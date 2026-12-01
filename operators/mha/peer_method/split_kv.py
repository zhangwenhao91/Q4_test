"""Experimental split-KV attention; keep FP32 partials and merge with LSE."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent


def generated_source(splits):
    if splits not in (2, 4):
        raise ValueError('Initial candidates: 2 or 4 KV splits')
    path = HERE/'tests/test_mha.py'
    text = path.read_text(encoding='utf-8')
    manifest = json.loads((HERE/'upstream/source.json').read_text())
    if hashlib.sha256(path.read_bytes()).hexdigest() != manifest['files']['test_mha.py']:
        raise RuntimeError('Peer source checksum mismatch')
    tree = ast.parse(text)
    nodes = [n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef))
             and n.name in ('FwdTiling', 'flash_attention_fwd')]
    source = '\n\n'.join(('@dataclass(frozen=True)\n' if isinstance(n, ast.ClassDef) else '')
                           + ast.get_source_segment(text, n) for n in nodes)
    def replace(old, new, count):
        nonlocal source
        if source.count(old) != count:
            raise RuntimeError('Unexpected peer source: ' + old[:70])
        source = source.replace(old, new)
    replace('NUM_KV_BLOCKS = kv_len // BC',
            f'assert isinstance(kv_len, int) and kv_len % (BC * {splits}) == 0\n'
            f'    KV_SPLITS = {splits}\n'
            '    Q_PAD = NUM_M_TILES * BR\n'
            '    NUM_KV_BLOCKS = kv_len // (BC * KV_SPLITS)', 1)
    replace('O: T.Buffer((q_len, D), out_dtype)',
            'O: T.Buffer((KV_SPLITS * Q_PAD, D), out_dtype)', 2)
    replace('LSE: T.Buffer((q_len,), accum_dtype)',
            'LSE: T.Buffer((KV_SPLITS * Q_PAD,), accum_dtype)', 1)
    # Preserve indentation in both branches; all output tiles have padded rows.
    source = source.replace('with T.Kernel(NUM_BLOCKS) as bx:',
                            'with T.Kernel(NUM_BLOCKS * KV_SPLITS) as block_id:')
    lines = source.splitlines()
    for i in range(len(lines)-1, -1, -1):
        if 'with T.Kernel(NUM_BLOCKS * KV_SPLITS) as block_id:' in lines[i]:
            pad = ' ' * (len(lines[i]) - len(lines[i].lstrip()) + 4)
            lines[i+1:i+1] = [pad+'bx = block_id % NUM_BLOCKS',
                              pad+'split_id = block_id // NUM_BLOCKS']
    source = '\n'.join(lines)
    import re
    source, count = re.subn(r'(kv_step\(\s*)kv,', r'\1kv + split_id * NUM_KV_BLOCKS,', source)
    if count != 2:
        raise RuntimeError('Expected two KV pipeline callsites')
    for name, count in [('store_lse', 1), ('finalize_fp32', 2), ('finalize_cast', 2)]:
        source, actual = re.subn(r'(?m)^(\s*)'+name+r'\(mt,',
            r'\1'+name+'(mt + split_id * NUM_M_TILES,', source)
        if actual != count:
            raise RuntimeError('Unexpected finalize callsites: ' + name)
    preamble = ('import math\nfrom dataclasses import dataclass\n'
                'import tilelang.ascend.language as T\n'
                'from tilelang.ascend.language import simd as S\n'
                'from tilelang.layout import make_ascend_compact_nz_layout\n\n')
    return preamble + source + '\n'


def merge_program(q_len, splits):
    import tilelang.ascend.language as T
    from tilelang.ascend.language import simd as S
    q_pad = ((q_len + 127)//128)*128
    rows = 16

    @T.prim_func
    def merge(
        Parts: T.Buffer((splits*q_pad, 128), 'float32'),
        LSE: T.Buffer((splits*q_pad,), 'float32'),
        O: T.Buffer((q_len, 128), 'float32'),
    ):
        with T.Kernel(T.ceildiv(q_len, rows)) as bx:
            part_ub = T.alloc_shared((splits, rows, 128), 'float32')
            lse_ub = T.alloc_shared((splits, rows), 'float32')
            out_ub = T.alloc_shared((rows, 128), 'float32')
            for s in T.serial(splits):
                T.copy(Parts[s*q_pad+bx*rows:s*q_pad+(bx+1)*rows, 0:128],
                       part_ub[s, 0:rows, 0:128])
                T.copy(LSE[s*q_pad+bx*rows:s*q_pad+(bx+1)*rows], lse_ub[s, 0:rows])
            with T.SimdVF():
                mask = S.pset(32, 'PAT_ALL')
                for r in range(rows):
                    maximum = S.vld(lse_ub[0, r], 'BRC_B32')
                    for s in range(1, splits):
                        maximum = S.vmax(maximum, S.vld(lse_ub[s, r], 'BRC_B32'), mask)
                    denom = S.vdup(T.float32(0), 'float32', mask)
                    acc0 = S.vdup(T.float32(0), 'float32', mask)
                    acc1 = S.vdup(T.float32(0), 'float32', mask)
                    for s in range(splits):
                        weight = S.vexpdif(S.vld(lse_ub[s, r], 'BRC_B32'), maximum, mask)
                        denom = S.vadd(denom, weight, mask)
                        acc0 = S.vadd(acc0, S.vmul(S.vld(part_ub[s, r, 0], 'NORM'), weight, mask), mask)
                        acc1 = S.vadd(acc1, S.vmul(S.vld(part_ub[s, r, 64], 'NORM'), weight, mask), mask)
                    S.vsts(out_ub[r, 0], S.vdiv(acc0, denom, mask), mask, 'NORM_B32')
                    S.vsts(out_ub[r, 64], S.vdiv(acc1, denom, mask), mask, 'NORM_B32')
            T.copy(out_ub, O[bx*rows:(bx+1)*rows, 0:128])
    return merge


def build(q_len, kv_len, splits, output_dir):
    import tilelang
    import tilelang.ascend.language as T
    source = generated_source(splits)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir/f'split_kv_{splits}.py'
    path.write_text(source, encoding='utf-8')
    name = 'q4_split_kv_' + hashlib.sha256(source.encode()).hexdigest()[:12]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    # Nonaligned Q remains runtime dynamic; KV length is specialized and aligned.
    q_symbol = T.dynamic('q_len') if q_len % 128 else q_len
    flags = {tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True}
    partial = tilelang.compile(module.flash_attention_fwd(
        q_symbol, kv_len, head_dim=128, out_dtype='float32', return_lse=True),
        out_idx=[-2, -1], pass_configs=flags)
    merge = tilelang.compile(merge_program(q_len, splits), out_idx=-1, pass_configs=flags)
    def run(q, k, v):
        parts, lse = partial(q, k, v)
        return merge(parts, lse)
    return run
