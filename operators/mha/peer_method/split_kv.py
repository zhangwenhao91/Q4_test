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


def generated_merge_source(q_len, splits, rows=16):
    """Emit an explicit SSA reduction; no SIMD values escape a loop frame."""
    if q_len <= 0 or splits not in (2, 4) or rows not in (16, 32, 64):
        raise ValueError('Invalid merge configuration')
    q_pad = ((q_len + 127)//128)*128
    lines = [
        'def merge_program():',
        '    @T.prim_func',
        '    def merge(',
        f"        Parts: T.Buffer(({splits*q_pad}, 128), 'float32'),",
        f"        LSE: T.Buffer(({splits*q_pad},), 'float32'),",
        f"        O: T.Buffer(({q_len}, 128), 'float32'),",
        '    ):',
        f'        with T.Kernel({(q_len+rows-1)//rows}) as bx:',
        f"            part_ub = T.alloc_shared(({splits}, {rows}, 128), 'float32')",
        f"            lse_ub = T.alloc_shared(({splits}, {rows}), 'float32')",
        f"            out_ub = T.alloc_shared(({rows}, 128), 'float32')",
    ]
    # Explicit copies also avoid runtime split indexing in the generated merge.
    for i in range(splits):
        lines += [
            f'            T.copy(Parts[{i*q_pad}+bx*{rows}:{i*q_pad}+(bx+1)*{rows}, 0:128], part_ub[{i}, 0:{rows}, 0:128])',
            f'            T.copy(LSE[{i*q_pad}+bx*{rows}:{i*q_pad}+(bx+1)*{rows}], lse_ub[{i}, 0:{rows}])',
        ]
    lines += ['            with T.SimdVF():',
              "                mask = S.pset(32, 'PAT_ALL')",
              f'                for r in range({rows}):']
    body = ["lse0 = S.vld(lse_ub[0, r], 'BRC_B32')"]
    for i in range(1, splits):
        body += [f"lse{i} = S.vld(lse_ub[{i}, r], 'BRC_B32')"]
    body += ['max0 = lse0']
    for i in range(1, splits):
        body += [f'max{i} = S.vmax(max{i-1}, lse{i}, mask)']
    for i in range(splits):
        body += [f'w{i} = S.vexpdif(lse{i}, max{splits-1}, mask)']
        body += [f"p{i}_lo = S.vmul(S.vld(part_ub[{i}, r, 0], 'NORM'), w{i}, mask)",
                 f"p{i}_hi = S.vmul(S.vld(part_ub[{i}, r, 64], 'NORM'), w{i}, mask)"]
    body += ['den0 = w0', 'lo0 = p0_lo', 'hi0 = p0_hi']
    for i in range(1, splits):
        body += [f'den{i} = S.vadd(den{i-1}, w{i}, mask)',
                 f'lo{i} = S.vadd(lo{i-1}, p{i}_lo, mask)',
                 f'hi{i} = S.vadd(hi{i-1}, p{i}_hi, mask)']
    body += [f"S.vsts(out_ub[r, 0], S.vdiv(lo{splits-1}, den{splits-1}, mask), mask, 'NORM_B32')",
             f"S.vsts(out_ub[r, 64], S.vdiv(hi{splits-1}, den{splits-1}, mask), mask, 'NORM_B32')"]
    lines += ['                    '+line for line in body]
    lines += [f'            T.copy(out_ub, O[bx*{rows}:(bx+1)*{rows}, 0:128])',
              '    return merge', '']
    return '\n'.join(lines)


def build(q_len, kv_len, splits, output_dir, merge_rows=16):
    import tilelang
    import tilelang.ascend.language as T
    source = generated_source(splits) + '\n' + generated_merge_source(q_len, splits, merge_rows)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir/f'split_kv_{splits}_merge{merge_rows}.py'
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
    merge = tilelang.compile(module.merge_program(), out_idx=-1, pass_configs=flags)
    def run(q, k, v):
        parts, lse = partial(q, k, v)
        return merge(parts, lse)
    run.partial = partial
    run.merge = merge
    return run
