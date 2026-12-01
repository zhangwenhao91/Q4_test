"""Single-kernel candidates: paired unit flags, and peer GQA core at one head."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PREAMBLE = ('import math\nfrom dataclasses import dataclass\n'
            'import tilelang.ascend.language as T\n'
            'from tilelang.ascend.language import simd as S\n'
            'from tilelang.layout import make_ascend_compact_nz_layout\n')


def source_tree(kind):
    pipeline = kind.startswith('gqa_s2')
    base_kind = 'gqa_core' if pipeline else kind
    if base_kind == 'unitflag':
        path = HERE/'tests/test_mha.py'
        manifest = json.loads((HERE/'upstream/source.json').read_text())
        digest = manifest['files']['test_mha.py']
    elif base_kind == 'gqa_core':
        path = HERE/'gqa_core/test_gqa.py'
        digest = json.loads((HERE/'gqa_core/source.json').read_text())['sha256']
    else:
        raise ValueError(kind)
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise RuntimeError('Candidate source checksum mismatch')
    tree = ast.parse(path.read_text(encoding='utf-8'))
    nodes = [n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef))
             and n.name in ('FwdTiling', 'flash_attention_fwd')]
    if len(nodes) != 2:
        raise RuntimeError('Unexpected upstream definitions')
    tree = ast.Module(body=nodes, type_ignores=[])
    if base_kind == 'unitflag':
        counts = {'gemm': 0, 'dual_copy': 0}
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                continue
            if not isinstance(node.func.value, ast.Name) or node.func.value.id != 'T':
                continue
            name = node.func.attr
            match = name == 'gemm' or (name == 'dual_copy' and node.args
                and isinstance(node.args[0], ast.Name)
                and node.args[0].id in ('qk_acc_l0c', 'pv_acc_l0c'))
            if match:
                if any(k.arg=='unit_flag_ctrl' for k in node.keywords):
                    raise RuntimeError('Unexpected preexisting unit flag')
                node.keywords.append(ast.keyword(arg='unit_flag_ctrl', value=ast.Constant(3)))
                counts[name] += 1
        if counts != {'gemm': 4, 'dual_copy': 4}:
            raise RuntimeError('Unexpected paired flag callsites: '+str(counts))
    if pipeline:
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef))
        stage = next(n for n in cls.body if isinstance(n, ast.AnnAssign) and n.target.id=='num_stages')
        if stage.value.value != 3:
            raise RuntimeError('Unexpected original pipeline depth')
        stage.value = ast.Constant(2)
        buffers = {'K_shared', 'V_shared'} if 'kv2' in kind else set()
        if kind.endswith('_s2buf'):
            buffers.add('S_ub')
        edits = {name: 0 for name in buffers}
        for node in ast.walk(tree):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr=='annotate_buffer_versions'):
                for key, value in zip(node.args[0].keys, node.args[0].values):
                    if isinstance(key, ast.Name) and key.id in buffers:
                        if not isinstance(value, ast.Constant) or value.value != 3:
                            raise RuntimeError('Unexpected original buffer depth')
                        value.value = 2
                        edits[key.id] += 1
        if any(count!=2 for count in edits.values()):
            raise RuntimeError('Unexpected buffer callsites: '+str(edits))
    return ast.fix_missing_locations(tree)


def build_candidates(q_len, kv_len, output_dir, tune_pipeline=False, selected=None):
    import tilelang
    import tilelang.ascend.language as T
    output_dir = Path(output_dir)
    candidates = {}
    kinds = (('gqa_core', 'gqa_s2', 'gqa_s2_kv2', 'gqa_s2_kv2_s2buf')
             if tune_pipeline else ('unitflag', 'gqa_core'))
    if selected is not None:
        if selected not in kinds:
            raise ValueError('Unknown selected candidate: '+selected)
        kinds = (selected,)
    for kind in kinds:
        if kind != 'unitflag' and q_len % 128:
            continue  # This source has no dynamic/nonaligned Q support.
        text = PREAMBLE + '\n' + ast.unparse(source_tree(kind)) + '\n'
        path = output_dir/(kind+'.py')
        path.write_text(text, encoding='utf-8')
        name = 'q4_main_'+hashlib.sha256(text.encode()).hexdigest()[:12]
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        q = T.dynamic('q_len') if q_len % 128 else q_len
        kv = T.dynamic('kv_len') if q_len % 128 else kv_len
        candidates[kind] = tilelang.compile(module.flash_attention_fwd(
            q, kv, head_dim=128, out_dtype='float32'), out_idx=-1,
            pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True})
    return candidates
