"""Small, auditable edits to the pinned PR; keep its layout and dynamic API."""
import difflib
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
KINDS = ('stages2', 'stages2_flags', 'stages2_flags_qresident')


def source(kind):
    if kind not in KINDS:
        raise ValueError(kind)
    raw = (HERE/'upstream_49a5122/core.py').read_bytes()
    manifest = json.loads((HERE/'upstream_49a5122/source.json').read_text())
    if hashlib.sha256(raw).hexdigest() != manifest['files']['core.py']:
        raise RuntimeError('Pinned PR core checksum mismatch')
    text = raw.decode('utf-8')
    def replace(old, new, count):
        nonlocal text
        if text.count(old) != count:
            raise RuntimeError('Unexpected PR callsites: '+old)
        text = text.replace(old, new)
    replace('num_stages: int = 3', 'num_stages: int = 2', 1)
    for name in ('K_shared', 'V_shared', 'S_ub'):
        replace(name+': 3,', name+': 2,', 2)
    if 'flags' in kind:
        replace('clear_accum=True)', 'clear_accum=True, unit_flag_ctrl=3)', 4)
        for old in ('T.dual_copy(qk_acc_l0c, S_ub[0:ROWS, 0:BC])',
                    'T.dual_copy(pv_acc_l0c, O_tmp_ub[0:ROWS, 0:D])'):
            replace(old, old[:-1]+', unit_flag_ctrl=3)', 2)
    if 'qresident' in kind:
        lines = text.splitlines()
        q_copy = 'T.copy(Q_shared[0:BR, 0:D], qk_a_l0)'
        if sum(line.strip()==q_copy for line in lines) != 2:
            raise RuntimeError('Unexpected automatic/manual Q copy sites')
        lines = [line for line in lines if line.strip()!=q_copy]
        count = 0
        for i in range(len(lines)-1, -1, -1):
            if 'T.copy(Q[mt * BR : (mt + 1) * BR, 0:D], Q_shared[0:BR, 0:D])' in lines[i]:
                pad = lines[i][:len(lines[i])-len(lines[i].lstrip())]
                lines.insert(i+1, pad+'T.copy(Q_shared[0:BR, 0:D], qk_a_l0)')
                count += 1
        if count != 2:
            raise RuntimeError('Unexpected Q block loading sites')
        text = '\n'.join(lines)+'\n'
    return text


def build_candidates(q_len, kv_len, output_dir):
    import tilelang
    import tilelang.ascend.language as T
    functions = {}
    original = (HERE/'upstream_49a5122/core.py').read_text(encoding='utf-8')
    for kind in KINDS:
        text = source(kind)
        output = Path(output_dir)/('minimal_'+kind)
        output.mkdir(parents=True, exist_ok=True)
        path = output/'core.py'
        path.write_text(text, encoding='utf-8')
        delta = list(difflib.unified_diff(original.splitlines(True), text.splitlines(True),
                     fromfile='a/core.py', tofile='b/core.py'))
        (output/'changes.patch').write_text(''.join(delta), encoding='utf-8')
        changes = dict(added=sum(x.startswith('+') and not x.startswith('+++') for x in delta),
                       removed=sum(x.startswith('-') and not x.startswith('---') for x in delta))
        (output/'diff_stats.json').write_text(json.dumps(changes, indent=2))
        name = 'q4_minimal_'+hashlib.sha256(text.encode()).hexdigest()[:12]
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        q = T.dynamic('q_len') if q_len % 128 else q_len
        k = T.dynamic('kv_len') if q_len % 128 else kv_len
        fn = tilelang.compile(module.flash_attention_fwd(q,k,head_dim=128,out_dtype='float32'),
            out_idx=-1,pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH:True})
        (output/'kernel.cpp').write_text(fn.get_kernel_source(), encoding='utf-8')
        label = 'minimal_'+kind
        functions[label] = fn
        print('[minimal-diff]',json.dumps(dict(label=label,**changes)),flush=True)
    return functions


def preflight(output_dir):
    import math
    import torch
    checks = []
    for qn,kn in ((128,256),(257,512)):
        output = Path(output_dir)/f'q{qn}-kv{kn}'
        functions = build_candidates(qn,kn,output)
        for seed in (42,43,44):
            torch.manual_seed(seed)
            cpu = [torch.randn(n,128,dtype=torch.bfloat16) for n in (qn,kn,kn)]
            q,k,v = [x.npu() for x in cpu]
            expected = ((cpu[0].float()@cpu[1].float().T)/math.sqrt(128)).softmax(-1)@cpu[2].float()
            for label,fn in functions.items():
                y = fn(q,k,v)
                torch.npu.synchronize()
                y = y.cpu()
                delta = y-expected
                relative = delta.norm().item()/max(expected.norm().item(),1e-30)
                maximum = delta.abs().max().item()
                passed = (y.shape==expected.shape and y.dtype==torch.float32 and
                          bool(torch.isfinite(y).all()) and relative<=.01 and maximum<=.02)
                row = dict(label=label,q_len=qn,kv_len=kn,seed=seed,
                           relative_l2=relative,max_abs=maximum,passed=passed)
                checks.append(row)
                (Path(output_dir)/'correctness.json').write_text(json.dumps(checks,indent=2))
                print('[minimal-preflight]',json.dumps(row),flush=True)
                if not passed:
                    raise AssertionError('Minimal-change preflight failed: '+label)
