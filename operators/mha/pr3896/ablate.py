"""Remove one optimization group at a time from the validated PR-derived core."""
import ast
import hashlib
import importlib.util
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
KINDS = ('no_flags', 'stages3', 'no_qresident', 'no_flags_no_qresident')


def source(kind):
    if kind not in KINDS:
        raise ValueError(kind)
    text = (HERE/'optimized_core.py').read_text(encoding='utf-8')
    if kind in ('no_flags', 'no_flags_no_qresident'):
        if text.count(', unit_flag_ctrl=3)') != 4:
            raise RuntimeError('Unexpected GEMM/Fixpipe sites')
        text = text.replace(', unit_flag_ctrl=3)', ')')
    if kind == 'stages3':
        if text.count('num_stages: int = 2') != 1:
            raise RuntimeError('Unexpected pipeline setting')
        text = text.replace('num_stages: int = 2','num_stages: int = 3')
        for name in ('K_shared','V_shared','S_ub'):
            if text.count(name+': 2,') != 2:
                raise RuntimeError('Unexpected buffer versions: '+name)
            text = text.replace(name+': 2,',name+': 3,')
    if kind in ('no_qresident', 'no_flags_no_qresident'):
        signature = 'def qk(kv, K, K_shared, qk_a_l0, qk_b_l0, qk_acc_l0c, S_ub):'
        call = 'qk(kv, K, K_shared, qk_a_l0, qk_b_l0, qk_acc_l0c, S_ub)'
        if text.count(signature) != 1 or text.count(call) != 2:
            raise RuntimeError('Unexpected qk macro interface')
        text = text.replace(signature,signature.replace('kv, K,','kv, K, Q_shared,')+
                            '\n        T.copy(Q_shared[0:BR, 0:D], qk_b_l0)')
        # Only update the call, not the newly changed signature.
        text = text.replace('\n        '+call,'\n        '+call.replace('kv, K,','kv, K, Q_shared,'))
        lines = text.splitlines()
        preload = 'T.copy(Q_shared[0:BR, 0:D], qk_b_l0)'
        removed = sum(line.strip()==preload and len(line)-len(line.lstrip())>8 for line in lines)
        if removed != 2:
            raise RuntimeError('Unexpected resident Q sites')
        text = '\n'.join(line for line in lines if not
            (line.strip()==preload and len(line)-len(line.lstrip())>8))+'\n'
    # Identify each ablation in captured work plans without changing scheduling.
    text = text.replace("policy='dn_nz_unified'", "policy='ablate_"+kind+"'")
    ast.parse(text)
    return text


def load(kind, output_dir):
    text = source(kind)
    output = Path(output_dir)/('ablate_'+kind)
    output.mkdir(parents=True,exist_ok=True)
    path = output/'operator.py'
    path.write_text(text,encoding='utf-8')
    name = 'q4_ablate_'+hashlib.sha256(text.encode()).hexdigest()[:12]
    spec = importlib.util.spec_from_file_location(name,path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module, output


def build_candidates(q_len, kv_len, output_dir, kinds=None):
    functions = {}
    for kind in (KINDS if kinds is None else kinds):
        module, output = load(kind,output_dir)
        functions['ablate_'+kind] = module.build_candidates(q_len,kv_len,output)['dn_unified']
    return functions


def preflight(output_dir, kinds=None):
    for kind in (KINDS if kinds is None else kinds):
        module, output = load(kind,output_dir)
        module.preflight(output/'preflight')
