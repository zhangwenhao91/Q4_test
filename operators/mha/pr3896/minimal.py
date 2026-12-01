"""Small, auditable edits to the pinned PR; keep its layout and dynamic API."""
import ast
import difflib
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PREAMBLE = (
    'import math\nfrom dataclasses import dataclass\n'
    'import tilelang.ascend.language as T\n'
    'from tilelang.ascend.language import simd as S\n'
    'from tilelang.layout import make_ascend_compact_nz_layout\n'
)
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


def preflight(output_dir, scheduled=False):
    import math
    import torch
    checks = []
    cases = ((128,256),(384,512),(257,512),(321,512)) if scheduled else ((128,256),(257,512))
    for qn,kn in cases:
        output = Path(output_dir)/f'q{qn}-kv{kn}'
        functions = (build_scheduled(qn,kn,output,force_cores=2) if scheduled else build_candidates(qn,kn,output))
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


def scheduled_tree(q_len, kv_len, work, base_tree):
    cores, slots, total, nk = [work[k] for k in ('cores', 'slots', 'total_tasks', 'kv_blocks')]
    tree = base_tree
    forward = next((n for n in tree.body if isinstance(n, ast.FunctionDef)))
    main = next((n for n in ast.walk(forward) if isinstance(n, ast.FunctionDef) and n.name == 'main_with_lse'))
    for arg in main.args.args:
        if arg.arg in ('O', 'LSE'):
            shape = f'({cores * slots * 128}, D)' if arg.arg == 'O' else f'({cores * slots * 128},)'
            arg.annotation.args[0] = ast.parse(shape, mode='eval').body
    kernel = next((n for n in main.body if isinstance(n, ast.With)))
    kernel.items[0].context_expr.args[0] = ast.Constant(cores)
    tile_loop = next((n for n in kernel.body if isinstance(n, ast.For)))
    tile_body = tile_loop.body[1:]
    for node in ast.walk(ast.Module(body=tile_body, type_ignores=[])):
        if isinstance(node, ast.For) and isinstance(node.iter, ast.Call) and isinstance(node.iter.func, ast.Attribute) and (node.iter.func.attr == 'Pipelined'):
            node.target = ast.Name(id='local_kv', ctx=ast.Store())
            node.iter.args[0] = ast.parse('kv_end-kv_begin', mode='eval').body
            node.body[0:0] = ast.parse('kv = kv_begin+local_kv').body
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and (node.func.id in ('store_lse', 'finalize_fp32', 'finalize_cast')):
            node.args[0] = ast.parse(f'bx*{slots}+slot', mode='eval').body
    shell = ast.parse(f'\nfor slot in T.serial({slots}):\n    mt = first_q+slot\n    kv_begin = T.max(task_begin,mt*{nk})-mt*{nk}\n    kv_end = T.min(task_end,(mt+1)*{nk})-mt*{nk}\n    if kv_begin < kv_end:\n        pass\n').body[0]
    shell.body[-1].body = tile_body
    index = kernel.body.index(tile_loop)
    kernel.body[index:index + 1] = ast.parse(f'\ntask_begin = (bx*{total})//{cores}\ntask_end = ((bx+1)*{total})//{cores}\nfirst_q = task_begin//{nk}\n').body + [shell]
    return ast.fix_missing_locations(tree)


def build_scheduled(q_len, kv_len, output_dir, force_cores=None):
    """PR layout/softmax + the 17-line patch + generic task balancing."""
    import torch
    import tilelang
    from .optimized_core import plan, merge_program
    actual = int(torch.npu.get_device_properties(0).cube_core_num)
    if force_cores is not None and not 0<force_cores<=actual:
        raise ValueError('Invalid forced core count')
    work = plan(q_len,kv_len,force_cores or actual)
    work.update(available_aic=actual,forced_preflight_cores=force_cores)
    direct = q_len%128==0 and work['q_tiles']%work['cores']==0
    work.update(policy='pr_layout_balanced',mode='direct' if direct else 'stream',merge_rows=64)
    text = source('stages2_flags_qresident')
    text = text.replace('assert q_len > 0 and q_len % BR == 0','assert q_len > 0')
    tree = ast.parse(text)
    tree.body = [n for n in tree.body if isinstance(n,(ast.ClassDef,ast.FunctionDef))
                 and n.name in ('FwdTiling','flash_attention_fwd')]
    if not direct:
        tree = scheduled_tree(q_len,kv_len,work,tree)
    text = PREAMBLE+'\n'+ast.unparse(tree)+'\n'
    output = Path(output_dir)/'minimal_balanced'
    output.mkdir(parents=True,exist_ok=True)
    path = output/'core.py'
    path.write_text(text,encoding='utf-8')
    original = (HERE/'upstream_49a5122/core.py').read_text(encoding='utf-8')
    (output/'changes.patch').write_text(''.join(difflib.unified_diff(original.splitlines(True),
        text.splitlines(True),fromfile='a/core.py',tofile='b/core.py')),encoding='utf-8')
    name = 'q4_minimal_balanced_'+hashlib.sha256(text.encode()).hexdigest()[:12]
    spec = importlib.util.spec_from_file_location(name,path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    flags = {tilelang.PassConfigKey.TL_ENABLE_FAST_MATH:True}
    partial = tilelang.compile(module.flash_attention_fwd(q_len,kv_len,head_dim=128,
        num_blocks=work['cores'] if direct else None,out_dtype='float32',return_lse=not direct),
        out_idx=-1 if direct else [-2,-1],pass_configs=flags)
    (output/'main.cpp').write_text(partial.get_kernel_source(),encoding='utf-8')
    if direct:
        def run(q,k,v):
            return partial(q,k,v)
    else:
        merge = tilelang.compile(merge_program(q_len,work,64),out_idx=-1,pass_configs=flags)
        (output/'merge.cpp').write_text(merge.get_kernel_source(),encoding='utf-8')
        def run(q,k,v):
            parts,lse = partial(q,k,v)
            return merge(parts,lse)
        run.partial,run.merge = partial,merge
    run.work_plan = work
    return {'minimal_balanced':run}
