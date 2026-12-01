"""Balance flattened Q-tile/KV-block tasks, then merge at most two partials."""
import ast
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys
from dn_candidate import candidate_tree
from main_candidates import PREAMBLE
from split_kv import generated_merge_source


def plan(q_len,kv_len,available_cores):
    if kv_len%128 or min(q_len,kv_len,available_cores)<=0:
        raise ValueError('Initial stream partition requires positive aligned lengths and cores')
    nq,nk = (q_len+127)//128,kv_len//128
    cores = min(available_cores,nq)
    total = nq*nk
    maximum_work = (total+cores-1)//cores
    slots = (maximum_work+nk-1)//nk+1
    return dict(q_tiles=nq,kv_blocks=nk,total_tasks=total,cores=cores,
                available_aic=available_cores,slots=slots,max_tasks_per_core=maximum_work)


def allow_q_tail(tree):
    """Use bounded global Q copies and ceil tile count; KV stays aligned."""
    forward = next(n for n in tree.body if isinstance(n,ast.FunctionDef))
    forward.body = [n for n in forward.body if not (isinstance(n,ast.Assert)
                    and ast.unparse(n.test)=='q_len % BR == 0')]
    for node in forward.body:
        if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name) and node.targets[0].id=='NUM_M_TILES':
            node.value = ast.parse('(q_len+BR-1)//BR',mode='eval').body
    return ast.fix_missing_locations(tree)


def partial_tree(q_len,kv_len,work):
    cores,slots,total,nk = [work[k] for k in ('cores','slots','total_tasks','kv_blocks')]
    tree = allow_q_tail(candidate_tree(direct_nz=True))
    forward = next(n for n in tree.body if isinstance(n,ast.FunctionDef))
    main = next(n for n in ast.walk(forward) if isinstance(n,ast.FunctionDef) and n.name=='main_with_lse')
    for arg in main.args.args:
        if arg.arg in ('O','LSE'):
            shape = f'({cores*slots*128}, D)' if arg.arg=='O' else f'({cores*slots*128},)'
            arg.annotation.args[0] = ast.parse(shape,mode='eval').body
    kernel = next(n for n in main.body if isinstance(n,ast.With))
    kernel.items[0].context_expr.args[0] = ast.Constant(cores)
    tile_loop = next(n for n in kernel.body if isinstance(n,ast.For))
    # Retain original Q loading, online softmax and output/LSE finalization.
    tile_body = tile_loop.body[1:]
    for node in ast.walk(ast.Module(body=tile_body,type_ignores=[])):
        if isinstance(node,ast.For) and isinstance(node.iter,ast.Call) and isinstance(node.iter.func,ast.Attribute) and node.iter.func.attr=='Pipelined':
            node.target = ast.Name(id='local_kv',ctx=ast.Store())
            node.iter.args[0] = ast.parse('kv_end-kv_begin',mode='eval').body
            node.body[0:0] = ast.parse('kv = kv_begin+local_kv').body
        if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id in ('store_lse','finalize_fp32','finalize_cast'):
            node.args[0] = ast.parse(f'bx*{slots}+slot',mode='eval').body
    shell = ast.parse(f'''
for slot in T.serial({slots}):
    mt = first_q+slot
    kv_begin = T.max(task_begin,mt*{nk})-mt*{nk}
    kv_end = T.min(task_end,(mt+1)*{nk})-mt*{nk}
    if kv_begin < kv_end:
        pass
''').body[0]
    shell.body[-1].body = tile_body
    index = kernel.body.index(tile_loop)
    kernel.body[index:index+1] = ast.parse(f'''
task_begin = (bx*{total})//{cores}
task_end = ((bx+1)*{total})//{cores}
first_q = task_begin//{nk}
''').body+[shell]
    return ast.fix_missing_locations(tree)


def merge_tree(q_len,work,rows):
    cores,slots,total,nk = [work[k] for k in ('cores','slots','total_tasks','kv_blocks')]
    tree = ast.parse(generated_merge_source(q_len,2,rows))
    merge = next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='merge')
    for arg in merge.args.args:
        if arg.arg in ('Parts','LSE'):
            shape = f'({cores*slots*128},128)' if arg.arg=='Parts' else f'({cores*slots*128},)'
            arg.annotation.args[0] = ast.parse(shape,mode='eval').body
    kernel = next(n for n in merge.body if isinstance(n,ast.With))
    copied = {'Parts':0,'LSE':0}
    for node in kernel.body:
        if not (isinstance(node,ast.Expr) and isinstance(node.value,ast.Call)):
            continue
        call = node.value
        if not (isinstance(call.func,ast.Attribute) and call.func.attr=='copy' and isinstance(call.args[0],ast.Subscript)):
            continue
        name = call.args[0].value.id
        if name not in copied:
            continue
        which = copied[name]
        text = f'{name}[base{which}:base{which}+{rows},0:128]' if name=='Parts' else f'LSE[base{which}:base{which}+{rows}]'
        call.args[0] = ast.parse(text,mode='eval').body
        copied[name] += 1
    if copied != {'Parts':2,'LSE':2}:
        raise RuntimeError('Unexpected merge load sites')
    indexing = ast.parse(f'''
query_tile = (bx*{rows})//128
within_tile = (bx*{rows})%128
core0 = (((query_tile*{nk}+1)*{cores})-1)//{total}
core1 = ((((query_tile+1)*{nk})*{cores})-1)//{total}
slot0 = query_tile-(((core0*{total})//{cores})//{nk})
slot1 = query_tile-(((core1*{total})//{cores})//{nk})
base0 = (core0*{slots}+slot0)*128+within_tile
base1 = (core1*{slots}+slot1)*128+within_tile
''').body
    kernel.body[0:0] = indexing
    return ast.fix_missing_locations(tree)


def build_candidates(q_len,kv_len,output_dir,force_cores=None):
    import torch
    import tilelang
    props = torch.npu.get_device_properties(0)
    actual = int(props.cube_core_num)
    if force_cores is not None and not 0<force_cores<=actual:
        raise ValueError('Invalid forced preflight core count')
    work = plan(q_len,kv_len,force_cores or actual)
    work['available_aic'] = actual
    work['forced_preflight_cores'] = force_cores
    print('[stream-k-plan]',json.dumps(work),flush=True)
    functions = {}
    for rows in (32,64):
        label = f'dn_stream_merge{rows}'
        text = PREAMBLE+'\n'+ast.unparse(partial_tree(q_len,kv_len,work))+'\n'+ast.unparse(merge_tree(q_len,work,rows))+'\n'
        path = Path(output_dir)/(label+'.py')
        path.write_text(text,encoding='utf-8')
        name = 'q4_stream_'+hashlib.sha256(text.encode()).hexdigest()[:12]
        spec = importlib.util.spec_from_file_location(name,path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        flags = {tilelang.PassConfigKey.TL_ENABLE_FAST_MATH:True}
        partial = tilelang.compile(module.flash_attention_fwd(q_len,kv_len,head_dim=128,
            out_dtype='float32',return_lse=True),out_idx=[-2,-1],pass_configs=flags)
        merge = tilelang.compile(module.merge_program(),out_idx=-1,pass_configs=flags)
        for suffix,kernel in [('partial',partial),('merge',merge)]:
            (Path(output_dir)/(label+'_'+suffix+'.cpp')).write_text(kernel.get_kernel_source(),encoding='utf-8')
        def run(q,k,v,partial=partial,merge=merge):
            parts,lse = partial(q,k,v)
            return merge(parts,lse)
        run.partial,run.merge,run.work_plan = partial,merge,work
        functions[label] = run
    return functions


def preflight(output_dir):
    import torch
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True,exist_ok=True)
    # 3 query tiles / 2 cores forces one Q tile to span two cores.
    functions = build_candidates(384,512,output_dir,force_cores=2)
    checks = []
    for seed in (42,43,44):
        torch.manual_seed(seed)
        cpu = [torch.randn(n,128,dtype=torch.bfloat16) for n in (384,512,512)]
        q,k,v = [x.npu() for x in cpu]
        ref = ((cpu[0].float()@cpu[1].float().T)/math.sqrt(128)).softmax(-1)@cpu[2].float()
        for label,fn in functions.items():
            actual = fn(q,k,v)
            torch.npu.synchronize()
            actual = actual.cpu()
            delta = actual-ref
            relative = delta.norm().item()/max(ref.norm().item(),1e-30)
            maximum = delta.abs().max().item()
            passed = (actual.shape==ref.shape and actual.dtype==torch.float32
                and bool(torch.isfinite(actual).all()) and relative<=.01 and maximum<=.02)
            checks.append(dict(label=label,seed=seed,relative_l2=relative,max_abs=maximum,passed=passed))
            (output_dir/'correctness.json').write_text(json.dumps(checks,indent=2))
            print('[stream-k-preflight]',json.dumps(checks[-1]),flush=True)
            if not passed:
                raise AssertionError('Stream partition/merge preflight failed; no timing')
