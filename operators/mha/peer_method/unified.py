"""One DN/NZ policy: direct when Q tiles divide cores, otherwise Stream-K."""
import ast
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys
from dn_candidate import candidate_tree
from main_candidates import PREAMBLE
from stream_kv import plan, partial_tree, merge_tree


def build_candidates(q_len,kv_len,output_dir,force_cores=None):
    import torch
    import tilelang
    actual = int(torch.npu.get_device_properties(0).cube_core_num)
    if force_cores is not None and not 0<force_cores<=actual:
        raise ValueError('Invalid forced core count')
    work = plan(q_len,kv_len,force_cores or actual)
    direct = work['q_tiles'] % work['cores'] == 0 and q_len % 128 == 0
    work.update(available_aic=actual, forced_preflight_cores=force_cores,
                policy='dn_nz_unified', mode='direct' if direct else 'stream', merge_rows=64)
    # Tail Q always uses partial storage plus a bounded T.copy merge store.
    # It never uses a full-tile dual_copy store into a short final output tile.
    tree = candidate_tree(True) if direct else partial_tree(q_len,kv_len,work)
    text = PREAMBLE+'\n'+ast.unparse(tree)+'\n'
    if not direct:
        text += ast.unparse(merge_tree(q_len,work,64))+'\n'
    output_dir=Path(output_dir)
    output_dir.mkdir(parents=True,exist_ok=True)
    path=output_dir/'dn_unified.py'
    path.write_text(text,encoding='utf-8')
    name='q4_unified_'+hashlib.sha256(text.encode()).hexdigest()[:12]
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    sys.modules[name]=module
    spec.loader.exec_module(module)
    flags={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH:True}
    kernel=tilelang.compile(module.flash_attention_fwd(q_len,kv_len,head_dim=128,
        num_blocks=work['cores'] if direct else None,
        out_dtype='float32',return_lse=not direct),out_idx=-1 if direct else [-2,-1],pass_configs=flags)
    (output_dir/'dn_unified_main.cpp').write_text(kernel.get_kernel_source(),encoding='utf-8')
    if direct:
        def run(q,k,v):
            return kernel(q,k,v)
    else:
        merge=tilelang.compile(module.merge_program(),out_idx=-1,pass_configs=flags)
        (output_dir/'dn_unified_merge.cpp').write_text(merge.get_kernel_source(),encoding='utf-8')
        def run(q,k,v):
            parts,lse=kernel(q,k,v)
            return merge(parts,lse)
        run.partial,run.merge=kernel,merge
    run.work_plan=work
    print('[unified-plan]',json.dumps(work),flush=True)
    return {'dn_unified':run}


def preflight(output_dir):
    import torch
    checks=[]
    # Direct, crossing boundary, tail <64 and tail >64, and 4097-like geometry.
    for qn,kn,cores in [(128,256,2),(384,512,2),(257,512,2),(321,512,2),(4097,256,28)]:
        functions=build_candidates(qn,kn,Path(output_dir)/f'q{qn}-k{kn}',force_cores=cores)
        for seed in (42,43,44):
            torch.manual_seed(seed)
            cpu=[torch.randn(n,128,dtype=torch.bfloat16) for n in (qn,kn,kn)]
            q,k,v=[x.npu() for x in cpu]
            expected=((cpu[0].float()@cpu[1].float().T)/math.sqrt(128)).softmax(-1)@cpu[2].float()
            out=functions['dn_unified'](q,k,v)
            torch.npu.synchronize()
            actual=out.cpu()
            delta=actual-expected
            rel=delta.norm().item()/max(expected.norm().item(),1e-30)
            maximum=delta.abs().max().item()
            passed=(actual.shape==expected.shape and actual.dtype==torch.float32
                    and bool(torch.isfinite(actual).all()) and rel<=.01 and maximum<=.02)
            row=dict(q_len=qn,kv_len=kn,seed=seed,relative_l2=rel,max_abs=maximum,passed=passed)
            checks.append(row)
            Path(output_dir,'correctness.json').write_text(json.dumps(checks,indent=2))
            print('[unified-preflight]',json.dumps(row),flush=True)
            if not passed:
                raise AssertionError('Unified preflight failed; no performance measurement')
