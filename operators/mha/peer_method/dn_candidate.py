"""AC-inspired DN score layout with query-lane online softmax; one TL kernel."""
import ast
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys
from main_candidates import source_tree, PREAMBLE


QK = '''@T.macro
def qk(kv, K, K_shared, qk_a_l0, qk_b_l0, qk_acc_l0c, S_ub):
    T.copy(K[kv*BC:(kv+1)*BC, 0:D], K_shared[0:BC, 0:D])
    T.copy(K_shared[0:BC, 0:D], qk_a_l0)
    T.gemm(qk_a_l0, qk_b_l0, qk_acc_l0c, transpose_B=True, clear_accum=True, unit_flag_ctrl=3)
    T.dual_copy(qk_acc_l0c, S_ub[0:BC, 0:ROWS], unit_flag_ctrl=3)
'''

PACK = '''@T.macro
def pack_p(P_nz_ub, P_shared):
    # P is plain ND in per-AIV UB; compiler supplies UB->L1 ND/NZ conversion.
    T.dual_copy(P_nz_ub[0:BC, 0:ROWS], P_shared[0:BC, 0:BR])
'''

PV = '''@T.macro
def pv(kv, V, P_shared, V_shared, pv_a_l0, pv_b_l0, pv_acc_l0c, O_tmp_ub):
    T.copy(V[kv*BC:(kv+1)*BC, 0:D], V_shared[0:BC, 0:D])
    T.copy(P_shared[0:BC, 0:BR], pv_a_l0)
    T.copy(V_shared[0:BC, 0:D], pv_b_l0)
    T.gemm(pv_a_l0, pv_b_l0, pv_acc_l0c, transpose_A=True, clear_accum=True, unit_flag_ctrl=3)
    T.dual_copy(pv_acc_l0c, O_tmp_ub[0:ROWS, 0:D], unit_flag_ctrl=3)
'''


def softmax_source(direct_nz=False):
    lines = [
        '@T.macro',
        'def softmax(S_ub, P_nz_ub, m_ub, l_ub, alpha_ub, old_m_ub, row_sum_ub):',
        '    with T.SimdVF(latency=1000):',
        '        mask = S.pset(32, "PAT_ALL")',
        '        previous_max = S.vld(m_ub[0], "NORM")',
    ]
    if direct_nz:
        lines += [
            '        packed_mask = S.pset(16, "PAT_VL64")',
            '        probability_ptr = S.make_ubuf_ptr(T.access_ptr(P_nz_ub[0, 0], "w", BC+1, ROWS), "bfloat16")',
        ]
    # alloc_var is essential: ordinary immutable registers cannot cross a loop.
    for i in range(4):
        lines += [f'        maximum{i} = S.alloc_var(accum_dtype)',
                  f'        maximum{i} = S.vdup(-T.infinity(accum_dtype), accum_dtype, mask)']
    lines.append('        for j in range(0, BC, 4):')
    for i in range(4):
        lines += [f'            score{i} = S.vld(S_ub[j+{i}, 0], "NORM")',
                  f'            maximum{i} = S.vmax(maximum{i}, score{i}, mask)']
    lines += [
        '        maximum01 = S.vmax(maximum0, maximum1, mask)',
        '        maximum23 = S.vmax(maximum2, maximum3, mask)',
        '        scaled_max = S.vmuls(S.vmax(maximum01, maximum23, mask), T.float32(scale), mask)',
        '        next_max = S.vmax(previous_max, scaled_max, mask)',
        '        alpha = S.vexpdif(previous_max, next_max, mask)',
        '        S.vsts(m_ub[0], next_max, mask, "NORM_B32")',
        '        S.vsts(alpha_ub[0], alpha, mask, "NORM_B32")',
    ]
    for i in range(4):
        lines += [f'        sum{i} = S.alloc_var(accum_dtype)',
                  f'        sum{i} = S.vdup(T.float32(0), accum_dtype, mask)']
    lines.append('        for j in range(0, BC, 4):')
    for i in range(4):
        lines += [
            f'            value{i} = S.vmuls(S.vld(S_ub[j+{i}, 0], "NORM"), T.float32(scale), mask)',
            f'            probability{i} = S.vexpdif(value{i}, next_max, mask)',
            f'            sum{i} = S.vadd(sum{i}, probability{i}, mask)',
            f'            cast{i} = S.vcvt(probability{i}, "bfloat16", mask, part=0)',
        ]
        if direct_nz:
            lines += [
                f'            packed_bits{i} = S.vpack(T.reinterpret(cast{i}, "uint32x64"), part=0)',
                f'            probability_ptr = S.vsstb(T.reinterpret(packed_bits{i}, "bfloat16x128"), probability_ptr, T.int32(((BC+1)<<16)|1), packed_mask, update=True)',
            ]
        else:
            lines.append(f'            S.vsts(P_nz_ub[j+{i}, 0], cast{i}, mask, "PK_B32")')
    lines += [
        '        sum01 = S.vadd(sum0, sum1, mask)',
        '        sum23 = S.vadd(sum2, sum3, mask)',
        '        block_sum = S.vadd(sum01, sum23, mask)',
        '        denominator = S.alloc_var(accum_dtype)',
        '        denominator = S.vld(l_ub[0], "NORM")',
        '        S.vmadd(denominator, alpha, block_sum, mask)',
        '        S.vsts(l_ub[0], denominator, mask, "NORM_B32")',
    ]
    return '\n'.join(lines)


def candidate_tree(direct_nz=False):
    tree = source_tree('gqa_s2_kv2_s2buf')
    forward = next(n for n in tree.body if isinstance(n, ast.FunctionDef))
    replacements = {name: ast.parse(text).body[0] for name, text in
                    [('qk',QK),('softmax',softmax_source(direct_nz)),('pack_p',PACK),('pv',PV)]}
    for i in range(len(forward.body)-1,-1,-1):
        node = forward.body[i]
        if isinstance(node,ast.FunctionDef) and node.name in replacements:
            forward.body[i] = replacements[node.name]
        elif isinstance(node,ast.FunctionDef) and node.name=='kv_manual':
            del forward.body[i]
    shapes = dict(qk_a_l0='(BC, D)', qk_b_l0='(BR, D)', qk_acc_l0c='(BC, BR)',
                  P_shared='(BC, BR)', pv_a_l0='(BC, BR)', pv_b_l0='(BC, D)',
                  V_shared='(BC, D)', S_ub='(BC, ROWS)', P_nz_ub='(BC, ROWS)')
    if direct_nz:
        shapes['P_nz_ub'] = '(BC+1, ROWS)'
    for node in ast.walk(forward):
        if isinstance(node,ast.Assign) and len(node.targets)==1 and isinstance(node.targets[0],ast.Name):
            name = node.targets[0].id
            if name in shapes and isinstance(node.value,ast.Call):
                node.value.args[0] = ast.parse(shapes[name],mode='eval').body
            elif name=='kv_step':
                node.value = ast.Name(id='kv_auto',ctx=ast.Load())
        if not isinstance(node,ast.Call) or not isinstance(node.func,ast.Attribute):
            continue
        if node.func.attr=='copy' and len(node.args)>1 and isinstance(node.args[1],ast.Name):
            if (node.args[1].id=='qk_a_l0' and isinstance(node.args[0],ast.Subscript)
                    and isinstance(node.args[0].value,ast.Name) and node.args[0].value.id=='Q_shared'):
                node.args[1].id = 'qk_b_l0'
        if node.func.attr=='annotate_buffer_versions':
            for key in node.args[0].keys:
                if isinstance(key,ast.Name) and key.id=='qk_a_l0':
                    key.id = 'qk_b_l0'
    # A plain ND probability buffer is required for the initial compiler conversion path.
    for main in [n for n in ast.walk(forward) if isinstance(n,ast.FunctionDef) and n.name in ('main','main_with_lse')]:
        kernel = next(n for n in main.body if isinstance(n,ast.With))
        if not direct_nz:
            kernel.body = [n for n in kernel.body if not (isinstance(n,ast.Expr)
                and isinstance(n.value,ast.Call) and isinstance(n.value.func,ast.Attribute)
                and n.value.func.attr=='annotate_layout')]
    forward.body.insert(0,ast.parse('assert not manual_schedule').body[0])
    scale_index = next(i for i,n in enumerate(forward.body) if isinstance(n,ast.Assign)
                       and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='scale')
    forward.body[scale_index+1:scale_index+1] = ast.parse('assert scale > 0\nassert BR == 128 and BC == 128').body
    return ast.fix_missing_locations(tree)


def build_candidates(q_len, kv_len, output_dir, include_nz=False):
    import tilelang
    if q_len % 128 or kv_len % 128:
        raise ValueError('Initial DN prototype requires static 128-aligned lengths')
    candidates = {}
    for direct_nz in ((False,True) if include_nz else (False,)):
        label = 'dn_query_lanes_nz' if direct_nz else 'dn_query_lanes'
        text = PREAMBLE+'\n'+ast.unparse(candidate_tree(direct_nz))+'\n'
        path = Path(output_dir)/(label+'.py')
        path.write_text(text,encoding='utf-8')
        name = 'q4_dn_'+hashlib.sha256(text.encode()).hexdigest()[:12]
        spec = importlib.util.spec_from_file_location(name,path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        kernel = tilelang.compile(module.flash_attention_fwd(q_len,kv_len,head_dim=128,out_dtype='float32'),
            out_idx=-1,pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH:True})
        cpp = kernel.get_kernel_source()
        if isinstance(cpp,str) and cpp.strip():
            (Path(output_dir)/(label+'.cpp')).write_text(cpp,encoding='utf-8')
            counts = {term:cpp.lower().count(term) for term in ['nd2nz','vsstb','vpack','transpose']}
            (Path(output_dir)/(label+'_codegen.json')).write_text(json.dumps(counts,indent=2))
            print('[dn-codegen]',label,json.dumps(counts),flush=True)
        candidates[label] = kernel
    return candidates


def preflight(output_dir, include_nz=False):
    """Small nonsquare CPU-reference check to catch orientation/layout mistakes."""
    import torch
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True,exist_ok=True)
    kernels = build_candidates(128,256,output_dir,include_nz=include_nz)
    checks = []
    for seed in (42,43,44):
        torch.manual_seed(seed)
        cpu = [torch.randn(n,128,dtype=torch.bfloat16) for n in (128,256,256)]
        q,k,v = [x.npu() for x in cpu]
        ref = ((cpu[0].float()@cpu[1].float().T)/math.sqrt(128)).softmax(-1)@cpu[2].float()
        for label,kernel in kernels.items():
            out = kernel(q,k,v)
            torch.npu.synchronize()
            actual = out.cpu()
            delta = actual-ref
            rel = delta.norm().item()/max(ref.norm().item(),1e-30)
            maximum = delta.abs().max().item()
            passed = (actual.shape==ref.shape and actual.dtype==torch.float32
                      and bool(torch.isfinite(actual).all()) and rel<=.01 and maximum<=.02)
            checks.append(dict(label=label,seed=seed,q_len=128,kv_len=256,relative_l2=rel,max_abs=maximum,passed=passed))
            (output_dir/'correctness.json').write_text(json.dumps(checks,indent=2))
            print('[dn-preflight]',json.dumps(checks[-1]),flush=True)
            if not passed:
                raise AssertionError('DN orientation/layout preflight failed: '+label+'; no timing')
