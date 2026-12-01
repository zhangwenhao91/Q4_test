"""Experimental two-KV-block online-softmax update in a single kernel."""
import ast
import hashlib
import importlib.util
from pathlib import Path
import sys
from main_candidates import source_tree, PREAMBLE


def softmax_source():
    lines = [
        '@T.macro',
        'def softmax(S_ub, P_nz_ub, m_ub, l_ub, alpha_ub, old_m_ub, row_sum_ub, S_next, P_next):',
        '    with T.SimdVF(latency=1400):',
        '        full = S.pset(32, "PAT_ALL")',
        '        one = S.pset(32, "PAT_VL1")',
        '        b16 = S.pset(16, "PAT_VL128")',
        '        old_max = S.vld(m_ub[0], "NORM")',
        '        ptr0 = S.make_ubuf_ptr(T.access_ptr(P_nz_ub[0, 0], "w", ROWS+1, BC), "bfloat16")',
        '        ptr1 = S.make_ubuf_ptr(T.access_ptr(P_next[0, 0], "w", ROWS+1, BC), "bfloat16")',
        '        for r in range(0, ROWS, 2):',
    ]
    for row in (0, 1):
        rr = 'r' if row == 0 else 'r+1'
        for seg, buf in enumerate(('S_ub', 'S_next')):
            for half in (0, 1):
                lines.append(f'            s{row}{seg}{half} = S.vld({buf}[{rr}, {half*64}], "NORM")')
        lines += [
            f'            a{row} = S.vmax(s{row}00, s{row}01, full)',
            f'            b{row} = S.vmax(s{row}10, s{row}11, full)',
            f'            max{row} = S.vmuls(S.vcmax(S.vmax(a{row}, b{row}, full), full), T.float32(scale), one)',
            f'            S.vsts(m_ub[{rr}], max{row}, one, "ONEPT_B32")',
        ]
    lines += [
        '        S.mem_bar("VST_VLD")',
        '        new_max = S.vmax(S.vld(m_ub[0], "NORM"), old_max, full)',
        '        S.vsts(m_ub[0], new_max, full, "NORM_B32")',
        '        S.mem_bar("VST_VLD")',
        '        for r in range(0, ROWS, 2):',
    ]
    for row in (0, 1):
        rr = 'r' if row == 0 else 'r+1'
        lines.append(f'            m{row} = S.vld(m_ub[{rr}], "BRC_B32")')
        for seg, buf in enumerate(('S_ub', 'S_next')):
            lines += [f'            p{row}{seg}0, p{row}{seg}1 = S.vld2({buf}[{rr}, 0], "DINTLV_B32")']
            for half in (0, 1):
                lines.append(f'            e{row}{seg}{half} = S.vexpdif(S.vmuls(p{row}{seg}{half}, T.float32(scale), full), m{row}, full)')
        lines += [
            f'            sum{row}a = S.vadd(e{row}00, e{row}01, full)',
            f'            sum{row}b = S.vadd(e{row}10, e{row}11, full)',
            f'            sum{row} = S.vcadd(S.vadd(sum{row}a, sum{row}b, full), full)',
            f'            S.vsts(row_sum_ub[{rr}], sum{row}, one, "ONEPT_B32")',
        ]
    for seg in (0, 1):
        for row in (0, 1):
            lines += [
                f'            even{row}{seg} = S.vcvt(e{row}{seg}0, "bfloat16", full, sat=False, part=0)',
                f'            odd{row}{seg} = S.vcvt(e{row}{seg}1, "bfloat16", full, sat=False, part=1)',
                f'            bits{row}{seg} = S.vor(T.reinterpret(even{row}{seg}, "uint16x128"), T.reinterpret(odd{row}{seg}, "uint16x128"), b16)',
                f'            ptr{seg} = S.vsstb(T.reinterpret(bits{row}{seg}, "bfloat16x128"), ptr{seg}, T.int32(((ROWS+1)<<16)|1), b16, update=True)',
            ]
    lines += [
        '        S.mem_bar("VST_VLD")',
        '        alpha = S.vexpdif(old_max, new_max, full)',
        '        S.vsts(alpha_ub[0], alpha, full, "NORM_B32")',
        '        denominator = S.alloc_var(accum_dtype)',
        '        denominator = S.vld(l_ub[0], "NORM")',
        '        S.vmadd(denominator, alpha, S.vld(row_sum_ub[0], "NORM"), full)',
        '        S.vsts(l_ub[0], denominator, full, "NORM_B32")',
    ]
    return '\n'.join(lines)


PV = '''@T.macro
def pv(kv, V, P_shared, V_shared, pv_a_l0, pv_b_l0, pv_acc_l0c, O_tmp_ub, P_shared_next):
    T.copy(V[kv*BC:(kv+1)*BC, 0:D], V_shared[0:D, 0:BC], transpose=True)
    T.copy(P_shared[0:BR, 0:BC], pv_a_l0)
    T.copy(V_shared[0:D, 0:BC], pv_b_l0)
    T.gemm(pv_a_l0, pv_b_l0, pv_acc_l0c, transpose_B=True, clear_accum=True)
    T.copy(V[(kv+1)*BC:(kv+2)*BC, 0:D], V_shared[0:D, 0:BC], transpose=True)
    T.copy(P_shared_next[0:BR, 0:BC], pv_a_l0)
    T.copy(V_shared[0:D, 0:BC], pv_b_l0)
    T.gemm(pv_a_l0, pv_b_l0, pv_acc_l0c, transpose_B=True, clear_accum=False, unit_flag_ctrl=3)
    T.dual_copy(pv_acc_l0c, O_tmp_ub[0:ROWS, 0:D], unit_flag_ctrl=3)
'''


def grouped_tree(stages):
    if stages not in (1, 2):
        raise ValueError(stages)
    tree = source_tree('gqa_s2_kv2_s2buf')
    cls, forward = tree.body
    next(n for n in cls.body if isinstance(n, ast.AnnAssign) and n.target.id=='num_stages').value.value = stages
    soft = ast.parse(softmax_source()).body[0]
    pv = ast.parse(PV).body[0]
    for i in range(len(forward.body)-1, -1, -1):
        node = forward.body[i]
        if isinstance(node, ast.FunctionDef):
            if node.name == 'softmax':
                forward.body[i] = soft
            elif node.name == 'pv':
                forward.body[i] = pv
            elif node.name == 'kv_manual':
                del forward.body[i]
            elif node.name == 'kv_auto':
                node.args.args += [ast.arg(arg=n) for n in ['S_next', 'P_next', 'P_shared_next']]
                node.body = ast.parse('''
qk(2*kv, K, K_shared, qk_a_l0, qk_b_l0, qk_acc_l0c, S_ub)
qk(2*kv+1, K, K_shared, qk_a_l0, qk_b_l0, qk_acc_l0c, S_next)
softmax(S_ub, P_nz_ub, m_ub, l_ub, alpha_ub, old_m_ub, row_sum_ub, S_next, P_next)
pack_p(P_nz_ub, P_shared)
pack_p(P_next, P_shared_next)
pv(2*kv, V, P_shared, V_shared, pv_a_l0, pv_b_l0, pv_acc_l0c, O_tmp_ub, P_shared_next)
accumulate_output(O_tmp_ub, O_ub, alpha_ub)
''').body
    for node in ast.walk(forward):
        if isinstance(node, ast.Assign) and len(node.targets)==1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name == 'NUM_KV_BLOCKS':
                node.value = ast.parse('kv_len // (2*BC)', mode='eval').body
            elif name == 'kv_step':
                node.value = ast.Name(id='kv_auto', ctx=ast.Load())
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id=='kv_step':
            node.args += [ast.Name(id=n, ctx=ast.Load()) for n in ['S_next','P_next','P_shared_next']]
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr=='annotate_buffer_versions'):
            for key, value in zip(node.args[0].keys, node.args[0].values):
                if key.id in ('S_ub','P_nz_ub'):
                    value.value = 1
            node.args[0].keys += [ast.Name(id=n, ctx=ast.Load()) for n in ['S_next','P_next','P_shared_next']]
            node.args[0].values += [ast.Constant(1)]*3
    # Insert new buffers immediately before each main's version annotations.
    for main in [n for n in ast.walk(forward) if isinstance(n,ast.FunctionDef) and n.name in ('main','main_with_lse')]:
        kernel = next(n for n in main.body if isinstance(n,ast.With))
        index = next(i for i,n in enumerate(kernel.body) if isinstance(n,ast.Expr)
                     and isinstance(n.value,ast.Call) and isinstance(n.value.func,ast.Attribute)
                     and n.value.func.attr=='annotate_buffer_versions')
        kernel.body[index:index] = ast.parse('''
S_next = T.alloc_shared((ROWS, BC), accum_dtype)
P_next = T.alloc_shared((ROWS+1, BC), dtype)
P_shared_next = T.alloc_l1((BR, BC), dtype)
T.annotate_layout({P_next: make_ascend_compact_nz_layout(P_next)})
''').body
    forward.body.insert(0, ast.parse('assert not manual_schedule').body[0])
    forward.body.insert(1, ast.parse('assert isinstance(kv_len, int) and kv_len % 256 == 0').body[0])
    return ast.fix_missing_locations(tree)


def build_candidates(q_len, kv_len, output_dir):
    import tilelang
    if q_len % 128 or kv_len % 256:
        raise ValueError('Initial grouped candidate requires aligned static lengths')
    functions = {}
    for stages in (1, 2):
        label = f'group2_s{stages}'
        text = PREAMBLE+'\n'+ast.unparse(grouped_tree(stages))+'\n'
        path = Path(output_dir)/(label+'.py')
        path.write_text(text, encoding='utf-8')
        name = 'q4_group_'+hashlib.sha256(text.encode()).hexdigest()[:12]
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        functions[label] = tilelang.compile(module.flash_attention_fwd(q_len, kv_len,
            head_dim=128, out_dtype='float32'), out_idx=-1,
            pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True})
    return functions
