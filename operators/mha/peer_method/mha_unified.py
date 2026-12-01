"""Standalone unified MHA for Ascend TileLang.

BF16 Q/K/V: [Q,128], [KV,128], [KV,128]; FP32 output: [Q,128].
Noncausal, no dropout; positive Q, KV divisible by 128; current NPU device.
All DSL, partitioning, LSE merge and build code live in this file.
Derived from Q4_test unified revision 0ad7d25 and its pinned peer/GQA sources.
Requires a compatible Ascend TileLang + PyTorch NPU environment.
"""
import ast
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys


import math
from dataclasses import dataclass
import tilelang.ascend.language as T
from tilelang.ascend.language import simd as S
from tilelang.layout import make_ascend_compact_nz_layout


PREAMBLE = 'import math\nfrom dataclasses import dataclass\nimport tilelang.ascend.language as T\nfrom tilelang.ascend.language import simd as S\nfrom tilelang.layout import make_ascend_compact_nz_layout\n'

@dataclass(frozen=True)
class FwdTiling:
    block_q: int = 128
    block_kv: int = 128
    num_stages: int = 2

def flash_attention_fwd(q_len, kv_len, head_dim=128, *, out_dtype='bfloat16', softmax_scale=None, num_blocks=None, tiling=None, manual_schedule=False, return_lse=False):
    assert not manual_schedule
    'Keep each Q tile in its own L0A buffer for the complete KV loop.\n\n    Q is loaded from L1 to qk_a_l0 once per query tile. The KV loop only\n    reads that buffer; PV continues to use the separate pv_a_l0 allocation.\n    Both GEMMs and their L0C-to-UB drains use paired UnitFlag control 3.\n    Shapes, tile sizes, arithmetic and launch geometry match the original.\n    '
    tiling = tiling or FwdTiling()
    BR = tiling.block_q
    BC = tiling.block_kv
    PIPELINE_STAGES = tiling.num_stages
    ROWS = BR // 2
    VL = 64
    D = head_dim
    dtype = 'bfloat16'
    accum_dtype = 'float32'
    scale = softmax_scale if softmax_scale is not None else 1.0 / math.sqrt(head_dim)
    assert scale > 0
    assert BR == 128 and BC == 128
    SCALE_AFTER_MAX = math.isfinite(scale) and scale > 0
    assert head_dim == 128, 'The SIMD packing path requires head_dim == 128.'
    assert BR % 2 == 0
    assert BC == 2 * VL
    assert q_len % BR == 0
    assert kv_len % BC == 0
    NUM_M_TILES = q_len // BR
    NUM_KV_BLOCKS = kv_len // BC
    NUM_BLOCKS = NUM_M_TILES if num_blocks is None else num_blocks
    assert NUM_BLOCKS > 0
    assert NUM_KV_BLOCKS > 0
    assert NUM_M_TILES % NUM_BLOCKS == 0, 'M tiles must divide evenly across cores.'
    M_TILES_PER_BLOCK = NUM_M_TILES // NUM_BLOCKS
    is_cast_out = out_dtype != accum_dtype
    assert out_dtype in (accum_dtype, 'bfloat16', 'float16'), f'out_dtype must be {accum_dtype} (no cast) or a 16-bit type (bfloat16/float16); got {out_dtype!r}.'

    @T.macro
    def qk(kv, K, K_shared, qk_a_l0, qk_b_l0, qk_acc_l0c, S_ub):
        T.copy(K[kv * BC:(kv + 1) * BC, 0:D], K_shared[0:BC, 0:D])
        T.copy(K_shared[0:BC, 0:D], qk_a_l0)
        T.gemm(qk_a_l0, qk_b_l0, qk_acc_l0c, transpose_B=True, clear_accum=True, unit_flag_ctrl=3)
        T.dual_copy(qk_acc_l0c, S_ub[0:BC, 0:ROWS], unit_flag_ctrl=3)

    @T.macro
    def softmax(S_ub, P_nz_ub, m_ub, l_ub, alpha_ub, old_m_ub, row_sum_ub):
        with T.SimdVF(latency=1000):
            mask = S.pset(32, 'PAT_ALL')
            previous_max = S.vld(m_ub[0], 'NORM')
            packed_mask = S.pset(16, 'PAT_VL64')
            probability_ptr = S.make_ubuf_ptr(T.access_ptr(P_nz_ub[0, 0], 'w', BC + 1, ROWS), 'bfloat16')
            maximum0 = S.alloc_var(accum_dtype)
            maximum0 = S.vdup(-T.infinity(accum_dtype), accum_dtype, mask)
            maximum1 = S.alloc_var(accum_dtype)
            maximum1 = S.vdup(-T.infinity(accum_dtype), accum_dtype, mask)
            maximum2 = S.alloc_var(accum_dtype)
            maximum2 = S.vdup(-T.infinity(accum_dtype), accum_dtype, mask)
            maximum3 = S.alloc_var(accum_dtype)
            maximum3 = S.vdup(-T.infinity(accum_dtype), accum_dtype, mask)
            for j in range(0, BC, 4):
                score0 = S.vld(S_ub[j + 0, 0], 'NORM')
                maximum0 = S.vmax(maximum0, score0, mask)
                score1 = S.vld(S_ub[j + 1, 0], 'NORM')
                maximum1 = S.vmax(maximum1, score1, mask)
                score2 = S.vld(S_ub[j + 2, 0], 'NORM')
                maximum2 = S.vmax(maximum2, score2, mask)
                score3 = S.vld(S_ub[j + 3, 0], 'NORM')
                maximum3 = S.vmax(maximum3, score3, mask)
            maximum01 = S.vmax(maximum0, maximum1, mask)
            maximum23 = S.vmax(maximum2, maximum3, mask)
            scaled_max = S.vmuls(S.vmax(maximum01, maximum23, mask), T.float32(scale), mask)
            next_max = S.vmax(previous_max, scaled_max, mask)
            alpha = S.vexpdif(previous_max, next_max, mask)
            S.vsts(m_ub[0], next_max, mask, 'NORM_B32')
            S.vsts(alpha_ub[0], alpha, mask, 'NORM_B32')
            sum0 = S.alloc_var(accum_dtype)
            sum0 = S.vdup(T.float32(0), accum_dtype, mask)
            sum1 = S.alloc_var(accum_dtype)
            sum1 = S.vdup(T.float32(0), accum_dtype, mask)
            sum2 = S.alloc_var(accum_dtype)
            sum2 = S.vdup(T.float32(0), accum_dtype, mask)
            sum3 = S.alloc_var(accum_dtype)
            sum3 = S.vdup(T.float32(0), accum_dtype, mask)
            for j in range(0, BC, 4):
                value0 = S.vmuls(S.vld(S_ub[j + 0, 0], 'NORM'), T.float32(scale), mask)
                probability0 = S.vexpdif(value0, next_max, mask)
                sum0 = S.vadd(sum0, probability0, mask)
                cast0 = S.vcvt(probability0, 'bfloat16', mask, part=0)
                packed_bits0 = S.vpack(T.reinterpret(cast0, 'uint32x64'), part=0)
                probability_ptr = S.vsstb(T.reinterpret(packed_bits0, 'bfloat16x128'), probability_ptr, T.int32(BC + 1 << 16 | 1), packed_mask, update=True)
                value1 = S.vmuls(S.vld(S_ub[j + 1, 0], 'NORM'), T.float32(scale), mask)
                probability1 = S.vexpdif(value1, next_max, mask)
                sum1 = S.vadd(sum1, probability1, mask)
                cast1 = S.vcvt(probability1, 'bfloat16', mask, part=0)
                packed_bits1 = S.vpack(T.reinterpret(cast1, 'uint32x64'), part=0)
                probability_ptr = S.vsstb(T.reinterpret(packed_bits1, 'bfloat16x128'), probability_ptr, T.int32(BC + 1 << 16 | 1), packed_mask, update=True)
                value2 = S.vmuls(S.vld(S_ub[j + 2, 0], 'NORM'), T.float32(scale), mask)
                probability2 = S.vexpdif(value2, next_max, mask)
                sum2 = S.vadd(sum2, probability2, mask)
                cast2 = S.vcvt(probability2, 'bfloat16', mask, part=0)
                packed_bits2 = S.vpack(T.reinterpret(cast2, 'uint32x64'), part=0)
                probability_ptr = S.vsstb(T.reinterpret(packed_bits2, 'bfloat16x128'), probability_ptr, T.int32(BC + 1 << 16 | 1), packed_mask, update=True)
                value3 = S.vmuls(S.vld(S_ub[j + 3, 0], 'NORM'), T.float32(scale), mask)
                probability3 = S.vexpdif(value3, next_max, mask)
                sum3 = S.vadd(sum3, probability3, mask)
                cast3 = S.vcvt(probability3, 'bfloat16', mask, part=0)
                packed_bits3 = S.vpack(T.reinterpret(cast3, 'uint32x64'), part=0)
                probability_ptr = S.vsstb(T.reinterpret(packed_bits3, 'bfloat16x128'), probability_ptr, T.int32(BC + 1 << 16 | 1), packed_mask, update=True)
            sum01 = S.vadd(sum0, sum1, mask)
            sum23 = S.vadd(sum2, sum3, mask)
            block_sum = S.vadd(sum01, sum23, mask)
            denominator = S.alloc_var(accum_dtype)
            denominator = S.vld(l_ub[0], 'NORM')
            S.vmadd(denominator, alpha, block_sum, mask)
            S.vsts(l_ub[0], denominator, mask, 'NORM_B32')

    @T.macro
    def pack_p(P_nz_ub, P_shared):
        T.dual_copy(P_nz_ub[0:BC, 0:ROWS], P_shared[0:BC, 0:BR])

    @T.macro
    def pv(kv, V, P_shared, V_shared, pv_a_l0, pv_b_l0, pv_acc_l0c, O_tmp_ub):
        T.copy(V[kv * BC:(kv + 1) * BC, 0:D], V_shared[0:BC, 0:D])
        T.copy(P_shared[0:BC, 0:BR], pv_a_l0)
        T.copy(V_shared[0:BC, 0:D], pv_b_l0)
        T.gemm(pv_a_l0, pv_b_l0, pv_acc_l0c, transpose_A=True, clear_accum=True, unit_flag_ctrl=3)
        T.dual_copy(pv_acc_l0c, O_tmp_ub[0:ROWS, 0:D], unit_flag_ctrl=3)

    @T.macro
    def accumulate_output(O_tmp_ub, O_ub, alpha_ub):
        with T.SimdVF(latency=318):
            rescale_mask = S.pset(32, 'PAT_ALL')
            for i in range(ROWS):
                alpha = S.vld(alpha_ub[i], 'BRC_B32')
                for c in range(0, D, VL):
                    updated = S.alloc_var(accum_dtype)
                    updated = S.vld(O_ub[i, c], 'NORM')
                    cur = S.vld(O_tmp_ub[i, c], 'NORM')
                    S.vmadd(updated, alpha, cur, rescale_mask)
                    S.vsts(O_ub[i, c], updated, rescale_mask, 'NORM_B32')

    @T.macro
    def kv_auto(kv, K, V, K_shared, V_shared, P_shared, qk_a_l0, qk_b_l0, pv_a_l0, pv_b_l0, qk_acc_l0c, pv_acc_l0c, S_ub, P_nz_ub, O_tmp_ub, O_ub, m_ub, l_ub, alpha_ub, old_m_ub, row_sum_ub):
        qk(kv, K, K_shared, qk_a_l0, qk_b_l0, qk_acc_l0c, S_ub)
        softmax(S_ub, P_nz_ub, m_ub, l_ub, alpha_ub, old_m_ub, row_sum_ub)
        pack_p(P_nz_ub, P_shared)
        pv(kv, V, P_shared, V_shared, pv_a_l0, pv_b_l0, pv_acc_l0c, O_tmp_ub)
        accumulate_output(O_tmp_ub, O_ub, alpha_ub)

    @T.macro
    def init_m_l(m_ub, l_ub):
        with T.SimdVF(latency=400):
            init_mask = S.pset(32, 'PAT_ALL')
            zero = S.vdup(T.float32(0.0), accum_dtype, init_mask)
            initial_m = S.vdup(-T.infinity(accum_dtype), accum_dtype, init_mask)
            S.vsts(l_ub[0], zero, init_mask, 'NORM_B32')
            S.vsts(m_ub[0], initial_m, init_mask, 'NORM_B32')

    @T.macro
    def clear_O_ub(O_ub):
        with T.SimdVF(latency=142):
            clear_mask = S.pset(32, 'PAT_ALL')
            output_zero = S.vdup(T.float32(0.0), accum_dtype, clear_mask)
            for i in range(ROWS):
                for c in range(0, D, VL):
                    S.vsts(O_ub[i, c], output_zero, clear_mask, 'NORM_B32')

    @T.macro
    def finalize_fp32(mt, O, O_ub, l_ub):
        with T.SimdVF(latency=1780):
            normalize_mask = S.pset(32, 'PAT_ALL')
            for i in range(ROWS):
                denominator = S.vld(l_ub[i], 'BRC_B32')
                for c in range(0, D, VL):
                    normalized = S.vdiv(S.vld(O_ub[i, c], 'NORM'), denominator, normalize_mask)
                    S.vsts(O_ub[i, c], normalized, normalize_mask, 'NORM_B32')
        T.dual_copy(O_ub[0:ROWS, 0:D], O[mt * BR:(mt + 1) * BR, 0:D])

    @T.macro
    def finalize_cast(mt, O, O_ub, O_cast_ub, l_ub):
        with T.SimdVF(latency=1780):
            normalize_mask = S.pset(32, 'PAT_ALL')
            for i in range(ROWS):
                denominator = S.vld(l_ub[i], 'BRC_B32')
                for c in range(0, D, VL):
                    normalized = S.vdiv(S.vld(O_ub[i, c], 'NORM'), denominator, normalize_mask)
                    S.vsts(O_ub[i, c], normalized, normalize_mask, 'NORM_B32')
        with T.SimdVF(latency=193):
            cast_full = S.pset(32, 'PAT_ALL')
            for r in range(ROWS):
                for c in range(0, D, VL):
                    ob = S.vcvt(S.vld(O_ub[r, c], 'NORM'), out_dtype, cast_full)
                    S.vsts(O_cast_ub[r, c], ob, cast_full, 'PK_B32')
        T.dual_copy(O_cast_ub[0:ROWS, 0:D], O[mt * BR:(mt + 1) * BR, 0:D])

    @T.macro
    def store_lse(mt, LSE, m_ub, l_ub, lse_ub):
        with T.SimdVF(latency=256):
            lse_mask = S.pset(32, 'PAT_ALL')
            lse = S.vadd(S.vln(S.vld(l_ub[0], 'NORM'), lse_mask), S.vld(m_ub[0], 'NORM'), lse_mask)
            S.vsts(lse_ub[0], lse, lse_mask, 'NORM_B32')
        T.dual_copy(lse_ub[0:ROWS], LSE[mt * BR:(mt + 1) * BR])
    kv_step = kv_auto
    if not return_lse:

        @T.prim_func
        def main(Q: T.Buffer((q_len, D), dtype), K: T.Buffer((kv_len, D), dtype), V: T.Buffer((kv_len, D), dtype), O: T.Buffer((q_len, D), out_dtype)):
            with T.Kernel(NUM_BLOCKS) as bx:
                Q_shared = T.alloc_l1((BR, D), dtype)
                K_shared = T.alloc_l1((BC, D), dtype)
                V_shared = T.alloc_l1((BC, D), dtype)
                P_shared = T.alloc_l1((BC, BR), dtype)
                qk_a_l0 = T.alloc_l0a((BC, D), dtype)
                qk_b_l0 = T.alloc_l0b((BR, D), dtype)
                pv_a_l0 = T.alloc_l0a((BC, BR), dtype)
                pv_b_l0 = T.alloc_l0b((BC, D), dtype)
                qk_acc_l0c = T.alloc_l0c((BC, BR), accum_dtype)
                pv_acc_l0c = T.alloc_l0c((BR, D), accum_dtype)
                S_ub = T.alloc_shared((BC, ROWS), accum_dtype)
                P_nz_ub = T.alloc_shared((BC + 1, ROWS), dtype)
                T.annotate_layout({P_nz_ub: make_ascend_compact_nz_layout(P_nz_ub)})
                O_tmp_ub = T.alloc_shared((ROWS, D), accum_dtype)
                O_ub = T.alloc_shared((ROWS, D), accum_dtype)
                m_ub = T.alloc_shared((ROWS,), accum_dtype)
                l_ub = T.alloc_shared((ROWS,), accum_dtype)
                alpha_ub = T.alloc_shared((ROWS,), accum_dtype)
                old_m_ub = T.alloc_shared((ROWS,), accum_dtype)
                row_sum_ub = T.alloc_shared((ROWS,), accum_dtype)
                T.annotate_buffer_versions({qk_b_l0: 1, K_shared: 2, V_shared: 2, qk_acc_l0c: 2, pv_acc_l0c: 2, S_ub: 2, P_nz_ub: 2, alpha_ub: 3, O_tmp_ub: 2})
                for local_mt in T.serial(M_TILES_PER_BLOCK):
                    mt = bx * M_TILES_PER_BLOCK + local_mt
                    T.copy(Q[mt * BR:(mt + 1) * BR, 0:D], Q_shared[0:BR, 0:D])
                    T.copy(Q_shared[0:BR, 0:D], qk_b_l0)
                    init_m_l(m_ub, l_ub)
                    clear_O_ub(O_ub)
                    for kv in T.Pipelined(NUM_KV_BLOCKS, num_stages=PIPELINE_STAGES, annotations={'enable_offset': True}):
                        kv_step(kv, K, V, K_shared, V_shared, P_shared, qk_a_l0, qk_b_l0, pv_a_l0, pv_b_l0, qk_acc_l0c, pv_acc_l0c, S_ub, P_nz_ub, O_tmp_ub, O_ub, m_ub, l_ub, alpha_ub, old_m_ub, row_sum_ub)
                    if is_cast_out:
                        O_cast_ub = T.view(O_ub, (ROWS * 2, D), dtype=out_dtype)
                        finalize_cast(mt, O, O_ub, O_cast_ub, l_ub)
                    else:
                        finalize_fp32(mt, O, O_ub, l_ub)
        return main

    @T.prim_func
    def main_with_lse(Q: T.Buffer((q_len, D), dtype), K: T.Buffer((kv_len, D), dtype), V: T.Buffer((kv_len, D), dtype), O: T.Buffer((q_len, D), out_dtype), LSE: T.Buffer((q_len,), accum_dtype)):
        with T.Kernel(NUM_BLOCKS) as bx:
            Q_shared = T.alloc_l1((BR, D), dtype)
            K_shared = T.alloc_l1((BC, D), dtype)
            V_shared = T.alloc_l1((BC, D), dtype)
            P_shared = T.alloc_l1((BC, BR), dtype)
            qk_a_l0 = T.alloc_l0a((BC, D), dtype)
            qk_b_l0 = T.alloc_l0b((BR, D), dtype)
            pv_a_l0 = T.alloc_l0a((BC, BR), dtype)
            pv_b_l0 = T.alloc_l0b((BC, D), dtype)
            qk_acc_l0c = T.alloc_l0c((BC, BR), accum_dtype)
            pv_acc_l0c = T.alloc_l0c((BR, D), accum_dtype)
            S_ub = T.alloc_shared((BC, ROWS), accum_dtype)
            P_nz_ub = T.alloc_shared((BC + 1, ROWS), dtype)
            T.annotate_layout({P_nz_ub: make_ascend_compact_nz_layout(P_nz_ub)})
            O_tmp_ub = T.alloc_shared((ROWS, D), accum_dtype)
            O_ub = T.alloc_shared((ROWS, D), accum_dtype)
            m_ub = T.alloc_shared((ROWS,), accum_dtype)
            l_ub = T.alloc_shared((ROWS,), accum_dtype)
            alpha_ub = T.alloc_shared((ROWS,), accum_dtype)
            old_m_ub = T.alloc_shared((ROWS,), accum_dtype)
            row_sum_ub = T.alloc_shared((ROWS,), accum_dtype)
            T.annotate_buffer_versions({qk_b_l0: 1, K_shared: 2, V_shared: 2, qk_acc_l0c: 2, pv_acc_l0c: 2, S_ub: 2, P_nz_ub: 2, alpha_ub: 3, O_tmp_ub: 2})
            for local_mt in T.serial(M_TILES_PER_BLOCK):
                mt = bx * M_TILES_PER_BLOCK + local_mt
                T.copy(Q[mt * BR:(mt + 1) * BR, 0:D], Q_shared[0:BR, 0:D])
                T.copy(Q_shared[0:BR, 0:D], qk_b_l0)
                init_m_l(m_ub, l_ub)
                clear_O_ub(O_ub)
                for kv in T.Pipelined(NUM_KV_BLOCKS, num_stages=PIPELINE_STAGES, annotations={'enable_offset': True}):
                    kv_step(kv, K, V, K_shared, V_shared, P_shared, qk_a_l0, qk_b_l0, pv_a_l0, pv_b_l0, qk_acc_l0c, pv_acc_l0c, S_ub, P_nz_ub, O_tmp_ub, O_ub, m_ub, l_ub, alpha_ub, old_m_ub, row_sum_ub)
                store_lse(mt, LSE, m_ub, l_ub, row_sum_ub)
                if is_cast_out:
                    O_cast_ub = T.view(O_ub, (ROWS * 2, D), dtype=out_dtype)
                    finalize_cast(mt, O, O_ub, O_cast_ub, l_ub)
                else:
                    finalize_fp32(mt, O, O_ub, l_ub)
    return main_with_lse

def candidate_tree(direct_nz=True):
    if not direct_nz:
        raise ValueError('Standalone operator supports direct NZ only')
    tree = ast.parse(Path(__file__).read_text(encoding='utf-8'))
    nodes = [n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef))
             and n.name in ('FwdTiling', 'flash_attention_fwd')]
    if len(nodes) != 2:
        raise RuntimeError('Missing embedded attention definitions')
    return ast.Module(body=nodes, type_ignores=[])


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

def build(q_len, kv_len, output_dir):
    """Compile once, then call kernel(q, k, v) repeatedly; Q/KV are shape-specialized."""
    return build_candidates(q_len, kv_len, output_dir)['dn_unified']

