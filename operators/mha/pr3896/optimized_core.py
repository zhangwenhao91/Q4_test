"""Optimized MHA derived from tile-ai/tilelang PR #3896 head 49a51226eb4068d5c0bf205cee886d2a7dcf0b05.
DN/NZ, two-stage pipeline, register-array four-chain softmax and unified scheduling.
BF16 input, FP32 output, D128, KV128-aligned; Q specialized including tails.
Original dynamic flash_attention_fwd remains unchanged in upstream_49a5122/core.py."""

import json
import math
from dataclasses import dataclass
from pathlib import Path

import tilelang.ascend.language as T
from tilelang.ascend.language import simd as S
from tilelang.layout import make_ascend_compact_nz_layout


@dataclass(frozen=True)
class FwdTiling:
    block_q: int = 128
    block_kv: int = 128
    num_stages: int = 2


def flash_attention_fwd(
    q_len,
    kv_len,
    head_dim=128,
    *,
    out_dtype="bfloat16",
    softmax_scale=None,
    num_blocks=None,
    tiling=None,
    manual_schedule=False,
    return_lse=False,
    partition=None,
):
    """Low-level DSL builder; use build() for the supported FP32 unified path.

    This builder also retains inherited cast/LSE paths for internal compilation.
    The validated public path specializes positive Q/KV lengths, D=128, BF16
    inputs and FP32 output; it routes nonaligned Q through partials and merge.
    """
    if manual_schedule:
        raise ValueError("The optimized kernel supports automatic scheduling only")
    if head_dim != 128:
        raise ValueError("The SIMD packing path requires head_dim=128")
    tiling = tiling or FwdTiling()
    BR = tiling.block_q
    BC = tiling.block_kv
    PIPELINE_STAGES = tiling.num_stages
    ROWS = BR // 2
    VL = 64
    D = head_dim
    dtype = "bfloat16"
    accum_dtype = "float32"
    scale = softmax_scale if softmax_scale is not None else 1.0 / math.sqrt(head_dim)
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("softmax_scale must be finite and positive")
    if BR != 128 or BC != 128:
        raise ValueError("This implementation requires block_q=block_kv=128")
    if type(PIPELINE_STAGES) is not int or PIPELINE_STAGES <= 0:
        raise ValueError("num_stages must be a positive integer")
    if isinstance(q_len, int):
        if isinstance(q_len, bool) or q_len <= 0:
            raise ValueError("q_len must be positive")
    if isinstance(kv_len, int):
        if isinstance(kv_len, bool) or kv_len <= 0 or kv_len % BC:
            raise ValueError("kv_len must be positive and divisible by 128")
    NUM_M_TILES = (q_len + BR - 1) // BR
    NUM_KV_BLOCKS = kv_len // BC
    if num_blocks is None:
        NUM_BLOCKS = NUM_M_TILES
        M_TILES_PER_BLOCK = 1
    else:
        if type(q_len) is not int:
            raise TypeError("Explicit num_blocks requires a static integer q_len")
        NUM_BLOCKS = num_blocks
        if type(NUM_BLOCKS) is not int or NUM_BLOCKS <= 0:
            raise ValueError("num_blocks must be a positive integer")
        if NUM_M_TILES % NUM_BLOCKS:
            raise ValueError("Q tiles must divide evenly across num_blocks")
        M_TILES_PER_BLOCK = NUM_M_TILES // NUM_BLOCKS
    is_cast_out = out_dtype != accum_dtype
    if out_dtype not in (accum_dtype, "bfloat16", "float16"):
        raise ValueError("out_dtype must be float32, bfloat16 or float16")

    @T.macro
    def qk(kv, K, K_shared, qk_a_l0, qk_b_l0, qk_acc_l0c, S_ub):
        T.copy(K[kv * BC : (kv + 1) * BC, 0:D], K_shared[0:BC, 0:D])
        T.copy(K_shared[0:BC, 0:D], qk_a_l0)
        T.gemm(qk_a_l0, qk_b_l0, qk_acc_l0c, transpose_B=True, clear_accum=True, unit_flag_ctrl=3)
        T.dual_copy(qk_acc_l0c, S_ub[0:BC, 0:ROWS], unit_flag_ctrl=3)

    @T.macro
    def softmax(S_ub, P_nz_ub, m_ub, l_ub, alpha_ub):
        with T.SimdVF(latency=1000):
            mask = S.pset(32, "PAT_ALL")
            previous_max = S.vld(m_ub[0], "NORM")
            packed_mask = S.pset(16, "PAT_VL64")
            probability_ptr = S.make_ubuf_ptr(
                T.access_ptr(P_nz_ub[0, 0], "w", BC + 1, ROWS), "bfloat16"
            )
            maximum = S.alloc_local((4,), accum_dtype)
            for i in T.unroll(4, explicit=True):
                maximum[i] = S.vdup(-T.infinity(accum_dtype), accum_dtype, mask)
            for j in range(0, BC, 4):
                for i in T.unroll(4, explicit=True):
                    score = S.vld(S_ub[j + i, 0], "NORM")
                    maximum[i] = S.vmax(maximum[i], score, mask)
            maximum01 = S.vmax(maximum[0], maximum[1], mask)
            maximum23 = S.vmax(maximum[2], maximum[3], mask)
            scaled_max = S.vmuls(S.vmax(maximum01, maximum23, mask), T.float32(scale), mask)
            next_max = S.vmax(previous_max, scaled_max, mask)
            alpha = S.vexpdif(previous_max, next_max, mask)
            S.vsts(m_ub[0], next_max, mask, "NORM_B32")
            S.vsts(alpha_ub[0], alpha, mask, "NORM_B32")
            sums = S.alloc_local((4,), accum_dtype)
            for i in T.unroll(4, explicit=True):
                sums[i] = S.vdup(T.float32(0), accum_dtype, mask)
            for j in range(0, BC, 4):
                for i in T.unroll(4, explicit=True):
                    value = S.vmuls(S.vld(S_ub[j + i, 0], "NORM"), T.float32(scale), mask)
                    probability = S.vexpdif(value, next_max, mask)
                    sums[i] = S.vadd(sums[i], probability, mask)
                    cast = S.vcvt(probability, "bfloat16", mask, part=0)
                    packed_bits = S.vpack(T.reinterpret(cast, "uint32x64"), part=0)
                    probability_ptr = S.vsstb(
                        T.reinterpret(packed_bits, "bfloat16x128"),
                        probability_ptr,
                        T.int32(((BC + 1) << 16) | 1),
                        packed_mask,
                        update=True,
                    )
            sum01 = S.vadd(sums[0], sums[1], mask)
            sum23 = S.vadd(sums[2], sums[3], mask)
            block_sum = S.vadd(sum01, sum23, mask)
            denominator = S.alloc_var(accum_dtype)
            denominator = S.vld(l_ub[0], "NORM")
            S.vmadd(denominator, alpha, block_sum, mask)
            S.vsts(l_ub[0], denominator, mask, "NORM_B32")

    @T.macro
    def pack_p(P_nz_ub, P_shared):
        T.dual_copy(P_nz_ub[0:BC, 0:ROWS], P_shared[0:BC, 0:BR])

    @T.macro
    def pv(kv, V, P_shared, V_shared, pv_a_l0, pv_b_l0, pv_acc_l0c, O_tmp_ub):
        T.copy(V[kv * BC : (kv + 1) * BC, 0:D], V_shared[0:BC, 0:D])
        T.copy(P_shared[0:BC, 0:BR], pv_a_l0)
        T.copy(V_shared[0:BC, 0:D], pv_b_l0)
        T.gemm(pv_a_l0, pv_b_l0, pv_acc_l0c, transpose_A=True, clear_accum=True, unit_flag_ctrl=3)
        T.dual_copy(pv_acc_l0c, O_tmp_ub[0:ROWS, 0:D], unit_flag_ctrl=3)

    @T.macro
    def accumulate_output(O_tmp_ub, O_ub, alpha_ub):
        with T.SimdVF(latency=318):
            rescale_mask = S.pset(32, "PAT_ALL")
            for i in range(ROWS):
                alpha = S.vld(alpha_ub[i], "BRC_B32")
                for c in range(0, D, VL):
                    prev = S.vld(O_ub[i, c], "NORM")
                    cur = S.vld(O_tmp_ub[i, c], "NORM")
                    updated = S.vadd(S.vmul(alpha, prev, rescale_mask), cur, rescale_mask)
                    S.vsts(O_ub[i, c], updated, rescale_mask, "NORM_B32")

    @T.macro
    def kv_auto(
        kv,
        K,
        V,
        K_shared,
        V_shared,
        P_shared,
        qk_a_l0,
        qk_b_l0,
        pv_a_l0,
        pv_b_l0,
        qk_acc_l0c,
        pv_acc_l0c,
        S_ub,
        P_nz_ub,
        O_tmp_ub,
        O_ub,
        m_ub,
        l_ub,
        alpha_ub,
    ):
        qk(kv, K, K_shared, qk_a_l0, qk_b_l0, qk_acc_l0c, S_ub)
        softmax(S_ub, P_nz_ub, m_ub, l_ub, alpha_ub)
        pack_p(P_nz_ub, P_shared)
        pv(kv, V, P_shared, V_shared, pv_a_l0, pv_b_l0, pv_acc_l0c, O_tmp_ub)
        accumulate_output(O_tmp_ub, O_ub, alpha_ub)

    @T.macro
    def init_m_l(m_ub, l_ub):
        with T.SimdVF(latency=400):
            init_mask = S.pset(32, "PAT_ALL")
            zero = S.vdup(T.float32(0.0), accum_dtype, init_mask)
            initial_m = S.vdup(-T.infinity(accum_dtype), accum_dtype, init_mask)
            S.vsts(l_ub[0], zero, init_mask, "NORM_B32")
            S.vsts(m_ub[0], initial_m, init_mask, "NORM_B32")

    @T.macro
    def clear_O_ub(O_ub):
        with T.SimdVF(latency=142):
            clear_mask = S.pset(32, "PAT_ALL")
            output_zero = S.vdup(T.float32(0.0), accum_dtype, clear_mask)
            for i in range(ROWS):
                for c in range(0, D, VL):
                    S.vsts(O_ub[i, c], output_zero, clear_mask, "NORM_B32")

    @T.macro
    def finalize_fp32(mt, O, O_ub, l_ub):
        with T.SimdVF(latency=1780):
            normalize_mask = S.pset(32, "PAT_ALL")
            for i in range(ROWS):
                denominator = S.vld(l_ub[i], "BRC_B32")
                for c in range(0, D, VL):
                    normalized = S.vdiv(S.vld(O_ub[i, c], "NORM"), denominator, normalize_mask)
                    S.vsts(O_ub[i, c], normalized, normalize_mask, "NORM_B32")
        T.dual_copy(O_ub[0:ROWS, 0:D], O[mt * BR : (mt + 1) * BR, 0:D])

    @T.macro
    def finalize_cast(mt, O, O_ub, O_cast_ub, l_ub):
        with T.SimdVF(latency=1780):
            normalize_mask = S.pset(32, "PAT_ALL")
            for i in range(ROWS):
                denominator = S.vld(l_ub[i], "BRC_B32")
                for c in range(0, D, VL):
                    normalized = S.vdiv(S.vld(O_ub[i, c], "NORM"), denominator, normalize_mask)
                    S.vsts(O_ub[i, c], normalized, normalize_mask, "NORM_B32")
        with T.SimdVF(latency=193):
            cast_full = S.pset(32, "PAT_ALL")
            for r in range(ROWS):
                for c in range(0, D, VL):
                    ob = S.vcvt(S.vld(O_ub[r, c], "NORM"), out_dtype, cast_full)
                    S.vsts(O_cast_ub[r, c], ob, cast_full, "PK_B32")
        T.dual_copy(O_cast_ub[0:ROWS, 0:D], O[mt * BR : (mt + 1) * BR, 0:D])

    @T.macro
    def store_lse(mt, LSE, m_ub, l_ub, lse_ub):
        with T.SimdVF(latency=256):
            lse_mask = S.pset(32, "PAT_ALL")
            lse = S.vadd(S.vln(S.vld(l_ub[0], "NORM"), lse_mask), S.vld(m_ub[0], "NORM"), lse_mask)
            S.vsts(lse_ub[0], lse, lse_mask, "NORM_B32")
        T.dual_copy(lse_ub[0:ROWS], LSE[mt * BR : (mt + 1) * BR])

    kv_step = kv_auto
    if partition is not None:
        if not return_lse or out_dtype != "float32":
            raise ValueError("Partitioned attention requires FP32 partials and LSE")
        validate_plan(q_len, partition)
        if partition["kv_blocks"] * BC != kv_len:
            raise ValueError("Partition KV length does not match the attention input")
        STREAM_CORES = partition["cores"]
        STREAM_SLOTS = partition["slots"]
        STREAM_TASKS = partition["total_tasks"]
        STREAM_KV_BLOCKS = partition["kv_blocks"]
        STORAGE_ROWS = STREAM_CORES * STREAM_SLOTS * BR

        @T.prim_func
        def main_partial(
            Q: T.Buffer((q_len, D), dtype),
            K: T.Buffer((kv_len, D), dtype),
            V: T.Buffer((kv_len, D), dtype),
            O: T.Buffer((STORAGE_ROWS, D), out_dtype),
            LSE: T.Buffer((STORAGE_ROWS,), accum_dtype),
        ):
            with T.Kernel(STREAM_CORES) as bx:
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
                lse_ub = T.alloc_shared((ROWS,), accum_dtype)
                T.annotate_buffer_versions(
                    {
                        K_shared: 2,
                        V_shared: 2,
                        qk_acc_l0c: 2,
                        pv_acc_l0c: 2,
                        S_ub: 2,
                        P_nz_ub: 2,
                        alpha_ub: 3,
                        O_tmp_ub: 2,
                    }
                )
                task_begin = bx * STREAM_TASKS // STREAM_CORES
                task_end = (bx + 1) * STREAM_TASKS // STREAM_CORES
                first_q = task_begin // STREAM_KV_BLOCKS
                for slot in T.serial(STREAM_SLOTS):
                    mt = first_q + slot
                    kv_begin = T.max(task_begin, mt * STREAM_KV_BLOCKS) - mt * STREAM_KV_BLOCKS
                    kv_end = T.min(task_end, (mt + 1) * STREAM_KV_BLOCKS) - mt * STREAM_KV_BLOCKS
                    if kv_begin < kv_end:
                        T.copy(Q[mt * BR : (mt + 1) * BR, 0:D], Q_shared[0:BR, 0:D])
                        T.copy(Q_shared[0:BR, 0:D], qk_b_l0)
                        init_m_l(m_ub, l_ub)
                        clear_O_ub(O_ub)
                        for local_kv in T.Pipelined(
                            kv_end - kv_begin,
                            num_stages=PIPELINE_STAGES,
                            annotations={"enable_offset": True},
                        ):
                            kv = kv_begin + local_kv
                            kv_step(
                                kv,
                                K,
                                V,
                                K_shared,
                                V_shared,
                                P_shared,
                                qk_a_l0,
                                qk_b_l0,
                                pv_a_l0,
                                pv_b_l0,
                                qk_acc_l0c,
                                pv_acc_l0c,
                                S_ub,
                                P_nz_ub,
                                O_tmp_ub,
                                O_ub,
                                m_ub,
                                l_ub,
                                alpha_ub,
                            )
                        store_lse(bx * STREAM_SLOTS + slot, LSE, m_ub, l_ub, lse_ub)
                        if is_cast_out:
                            O_cast_ub = T.view(O_ub, (ROWS * 2, D), dtype=out_dtype)
                            finalize_cast(bx * STREAM_SLOTS + slot, O, O_ub, O_cast_ub, l_ub)
                        else:
                            finalize_fp32(bx * STREAM_SLOTS + slot, O, O_ub, l_ub)

        return main_partial

    if not return_lse:

        @T.prim_func
        def main(
            Q: T.Buffer((q_len, D), dtype),
            K: T.Buffer((kv_len, D), dtype),
            V: T.Buffer((kv_len, D), dtype),
            O: T.Buffer((q_len, D), out_dtype),
        ):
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
                T.annotate_buffer_versions(
                    {
                        K_shared: 2,
                        V_shared: 2,
                        qk_acc_l0c: 2,
                        pv_acc_l0c: 2,
                        S_ub: 2,
                        P_nz_ub: 2,
                        alpha_ub: 3,
                        O_tmp_ub: 2,
                    }
                )
                for local_mt in T.serial(M_TILES_PER_BLOCK):
                    mt = bx * M_TILES_PER_BLOCK + local_mt
                    T.copy(Q[mt * BR : (mt + 1) * BR, 0:D], Q_shared[0:BR, 0:D])
                    T.copy(Q_shared[0:BR, 0:D], qk_b_l0)
                    init_m_l(m_ub, l_ub)
                    clear_O_ub(O_ub)
                    for kv in T.Pipelined(
                        NUM_KV_BLOCKS,
                        num_stages=PIPELINE_STAGES,
                        annotations={"enable_offset": True},
                    ):
                        kv_step(
                            kv,
                            K,
                            V,
                            K_shared,
                            V_shared,
                            P_shared,
                            qk_a_l0,
                            qk_b_l0,
                            pv_a_l0,
                            pv_b_l0,
                            qk_acc_l0c,
                            pv_acc_l0c,
                            S_ub,
                            P_nz_ub,
                            O_tmp_ub,
                            O_ub,
                            m_ub,
                            l_ub,
                            alpha_ub,
                        )
                    if is_cast_out:
                        O_cast_ub = T.view(O_ub, (ROWS * 2, D), dtype=out_dtype)
                        finalize_cast(mt, O, O_ub, O_cast_ub, l_ub)
                    else:
                        finalize_fp32(mt, O, O_ub, l_ub)

        return main

    @T.prim_func
    def main_with_lse(
        Q: T.Buffer((q_len, D), dtype),
        K: T.Buffer((kv_len, D), dtype),
        V: T.Buffer((kv_len, D), dtype),
        O: T.Buffer((q_len, D), out_dtype),
        LSE: T.Buffer((q_len,), accum_dtype),
    ):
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
            lse_ub = T.alloc_shared((ROWS,), accum_dtype)
            T.annotate_buffer_versions(
                {
                    K_shared: 2,
                    V_shared: 2,
                    qk_acc_l0c: 2,
                    pv_acc_l0c: 2,
                    S_ub: 2,
                    P_nz_ub: 2,
                    alpha_ub: 3,
                    O_tmp_ub: 2,
                }
            )
            for local_mt in T.serial(M_TILES_PER_BLOCK):
                mt = bx * M_TILES_PER_BLOCK + local_mt
                T.copy(Q[mt * BR : (mt + 1) * BR, 0:D], Q_shared[0:BR, 0:D])
                T.copy(Q_shared[0:BR, 0:D], qk_b_l0)
                init_m_l(m_ub, l_ub)
                clear_O_ub(O_ub)
                for kv in T.Pipelined(
                    NUM_KV_BLOCKS, num_stages=PIPELINE_STAGES, annotations={"enable_offset": True}
                ):
                    kv_step(
                        kv,
                        K,
                        V,
                        K_shared,
                        V_shared,
                        P_shared,
                        qk_a_l0,
                        qk_b_l0,
                        pv_a_l0,
                        pv_b_l0,
                        qk_acc_l0c,
                        pv_acc_l0c,
                        S_ub,
                        P_nz_ub,
                        O_tmp_ub,
                        O_ub,
                        m_ub,
                        l_ub,
                        alpha_ub,
                    )
                store_lse(mt, LSE, m_ub, l_ub, lse_ub)
                if is_cast_out:
                    O_cast_ub = T.view(O_ub, (ROWS * 2, D), dtype=out_dtype)
                    finalize_cast(mt, O, O_ub, O_cast_ub, l_ub)
                else:
                    finalize_fp32(mt, O, O_ub, l_ub)

    return main_with_lse


def device_core_count():
    """Read available Cube cores on the current logical NPU, not across cards."""
    import torch

    props = torch.npu.get_device_properties(torch.npu.current_device())
    try:
        cores = int(props.cube_core_num)
    except (AttributeError, TypeError, ValueError) as exc:
        raise RuntimeError("Cannot determine this NPU's available Cube core count") from exc
    if cores <= 0:
        raise RuntimeError("The current NPU reports no available Cube cores")
    return cores


def plan(q_len, kv_len, available_cores):
    if any(type(x) is not int for x in (q_len, kv_len, available_cores)):
        raise TypeError("Q/KV lengths and available_cores must be integers")
    if kv_len % 128 or min(q_len, kv_len, available_cores) <= 0:
        raise ValueError("Lengths/cores must be positive; KV must be divisible by 128")
    nq, nk = ((q_len + 127) // 128, kv_len // 128)
    cores = min(available_cores, nq)
    total = nq * nk
    maximum_work = (total + cores - 1) // cores
    slots = (maximum_work + nk - 1) // nk + 1
    return dict(
        q_tiles=nq,
        kv_blocks=nk,
        total_tasks=total,
        cores=cores,
        available_aic=available_cores,
        slots=slots,
        max_tasks_per_core=maximum_work,
    )


def validate_plan(q_len, work):
    """Reject inconsistent shape, ownership or allocation metadata before compilation."""
    if not isinstance(work, dict):
        raise TypeError("work must be a plan dictionary")
    keys = ("q_tiles", "kv_blocks", "total_tasks", "cores", "slots", "max_tasks_per_core")
    for key in keys + ("available_aic",):
        if key not in work:
            raise ValueError(f"Missing partition field: {key}")
        if type(work[key]) is not int or work[key] <= 0:
            raise ValueError(f"Partition field must be a positive integer: {key}")
    expected = plan(q_len, work["kv_blocks"] * 128, work["cores"])
    for key in keys:
        if work[key] != expected[key]:
            raise ValueError(f"Inconsistent partition for q_len={q_len}: {key}")
    if work["available_aic"] < work["cores"]:
        raise ValueError("Partition uses more cores than are available")


def preflight_cases(available_cores):
    """Small direct, cross-core and tail cases plus a full-device ownership case."""
    if type(available_cores) is not int or available_cores <= 0:
        raise ValueError("available_cores must be a positive integer")
    small = min(2, available_cores)
    # At least two KV blocks per core allows a nontrivial split at full core count.
    # For 28 cores this remains Q4097/KV256; 32 cores uses Q4609/KV256.
    full_tiles = available_cores + 5
    if available_cores > 1 and full_tiles % available_cores == 0:
        full_tiles += 1
    full_q = (full_tiles - 1) * 128 + 1
    return [
        (128, 256, small),
        (384, 512, small),
        (257, 512, small),
        (321, 512, small),
        (full_q, 256, available_cores),
    ]


def merge_program(q_len, work, rows=64):
    """Merge the at-most-two owners of each Q tile using LSE weights.

    plan() limits cores to Q tiles, so each core receives at least one full
    Q tile's worth of KV tasks. A Q tile therefore intersects at most two
    contiguous core intervals. For an unsplit tile both owners coincide;
    merging that state twice with equal weights returns the original output.
    """
    validate_plan(q_len, work)
    if type(rows) is not int or rows not in (16, 32, 64):
        raise ValueError("Invalid merge configuration")
    cores, slots, total, nk = [work[k] for k in ("cores", "slots", "total_tasks", "kv_blocks")]
    storage_rows = cores * slots * 128
    num_blocks = (q_len + rows - 1) // rows

    @T.prim_func
    def merge(
        Parts: T.Buffer((storage_rows, 128), "float32"),
        LSE: T.Buffer((storage_rows,), "float32"),
        O: T.Buffer((q_len, 128), "float32"),
    ):
        with T.Kernel(num_blocks) as bx:
            query_tile = (bx * rows) // 128
            within_tile = (bx * rows) % 128
            core0 = (((query_tile * nk + 1) * cores) - 1) // total
            core1 = ((((query_tile + 1) * nk) * cores) - 1) // total
            slot0 = query_tile - (((core0 * total) // cores) // nk)
            slot1 = query_tile - (((core1 * total) // cores) // nk)
            base0 = (core0 * slots + slot0) * 128 + within_tile
            base1 = (core1 * slots + slot1) * 128 + within_tile
            part_ub = T.alloc_shared((2, rows, 128), "float32")
            lse_ub = T.alloc_shared((2, rows), "float32")
            out_ub = T.alloc_shared((rows, 128), "float32")
            T.copy(Parts[base0 : base0 + rows, 0:128], part_ub[0, 0:rows, 0:128])
            T.copy(LSE[base0 : base0 + rows], lse_ub[0, 0:rows])
            T.copy(Parts[base1 : base1 + rows, 0:128], part_ub[1, 0:rows, 0:128])
            T.copy(LSE[base1 : base1 + rows], lse_ub[1, 0:rows])
            with T.SimdVF():
                mask = S.pset(32, "PAT_ALL")
                for r in range(rows):
                    lse0 = S.vld(lse_ub[0, r], "BRC_B32")
                    lse1 = S.vld(lse_ub[1, r], "BRC_B32")
                    maximum = S.vmax(lse0, lse1, mask)
                    w0 = S.vexpdif(lse0, maximum, mask)
                    p0_lo = S.vmul(S.vld(part_ub[0, r, 0], "NORM"), w0, mask)
                    p0_hi = S.vmul(S.vld(part_ub[0, r, 64], "NORM"), w0, mask)
                    w1 = S.vexpdif(lse1, maximum, mask)
                    p1_lo = S.vmul(S.vld(part_ub[1, r, 0], "NORM"), w1, mask)
                    p1_hi = S.vmul(S.vld(part_ub[1, r, 64], "NORM"), w1, mask)
                    denominator = S.vadd(w0, w1, mask)
                    lo = S.vadd(p0_lo, p1_lo, mask)
                    hi = S.vadd(p0_hi, p1_hi, mask)
                    S.vsts(out_ub[r, 0], S.vdiv(lo, denominator, mask), mask, "NORM_B32")
                    S.vsts(out_ub[r, 64], S.vdiv(hi, denominator, mask), mask, "NORM_B32")
            T.copy(out_ub, O[bx * rows : (bx + 1) * rows, 0:128])

    return merge


def build_candidates(q_len, kv_len, output_dir, force_cores=None):
    import tilelang

    actual = device_core_count()
    if force_cores is not None and (type(force_cores) is not int or not 0 < force_cores <= actual):
        raise ValueError("Invalid forced core count")
    work = plan(q_len, kv_len, force_cores or actual)
    direct = work["q_tiles"] % work["cores"] == 0 and q_len % 128 == 0
    work.update(
        available_aic=actual,
        forced_preflight_cores=force_cores,
        policy="dn_nz_unified",
        mode="direct" if direct else "stream",
        merge_rows=64,
        softmax_impl="four_chain_register_array_unroll",
        merge_impl="direct_dsl",
        attention_impl="direct_dsl",
    )
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "work_plan.json").write_text(json.dumps(work, indent=2), encoding="utf-8")
    flags = {tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True}
    kernel = tilelang.compile(
        flash_attention_fwd(
            q_len,
            kv_len,
            head_dim=128,
            num_blocks=work["cores"] if direct else None,
            out_dtype="float32",
            return_lse=not direct,
            partition=None if direct else work,
        ),
        out_idx=-1 if direct else [-2, -1],
        pass_configs=flags,
    )
    (output_dir / "dn_unified_main.cpp").write_text(kernel.get_kernel_source(), encoding="utf-8")
    if direct:

        def run(q, k, v):
            return kernel(q, k, v)

    else:
        merge = tilelang.compile(merge_program(q_len, work, 64), out_idx=-1, pass_configs=flags)
        (output_dir / "dn_unified_merge.cpp").write_text(
            merge.get_kernel_source(), encoding="utf-8"
        )

        def run(q, k, v):
            parts, lse = kernel(q, k, v)
            return merge(parts, lse)

        run.partial, run.merge = (kernel, merge)
    run.work_plan = work
    print("[unified-plan]", json.dumps(work), flush=True)
    return {"dn_unified": run}


def preflight(output_dir):
    import torch

    checks = []
    actual = device_core_count()
    print("[preflight-device]", json.dumps(dict(available_aic=actual)), flush=True)
    if actual == 1:
        print(
            "[preflight-device] Single-core device: cross-core merging cannot be tested", flush=True
        )
    for qn, kn, cores in preflight_cases(actual):
        functions = build_candidates(qn, kn, Path(output_dir) / f"q{qn}-k{kn}", force_cores=cores)
        for seed in (42, 43, 44):
            torch.manual_seed(seed)
            cpu = [torch.randn(n, 128, dtype=torch.bfloat16) for n in (qn, kn, kn)]
            q, k, v = [x.npu() for x in cpu]
            expected = (cpu[0].float() @ cpu[1].float().T / math.sqrt(128)).softmax(-1) @ cpu[
                2
            ].float()
            out = functions["dn_unified"](q, k, v)
            torch.npu.synchronize()
            actual = out.cpu()
            delta = actual - expected
            rel = delta.norm().item() / max(expected.norm().item(), 1e-30)
            maximum = delta.abs().max().item()
            passed = (
                actual.shape == expected.shape
                and actual.dtype == torch.float32
                and bool(torch.isfinite(actual).all())
                and (rel <= 0.01)
                and (maximum <= 0.02)
            )
            row = dict(
                q_len=qn, kv_len=kn, seed=seed, relative_l2=rel, max_abs=maximum, passed=passed
            )
            checks.append(row)
            Path(output_dir, "correctness.json").write_text(json.dumps(checks, indent=2))
            print("[unified-preflight]", json.dumps(row), flush=True)
            if not passed:
                raise AssertionError("Unified preflight failed; no performance measurement")


def build(q_len, kv_len, output_dir):
    """Public entry: build a length-specialized noncausal, dropout-free MHA.

    Inputs: BF16 tensors [q_len, 128], [kv_len, 128], [kv_len, 128] on the
    current NPU. Output: FP32 [q_len, 128]. KV must be 128-aligned; Q may have
    a tail. Compile outside timing, then reuse the returned callable.
    output_dir stores the work plan and compiler-generated C++; use a separate
    directory per concurrent build. No dynamic cross-shape reuse is promised.
    """
    return build_candidates(q_len, kv_len, output_dir)["dn_unified"]
