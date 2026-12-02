"""Optimized MHA derived from tile-ai/tilelang PR #3896 head 49a51226eb4068d5c0bf205cee886d2a7dcf0b05.
DN/NZ, two-stage pipeline, register-array four-chain softmax and unified scheduling.
BF16 input, D128, KV128-aligned. Public build uses FP32 automatic scheduling.
The low-level PR-style cast/manual/LSE paths are retained; device revalidation is pending.
Both flash_attention_fwd and build support runtime Q/KV lengths."""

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
    # Keep symbolic lengths in the optimized DSL; never evaluate them in Python.
    # Runtime callers must provide positive lengths and 128-aligned KV.
    if isinstance(q_len, int) and q_len <= 0:
        raise ValueError("Q length must be positive")
    if isinstance(kv_len, int) and (kv_len <= 0 or kv_len % 128):
        raise ValueError("KV length must be positive and divisible by 128")
    tiling = tiling or FwdTiling()
    # Expand config into compile-time local scalars so the hygienic T.macro
    # definitions below capture plain values, not dataclass attribute reads.
    BR = tiling.block_q
    BC = tiling.block_kv
    PIPELINE_STAGES = tiling.num_stages
    if any((type(x) is not int for x in (BR, BC, PIPELINE_STAGES))) or (
        BR,
        BC,
        PIPELINE_STAGES,
    ) != (128, 128, 2):
        raise ValueError("The validated optimized tiling is block_q=128, block_kv=128, num_stages=2")
    if type(head_dim) is not int or head_dim != 128:
        raise ValueError("The optimized paths require head_dim=128")
    ROWS = BR // 2
    VL = 64  # Ascend fp32 SIMD lane count
    D = head_dim
    dtype = "bfloat16"
    accum_dtype = "float32"
    scale = softmax_scale if softmax_scale is not None else 1.0 / math.sqrt(head_dim)
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("softmax_scale must be finite and positive")
    NUM_M_TILES = (q_len + BR - 1) // BR
    NUM_KV_BLOCKS = kv_len // BC
    dynamic_persistent = num_blocks is not None and not isinstance(q_len, int)
    if num_blocks is None:
        NUM_BLOCKS = NUM_M_TILES
        M_TILES_PER_BLOCK = 1
    else:
        if type(num_blocks) is not int or num_blocks <= 0:
            raise ValueError("num_blocks must be a positive integer")
        if isinstance(q_len, int) and NUM_M_TILES % num_blocks:
            raise ValueError("Q tiles must divide evenly across num_blocks")
        NUM_BLOCKS = T.min(num_blocks, NUM_M_TILES) if dynamic_persistent else num_blocks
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
            probability_ptr = S.make_ubuf_ptr(T.access_ptr(P_nz_ub[0, 0], "w", BC + 1, ROWS), "bfloat16")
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
                        T.int32(BC + 1 << 16 | 1),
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

    # Retain PR manual Stage ordering; memory/GEMM operands follow the DN layout.
    @T.macro
    def kv_manual(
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
        with T.Stage(0):
            T.copy(K[kv * BC : (kv + 1) * BC, 0:D], K_shared[0:BC, 0:D])
        with T.Stage(1):
            T.copy(K_shared[0:BC, 0:D], qk_a_l0)
            T.gemm(qk_a_l0, qk_b_l0, qk_acc_l0c, transpose_B=True, clear_accum=True, unit_flag_ctrl=3)
        with T.Stage(3):
            T.dual_copy(qk_acc_l0c, S_ub[0:BC, 0:ROWS], unit_flag_ctrl=3)
        with T.Stage(5):
            softmax(S_ub, P_nz_ub, m_ub, l_ub, alpha_ub)
        with T.Stage(6):
            pack_p(P_nz_ub, P_shared)
        with T.Stage(3):
            T.copy(V[kv * BC : (kv + 1) * BC, 0:D], V_shared[0:BC, 0:D])
        with T.Stage(6):
            T.copy(P_shared[0:BC, 0:BR], pv_a_l0)
            T.copy(V_shared[0:BC, 0:D], pv_b_l0)
            T.gemm(pv_a_l0, pv_b_l0, pv_acc_l0c, transpose_A=True, clear_accum=True, unit_flag_ctrl=3)
        with T.Stage(7):
            T.dual_copy(pv_acc_l0c, O_tmp_ub[0:ROWS, 0:D], unit_flag_ctrl=3)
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

    kv_step = kv_manual if manual_schedule else kv_auto
    if partition is not None:
        if manual_schedule:
            raise ValueError("Partitioned attention currently supports automatic scheduling only")
        if not return_lse or out_dtype != "float32":
            raise ValueError("Partitioned attention requires FP32 partials and LSE")
        if isinstance(q_len, int) and isinstance(kv_len, int):
            validate_plan(q_len, partition)
            if partition["kv_blocks"] * BC != kv_len:
                raise ValueError("Partition KV length does not match the attention input")
        else:
            # Derive every symbolic field here, rather than trust host metadata.
            partition = _dynamic_plan(q_len, kv_len, partition["available_aic"])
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
                for local_mt in T.serial((NUM_M_TILES - bx + NUM_BLOCKS - 1) // NUM_BLOCKS if dynamic_persistent else M_TILES_PER_BLOCK):
                    mt = bx + local_mt * NUM_BLOCKS if dynamic_persistent else bx * M_TILES_PER_BLOCK + local_mt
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
            for local_mt in T.serial((NUM_M_TILES - bx + NUM_BLOCKS - 1) // NUM_BLOCKS if dynamic_persistent else M_TILES_PER_BLOCK):
                mt = bx + local_mt * NUM_BLOCKS if dynamic_persistent else bx * M_TILES_PER_BLOCK + local_mt
                T.copy(Q[mt * BR : (mt + 1) * BR, 0:D], Q_shared[0:BR, 0:D])
                T.copy(Q_shared[0:BR, 0:D], qk_b_l0)
                init_m_l(m_ub, l_ub)
                clear_O_ub(O_ub)
                for kv in T.Pipelined(NUM_KV_BLOCKS, num_stages=PIPELINE_STAGES, annotations={"enable_offset": True}):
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
    if any((type(x) is not int for x in (q_len, kv_len, available_cores))):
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


def _dynamic_plan(q_len, kv_len, available_cores):
    """The same ownership arithmetic as plan(), expressed with runtime lengths."""
    if type(available_cores) is not int or available_cores <= 0:
        raise ValueError("available_cores must be a positive integer")
    nq, nk = (q_len + 127) // 128, kv_len // 128
    cores = T.min(available_cores, nq)
    total = nq * nk
    maximum_work = (total + cores - 1) // cores
    return dict(
        q_tiles=nq,
        kv_blocks=nk,
        total_tasks=total,
        cores=cores,
        available_aic=available_cores,
        slots=(maximum_work + nk - 1) // nk + 1,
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


def merge_program(q_len, work, rows=64, *, kv_len=None):
    """Merge the at-most-two owners of each Q tile using LSE weights.

    plan() limits cores to Q tiles, so each core receives at least one full
    Q tile's worth of KV tasks. A Q tile therefore intersects at most two
    contiguous core intervals. For an unsplit tile both owners coincide;
    merging that state twice with equal weights returns the original output.
    """
    if kv_len is None:
        validate_plan(q_len, work)
    else:
        work = _dynamic_plan(q_len, kv_len, work["available_aic"])
    if type(rows) is not int or rows not in (16, 32, 64):
        raise ValueError("Invalid merge configuration")
    cores, slots, total, nk = [work[k] for k in ("cores", "slots", "total_tasks", "kv_blocks")]
    storage_rows = cores * slots * 128
    num_blocks = (q_len + rows - 1) // rows

    @T.macro
    def merge_body(Parts, LSE, O):
        with T.Kernel(num_blocks) as bx:
            query_tile = bx * rows // 128
            within_tile = bx * rows % 128
            core0 = ((query_tile * nk + 1) * cores - 1) // total
            core1 = ((query_tile + 1) * nk * cores - 1) // total
            slot0 = query_tile - core0 * total // cores // nk
            slot1 = query_tile - core1 * total // cores // nk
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

    if kv_len is not None:
        # Q/K are shape carriers: neither tensor's data is read by merge.
        # Bind both runtime symbols directly, without inferring them from Parts.
        @T.prim_func
        def merge_dynamic(
            Q: T.Buffer((q_len, 128), "bfloat16"),
            K: T.Buffer((kv_len, 128), "bfloat16"),
            Parts: T.Buffer((storage_rows, 128), "float32"),
            LSE: T.Buffer((storage_rows,), "float32"),
            O: T.Buffer((q_len, 128), "float32"),
        ):
            merge_body(Parts, LSE, O)

        return merge_dynamic

    @T.prim_func
    def merge(
        Parts: T.Buffer((storage_rows, 128), "float32"),
        LSE: T.Buffer((storage_rows,), "float32"),
        O: T.Buffer((q_len, 128), "float32"),
    ):
        merge_body(Parts, LSE, O)

    return merge


def build(q_len, kv_len, output_dir):
    """Public entry: build a static or dynamic noncausal, dropout-free MHA.

    Inputs: BF16 tensors [q_len, 128], [kv_len, 128], [kv_len, 128] on the
    current NPU. Output: FP32 [q_len, 128]. KV must be 128-aligned; Q may have
    a tail. Compile outside timing, then reuse the returned callable.
    output_dir stores the work plan and compiler-generated C++; use a separate
    directory per concurrent build. Pass None for either length to compile
    reusable dynamic direct/partial/merge kernels; runtime KV remains 128-aligned.
    """
    import tilelang

    if q_len is None or kv_len is None:
        return _build_dynamic(q_len, kv_len, output_dir)
    actual = device_core_count()
    work = plan(q_len, kv_len, actual)
    direct = work["q_tiles"] % work["cores"] == 0 and q_len % 128 == 0
    work.update(
        available_aic=actual,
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
            num_blocks=work["cores"] if direct else None,
            partition=None if direct else work,
            out_dtype="float32",
            return_lse=not direct,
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
        (output_dir / "dn_unified_merge.cpp").write_text(merge.get_kernel_source(), encoding="utf-8")

        def run(q, k, v):
            parts, lse = kernel(q, k, v)
            return merge(parts, lse)

        run.partial, run.merge = (kernel, merge)
    run.work_plan = work
    print("[unified-plan]", json.dumps(work), flush=True)
    return run


def _build_dynamic(q_len, kv_len, output_dir):
    """Compile once; runtime lengths control both ownership and merge addresses."""
    import torch
    import tilelang

    actual = device_core_count()
    device = torch.npu.current_device()
    fixed_q, fixed_kv = q_len, kv_len
    q_len = T.dynamic("q_len") if q_len is None else q_len
    kv_len = T.dynamic("kv_len") if kv_len is None else kv_len
    work = _dynamic_plan(q_len, kv_len, actual)
    flags = {tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True}
    # Caller-owned outputs avoid adapter inference of composite workspace shapes.
    partial = tilelang.compile(
        flash_attention_fwd(q_len, kv_len, out_dtype="float32", return_lse=True, partition=work),
        out_idx=[],
        pass_configs=flags,
    )
    merge = tilelang.compile(merge_program(q_len, work, kv_len=kv_len), out_idx=[], pass_configs=flags)
    direct = tilelang.compile(
        flash_attention_fwd(q_len, kv_len, num_blocks=actual if fixed_q is None else None, out_dtype="float32"),
        out_idx=-1,
        pass_configs=flags,
    )
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "dn_dynamic_main.cpp").write_text(partial.get_kernel_source(), encoding="utf-8")
    (output_dir / "dn_dynamic_merge.cpp").write_text(merge.get_kernel_source(), encoding="utf-8")
    (output_dir / "dn_dynamic_direct.cpp").write_text(direct.get_kernel_source(), encoding="utf-8")

    def run(q, k, v):
        if any(x.ndim != 2 or x.shape[1] != 128 or x.dtype != torch.bfloat16 or not x.is_contiguous() for x in (q, k, v)):
            raise ValueError("Expected contiguous BF16 [length,128] Q/K/V")
        if (
            q.device != k.device
            or q.device != v.device
            or q.device.type != "npu"
            or q.device.index != device
            or torch.npu.current_device() != device
        ):
            raise ValueError("Q/K/V must be on the NPU used to build this kernel")
        if k.shape != v.shape:
            raise ValueError("K and V must have the same shape")
        nq, nk = q.shape[0], k.shape[0]
        if (fixed_q is not None and nq != fixed_q) or (fixed_kv is not None and nk != fixed_kv):
            raise ValueError("Input length differs from the fixed build dimension")
        allocation = plan(nq, nk, actual)
        if nq % 128 == 0 and allocation["q_tiles"] % allocation["cores"] == 0:
            return direct(q, k, v)
        storage_rows = allocation["cores"] * allocation["slots"] * 128
        parts = torch.empty((storage_rows, 128), dtype=torch.float32, device=q.device)
        lse = torch.empty((storage_rows,), dtype=torch.float32, device=q.device)
        output = torch.empty((nq, 128), dtype=torch.float32, device=q.device)
        partial(q, k, v, parts, lse)
        merge(q, k, parts, lse, output)
        return output

    run.partial, run.merge, run.direct = partial, merge, direct
    run.work_plan = dict(mode="dynamic_dispatch", available_aic=actual, merge_rows=64, compiled_kernels=3)
    (output_dir / "work_plan.json").write_text(json.dumps(run.work_plan, indent=2), encoding="utf-8")
    print("[unified-plan]", json.dumps(run.work_plan), flush=True)
    return run
