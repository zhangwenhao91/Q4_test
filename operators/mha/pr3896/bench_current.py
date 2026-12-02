"""Formal comparison: pinned PR original, current optimized MHA and cached AscendC."""

import argparse
import hashlib
import inspect
import json
import math
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "peer_method" / "tests"))


def main():
    p = argparse.ArgumentParser(
        description="Pinned PR3896 original / optimized / AscendC, cached metadata"
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--smoke", action="store_true", help="Only Q=KV=4096; default tests all eight shapes"
    )
    p.add_argument(
        "--dynamic",
        action="store_true",
        help="Also reuse one dynamic balanced kernel pair across all shapes",
    )
    a = p.parse_args()
    source_dir = HERE / "upstream_49a5122"
    manifest = json.loads((source_dir / "source.json").read_text(encoding="utf-8"))
    for name, digest in manifest["files"].items():
        if hashlib.sha256((source_dir / name).read_bytes()).hexdigest() != digest:
            raise RuntimeError("Pinned PR source checksum mismatch: " + name)
    a.output.mkdir(parents=True, exist_ok=False)
    import test_mha as peer
    import test_mha_baseline as baseline
    import tilelang
    import torch
    import torch_npu  # noqa: F401 -- registers the NPU backend
    from tilelang.profiler import do_bench

    (a.output / "do_bench_source.txt").write_text(inspect.getsource(do_bench))
    profiler_dir = Path(inspect.getfile(do_bench)).parent
    dest = a.output / "profiler_sources"
    dest.mkdir()
    for f in profiler_dir.rglob("*.py"):
        target = dest / f.relative_to(profiler_dir)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(f.read_bytes())
    torch.npu.set_device(0)
    (a.output / "device.txt").write_text(str(torch.npu.get_device_properties(0)))
    fa, fa_meta = baseline._load_flash_attn()
    cases = list(baseline.BASELINE_CASES)
    if a.smoke:
        cases = [
            c
            for c in cases
            if c["q_len"] == c["kv_len"] and c["q_len"] in ((4096, 7168) if a.dynamic else (4096,))
        ]
    dynamic = None
    if a.dynamic:
        from pr3896.dynamic_core import build as build_dynamic

        dynamic = build_dynamic(None, None, a.output / "dynamic-build")
    results = []
    with torch.no_grad():
        for cfg in cases:
            qn, kn = (cfg["q_len"], cfg["kv_len"])
            output = a.output / f"q{qn}-kv{kn}"
            output.mkdir()
            import tilelang.ascend.language as T
            from pr3896.upstream_49a5122.core import flash_attention_fwd as pr_original

            q_symbol = T.dynamic("q_len") if cfg.get("dynamic") else qn
            k_symbol = T.dynamic("kv_len") if cfg.get("dynamic") else kn
            kernel = tilelang.compile(
                pr_original(q_symbol, k_symbol, head_dim=128, out_dtype="float32"),
                out_idx=-1,
                pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True},
            )
            candidates = {"pr3896_original": kernel}
            unsupported = {}
            from pr3896.optimized_core import build as build_unified

            candidates["pr3896_optimized"] = build_unified(qn, kn, output)
            if dynamic is not None:
                candidates["pr3896_dynamic_balanced"] = dynamic
            records = []
            for seed in (42, 43, 44):
                q, k, v = peer.make_inputs(qn, kn, torch.device("npu"), seed)
                expected = peer.ref_program(q, k, v)
                for label, fn in candidates.items():
                    y = fn(q, k, v)
                    torch.npu.synchronize()
                    diff = (y.float() - expected.float()).abs()
                    passed = (
                        y.shape == expected.shape
                        and y.dtype == torch.float32
                        and bool(torch.isfinite(y).all())
                        and torch.allclose(y.float(), expected.float(), atol=0.05, rtol=0.05)
                    )
                    check = dict(label=label, seed=seed, max_abs=diff.max().item(), passed=passed)
                    relative = diff.max().item() / max(expected.abs().max().item(), 1e-30)
                    check["pr_relative_max"] = relative
                    check["passed"] = passed = passed and relative < 0.05
                    records.append(check)
                    (output / "correctness.json").write_text(json.dumps(records, indent=2))
                    if not passed:
                        raise AssertionError("Accuracy failed: " + label)
            (q, k, v), (aq, ak, av) = baseline._make_inputs(qn, kn, torch.device("npu"))
            metadata = fa_meta(
                num_heads_q=1,
                num_heads_kv=1,
                head_dim=128,
                head_dim_v=128,
                batch_size=1,
                max_seqlen_q=qn,
                max_seqlen_kv=kn,
                mask_mode=0,
                win_left=-1,
                win_right=-1,
                layout_q="BSND",
                layout_kv="BSND",
                layout_out="BSND",
            )

            def ac():
                return fa(
                    aq,
                    ak,
                    av,
                    metadata=metadata,
                    softmax_scale=1 / math.sqrt(128),
                    mask_mode=0,
                    max_seqlen_q=qn,
                    max_seqlen_kv=kn,
                    layout_q="BSND",
                    layout_kv="BSND",
                    layout_out="BSND",
                    return_softmax_lse=False,
                )

            functions = {label: lambda fn=fn: fn(q, k, v) for label, fn in candidates.items()}
            functions["ascendc"] = ac
            timings = {}
            for label, fn in functions.items():
                fn()
                torch.npu.synchronize()
                samples = [baseline._bench_ms(fn) for _ in range(3)]
                ms = statistics.median(samples)
                for _ in range(10):
                    fn()
                torch.npu.synchronize()
                event, wall = ([], [])
                for _ in range(3):
                    start, end = (
                        torch.npu.Event(enable_timing=True),
                        torch.npu.Event(enable_timing=True),
                    )
                    begin = time.perf_counter()
                    start.record()
                    for _ in range(20):
                        fn()
                    end.record()
                    end.synchronize()
                    event.append(start.elapsed_time(end) * 1000 / 20)
                    wall.append((time.perf_counter() - begin) * 1000000.0 / 20)
                timings[label] = dict(
                    msprof_us=ms * 1000,
                    msprof_samples_us=[x * 1000 for x in samples],
                    full_chain_event_us=statistics.median(event),
                    full_chain_wall_us=statistics.median(wall),
                )
            components = {}
            for label, fn in candidates.items():
                if fn is dynamic or not hasattr(fn, "partial"):
                    continue
                parts, lse = fn.partial(q, k, v)
                torch.npu.synchronize()
                partial_ms = baseline._bench_ms(lambda fn=fn: fn.partial(q, k, v))
                merge_ms = baseline._bench_ms(lambda fn=fn: fn.merge(parts, lse))
                components[label] = dict(
                    partial_us=partial_ms * 1000,
                    merge_us=merge_ms * 1000,
                    isolated_sum_us=(partial_ms + merge_ms) * 1000,
                )
            row = dict(
                q_len=qn,
                kv_len=kn,
                metadata="cached",
                tl_output="float32",
                ac_output="bfloat16",
                tl_source="PR3896@49a51226eb4068d5c0bf205cee886d2a7dcf0b05",
                timings=timings,
                components=components,
                accuracy=records,
                unsupported_candidates=unsupported,
                work_plans={
                    label: fn.work_plan
                    for label, fn in candidates.items()
                    if hasattr(fn, "work_plan")
                },
                ac_over_candidate={
                    label: timings["ascendc"]["msprof_us"] / t["msprof_us"]
                    for label, t in timings.items()
                    if label != "ascendc"
                },
            )
            results.append(row)
            row["pr_original_over_optimized"] = (
                timings["pr3896_original"]["msprof_us"] / timings["pr3896_optimized"]["msprof_us"]
            )
            (a.output / "summary.json").write_text(json.dumps(results, indent=2))
            print("[main-kernel]", json.dumps(row), flush=True)
    print("Formal comparison completed; inspect main-kernel records in runner.log.")


if __name__ == "__main__":
    main()
