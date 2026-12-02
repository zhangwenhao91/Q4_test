"""NPU acceptance: three compilations total, independent runtime Q/KV lengths."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = Path(__file__).with_name("dynamic_core.py")
    manifest = json.loads(source.with_name("dynamic_source.json").read_text())
    assert (
        hashlib.sha256(source.read_bytes()).hexdigest() == manifest["sha256"]
    ), "Dynamic snapshot checksum mismatch"
    import tilelang
    import torch
    import torch_npu  # noqa: F401
    from pr3896.dynamic_core import build

    torch.npu.set_device(0)
    real_compile = tilelang.compile
    compilations = []

    def track(*args, **kwargs):
        compilations.append(1)
        return real_compile(*args, **kwargs)

    tilelang.compile = track
    try:
        run = build(None, None, args.output)
        assert len(compilations) == 3, compilations
        records = []
        with torch.no_grad():
            for qn, kn in (
                (1, 128),
                (65, 256),
                (257, 512),
                (4096, 128),
                (4097, 256),
                (4096, 4096),
                (7168, 7168),
                (1024, 1024),
                (4097, 4096),
            ):
                for seed in (42, 43, 44):
                    torch.manual_seed(seed)
                    q = torch.randn(qn, 128, dtype=torch.bfloat16, device="npu")
                    k = torch.randn(kn, 128, dtype=torch.bfloat16, device="npu")
                    v = torch.randn_like(k)
                    y = run(q, k, v)
                    torch.npu.synchronize()
                    ref = torch.nn.functional.scaled_dot_product_attention(
                        q[None], k[None], v[None]
                    )[0].float()
                    relative = (y - ref).abs().max().item() / max(ref.abs().max().item(), 1e-30)
                    assert (
                        y.shape == ref.shape
                        and y.dtype == torch.float32
                        and bool(torch.isfinite(y).all())
                    )
                    torch.testing.assert_close(y, ref, atol=0.05, rtol=0.05)
                    assert relative < 0.05
                    assert len(compilations) == 3, "Unexpected recompilation"
                    row = dict(
                        q_len=qn,
                        kv_len=kn,
                        seed=seed,
                        relative_max=relative,
                        compilations=3,
                        passed=True,
                    )
                    records.append(row)
                    (args.output / "reuse.json").write_text(json.dumps(records, indent=2))
                    print("[dynamic-reuse]", json.dumps(row), flush=True)
    finally:
        tilelang.compile = real_compile


if __name__ == "__main__":
    main()
