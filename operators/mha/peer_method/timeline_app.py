"""Validate or launch exactly one selected TL kernel for diagnostic replay."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE/'tests'))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--implementation', choices=['peer_original','gqa_s2_kv2_s2buf'], required=True)
    p.add_argument('--mode', choices=['validate','capture'], required=True)
    p.add_argument('--output', required=True, type=Path)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    import torch
    import torch_npu
    import tilelang
    import test_mha as peer
    from main_candidates import build_candidates
    torch.npu.set_device(0)
    if a.implementation == 'peer_original':
        kernel = peer.build_mha_kernel(dict(shapes=[(4096,4096)]),4096,4096)
    else:
        kernel = build_candidates(4096,4096,a.output,tune_pipeline=True,
                                  selected=a.implementation)[a.implementation]
    cpp = kernel.get_kernel_source()
    if not isinstance(cpp,str) or not cpp.strip():
        raise RuntimeError('Missing generated device source')
    (a.output/'kernel.cpp').write_text(cpp,encoding='utf-8')
    metadata = dict(implementation=a.implementation,mode=a.mode,capture_succeeded=False,
        device=str(torch.npu.get_device_properties(0)),torch=torch.__version__,
        torch_npu=torch_npu.__version__,tilelang=tilelang.__version__,
        cpp_sha256=hashlib.sha256(cpp.encode()).hexdigest(),output_dtype='float32',
        note='Diagnostic replay, not the ordinary msprof 2/5 latency measurement')
    path = a.output/'metadata.json'
    path.write_text(json.dumps(metadata,indent=2))
    with torch.no_grad():
        q,k,v = peer.make_inputs(4096,4096,torch.device('npu'),42)
        if a.mode == 'validate':
            expected = peer.ref_program(q,k,v)
            actual = kernel(q,k,v)
            torch.npu.synchronize()
            passed = (actual.shape == expected.shape and actual.dtype == torch.float32
                and bool(torch.isfinite(actual).all())
                and torch.allclose(actual,expected,atol=.05,rtol=.05))
            metadata.update(passed=passed,max_abs=(actual-expected).abs().max().item())
            path.write_text(json.dumps(metadata,indent=2))
            if not passed:
                raise AssertionError('Validation failed')
        else:
            # No app warmup/validation kernel: collector handles warmup/replay.
            kernel(q,k,v)
            torch.npu.synchronize()
            metadata['capture_succeeded'] = True
            path.write_text(json.dumps(metadata,indent=2))
    print('TIMELINE APP',json.dumps(metadata),flush=True)


if __name__ == '__main__':
    main()
