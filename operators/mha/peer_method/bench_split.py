"""Screen split-KV candidates against the unchanged peer/cached baseline."""
import argparse
import hashlib
import inspect
import json
import math
from pathlib import Path
import statistics
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE/'tests'))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--all', action='store_true')
    p.add_argument('--merge-scan', action='store_true')
    p.add_argument('--main-scan', action='store_true')
    p.add_argument('--pipeline-scan', action='store_true')
    p.add_argument('--profile-pipes', action='store_true')
    p.add_argument('--group-scan', action='store_true')
    p.add_argument('--dn-scan', action='store_true')
    p.add_argument('--dn-nz-scan', action='store_true')
    p.add_argument('--stream-scan', action='store_true')
    p.add_argument('--unified', action='store_true')
    p.add_argument('--pr3896', action='store_true')
    p.add_argument('--minimal', action='store_true')
    p.add_argument('--minimal-balanced', action='store_true')
    p.add_argument('--minimal-ablate', action='store_true')
    p.add_argument('--minimal-trim', action='store_true')
    p.add_argument('--minimal-confirm', action='store_true')
    a = p.parse_args()
    if a.minimal_trim or a.minimal_confirm:
        a.minimal_ablate = True
    ablation_kinds = ('no_flags', 'no_qresident', 'no_flags_no_qresident') if a.minimal_trim else None
    if a.minimal_confirm:
        ablation_kinds = ('no_flags', 'no_qresident')
    if a.minimal or a.minimal_balanced or a.minimal_ablate:
        a.pr3896 = True
    if a.pr3896:
        a.unified = a.main_scan = a.pipeline_scan = True
        a.all = True
        source_dir = HERE.parent/'pr3896'/'upstream_49a5122'
        manifest = json.loads((source_dir/'source.json').read_text(encoding='utf-8'))
        for name, digest in manifest['files'].items():
            if hashlib.sha256((source_dir/name).read_bytes()).hexdigest() != digest:
                raise RuntimeError('Pinned PR source checksum mismatch: '+name)
    a.output.mkdir(parents=True, exist_ok=False)
    import torch
    import torch_npu
    import tilelang
    import test_mha as peer
    import test_mha_baseline as baseline
    from split_kv import build
    from tilelang.profiler import do_bench
    (a.output/'do_bench_source.txt').write_text(inspect.getsource(do_bench))
    # Keep backend implementation available for multi-kernel timing review.
    profiler_dir = Path(inspect.getfile(do_bench)).parent
    dest = a.output/'profiler_sources'
    dest.mkdir()
    for f in profiler_dir.rglob('*.py'):
        target = dest/f.relative_to(profiler_dir)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(f.read_bytes())
    torch.npu.set_device(0)
    (a.output/'device.txt').write_text(str(torch.npu.get_device_properties(0)))
    fa, fa_meta = baseline._load_flash_attn()
    cases = [c for c in baseline.BASELINE_CASES if a.unified or a.stream_scan or c['q_len'] >= 4096]
    if not a.all:
        cases = [c for c in cases if c['q_len'] == c['kv_len'] == 4096]
    results = []
    with torch.no_grad():
        if a.unified:
            if a.pr3896:
                sys.path.insert(0, str(HERE.parent))
                from pr3896.optimized_core import preflight as unified_preflight
            else:
                from unified import preflight as unified_preflight
            unified_preflight(a.output/'unified-preflight')
            if a.minimal:
                from pr3896.minimal import preflight as minimal_preflight
                minimal_preflight(a.output/'minimal-preflight')
            if a.minimal_balanced:
                from pr3896.minimal import preflight as minimal_preflight
                minimal_preflight(a.output/'balanced-preflight',scheduled=True)
            if a.minimal_ablate:
                from pr3896.ablate import preflight as ablate_preflight
                ablate_preflight(a.output/'ablate-preflight',kinds=ablation_kinds)
        if a.dn_scan:
            from dn_candidate import preflight
            preflight(a.output/'dn-preflight',include_nz=a.dn_nz_scan)
        if a.stream_scan:
            from stream_kv import preflight as stream_preflight
            stream_preflight(a.output/'stream-preflight')
        for cfg in cases:
            qn, kn = cfg['q_len'], cfg['kv_len']
            output = a.output/f'q{qn}-kv{kn}'
            output.mkdir()
            if a.pr3896:
                from pr3896.upstream_49a5122.core import flash_attention_fwd as pr_original
                import tilelang.ascend.language as T
                # Use the actual, pinned PR module instead of the peer's copied implementation.
                q_symbol = T.dynamic('q_len') if cfg.get('dynamic') else qn
                k_symbol = T.dynamic('kv_len') if cfg.get('dynamic') else kn
                kernel = tilelang.compile(pr_original(q_symbol,k_symbol,head_dim=128,out_dtype='float32'),
                    out_idx=-1,pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH:True})
                candidates = {'pr3896_original':kernel}
            else:
                kernel = peer.build_mha_kernel(dict(dynamic=bool(cfg.get('dynamic')), shapes=[(qn, kn)]), qn, kn)
                candidates = {'peer_original': kernel}
            unsupported = {}
            stream_supported = qn % 128 == 0 and kn % 128 == 0 and not cfg.get('dynamic')
            if a.stream_scan and not stream_supported:
                unsupported = {label: 'Requires static Q and KV lengths divisible by 128; no padding or fallback'
                               for label in ('dn_stream_merge32', 'dn_stream_merge64')}
                print('[candidate-unsupported]', json.dumps(dict(q_len=qn, kv_len=kn,
                      candidates=unsupported)), flush=True)
            if a.unified:
                if a.pr3896:
                    from pr3896.optimized_core import build_candidates as build_unified
                    candidates['pr3896_optimized'] = build_unified(qn,kn,output)['dn_unified']
                    if a.minimal:
                        from pr3896.minimal import build_candidates as build_minimal
                        candidates.update(build_minimal(qn,kn,output))
                    if a.minimal_balanced:
                        from pr3896.minimal import build_scheduled
                        candidates.update(build_scheduled(qn,kn,output))
                    if a.minimal_ablate:
                        from pr3896.ablate import build_candidates as build_ablate
                        candidates.update(build_ablate(qn,kn,output,kinds=ablation_kinds))
                else:
                    from unified import build_candidates as build_unified
                    candidates.update(build_unified(qn,kn,output))
            elif a.main_scan:
                from main_candidates import build_candidates
                if not a.stream_scan or stream_supported:
                    candidates.update(build_candidates(qn, kn, output, tune_pipeline=a.pipeline_scan,
                        selected='gqa_s2_kv2_s2buf' if a.stream_scan else None))
            else:
                for splits in (2, 4):
                    if kn % (128*splits) == 0:
                        for rows in ((16, 32, 64) if a.merge_scan else (16,)):
                            candidates[f'split{splits}_merge{rows}'] = build(qn, kn, splits, output, merge_rows=rows)
            if a.profile_pipes:
                candidates = {label: fn for label, fn in candidates.items()
                              if label in ('peer_original', 'gqa_s2_kv2_s2buf')}
                if 'gqa_s2_kv2_s2buf' not in candidates:
                    raise RuntimeError('Pipe profiling requires the pipeline candidate at an aligned Q')
            if a.group_scan:
                from group_kv import build_candidates as build_grouped
                candidates = {label: fn for label, fn in candidates.items()
                              if label in ('peer_original', 'gqa_s2_kv2_s2buf')}
                candidates.update(build_grouped(qn, kn, output))
            if a.dn_scan:
                from dn_candidate import build_candidates as build_dn
                candidates = {label: fn for label, fn in candidates.items()
                              if label in ('peer_original', 'gqa_s2_kv2_s2buf')}
                candidates.update(build_dn(qn,kn,output,include_nz=a.dn_nz_scan))
            if a.stream_scan and stream_supported:
                from stream_kv import build_candidates as build_stream
                candidates = {label: fn for label,fn in candidates.items()
                              if label in ('peer_original','gqa_s2_kv2_s2buf')}
                candidates.update(build_stream(qn,kn,output))
            records = []
            # Check the peer accuracy distribution, not only scaled performance inputs.
            for seed in (42, 43, 44):
                q, k, v = peer.make_inputs(qn, kn, torch.device('npu'), seed)
                expected = peer.ref_program(q, k, v)
                for label, fn in candidates.items():
                    y = fn(q, k, v)
                    torch.npu.synchronize()
                    diff = (y.float()-expected.float()).abs()
                    passed = (y.shape == expected.shape and y.dtype == torch.float32
                              and bool(torch.isfinite(y).all())
                              and torch.allclose(y.float(), expected.float(), atol=.05, rtol=.05))
                    check = dict(label=label, seed=seed, max_abs=diff.max().item(), passed=passed)
                    if a.pr3896:
                        relative = diff.max().item()/max(expected.abs().max().item(),1e-30)
                        check['pr_relative_max'] = relative
                        check['passed'] = passed = passed and relative < .05
                    records.append(check)
                    (output/'correctness.json').write_text(json.dumps(records, indent=2))
                    if not passed:
                        raise AssertionError('Accuracy failed: '+label)
            (q, k, v), (aq, ak, av) = baseline._make_inputs(qn, kn, torch.device('npu'))
            metadata = fa_meta(num_heads_q=1, num_heads_kv=1, head_dim=128, head_dim_v=128,
                batch_size=1, max_seqlen_q=qn, max_seqlen_kv=kn, mask_mode=0,
                win_left=-1, win_right=-1, layout_q='BSND', layout_kv='BSND', layout_out='BSND')
            def ac():
                return fa(aq, ak, av, metadata=metadata, softmax_scale=1/math.sqrt(128),
                    mask_mode=0, max_seqlen_q=qn, max_seqlen_kv=kn,
                    layout_q='BSND', layout_kv='BSND', layout_out='BSND', return_softmax_lse=False)
            functions = {label: (lambda fn=fn: fn(q, k, v)) for label, fn in candidates.items()}
            functions['ascendc'] = ac
            timings = {}
            for label, fn in functions.items():
                fn()
                torch.npu.synchronize()
                # Retain peer msprof 2/5 settings; repeat the measurement for this scan.
                samples = [baseline._bench_ms(fn) for _ in range(3 if a.pipeline_scan or a.group_scan else 1)]
                ms = statistics.median(samples)
                # Auxiliary full-chain check: both partial and merge launches included.
                for _ in range(10):
                    fn()
                torch.npu.synchronize()
                event, wall = [], []
                for _ in range(3):
                    start, end = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
                    begin = time.perf_counter()
                    start.record()
                    for _ in range(20):
                        fn()
                    end.record()
                    end.synchronize()
                    event.append(start.elapsed_time(end)*1000/20)
                    wall.append((time.perf_counter()-begin)*1e6/20)
                timings[label] = dict(msprof_us=ms*1000, msprof_samples_us=[x*1000 for x in samples],
                                      full_chain_event_us=statistics.median(event),
                                      full_chain_wall_us=statistics.median(wall))
            components = {}
            for label, fn in candidates.items():
                if not hasattr(fn, 'partial'):
                    continue
                parts, lse = fn.partial(q, k, v)
                torch.npu.synchronize()
                partial_ms = baseline._bench_ms(lambda fn=fn: fn.partial(q, k, v))
                merge_ms = baseline._bench_ms(lambda fn=fn: fn.merge(parts, lse))
                components[label] = dict(partial_us=partial_ms*1000, merge_us=merge_ms*1000,
                    isolated_sum_us=(partial_ms+merge_ms)*1000)
            row = dict(q_len=qn, kv_len=kn, metadata='cached', tl_output='float32', ac_output='bfloat16',
                tl_source='PR3896@49a51226eb4068d5c0bf205cee886d2a7dcf0b05' if a.pr3896 else 'peer_method',
                timings=timings, components=components, accuracy=records, unsupported_candidates=unsupported,
                work_plans={label:fn.work_plan for label,fn in candidates.items() if hasattr(fn,'work_plan')},
                ac_over_candidate={label: timings['ascendc']['msprof_us']/t['msprof_us']
                                   for label, t in timings.items() if label!='ascendc'})
            results.append(row)
            if a.pr3896:
                row['pr_original_over_optimized'] = (timings['pr3896_original']['msprof_us'] /
                                                     timings['pr3896_optimized']['msprof_us'])
            (a.output/'summary.json').write_text(json.dumps(results, indent=2))
            print('[main-kernel]' if a.main_scan else '[split-kv]', json.dumps(row), flush=True)
            if a.profile_pipes:
                from profile_pipes import collect
                collect(functions, output/'profile')
    print('Screening completed; candidates require repeated confirmation before adoption.')


if __name__ == '__main__':
    main()
