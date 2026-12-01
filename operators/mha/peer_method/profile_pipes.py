"""Collect Level1 pipe metrics separately from ordinary latency measurements."""
import csv
import json
import math
from pathlib import Path
import statistics


def collect(functions, destination):
    import torch
    import torch_npu
    profiler = torch_npu.profiler
    try:
        config = profiler._ExperimentalConfig(
            profiler_level=profiler.ProfilerLevel.Level1,
            aic_metrics=profiler.AiCMetrics.PipeUtilization,
            export_type=profiler.ExportType.Text)
    except AttributeError as error:
        raise RuntimeError('Requested Level1/PipeUtilization is unavailable; no silent downgrade') from error
    destination = Path(destination)
    for label, fn in functions.items():
        for _ in range(30):
            fn()
        torch.npu.synchronize()
        with profiler.profile(
            activities=[profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.NPU],
            schedule=profiler.schedule(wait=1, warmup=1, active=3, repeat=1),
            on_trace_ready=profiler.tensorboard_trace_handler(str(destination/label)),
            record_shapes=True, profile_memory=False, with_stack=False,
            experimental_config=config,
        ) as prof:
            for _ in range(5):
                for _ in range(10):
                    fn()
                torch.npu.synchronize()
                prof.step()
        print('[pipe-profile] captured', label, flush=True)
    report = summarize(destination)
    (destination/'pipe_summary.json').write_text(json.dumps(report, indent=2))
    print('[pipe-profile]', json.dumps(report), flush=True)


def summarize(destination):
    result = {}
    for folder in sorted(Path(destination).iterdir()):
        if not folder.is_dir():
            continue
        files = list(folder.rglob('kernel_details.csv'))
        if not files:
            raise RuntimeError('Missing kernel_details.csv: '+str(folder))
        groups = {}
        for file in files:
            with file.open(encoding='utf-8-sig', newline='') as stream:
                reader = csv.DictReader(stream)
                for row in reader:
                    name = row.get('Name') or row.get('Op Name') or 'UNKNOWN'
                    entry = groups.setdefault(name, dict(rows=0, values={}))
                    entry['rows'] += 1
                    for key, value in row.items():
                        if not key or not any(s in key.lower() for s in
                            ['duration', 'mac', 'mte', 'vector', 'cube', 'util', 'aic', 'aiv', 'pipe']):
                            continue
                        try:
                            value = float(value)
                        except (ValueError, TypeError):
                            continue
                        if math.isfinite(value):
                            entry['values'].setdefault(key, []).append(value)
        if not groups:
            raise RuntimeError('Empty kernel profile: '+str(folder))
        result[folder.name] = {name: dict(rows=entry['rows'],
            metrics={key: dict(n=len(values), median=statistics.median(values), mean=statistics.mean(values))
                     for key, values in entry['values'].items()}) for name, entry in groups.items()}
    if not result:
        raise RuntimeError('No implementation profiles')
    return result
