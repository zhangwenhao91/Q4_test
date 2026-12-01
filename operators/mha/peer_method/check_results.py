"""Check that peer-method pytest runs actually executed, including no skips."""
import argparse
from pathlib import Path
import xml.etree.ElementTree as ET

p = argparse.ArgumentParser()
p.add_argument('--input', required=True, type=Path)
a = p.parse_args()
valid = True
for name in ['correctness', 'baseline']:
    file = a.input / (name + '.xml')
    if not file.is_file():
        raise SystemExit('Missing pytest result: ' + str(file))
    cases = ET.parse(file).getroot().findall('.//testcase')
    bad = [c for c in cases if any(c.find(tag) is not None for tag in ['failure', 'error', 'skipped'])]
    print(name, 'collected=', len(cases), 'failed/error/skipped=', len(bad))
    valid &= bool(cases) and not bad
mode = (a.input/'metadata_mode.txt').read_text().strip()
print('metadata='+mode+'; TL output=FP32; AC output=BF16')
for line in (a.input/'runner.log').read_text(errors='replace').splitlines():
    if line.startswith('[perf]'):
        print(line)
print('Timings and ratios: see [perf] lines in runner.log; not the earlier BF16/Event method.')
if not valid:
    raise SystemExit('Incomplete/failed execution; skipped tests do not count as passing')
