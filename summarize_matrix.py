"""Combine four method/metadata groups without mixing their contracts."""
import argparse
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('--input', required=True, type=Path)
a = p.parse_args()
folders = [f'original-{m}-{s}' for m in ['per_call', 'cached'] for s in ['aligned', 'tails']]
folders += [f'peer-{m}' for m in ['per_call', 'cached']]
for folder in folders:
    file = a.input/folder/'summary.txt'
    if not file.is_file() or not file.read_text().strip():
        raise SystemExit('Incomplete matrix: missing summary ' + str(file))
print('Original: BF16/BF16, CPU reference, NPU Event. Peer: TL FP32/AC BF16, SDPA reference, msprof.')
print('AC/TL > 1 means TL faster. Compare metadata modes within each method; contracts differ between methods.')
for folder in folders:
    print('\n=== ' + folder + ' ===')
    print((a.input/folder/'summary.txt').read_text())
