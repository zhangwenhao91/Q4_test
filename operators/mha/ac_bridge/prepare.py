"""Prepare a local pinned FA Python/C++ bridge; do not replace CANN packages."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def prepare():
    source = Path(__file__).with_name('upstream')
    manifest = json.loads((source/'source.json').read_text())
    target = ROOT/'third_party/ac-bridge-ba516241'
    files = {}
    for name, digest in manifest['sha256'].items():
        data = (source/name).read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise RuntimeError('Bridge source checksum mismatch: ' + name)
        if name.startswith('torch_extension/cann_ops_transformer/'):
            relative = name.removeprefix('torch_extension/')
        elif name.startswith('common/include/'):
            relative = 'cann_ops_transformer/' + name
        elif name.startswith('attention/flash_attn/torch_extension/csrc/'):
            relative = 'cann_ops_transformer/csrc/attention/' + Path(name).name
        elif name.startswith('attention/flash_attn/torch_extension/'):
            relative = 'cann_ops_transformer/ops/attention/flash_attn/' + Path(name).name
        else:
            relative = name
        files[relative] = data
    # Explicit discovery avoids importing unrelated system-installed operators
    # or entry-point overrides. Numeric wrappers and C++ sources stay pinned.
    files['cann_ops_transformer/__init__.py'] = b'import torch\nimport torch_npu\nfrom . import ops\n'
    files['cann_ops_transformer/ops/__init__.py'] = (
        b'from .attention.flash_attn.flash_attn import flash_attn, flash_attn_metadata\n')
    files['cann_ops_transformer/ops/attention/__init__.py'] = b''
    files['cann_ops_transformer/ops/attention/flash_attn/__init__.py'] = (
        b'from .flash_attn import flash_attn, flash_attn_metadata\n')
    for name, data in files.items():
        p = target/name
        if p.exists() and p.read_bytes() != data:
            raise RuntimeError('Existing bridge differs; preserve before changing: ' + str(p))
    for name, data in files.items():
        p = target/name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    (target/'source.json').write_text(json.dumps(manifest, indent=2))
    print('Pinned FA Python/C++ bridge:', target)
    return target


if __name__ == '__main__':
    prepare()
