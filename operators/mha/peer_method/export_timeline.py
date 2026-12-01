"""Verify collector success and export diagnostic source, trace and pipe CSVs."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil


def verify(root):
    selected = []
    for impl in ['peer_original','gqa_s2_kv2_s2buf']:
        folder = root/impl
        meta = json.loads((folder/'app/metadata.json').read_text())
        valid = json.loads((folder/'validate/metadata.json').read_text())
        if not meta['capture_succeeded'] or not valid.get('passed'):
            raise RuntimeError('Child process/precision check failed: '+impl)
        traces = list((folder/'op').rglob('trace.json'))
        if not traces or any(f.stat().st_size==0 for f in traces):
            raise RuntimeError('Missing nonempty trace.json: '+impl)
        for f in traces:
            content = json.loads(f.read_text())
            events = content.get('traceEvents',[]) if isinstance(content,dict) else content
            if not isinstance(events,list) or not events:
                raise RuntimeError('Empty/unknown trace format: '+str(f))
        selected += [folder/'app/metadata.json',folder/'app/kernel.cpp',folder/'validate/metadata.json']
        selected += list((folder/'app').glob('*.py')) + traces
        selected += [f for f in (folder/'op').rglob('*.csv') if f.name in
                     ('PipeUtilization.csv','Occupancy.csv','kernel_details.csv')]
    selected += [f for f in [root/'revision.txt',root/'tool-version.txt'] if f.exists()]
    return selected


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--input',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a = p.parse_args()
    files = verify(a.input)
    a.output.mkdir(parents=True,exist_ok=False)
    manifest = {}
    for f in files:
        rel = f.relative_to(a.input)
        target = a.output/rel
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(f,target)
        manifest[str(rel)] = dict(bytes=f.stat().st_size,sha256=hashlib.sha256(f.read_bytes()).hexdigest())
    (a.output/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print('EXPORTED',a.output,'files=',len(files))
    for impl in ['peer_original','gqa_s2_kv2_s2buf']:
        cpp = (a.output/impl/'app/kernel.cpp').read_text().lower()
        print('CODEGEN',impl,{s:cpp.count(s) for s in
              ['vexpdif','vcmax','vcadd','vdiv','vmadd','vsstb','wait_flag','set_flag']})
    print('Codegen counts are lexical, not runtime instruction counts. Full trace needed for attribution.')
    print('git add '+str(a.output))


if __name__ == '__main__':
    main()
