"""FBZ-001 replication. Sequential external wall time, warm files, alternating order."""
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time

cache, dest = (Path(s).resolve() for s in sys.argv[1:])
dest.mkdir()
os.environ['LC_ALL'] = 'C'
program = cache/'program.mb'
engines = {'rust': cache/'rust/release/fastbolge', 'zig': cache/'zig/bin/fast20-zig',
           'c': cache/'fast20'}
inputs = {'startup': b'(+ 1 2)\n'}
for name in ('fib4', 'fib1'):
    inputs[name] = (cache/f'upstream/interpreter/bench/{name}.lisp').read_bytes()
baseline = Path(__file__).resolve().parents[1]/'evidence/g0/baseline_runs.tsv'
with baseline.open() as f:
    expected = {r['workload']: r for r in csv.DictReader(f, delimiter='\t')
                if r['competitor'] == 'fastbolge'}


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def available():
    return int(re.search(r'MemAvailable:\s+(\d+)', Path('/proc/meminfo').read_text())[1])


hashes = {p.name: digest(p) for p in [program, *engines.values(), baseline, Path(__file__)]}
if hashes['program.mb'] != '092df5cdc240de33a355d3cf82bdf09e0859c5827ee57a65bf93dfc37e8f3256':
    raise ValueError(hashes)
(dest/'inputs.json').write_text(json.dumps([hashes, {k:v.hex() for k,v in inputs.items()}], indent=2))
rows = []
initial = available()
print('initial_available_kib', initial, flush=True)


def run(name, engine, n):
    prefix = f'{name}-{n}-{engine}'
    cmd = ['/usr/bin/time', '-v', '-o', str(dest/(prefix+'.time')), str(engines[engine])]
    if engine != 'c':
        cmd += ['-m', 'fast20', '--stats']
    cmd.append(str(program))
    if digest(program) != hashes['program.mb']:
        raise ValueError('program changed')
    ram = available()
    if ram < 4*1024**2:
        raise RuntimeError('insufficient headroom')
    ts = time.time()
    start = time.monotonic_ns()
    p = subprocess.run(cmd, input=inputs[name], capture_output=True, timeout=240)
    wall = (time.monotonic_ns()-start)/1e9
    (dest/(prefix+'.out')).write_bytes(p.stdout)
    (dest/(prefix+'.err')).write_bytes(p.stderr)
    m = re.search(rb'(\d+) steps in ', p.stderr)
    steps = m[1].decode() if m else ''
    sha = hashlib.sha256(p.stdout).hexdigest()
    row = dict(name=name, engine=engine, trial=n, epoch=ts, wall=wall, steps=steps,
               rc=p.returncode, sha=sha, available_kib=ram, argv=cmd)
    rows.append(row)
    with (dest/'runs.jsonl').open('a') as f:
        print(json.dumps(row), file=f)
    print(prefix, round(wall, 4), steps, ram, flush=True)
    if p.returncode or sha != expected[name]['stdout_sha256'] or (
            engine != 'c' and steps != expected[name]['steps']):
        raise RuntimeError(row)


for n in range(5):
    for i, w in enumerate(inputs):
        for e in (['zig', 'rust'] if (i+n)%2 == 0 else ['rust', 'zig']):
            run(w, e, n+1)
for w in inputs:
    run(w, 'c', 1)
ratios = []
for w in inputs:
    med = [statistics.median(r['wall'] for r in rows if r['name']==w and r['engine']==e)
           for e in ('rust', 'zig')]
    ratios.append(med[0]/med[1])
    print(w, *med, ratios[-1])
print('geomean', statistics.geometric_mean(ratios))
print('speed_gate', min(ratios) >= 1/1.05 and statistics.geometric_mean(ratios) >= 1.05)
print('initial_memory_gate', initial >= 6*1024**2)
