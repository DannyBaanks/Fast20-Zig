"""Recompute local FBZ-001 checks from raw outputs. Never merge timing series."""
from collections import Counter
import csv
import gzip
import hashlib
import json
import re
import statistics as st
import sys
from pathlib import Path


def require(condition, label):
    if not condition:
        raise ValueError(label)


evidence = Path(sys.argv[1])
series = evidence / (sys.argv[2] if len(sys.argv)>2 else 'series')
source = Path(__file__).resolve().parent
with (source.parent/'evidence/g0/baseline_runs.tsv').open() as f:
    expected = {r['workload']: r for r in csv.DictReader(f, delimiter='\t')
                if r['competitor'] == 'fastbolge'}
for name in ['fast20', 'fast20-zig', 'fastbolge']:
    suite = json.loads((evidence/f'pinned-{name}.json').read_text())
    require(suite['counts'] == dict(PASS=10, FAIL=0, INFO=0), name)
    require(len({c['name'] for c in suite['results'] if c['verdict']=='PASS'}) == 10, name)
print('Conformance: 10/10 each (C, Zig, Rust)')
families = Counter()
with gzip.open(evidence/'differential.jsonl.gz', 'rt') as f:
    for idx, line in enumerate(f):
        i, family, program, data, verdict, a, b = json.loads(line)
        require(i == idx and a[:3] == b[:3] and a[2] is not None and
                verdict == {0:'halt', 3:'runtime_error', 4:'limit'}.get(a[0]), (i, family))
        families[family] += 1
require(families == dict(triple=512, data=1024, io=256, boundary=9, mutate=512), families)
print('Differential:', families.total())
pairs = set()
with gzip.open(evidence/'phase/phase.jsonl.gz', 'rt') as f:
    for line in f:
        pos, v, good, a, b = json.loads(line)
        require(good and a[:3] == b[:3] and a[0] == 0, (pos, v))
        pairs.add((pos, v))
require(pairs == {(pos,v) for pos in range(1,95) for v in range(141)}, 'partial phase sweep')
print('Phase/value:', len(pairs))
jit = evidence/'jit'
require(len({(jit/(n+'.out')).read_bytes() for n in ('c','scalar','rust','jit')}) == 1, 'Lisp output')
require(re.search(rb'jit: comp=[1-9]\d* hits=[1-9]', (jit/'jit.err').read_bytes()), 'inactive JIT')
expr = re.findall(rb'\(\+ (\d+) (\d+)\)', (jit/'arithmetic.lisp').read_bytes())
require(len(expr) == 8 and [int(x)+int(y) for x,y in expr] ==
        [int(x) for x in (jit/'jit.out').read_bytes().splitlines() if x.isdigit()], 'arithmetic')
print('Lisp arithmetic: 8/8 (JIT, --no-jit, Rust, C)')
hashes, inputs = json.loads((series/'inputs.json').read_text())
require(hashes['program.mb'] == '092df5cdc240de33a355d3cf82bdf09e0859c5827ee57a65bf93dfc37e8f3256', 'Lisp image')
require(hashes['confirm.py'] == hashlib.sha256((source/'confirm.py').read_bytes()).hexdigest(), 'driver')
for name, sha in [('startup', hashlib.sha256(b'(+ 1 2)\n').hexdigest()),
                  ('fib4', 'de5eede00088171e1faa2785a75685e4fafcbe5421beb064e56bc17e94979c34'),
                  ('fib1', '246f9eb8893e4577ee4d38c26f5e58e317f473acae1b0c0a1af4885baf6ebc84')]:
    require(hashlib.sha256(bytes.fromhex(inputs[name])).hexdigest() == sha, name)
rows = [json.loads(line) for line in (series/'runs.jsonl').read_text().splitlines()]
need = {(w, e, i) for w in expected for e in ('rust','zig','c') for i in range(1, 2 if e=='c' else 6)}
for row in rows:
    w,e,i = row['name'],row['engine'],row['trial']
    need.remove((w,e,i))
    key = f'{w}-{i}-{e}'
    out = (series/(key+'.out')).read_bytes()
    require(hashlib.sha256(out).hexdigest() == row['sha'] == expected[w]['stdout_sha256'], key)
    require(row['rc']==0 and row['wall']>0 and 'Exit status: 0' in (series/(key+'.time')).read_text(), key)
    if e != 'c':
        err = (series/(key+'.err')).read_text()
        require(re.search(r'(\d+) steps in ', err)[1] == expected[w]['steps'] == row['steps'], key)
        if e == 'zig':
            require(re.search(r'jit: comp=[1-9]\d* hits=[1-9]', err), key)
require(not need, need)
ratios = []
for w in expected:
    med = [st.median(r['wall'] for r in rows if r['name']==w and r['engine']==e)
           for e in ('rust','zig')]
    rss = [st.median(int(re.search(r'Maximum resident set size \(kbytes\): (\d+)',
                                   path.read_text())[1]) for path in series.glob(f'{w}-*-{e}.time'))/1024
           for e in ('rust','zig')]
    print(f'{w}: median peak RSS Rust {rss[0]:.1f} MiB Zig {rss[1]:.1f} MiB')
    ratios.append(med[0]/med[1])
    print(f'{w}: Rust {med[0]:.4f}s Zig {med[1]:.4f}s ratio {ratios[-1]:.3f}x')
geo = st.geometric_mean(ratios)
speed = geo >= 1.05 and min(ratios) >= 1/1.05
memory = rows[0]['available_kib'] >= 6291456
print(f'Geometric mean {geo:.3f}x, speed gate {speed}, first run >=6 GiB {memory}')
if not (speed and memory):
    print('Full PREREG victory: NOT_DEMONSTRATED')
    sys.exit(3)
print('Measured gates satisfied. Check host and toolchain against PREREG.')
