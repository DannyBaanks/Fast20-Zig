"""Bounded Fast20 CLI comparison. Keep every input and observation for replay."""
import collections
import gzip
import itertools
import json
import random
import re
import subprocess
import sys
from pathlib import Path

cache, output = map(Path, sys.argv[1:])
rng = random.Random(20261220)
bins = [cache/'rust/release/fastbolge', cache/'zig/bin/fast20-zig']
ops = dict(zip('i</*jpov', [4, 5, 23, 39, 40, 62, 68, 81]))


def encode(s):
    return bytes((ops[c] - j - 33) % 94 + 33 for j, c in enumerate(s))


def corpus():
    for triple in itertools.product(ops, repeat=3):
        yield 'triple', encode(''.join(triple) + 'v'), b'Ab', None
    for byte in range(256):
        yield 'io', encode('/</<v'), bytes([byte]), (0, bytes([byte, (3**19-1) % 256]), 5)
    for n in (4095, 4096, 4097, 8191, 8192, 8193, 65535, 65536, 65537):
        yield 'boundary', encode('o'*(n-3) + '/<v'), b'Z', (0, b'Z', n)
    # MOVD separates d from c. Exercise ROT and CRZ on varying data cells.
    for _ in range(1024):
        body = ''.join(rng.choices('op*/<', k=rng.randint(1, 96)))
        yield 'data', encode('j' + body + '<v').ljust(135, b'.') + rng.randbytes(100), rng.randbytes(rng.randrange(24)), None
    seeds = sorted((cache/'upstream/conformance/cases').glob('f20-*.mb'))
    for _ in range(512):
        buf = bytearray(rng.choice(seeds).read_bytes())
        for _ in range(rng.randint(1, 4)):
            buf[rng.randrange(len(buf))] = rng.randrange(256)
        yield 'mutate', bytes(buf), rng.randbytes(rng.randrange(8)), None


def run(binary, path, data):
    cmd = [binary, '-m', 'fast20', '--stats', '--max-steps', '100000', path]
    try:
        p = subprocess.run(cmd, input=data, capture_output=True, timeout=4)
    except subprocess.TimeoutExpired:
        return -100, b'', None, 'timeout'
    m = re.search(rb'(\d+) steps in ', p.stderr)
    return p.returncode, p.stdout, int(m[1]) if m else None, p.stderr.decode(errors='replace')


counts = collections.Counter()
with gzip.open(output/'differential.jsonl.gz', 'xt') as log:
    for i, (family, program, data, expected) in enumerate(corpus()):
        path = cache / (output.name + '-cases') / f'{i}.mb'
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(program)
        a, b = [run(binary, path, data) for binary in bins]
        if a[0] not in (0, 3, 4) or b[0] not in (0, 3, 4):
            verdict = 'failure'
        elif a[:3] != b[:3] or a[2] is None or (expected is not None and a[:3] != expected):
            verdict = 'mismatch'
        else:
            verdict = {0:'halt', 3:'runtime_error', 4:'limit'}[a[0]]
        counts[family, verdict] += 1
        print(json.dumps([i, family, program.hex(), data.hex(), verdict, a, b],
                         default=bytes.hex), file=log)
for key, count in sorted(counts.items()):
    print(*key, count)
sys.exit(int(any(v in ('failure', 'mismatch') for _, v in counts)))
