"""Exercise native traces with valid randomized Lisp inputs and a CLI phase sweep."""
import gzip
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys

cache, dest = map(Path, sys.argv[1:3])
dest.mkdir()
rng = random.Random(20261220)
rust = cache/'rust/release/fastbolge'
zig = cache/'zig/bin/fast20-zig'


def invoke(exe, program, data, extra=(), timeout=3):
    args = [] if exe.name == 'fast20' else ['-m', 'fast20', '--stats', *extra]
    p = subprocess.run([exe, *args, program], input=data, capture_output=True, timeout=timeout)
    match = re.search(rb'(\d+) steps in ', p.stderr)
    return p.returncode, p.stdout, int(match[1]) if match else None, p.stderr


def lisp():
    pairs = [(rng.randrange(10), rng.randrange(10)) for _ in range(8)]
    data = ''.join(f'(+ {x} {y})\n' for x,y in pairs).encode()
    (dest/'arithmetic.lisp').write_bytes(data)
    results = []
    for name, binary, flags in [('jit', zig, []), ('rust', rust, []),
                                ('scalar', zig, ['--no-jit']), ('c', cache/'fast20', [])]:
        rc, out, steps, err = invoke(binary, cache/'program.mb', data, flags, 240)
        (dest/(name+'.out')).write_bytes(out)
        (dest/(name+'.err')).write_bytes(err)
        print(name, rc, steps, flush=True)
        if rc or [int(v) for v in out.splitlines() if v.isdigit()] != [x+y for x,y in pairs]:
            raise ValueError(name)
        if name == 'jit' and not re.search(rb'jit: comp=[1-9]\d* hits=[1-9]', err):
            raise ValueError('no JIT hits')
        if results and (out != results[0][0] or (name != 'c' and steps != results[0][1])):
            raise ValueError('differential mismatch')
        results.append((out, steps))
    print('Lisp arithmetic and full stdout agree')


def sweep():
    # All 94 phases and 141 defined instruction bytes. Keep data separate:
    # MOVD at address 0 places d at 135. JMP lands at 240, then HALT.
    counts = {}
    fd = os.memfd_create('phase.mb')
    with os.fdopen(fd, 'w+b', buffering=0) as f, gzip.open(dest/'phase.jsonl.gz','xt') as log:
        program = f'/proc/{os.getpid()}/fd/{fd}'
        for pos in range(1, 95):
            buf = bytearray([134] + [(68-i)%94 for i in range(1, 242)])
            buf[pos+1] = (5-pos-1)%94
            buf[pos+2] = (81-pos-2)%94
            buf[134+pos] = 240
            buf[241] = (81-241)%94
            for value in range(141):
                buf[pos] = value
                f.seek(0)
                f.write(buf)
                a, b = [invoke(e, program, b'Z') for e in (rust, zig)]
                op = (pos+value)%94
                want_steps = pos + {81:1, 4:2}.get(op, 3)
                if op == 81 or op == 4:
                    want_out = b''
                elif op == 39:
                    want_out = bytes([80])
                elif op == 62:
                    want_out = bytes([sum((2 if (240//3**i)%3 == 2 else 1)*3**i for i in range(19))%256])
                else:
                    want_out = {5:b'\0\0', 23:b'Z'}.get(op, b'\0')
                good = a[:3] == b[:3] == (0, want_out, want_steps)
                print(json.dumps([pos, value, good, a, b], default=bytes.hex), file=log)
                counts[good] = counts.get(good, 0)+1
            if pos%20 == 0:
                print('positions', pos, counts, flush=True)
    print('phase sweep', counts)
    if counts != {True: 13254}:
        raise ValueError('phase mismatch')


if sys.argv[3] == 'lisp':
    lisp()
elif sys.argv[3] == 'sweep':
    sweep()
else:
    sys.exit('expected lisp or sweep')
