# FBZ-001 local replication, 2026-12-20

## Scope

This compares the checked-in Fast20 Zig engine with EastAgile Fastbolge
bffb91022f4e3a0651b1c9444a9e91a30941574e in fixed 19-trit mode on one
Ryzen 5 8645HS, using MalbolgeLisp at 0dc37eb1c15548d45be1a019069fcb290b1d78a5.
See [PREREG](../../PREREG.md), [host and builds](build.log) and
[verified source hashes](provenance.txt). The reference fast20.c from the pinned
revision matches the local file. Converting LF to CRLF reproduces the G0 hash.

## External wall time

[Strict series](strict/runs.jsonl) started with 6,564,972 KiB available.
The preregistered memory condition applies at suite start. Available memory
varied during the run. A single monotonic clock surrounded process launch
through exit, including GNU time, I/O, load, JIT compilation and teardown.
The driver read and hashed the entire input program immediately before each
launch outside the timer, alternated engine order and used the same inputs.
All five trials per engine and workload are included. C ran once per workload
as an output control. Each .time file includes GNU time accounting.

| Workload | Rust median s | Zig median s | Rust / Zig | Steps in each VM |
| --- | ---: | ---: | ---: | ---: |
| startup | 4.6593 | 2.4284 | 1.919 | 2,401,426,209 |
| fib4 | 20.4801 | 5.4692 | 3.745 | 18,887,061,274 |
| fib1 | 36.3585 | 8.6851 | 4.186 | 35,454,292,527 |

| Claim | Status | Evidence |
| --- | --- | --- |
| Local speed threshold | DEMONSTRATED | 3.110x geometric mean exceeds 1.05x, no workload regresses |
| Output equivalence on three workloads | DEMONSTRATED | All 33 stdout hashes match G0. Rust and Zig also match step counts |
| Reference suite | DEMONSTRATED | 10/10 per engine in pinned-*.json |
| Bounded differential | DEMONSTRATED | 2,313 cases in differential.jsonl.gz, 1,034 halts and 1,279 matching runtime errors |
| All inputs, other CPUs, Classic or arbitrary-width Unshackled | NOT_DEMONSTRATED | Outside the experiment |

The 512 triples cover three normalized instructions followed by a halt.
Some terminate early or reach an error. Other controls include every input
byte followed by EOF, nine lengths near allocation boundaries, 1,024 generated
data programs and 512 mutations of reference programs. Seed 20261220.
A step budget disables Zig JIT. The separate phase and Lisp tests run without
that budget and use external timeouts. The phase sweep targets instruction
bytes at positions 1 through 94 in the first memory third. It does not
enumerate all register states. The Lisp test checks eight generated sums in
one session, including the complete transcript, and requires JIT hits.

## Negative results and exclusions

* The local conformance mirror lacked the ten program files. The first
  fast*.json runs failed. The pinned archive supplies all ten.
* wall.log records the rejected archive concatenation that included a license.
  Only init_module.mb and core.mb form the verified 371,331,415-byte image.
* series.log is the low-memory interrupted attempt. It is excluded in full.
  strict.log is the complete independent series.
* jit.log and phase.log record a launcher argument error before VM execution.
  The corrected runs use the -run.log suffix.

Run the [audit](../../bench/audit.py) with this directory and the argument
`strict`. For repeat measurements see [GUIA](../../GUIA.md). Full experiment
inputs are identified by digest. Build trees and downloaded programs remain
outside Git. The C engine only receives the defined reference and Lisp cases.

## Extended validation and verdict

The [audit](audit.txt) verified all 13,254 phase/value pairs against independent
one-step predictions and both CLIs. All eight randomized arithmetic answers and
complete transcripts agreed across four configurations. Rust and both Zig
modes counted 8,302,825,927 steps. The JIT recorded 777,110 hits, the disabled
control zero. Median peak RSS was about 1,798 MiB for Zig and 3,204 MiB for Rust.
The recorded CPU, kernel, governor, toolchains and initial memory meet PREREG.
**Local FBZ-001 victory DEMONSTRATED** for the pinned workloads, with no claim
of third-party certification or general equivalence. No engine code changed.
