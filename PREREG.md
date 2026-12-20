# PREREG — COMPOSE FBZ-001 (Fastbolge-Zig Arena)

Date: 2026-12-10
Worktree: `<HOME>/Development/ISyCo-worktrees/fastbolge-zig-arena` (branch `experiment/fastbolge-zig-arena`)
Project dir: `workspace/assembly/malbolge/fast20_zig/` (isolated; preserves `bolge_forge/src/vm.zig` and `zig-fast-vm/` untouched).

## 1. Host & Toolchain Frozen for Comparison

- CPU: AMD Ryzen 5 8645HS (Zen 4, 6C/12T), flags observed: `popcnt`, `avx2`, `bmi2`, `avx512f`.
- OS / Kernel: Ubuntu 24.04, Linux `7.0.0-44-generic` x86_64.
- RAM: 14 GiB physical (available >= 6 GiB before each benchmark suite; competitors run sequentially, never concurrently).
- CPU Governor: `powersave` (observed on host; recorded, not altered).
- `perf_event_paranoid`: `4` (hardware PMU counters unavailable to unprivileged user; measurements use wall clock, `/usr/bin/time -v` RSS/page-faults/user/sys, internal high-res load/exec timers, and `objdump`/`llvm-objdump` disassembly).
- Compilers:
  - `rustc 1.98.1 (48a229cea 2026-09-01)` (`RUSTFLAGS="-C target-cpu=native" cargo build --release`)
  - `clang 21.0.0` (`clang -O3 -march=native`)
  - `zig 0.16.0` (`-O ReleaseFast -mcpu=native` via `build.zig` / `zig build -Doptimize=ReleaseFast -Dcpu=native`)

## 2. Workloads & Dataset

- Program: MalbolgeLisp v1.2 `lisp.mb = cat init_module.mb core.mb` (`371,331,415` bytes, SHA-256 `092df5cdc240de33a355d3cf82bdf09e0859c5827ee57a65bf93dfc37e8f3256`), verified byte-identical to `CoEvoLang/experiments/malbolge_lisp_petri_dish/source/malbolge-lisp/lisp.zip` (`0dc37eb1c15548d45be1a019069fcb290b1d78a5`).
- Inputs (from `EastAgile/Malbolge@bffb91022f4e3a0651b1c9444a9e91a30941574e/interpreter/bench/`):
  1. `startup`: `(+ 1 2)\n` (~2.4B steps)
  2. `fib4`: iterative Fibonacci `(fib4 6)` (~18.9B steps)
  3. `fib1`: recursive Fibonacci `(fib1 6)` (~35.5B steps)
- Conformance suite: `EastAgile/Malbolge@bffb91022f4e3a0651b1c9444a9e91a30941574e/conformance/run.py` (`--mode fast20`, 10 defined cases) + independent unit/exhaustive/differential tests (CRZ19 vs tritwise oracle, ROT18, 141×94 encryption transitions, lazy fill across thirds, `d == c` self-modification, values >140, OOB `>= END`, EOF = `END - 1`, `--max-steps` overshoot).

## 3. Hypotheses Under Falsifiable Test (One Factor Per Gate)

- **G1 (Baseline Zig Native VM):** Clean, correct `u64`-cell Fast20 VM in Zig 0.16.0 with lazy `mmap` (`MAP_NORESERVE` + `MADV_HUGEPAGE`), parallel load, exact 10/10 conformance and byte-exact parity with `fast20.c` and `fastbolge`. Establishes the Zig baseline before micro-architectural bets.
- **G2 (Tagged `u32` Memory Compaction):** Encode executable/encryptable cells (`v <= 140`, 8 bits) + `state = v*94 + op` (14 bits) + `kind` (4 bits) + `tag=1` (1 bit) in a single `u32` (27 bits used, 5 bits free); raw values `141..END-1` use `tag=0` (`bit31 == 0`); uninitialized sentinel `0` is unambiguous because initialized value `0` has `tag=1` (`bit31 == 1`, always non-zero).
  - Falsifiable prediction: halves resident memory (~1.5 GiB vs ~3.0 GiB), cuts TLB/L3 pressure and load memory traffic, improving median wall time on MalbolgeLisp workloads without breaking exhaustive `141 × 94` transition equivalence.
- **G3 (Hot Loop — NOP Fusion & Dispatch/Threading):** Measure separately:
  1. Scalar NOP-run bulk encryption / unrolling (preserving exact encryption of every stepped cell, `c`/`d`/`steps`, lazy chunk boundaries, and `--max-steps`).
  2. Branch layout / `@call(.always_tail, ...)` threaded dispatch (verified in Zig 0.16 assembly first).
  - Rule: revert any factor that fails to improve outside noise or regresses any workload materially.
- **G4 (CRZ Working Set, SIMD, and Loader):**
  - Compare 5-trit `243×243` (59 KiB) vs 4-trit `81×81` (6.5 KiB, fits L1D) vs bitwise/SIMD alternatives, verified against tritwise oracle.
  - Optimize parallel loader (byte-to-cell conversion, thread count tuning, chunked hugepage pre-touch / zero-copy `mmap` of source file instead of `read`+copy).
- **G5 (Experimental x86-64 JIT — Optional):** Only attempted if G1–G4 profile shows clear remaining dispatch/encryption headroom; requires exact guards, write invalidation, deopt, and self-modification tests. Otherwise closed as `NOT_WORTHWHILE`.

## 4. Victory & Stop Criteria (G6)

- **Competitive victory** requires ALL of:
  1. 10/10 Fast20 conformance PASS + differential parity with `fast20.c` and `fastbolge` + byte-identical stdout SHA-256 on `startup`, `fib4`, `fib1`.
  2. Geometric mean speedup `>= 1.05x` over local `fastbolge` across the three workloads (`startup`, `fib4`, `fib1`) using the same warm-cache protocol and median of runs (`>= 3`, then `5` for final confirmation).
  3. No regression `> 5%` on any individual workload.
- **Stop conditions:** semantic discrepancy vs `fast20.c`/`fastbolge`, broken test, non-reproducible variance without explanation, OOM/thermal budget breach, or any attempt to game cache/buffering/step count.
