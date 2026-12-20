# Fast20-Zig

A Zig 0.16 virtual machine for **Fast20**, the fixed 19-trit dialect used by MalbolgeLisp. It uses compact 32-bit cells and an x86-64 tracing JIT. The interpreter, JIT, differential tests and measured outputs are included.

[Windows testing](WINDOWS.md) · [Guía en español](GUIA.md) · [VM semantics](SPEC_FAST20.md) · [Benchmark report](evidence/confirm91/REPORT.md)

## Check the published run

On Linux with Python 3.11 or newer, run the command below. On Windows use `py -3.11 bench/verify.py` or a newer Python. It checks the SHA-256 manifest and recomputes the results offline.

```sh
python3 bench/verify.py
```

## Run the VM on Linux x86-64

Use Zig 0.16.0 and a C toolchain with libc headers. The three bytes in the example encode input, output and halt. The output is `A`.

```sh
zig build test --summary all
zig build -Doptimize=ReleaseFast -Dcpu=native
printf A | ./zig-out/bin/fast20-zig examples/echo.mb
```

Use `--stats` to see the step count and trace hits on stderr. Use `--no-jit` to compare execution paths. A finite `--max-steps` disables the JIT. This VM cannot run 10-trit Classic Malbolge programs.

## Local comparison with Fastbolge

External wall time, median of five trials per engine on one AMD Ryzen 5 8645HS running Linux. The order alternated. Each process loaded the same warmed 371,331,415-byte MalbolgeLisp program. The Rust baseline is [EastAgile Fastbolge at bffb910](https://github.com/EastAgile/Malbolge/tree/bffb91022f4e3a0651b1c9444a9e91a30941574e).

| Workload | Rust | Zig | Rust time / Zig time |
| --- | ---: | ---: | ---: |
| Startup and addition | 4.659 s | 2.428 s | 1.92× |
| Iterative Fibonacci | 20.480 s | 5.469 s | 3.74× |
| Recursive Fibonacci | 36.359 s | 8.685 s | 4.19× |

The geometric mean was **3.11×** on these workloads. Median peak RSS was about 1,798 MiB for Zig and 3,204 MiB for Rust. Other CPUs and virtual machines may give different results.

The [audit](evidence/confirm91/audit.txt) covers 10 reference cases per engine, 2,313 differential cases, a sweep of 13,254 phase/value combinations, and eight generated sums. The differential set includes 1,279 matching runtime errors. See [PREREG](PREREG.md) for the original acceptance criteria.

## Run a new comparison

See [WINDOWS.md](WINDOWS.md) for dependencies and instructions for Linux guests. Run from a fresh checkout and give each run a unique name. The script downloads pinned upstream inputs, checks their digests, builds locally, tests both engines, and records results in `evidence/<name>`. Allow at least 6 GiB available RAM inside Linux before timing. Do not run two benchmarks concurrently on one host.

```sh
bash bench/reproduce.sh trial-01
```

The bundled run is `evidence/confirm91/strict`. Its sibling `series` is an interrupted attempt, excluded from the result. In new runs the complete series is named `series`. The original experiment used individual commands. The combined script allows a missing CPU governor file in a VM. WSL2 replication is pending.

## Provenance

The [original manifest](evidence/confirm91/ORIGINAL.sha256) records the experiment before export. Public copies replace local user paths and the hostname with placeholders. [SHA256SUMS.txt](evidence/confirm91/SHA256SUMS.txt) covers the published files. The measured Zig source and timing driver are unchanged.

Reference implementations and test material come from [East Agile](https://github.com/EastAgile/Malbolge) ([MIT notice](EASTAGILE-LICENSE.txt)) and [Iczelia's MalbolgeLisp](https://github.com/iczelia/malbolge-lisp/tree/0dc37eb1c15548d45be1a019069fcb290b1d78a5). The reproduction script fetches them separately. This is a local ISyCo experiment with no third-party endorsement.
