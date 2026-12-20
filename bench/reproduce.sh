#!/usr/bin/env bash
# Reproduce FBZ-001 from pinned inputs. Always use a fresh name.
set -euo pipefail
cd "$(dirname "$0")/.."
tag=${1:?pass a new run name}
[[ $tag =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
mkdir -p .zig-cache evidence
t=$PWD/.zig-cache/$tag
r=$PWD/evidence/$tag
test ! -e "$r" && test ! -e "$t" || { echo "Use a fresh run name" >&2; exit 2; }
mkdir "$r" "$t"
exec > >(tee "$r/protocol.log") 2>&1
date -u
uname -a
lscpu
free -b
cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || echo "CPU governor unavailable (virtualized host)"
zig version
rustc --version
clang --version
up=bffb91022f4e3a0651b1c9444a9e91a30941574e
lisp=0dc37eb1c15548d45be1a019069fcb290b1d78a5
(
  cd "$t"
  curl --retry 2 -fsSL "https://codeload.github.com/EastAgile/Malbolge/tar.gz/$up" -o ref.tar.gz
  for file in fast20.c lisp.zip; do
    curl --retry 2 -fsSL "https://raw.githubusercontent.com/iczelia/malbolge-lisp/$lisp/$file" -o "$file"
  done
  sha256sum -c <<'HASH'
13e48700b7cb47a4dc83ccbfa868dc199e7f81ab5784fddc3797591e32d7aea9  ref.tar.gz
b2e6edffee2cc92328a9b2a0fcae9abf95989c430e078c158a06142099124c88  lisp.zip
607467b591f3446e7e54dfccfee0fff867a03f325ca2767ff49be71e8a431143  fast20.c
HASH
  mkdir upstream
  tar -xzf ref.tar.gz --strip-components=1 -C upstream
  unzip -p lisp.zip init_module.mb core.mb > program.mb
  clang -O3 -march=native fast20.c -o fast20
  RUSTFLAGS="-C target-cpu=native" cargo build --offline --locked --release --manifest-path upstream/interpreter/Cargo.toml --target-dir rust
)
zig build -Doptimize=ReleaseFast -Dcpu=native -p "$t/zig" --summary all
zig build test --summary all
for bin in "$t"/{fast20,rust/release/fastbolge,zig/bin/fast20-zig}; do
  args=()
  if [[ $bin != "$t/fast20" ]]; then args=(-m fast20); fi
  python3 "$t/upstream/conformance/run.py" --mode fast20 --json "$r/pinned-${bin##*/}.json" -- "$bin" "${args[@]}"
done
python3 -Bu bench/differential.py "$t" "$r"
python3 -Bu bench/jit_fuzz.py "$t" "$r/phase" sweep
python3 -Bu bench/jit_fuzz.py "$t" "$r/jit" lisp
if ! awk '/^MemAvailable:/ {exit ($2 < 6291456)}' /proc/meminfo; then
  echo "NOT_DEMONSTRATED: PREREG requires 6 GiB available before timing"
  exit 3
fi
python3 -Bu bench/confirm.py "$t" "$r/series"
python3 -Bu bench/audit.py "$r"
