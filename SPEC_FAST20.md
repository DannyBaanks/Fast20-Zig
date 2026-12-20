# SPEC_FAST20 — Fixed-Width 19-Trit Malbolge (`fast20`)

Status: **FIXED FOR G0–G6** (Compose FBZ-001, 2026-12-10).
Primary references verified on disk:
- `CoEvoLang/experiments/malbolge_lisp_petri_dish/source/malbolge-lisp/fast20.c` (`iczelia/malbolge-lisp` HEAD `0dc37eb1c15548d45be1a019069fcb290b1d78a5`, SHA-256 `c224bfeaf3d3fa0fcb4e75750c94c4d7e8c34ed18e7c6dc94ce541171034ca4e`).
- `EastAgile/Malbolge` HEAD `bffb91022f4e3a0651b1c9444a9e91a30941574e` (`interpreter/src/fast20.rs`, `interpreter/src/lib.rs`, `interpreter/src/mem.rs`, `interpreter/src/main.rs`, MIT License).

> **Scope note:** `fast20` is the fixed-width 19-trit cousin of Malbolge Unshackled used by MalbolgeLisp v1.2 and `blc-mb`. It is **not** full growing-width Malbolge Unshackled, and it is strictly separate from 10-trit `classic` Malbolge (which remains preserved in `workspace/assembly/malbolge/bolge_forge/src/vm.zig` and `workspace/assembly/malbolge/zig-fast-vm/`).

---

## 1. Word Size, Address Space, and Registers

- Word width: **19 trits** (`0 ..= END - 1`).
- Address space size: `END = 3^19 = 1,162,261,467` cells (`< 2^31 = 2,147,483,648`).
- One third of memory: `THIRD = END / 3 = 3^18 = 387,420,489`.
- Registers:
  - `a: u32` — accumulator, initialized to `0`.
  - `c: u32` — code pointer, initialized to `0`.
  - `d: u32` — data pointer, initialized to `0`.
  - `steps: u64` — executed instruction count, initialized to `0`.

## 2. Program Loading and Memory Initialization

1. Input validation:
   - `src.len < 2` ⇒ `LoadError` (exit code 2).
   - `src.len > END` ⇒ `LoadError` (exit code 2).
2. Raw byte loading:
   - Loaded byte-for-byte into cells `0 .. src.len - 1` (`mem[i] = src[i]` as unsigned byte `0..=255`).
   - **No** whitespace skipping and **no** character/opcode validation during load (unlike `classic`).
3. Explicit `crz` tail up to next 4096-cell boundary:
   - `sz_r = ((len - 1) & ~4095) + 4096` (matching `fast20.c` `rup(S)` with 4096-byte/cell page granularity).
   - For `i` in `len .. sz_r` (clamped at `END`):
     `mem[i] = crz19(mem[i - 1], mem[i - 2])`.
4. Repeating 6-element pattern past `sz_r`:
   - Compute 6 further values: for `k` in `0..6` (`x = sz_r + k`):
     `v = crz19(prev1, prev2)`, store `pat[x % 6] = v`, advance `(prev2, prev1) = (prev1, v)`.
   - Every cell at address `x` with `sz_r <= x < END` has initial value:
     `pat[(x % THIRD) % 6]`.
   - Note: `THIRD % 6 == 387,420,489 % 6 == 3`, so the pattern phase resets at `THIRD` and `2 * THIRD`, matching `fast20.c` line 43 (`off = (curr - mem) % (END / 3)`).

## 3. Ternary Operations

### 3.1 `crz19(a, d)`
Trit-wise crazy operation over 19 base-3 digits (`i = 0..18`), with operand order `(ctrl=a, cell=d)` indexed `CRZ1[d_i][a_i]` (verified against `fast20.c`, `fastbolge`, and `AGENTS.md` T24):

| `d_i \ a_i` | 0 | 1 | 2 |
|---:|:---:|:---:|:---:|
| **0** | 1 | 0 | 0 |
| **1** | 1 | 0 | 2 |
| **2** | 2 | 2 | 1 |

### 3.2 `rot18(x)`
Right-rotates only the **low 18 trits** and **preserves the top (19th) trit**:
```
b = x % THIRD
top = x - b
rot18(x) = top + (b / 3) + (b % 3) * 3^17
```
where `3^17 = THIRD / 3 = 129,140,163`.

## 4. Opcode Decoding and Phase Offsets

For address `c < END` holding value `v = mem[c]`:
- Valid executable / encryptable value domain: `0 <= v <= 140` (`XLAT_N = 141`).
  - If `v > 140`, execution or encryption is **undefined in `fast20.c`** and MUST stop with `Exit::Error` (exit code 3).
- Third-of-memory phase offset `k(c)`:
  - `0 <= c < THIRD`: `k = 0`
  - `THIRD <= c < 2 * THIRD`: `k = 23`
  - `2 * THIRD <= c < END`: `k = 46`
  (Derived from `fast20.c`: `a1 = 94 - ((END-1)/6 - 29524)%94 = 76`, `a2 = 94 - ((END-1)/3 - 59048)%94 = 58`; `(a1 - THIRD) mod 94 = 23`, `(a2 - 2*THIRD) mod 94 = 46`.)
- `phase(c) = (c % 94 + k(c)) % 94`.
- `opcode = (phase(c) + v % 94) % 94` (equivalently `(c + v + k(c)) % 94`).

| Opcode | Mnemonic | Semantics |
|---:|---|---|
| 4 | `JMP` (`i`) | `c = mem[d]` (note: encryption then applies to the **new** `mem[c]`) |
| 5 | `OUT` (`<`) | Emit byte `a & 0xFF` (`a % 256`) to stdout |
| 23 | `IN` (`/`) | Flush stdout; read 1 byte from stdin → `a = byte`, or on EOF `a = END - 1` |
| 39 | `ROT` (`*`) | `a = rot18(mem[d]); mem[d] = a` |
| 40 | `MOVD` (`j`) | `d = mem[d]` |
| 62 | `CRZ` (`p`) | `a = crz19(a, mem[d]); mem[d] = a` |
| 68 | `NOP` (`o`) | No state mutation before encryption |
| 81 | `HALT` (`v`) | Increment `steps += 1` and halt with `Exit::Halted` (exit code 0); does **not** encrypt or advance `c`/`d` |
| all other `0..93` | `NOP` | Same as opcode 68 |

## 5. Self-Encryption and Step Progression

For every non-HALT instruction:
1. Execute the instruction above (for `JMP`, `c` is updated to `mem[d]` first; for `ROT`/`CRZ` when `d == c`, `mem[c]` is overwritten first).
2. Bounds check `c < END` (and `d < END` when dereferenced). Out-of-bounds access returns `Exit::Error` (exit code 3).
3. Read `t = mem[c]`. If `t > 140`, return `Exit::Error` (exit code 3).
4. Encrypt: `mem[c] = XLAT[t]` where `XLAT` is the 141-byte padded table from `fast20.c`:
   ```
   [0..33):   "SOMEBODY MAKE ME FEEL ALIVE[hj9>,"
   [33..127): "5z]&gqtyfr$(we4{WP)H-Zn,[%\\3dL+Q;>U!pJS72FhOA1CB6v^=I_0/8|jsb9m<.TVac`uY*MK'X~xDl}REokN:#?G\"i@"
   [127..141):"AND SHATTER ME"
   ```
   (Note: entry 126 is `'@'` = 64; entries 33..=126 are a bijection on 33..=126.)
5. Advance pointers and counter: `c += 1; d += 1; steps += 1`.
   - Note: `fast20` does **not** wrap `c` or `d` at `END`; stepping onto `>= END` and dereferencing it is an out-of-bounds `Exit::Error`.

## 6. Step Limit (`--max-steps`) and Exit Codes

- `fast20` checks `--max-steps` on jumps (and on slow-path re-entry), matching `fastbolge` (`fast20.rs`: *"the step limit is checked on jumps, so it can overshoot by a run of no-ops"*).
- Exit codes (matching `fastbolge` CLI):
  - `0`: `Halted`
  - `1`: Usage or I/O error
  - `2`: `LoadError`
  - `3`: Undefined behaviour / runtime `Error` (value `> 140` or address `>= END`)
  - `4`: `OutOfSteps` (`--max-steps` reached)

## 7. Audit Note on Upstream `EastAgile/Malbolge`

In `EastAgile/Malbolge@bffb91022f4e3a0651b1c9444a9e91a30941574e`:
- `interpreter/src/mem.rs` lines 3–6 doc comment states bits `32..40` = opcode, `40..48` = kind.
- `interpreter/src/fast20.rs` lines 42–61 executable constants actually use `STATE_SHIFT = 32` (16-bit `v * 94 + opcode`, max `13,253`) and `KIND_SHIFT = 56` (`u8` kind in bits `56..64`).
- `fast20.rs` hot loop uses `if k == K_JMP { ... } else if k == K_NOP { ... } else { match k { K_MOVD | K_ROT | K_CRZ => ... } }`, not a single centralized switch.
- Our implementation derives directly from the specification above and verifies bit-exact parity against both `fast20.c` and `fastbolge`.
