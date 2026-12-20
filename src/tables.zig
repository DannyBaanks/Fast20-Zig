//! Core constants, ternary operations, and lookup tables for the Fast20 dialect.
//! Supports both G1 baseline (u64 cells) and G2 compacted tagged u32 cells.

const std = @import("std");

/// Number of memory cells in Fast20: 3^19.
pub const END: u32 = 1_162_261_467;
/// One third of memory: 3^18.
pub const THIRD: u32 = END / 3;
/// 3^17, used for right-rotating the low 18 trits.
pub const POW17: u32 = THIRD / 3;

/// Number of cell values with a defined encryption in Fast20 (0..=140).
pub const XLAT_N: u32 = 141;

/// Number of encryption states: 141 values * 94 opcodes = 13,254.
pub const STATES: usize = @as(usize, XLAT_N) * 94;

/// Padded 141-byte encryption table matching fast20.c.
pub const XLAT: *const [141]u8 =
    "SOMEBODY MAKE ME FEEL ALIVE[hj9>," ++
    "5z]&gqtyfr$(we4{WP)H-Zn,[%\\3dL+Q;>U!pJS72FhOA1CB6v^=I_0/8|jsb9m<.TVac`uY*MK'X~xDl}REokN:#?G\"i@" ++
    "AND SHATTER ME";

/// Phase offsets for each third of memory (mod 94).
pub const OFFS: [3]u32 = .{ 0, 23, 46 };

comptime {
    if (END != 1_162_261_467 or THIRD != 387_420_489 or POW17 != 129_140_163) {
        @compileError("Fast20 power-of-3 constants mismatch");
    }
    if (END >= 0x8000_0000) {
        @compileError("END must fit in 31 bits for tagged u32 cell encoding");
    }
    if (XLAT.len != 141) @compileError("XLAT length must be 141");
    if (XLAT[33] != '5' or XLAT[126] != '@' or XLAT[127] != 'A' or XLAT[140] != 'E') {
        @compileError("XLAT boundary bytes mismatch");
    }
    const e: i64 = END;
    const a1: i64 = 94 - @rem(@divTrunc(e - 1, 6) - 29524, 94);
    const a2: i64 = 94 - @rem(@divTrunc(e - 1, 3) - 59048, 94);
    const o1: u32 = @intCast(@mod(a1 - @divTrunc(e, 3), 94));
    const o2: u32 = @intCast(@mod(a2 - 2 * @divTrunc(e, 3), 94));
    if (o1 != OFFS[1] or o2 != OFFS[2]) {
        @compileError("OFFS derivation mismatch");
    }
}

pub const Op = struct {
    pub const JMP: u8 = 4;
    pub const OUT: u8 = 5;
    pub const IN: u8 = 23;
    pub const ROT: u8 = 39;
    pub const MOVD: u8 = 40;
    pub const CRZ: u8 = 62;
    pub const NOP: u8 = 68;
    pub const HALT: u8 = 81;
};

pub const Kind = enum(u8) {
    bad = 0,
    nop = 1,
    jmp = 2,
    movd = 3,
    rot = 4,
    crz = 5,
    out = 6,
    in = 7,
    halt = 8,
};

pub inline fn kindOf(op: u32) Kind {
    return switch (op) {
        Op.JMP => .jmp,
        Op.MOVD => .movd,
        Op.ROT => .rot,
        Op.CRZ => .crz,
        Op.OUT => .out,
        Op.IN => .in,
        Op.HALT => .halt,
        else => .nop,
    };
}

/// Single-trit crazy table indexed [d_trit][a_trit].
pub const CRZ1: [3][3]u8 = .{
    .{ 1, 0, 0 },
    .{ 1, 0, 2 },
    .{ 2, 2, 1 },
};

/// Runtime-initialized lookup tables (built in <0.1 ms at startup for fast builds).
/// CRZ4 is 81 x 81 = 6,561 bytes (fits comfortably in 32 KiB L1D cache, 9x smaller than CRZ5).
pub var CRZ4: [81 * 81]u8 align(64) = undefined;
pub var NEXT64: [STATES]u64 align(64) = undefined;
pub var NEXT32: [STATES]u32 align(64) = undefined;
pub var PACK_TAB_64: [94 * 256]u64 align(64) = undefined;
pub var PACK_TAB_32: [94 * 256]u32 align(64) = undefined;
pub var CYCLE_LEN: [XLAT_N]u8 = undefined;
var tables_initialized: bool = false;

pub fn ensureTables() void {
    if (tables_initialized) return;

    // 1. Build 4-trit CRZ lookup table (81 x 81 = 6,561 bytes, L1D-resident).
    var a: usize = 0;
    while (a < 81) : (a += 1) {
        var d: usize = 0;
        while (d < 81) : (d += 1) {
            var r: usize = 0;
            var k: usize = 1;
            var aa = a;
            var dd = d;
            var i: usize = 0;
            while (i < 4) : (i += 1) {
                r += k * CRZ1[dd % 3][aa % 3];
                aa /= 3;
                dd /= 3;
                k *= 3;
            }
            CRZ4[a * 81 + d] = @intCast(r);
        }
    }

    // 2. Build NEXT64 and NEXT32 (141 x 94 = 13,254 entries).
    var v: u32 = 0;
    while (v < XLAT_N) : (v += 1) {
        const e: u32 = XLAT[v];
        var o: u32 = 0;
        while (o < 94) : (o += 1) {
            const diff: i32 = @as(i32, @intCast(o)) + @as(i32, @intCast(e)) - @as(i32, @intCast(v));
            const o2: u32 = @intCast(@mod(diff, 94));
            const idx = @as(usize, v) * 94 + @as(usize, o);
            NEXT64[idx] = makeCell64(e, o2);
            NEXT32[idx] = makeCell32(e, o2);
        }
    }

    // 3. Build 94 x 256 loader tables for first-third byte-to-cell conversion.
    var ph: u32 = 0;
    while (ph < 94) : (ph += 1) {
        var b: u32 = 0;
        while (b < 256) : (b += 1) {
            const idx = @as(usize, ph) * 256 + @as(usize, b);
            PACK_TAB_64[idx] = packPh64(ph, b);
            PACK_TAB_32[idx] = packPh32(ph, b);
        }
    }

    // 4. Compute exact XLAT cycle lengths for printable bijection 33..=126 (0 outside).
    @memset(&CYCLE_LEN, 0);
    var cv: usize = 33;
    while (cv <= 126) : (cv += 1) {
        var cur: usize = XLAT[cv];
        var len: u8 = 1;
        while (cur != cv) : (len += 1) {
            cur = XLAT[cur];
        }
        CYCLE_LEN[cv] = len;
    }

    tables_initialized = true;
}

inline fn crz4(a: u32, d: u32) u32 {
    return CRZ4[@as(usize, a) * 81 + @as(usize, d)];
}

inline fn div81(x: u32) u32 {
    // Exact for all x < 2^31 (END = 1,162,261,467 < 2^31).
    return @truncate((@as(u64, x) * 0xCA45_87E8) >> 38);
}

inline fn div6561(x: u32) u32 {
    // Exact for all x < 7,444,852,325 (END = 1,162,261,467).
    return @truncate((@as(u64, x) * 0x9FD1_CD5B) >> 44);
}

/// Fast 19-trit crazy operation using 4-trit L1D-resident lookup chunks (6.4 KiB)
/// with 4-way parallel @Vector(4, u64) quotient split (1 division stage instead of 3).
pub inline fn crz19(a_in: u32, d_in: u32) u32 {
    const V4 = @Vector(4, u64);
    const va: V4 = @splat(a_in);
    const vd: V4 = @splat(d_in);
    const cm: V4 = .{ 0x1948_B0FD, 0x27F4_7357, 0x3F23_7A37, 0x0C78_C921 };
    const csh: V4 = .{ 35, 42, 49, 53 };
    const c81: V4 = @splat(81);

    const qa = (va * cm) >> csh; // [q1, q2, q3, a4]
    const qd = (vd * cm) >> csh; // [p1, p2, p3, d4]

    const a_prev: V4 = .{ a_in, qa[0], qa[1], qa[2] };
    const d_prev: V4 = .{ d_in, qd[0], qd[1], qd[2] };

    const ra = a_prev - qa * c81;
    const rd = d_prev - qd * c81;
    const idx = ra * c81 + rd;

    const r0: u32 = CRZ4[@intCast(idx[0])];
    const r1: u32 = CRZ4[@intCast(idx[1])];
    const r2: u32 = CRZ4[@intCast(idx[2])];
    const r3: u32 = CRZ4[@intCast(idx[3])];
    // Top 3 trits: CRZ4(a4, d4) has trit 3 = CRZ1[0][0] = 1, so subtract 27.
    const r4: u32 = @as(u32, CRZ4[@intCast(qa[3] * 81 + qd[3])]) - 27;

    return (r4 * 43046721 + r0 + 81 * r1) + (6561 * r2 + 531441 * r3);
}

pub noinline fn crz19Cold(a_in: u32, d_in: u32) u32 {
    return crz19(a_in, d_in);
}

/// Reference trit-by-trit crazy oracle for testing.
pub fn crzSlow(a_in: u64, d_in: u64, width: u32) u64 {
    var a = a_in;
    var d = d_in;
    var r: u64 = 0;
    var k: u64 = 1;
    var i: u32 = 0;
    while (i < width) : (i += 1) {
        r += k * CRZ1[@intCast(d % 3)][@intCast(a % 3)];
        a /= 3;
        d /= 3;
        k *= 3;
    }
    return r;
}

/// Right-rotate low 18 trits while preserving the 19th (top) trit.
pub inline fn rot18(x: u32) u32 {
    const top: u32 = if (x >= 2 * THIRD) 2 * THIRD else if (x >= THIRD) THIRD else 0;
    const b = x - top;
    const q: u32 = @truncate((@as(u64, b) * 0xAAAA_AAAB) >> 33);
    const r = b - q * 3;
    return top + q + r * POW17;
}

/// Position phase term: (x + OFFS[third]) mod 94.
pub inline fn phase(x: u32) u32 {
    const k: u32 = if (x >= 2 * THIRD) OFFS[2] else if (x >= THIRD) OFFS[1] else 0;
    const s = (x % 94) + k;
    return if (s >= 94) s - 94 else s;
}

// ---------------------------------------------------------------------------
// G1 Baseline u64 cell encoding
//   bits  0..32  raw value (0 .. END-1)
//   bits 32..48  encryption state (v * 94 + op, for v < 141)
//   bits 56..64  Kind (0 = bad/uninitialized, 1..8 = executable)
// ---------------------------------------------------------------------------

pub const STATE_SHIFT64: u6 = 32;
pub const TRACE_BIT64: u64 = @as(u64, 1) << 52;
pub const CODE_WATCH_BIT64: u64 = @as(u64, 1) << 53;
pub const CORR_BIT64: u64 = @as(u64, 1) << 54;
pub const P2_BIT64: u64 = @as(u64, 1) << 55;
pub const KIND_SHIFT64: u6 = 56;
pub const KIND_ONE64: u64 = @as(u64, 1) << KIND_SHIFT64;

pub inline fn isPeriod2Val(v: u32) bool {
    if (v >= XLAT_N) return false;
    const e1: u32 = XLAT[v];
    return @as(u32, XLAT[e1]) == v;
}

pub inline fn makeCell64(v: u32, op: u32) u64 {
    if (v >= XLAT_N) {
        return @as(u64, v);
    }
    const state: u64 = @as(u64, v * 94 + op);
    const k: u64 = @intFromEnum(kindOf(op));
    const p2: u64 = if (isPeriod2Val(v)) P2_BIT64 else 0;
    return @as(u64, v) | (state << STATE_SHIFT64) | p2 | (k << KIND_SHIFT64);
}

pub inline fn packPh64(ph: u32, v: u32) u64 {
    return makeCell64(v, (ph + v % 94) % 94);
}

pub inline fn pack64(x: u32, v: u32) u64 {
    if (v >= XLAT_N) return @as(u64, v);
    return pack64Cold(x, v);
}

pub noinline fn pack64Cold(x: u32, v: u32) u64 {
    return PACK_TAB_64[@as(usize, phase(x)) * 256 + @as(usize, v)];
}

pub inline fn kind64(cell: u64) Kind {
    return @enumFromInt(@as(u8, @truncate(cell >> KIND_SHIFT64)));
}

pub inline fn kindRaw64(cell: u64) u8 {
    return @truncate(cell >> KIND_SHIFT64);
}

pub inline fn encrypt64(cell: u64) u64 {
    const state: usize = @intCast((cell >> STATE_SHIFT64) & 0xffff);
    return NEXT64[state];
}

pub fn isAlwaysNop64(cell_in: u64) bool {
    if (cell_in < KIND_ONE64) return false;
    var cell = cell_in;
    var steps: usize = 0;
    while (steps < 72) : (steps += 1) {
        if (kind64(cell) != .nop) return false;
        const v: u32 = @truncate(cell);
        if (v >= 33 and v <= 126) {
            const clen = CYCLE_LEN[v];
            var i: usize = 1;
            var cur = encrypt64(cell);
            while (i < clen) : (i += 1) {
                if (kind64(cur) != .nop) return false;
                cur = encrypt64(cur);
            }
            return true;
        }
        cell = encrypt64(cell);
    }
    return false;
}

pub fn encryptN64(cell_in: u64, n_in: u64) u64 {
    var cell = cell_in;
    var n = n_in;
    if (n == 0) return cell;
    var v: u32 = @truncate(cell);
    while (n > 0 and (v < 33 or v > 126)) {
        cell = encrypt64(cell);
        v = @truncate(cell);
        n -= 1;
    }
    if (n == 0) return cell;
    var rem: u32 = @intCast(n % @as(u64, CYCLE_LEN[v]));
    while (rem > 0) : (rem -= 1) {
        cell = encrypt64(cell);
    }
    return cell;
}

// ---------------------------------------------------------------------------
// G2 Compacted tagged u32 cell encoding (half memory footprint: 4 B/cell)
//
// Invariant:
//   - Uninitialized cell: 0x0000_0000 (bit31 = 0, value = 0)
//   - Initialized cell with v in 0..=140 (executable/encryptable):
//       bit  31     : 1 (TAG_EXEC)  -> NEVER zero, even when v == 0!
//       bits 27..31 : Kind (1..=8)  -> (cell >> 27) is 16 + kind (17..=24)
//       bits 22..27 : 0 (5 free bits)
//       bits 14..22 : v (8 bits, 0..=140)
//       bits  0..14 : state = v * 94 + op (14 bits, max 13,253 < 16,384)
//                     -> encrypt32(cell) is a single `and 0x3fff` + load!
//   - Initialized cell with v in 141..END-1 (raw data, non-executable):
//       bit  31     : 0 (since END - 1 = 0x4546_B3DA < 0x8000_0000)
//       bits  0..31 : v (>= 141, so NEVER zero; (cell >> 27) <= 8 < 16;
//                     signed i32 > 0, so a single `i32 <= 0` test checks both
//                     uninitialized and <=140 executable cells!)
// ---------------------------------------------------------------------------

pub const TAG_EXEC32: u32 = 0x8000_0000;
/// Bit 26 sits immediately below KIND_SHIFT32 (27), so `(cell >> 26) == TK_NOP_P2`
/// tests TAG_EXEC32 + Kind.nop + period-2 in a single shift + compare.
pub const P2_SHIFT32: u5 = 26;
pub const P2_BIT32: u32 = @as(u32, 1) << P2_SHIFT32;
/// Bit 25 marks a live executable NOP+P2 cell as a G5b CorridorBlock entry point.
pub const CORR_BIT32: u32 = @as(u32, 1) << 25;
/// Bit 24 marks a live executable cell watched by an active CorridorBlock.
pub const CODE_WATCH_BIT32: u32 = @as(u32, 1) << 24;
/// Bit 23 marks a live executable cell as a JIT trace entry point.
pub const TRACE_BIT32: u32 = @as(u32, 1) << 23;
/// Bit 22 marks a live executable cell watched by an active JIT trace (data-write watch only).
pub const JIT_WATCH_BIT32: u32 = @as(u32, 1) << 22;
/// JIT metadata bits preserved transparently across interpreter encrypt32() calls.
pub const JIT_META_MASK32: u32 = TRACE_BIT32 | JIT_WATCH_BIT32;
pub const STATE_MASK32: u32 = 0x3FFF;
pub const VAL_SHIFT32: u5 = 14;
pub const KIND_SHIFT32: u5 = 27;

pub const TK_NOP: u32 = 16 + @intFromEnum(Kind.nop); // 17
pub const TK_NOP_P2: u32 = TK_NOP * 2 + 1; // 35 = (cell >> 26) for period-2 NOP
pub const TK_JMP: u32 = 16 + @intFromEnum(Kind.jmp); // 18
pub const TK_MOVD: u32 = 16 + @intFromEnum(Kind.movd); // 19
pub const TK_ROT: u32 = 16 + @intFromEnum(Kind.rot); // 20
pub const TK_CRZ: u32 = 16 + @intFromEnum(Kind.crz); // 21
pub const TK_OUT: u32 = 16 + @intFromEnum(Kind.out); // 22
pub const TK_IN: u32 = 16 + @intFromEnum(Kind.in); // 23
pub const TK_HALT: u32 = 16 + @intFromEnum(Kind.halt); // 24

pub const K64_NOP_P2: u64 = (@as(u64, @intFromEnum(Kind.nop)) << 1) | 1; // 3 = (cell >> 55) for period-2 NOP

pub inline fn makeCell32(v: u32, op: u32) u32 {
    if (v >= XLAT_N) {
        return v;
    }
    const state: u32 = v * 94 + op;
    const k: u32 = @intFromEnum(kindOf(op));
    const p2: u32 = if (isPeriod2Val(v)) P2_BIT32 else 0;
    return TAG_EXEC32 | (k << KIND_SHIFT32) | p2 | (v << VAL_SHIFT32) | state;
}

pub inline fn packPh32(ph: u32, v: u32) u32 {
    return makeCell32(v, (ph + v % 94) % 94);
}

pub inline fn pack32(x: u32, v: u32) u32 {
    if (v >= XLAT_N) return v;
    return pack32Cold(x, v);
}

pub noinline fn pack32Cold(x: u32, v: u32) u32 {
    return PACK_TAB_32[@as(usize, phase(x)) * 256 + @as(usize, v)];
}

pub inline fn isExec32(cell: u32) bool {
    return @as(i32, @bitCast(cell)) < 0;
}

pub inline fn rawValue32(cell: u32) u32 {
    return if (@as(i32, @bitCast(cell)) < 0) ((cell >> VAL_SHIFT32) & 0xFF) else cell;
}

pub inline fn kindTag32(cell: u32) u32 {
    return cell >> KIND_SHIFT32;
}

pub inline fn kind32(cell: u32) Kind {
    if (!isExec32(cell)) return .bad;
    return @enumFromInt(@as(u8, @truncate((cell >> KIND_SHIFT32) & 0xF)));
}

pub inline fn encrypt32(cell: u32) u32 {
    return NEXT32[@as(usize, cell & STATE_MASK32)];
}

pub inline fn encryptKeepJit32(cell: u32) u32 {
    return NEXT32[@as(usize, cell & STATE_MASK32)] | (cell & JIT_META_MASK32);
}

pub fn isAlwaysNop32(cell_in: u32) bool {
    if (!isExec32(cell_in)) return false;
    var cell = cell_in;
    var steps: usize = 0;
    while (steps < 72) : (steps += 1) {
        if (kindTag32(cell) != TK_NOP) return false;
        const v: u32 = rawValue32(cell);
        if (v >= 33 and v <= 126) {
            const clen = CYCLE_LEN[v];
            var i: usize = 1;
            var cur = encrypt32(cell);
            while (i < clen) : (i += 1) {
                if (kindTag32(cur) != TK_NOP) return false;
                cur = encrypt32(cur);
            }
            return true;
        }
        cell = encrypt32(cell);
    }
    return false;
}

pub fn encryptN32(cell_in: u32, n_in: u64) u32 {
    var cell = cell_in;
    var n = n_in;
    if (n == 0) return cell;
    var v: u32 = rawValue32(cell);
    while (n > 0 and (v < 33 or v > 126)) {
        cell = encrypt32(cell);
        v = rawValue32(cell);
        n -= 1;
    }
    if (n == 0) return cell;
    var rem: u32 = @intCast(n % @as(u64, CYCLE_LEN[v]));
    while (rem > 0) : (rem -= 1) {
        cell = encrypt32(cell);
    }
    return cell;
}
