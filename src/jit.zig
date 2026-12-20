//! G8v4 Native x86-64 Live-Memory Trace JIT for Fast20 (u32 cells).
//!
//! Architecture & Soundness Invariants:
//! - Persistent Register Frame Trampoline: pushes callee-saved registers & loads
//!   VM state (`r12=ctx, r13=base, r14=next32, r15d=a, ebx=d, rbp=steps`) ONCE per
//!   trace chain (up to 4096 chained traces per trampoline call!).
//! - Permanent 16-byte Jump Table (`JUMP_TABLE_OFF`) per `EntrySlot`:
//!     * Active & clean: 5-byte `jmp rel32` to the slot's Native Dispatch Stub.
//!     * Dirty / disabled: 12-byte `mov eax, c0; xor edx, edx; jmp jitExit`.
//!     * Direct trace-to-trace native chaining patches `exit_jmp_off` -> `jump_table[target_slot]`,
//!       giving 1-instruction `jmp` chaining across loop iterations & multi-phase state machines
//!       (e.g. `c0=29` 6-phase loop, `c0=581143358`) with ZERO return to Zig and ZERO back-edge lists!
//! - Native Dispatch Stubs (`rebuildEntryStub`):
//!     * 1 variant: jumps straight to variant body (zero stub instructions).
//!     * Multi-variant code-phase polymorphism (e.g. `c0=29`): 1 load + `cmp/je` switch on common `exact_chk`.
//!     * Multi-variant data-branch polymorphism (e.g. `c0=581138xxx`): 1 load + `cmp/je` switch on common `seg0` JMP.
//!     * Fallback: zero-prologue native bail-chaining (`v0 -> v1 -> ... -> exit`) — ZERO C-ABI calls!
//! - Corridor Interoperability (ZERO `conflict` rejections!):
//!     * Mutating a corridor-watched code cell (`CODE_WATCH_BIT32`) is handled natively with a
//!       single 6-byte `or byte ptr [corr_hot + block_id*32 + (gate>>3)], (1 << (gate&7))`!
//! - Fast Native Codegen:
//!     * Inline custom-ABI `crz19Fast` inside `code_arena` (direct `call rel32`, preserves `r8..r15, rbx, rbp`).
//!     * Fast dword-load + register `bt` for `data_watch` (replaces slow microcoded `bt [mem], reg`).
//!     * 1-instruction `xor [base + addr*4], (init ^ final)` for `exact_store` (preserves all meta bits).
//!     * Branchless `xor+or` folding for `ro_jmps`, `exact_chks`, and `dyn_nops`.
//! - ZERO cell deferral, ZERO `exact_mask`, ZERO `onCodeExecEncrypt`, ZERO coarse bounding box.

const std = @import("std");
const builtin = @import("builtin");
const tables = @import("tables.zig");
const corridor_mod = @import("corridor.zig");
const c_lib = @cImport({
    @cInclude("sys/mman.h");
});

pub const SUPPORTED: bool = (builtin.cpu.arch == .x86_64 and builtin.os.tag == .linux);

pub const MAX_TRACES: usize = 2048;
pub const MASK_WORDS: usize = MAX_TRACES / 64;
pub const MAX_STEPS: usize = 120;
pub const MAX_SEGS: usize = 8;
pub const MAX_JMPS: usize = 36;
pub const MAX_DATA_OPS: usize = 12;
pub const MAX_WATCH: usize = 64;
pub const MAX_LIVE_ENC: usize = 64;
pub const MAX_DYN_NOP: usize = 32;
pub const MAX_RO_JMP: usize = 32;
pub const MAX_EXACT_CHK: usize = 32;
pub const MAX_VARIANTS: usize = 64;
pub const CODE_ARENA_BYTES: usize = 8 * 1024 * 1024; // 8 MiB RWX arena (lazy physical pages)

const ENTRY_SIZE: usize = 4096;
const ENTRY_MASK: usize = ENTRY_SIZE - 1;
const CODE_OWNER_SIZE: usize = 32768;
const CODE_OWNER_MASK: usize = CODE_OWNER_SIZE - 1;
const SAMPLE_SIZE: usize = 4096;
const SAMPLE_MASK: usize = SAMPLE_SIZE - 1;
const CHAIN_BUDGET: u32 = 65536;

const JUMP_TABLE_OFF: usize = 4096;
const JUMP_SLOT_BYTES: usize = 16;
const CODE_START_OFF: usize = JUMP_TABLE_OFF + ENTRY_SIZE * JUMP_SLOT_BYTES; // 69,632 bytes

const EMPTY_ID: u16 = 0xFFFF;
const META_MASK: u32 = tables.CORR_BIT32 | tables.CODE_WATCH_BIT32 | tables.TRACE_BIT32 | tables.JIT_WATCH_BIT32;
const STRIP_META_MASK: u32 = ~META_MASK;

const Corridors32 = corridor_mod.CorridorTable(u32);

inline fn hashAddr(addr: u32) u32 {
    return addr *% 2654435761;
}

const StubKind = enum(u8) {
    none = 0,
    single = 1,
    exact_switch = 2,
    jmp_switch = 3,
    chain = 4,
    seg1_jmp_switch = 5,
};

const DirectSlot = extern struct {
    addr: u32 = 0xFFFF_FFFF,
    jt_off: u32 = 0,
};

const EntrySlot = struct {
    addr: u32 = 0xFFFF_FFFF,
    ids: [MAX_VARIANTS]u16 = [_]u16{EMPTY_ID} ** MAX_VARIANTS,
    poly_id: u16 = EMPTY_ID,
    var_count: u8 = 0,
    compile_attempts: u8 = 0,
    disabled: bool = false,
    stub_kind: StubKind = .none,
    dirty: bool = false,
    poly_tried: bool = false,
    diag_last_rej: u8 = 0,
    diag_poly_fail: u8 = 0,
    bails: u64 = 0,
    steps: u64 = 0,
};

const CodeMaskSlot = struct {
    addr: u32 = 0,
    any_watch: [MASK_WORDS]u64 = [_]u64{0} ** MASK_WORDS,
    inspected: bool = false,
    deferred_non_nop: bool = false,

    inline fn isEmpty(self: *const @This()) bool {
        var acc: u64 = 0;
        inline for (0..MASK_WORDS) |w| acc |= self.any_watch[w];
        return acc == 0;
    }
};

const SampleSlot = struct {
    addr: u32 = 0xFFFF_FFFF,
    hits: u16 = 0,
    fails: u16 = 0,
};

const WatchKind = enum(u8) {
    p2_pair = 0,
    always_nop = 1,
    is_exec = 2,
};

const DataOpKind = enum(u8) { rot = 0, crz = 1 };

const DataOp = struct {
    seg: u8,
    off: u8,
    kind: DataOpKind,
};

const JmpCheck = struct {
    seg: u8,
    off: u8,
    small: bool,
    target: u32,
};

const SegJmp = struct {
    off: u8 = 0,
    small: bool = false,
    target: u32 = 0,
};

const ExactCheck = struct {
    addr: u32,
    exp: u32,
};

const LiveEncKind = enum(u8) {
    next_step = 0,
    p2_xor = 1,
    exact_xor = 2,
};

const LiveEnc = struct {
    addr: u32,
    kind: LiveEncKind,
    count: u8,
    val: u32, // xor_mask for p2_xor & exact_xor
    has_corr_owner: bool = false,
    can_defer: bool = false,
    defer_non_nop: bool = false,
    corr_block_id: u16 = 0,
    corr_gate_idx: u8 = 0,
};

const MAX_DEFER_SLOTS: usize = 256;

const DeferEnc = struct {
    addr: u32,
    val: u32, // xor_mask for p2_xor
    count: u8,
    is_p2: bool,
};

const DeferSlot = struct {
    hits: u64 = 0,
    len: u8 = 0,
    encs: [MAX_LIVE_ENC]DeferEnc = undefined,
};

pub const JitCtx = extern struct {
    base: [*]u32, // 0
    next32: [*]const u32, // 8
    data_watch: ?[*]const u8, // 16
    corridors: *anyopaque, // 24
    jit: *anyopaque, // 32
    crz4: [*]const u8, // 40
    fn_pack32: *const anyopaque, // 48
    corr_hot: ?[*]u8, // 56
    fn_data_wr: *const anyopaque, // 64
    a: u32, // 72
    d: u32, // 76
    steps: u64, // 80
    bail_reason: u32, // 88
    exit_c: u32, // 92
    dw_min: u32, // 96
    dw_span: u32, // 100
    direct_tab: [*]const DirectSlot, // 104
    jump_table: [*]const u8, // 112
    fn_corr_step: *const anyopaque, // 120
    corr_code_owner: ?[*]const u8, // 128
    corr_dcache: ?[*]u8, // 136
    corr_entry_tab: ?[*]const u8, // 144
    corr_c_addr: ?[*]const u8, // 152
    corr_prefix_hits: ?[*]u8, // 160
    corr_epoch: ?*const u32, // 168
    diag_mode: u32, // 176
    corr_epoch_val: u32 = 0, // 180
    deferred_dirty_mask: [4]u64 = .{ 0, 0, 0, 0 }, // 184..215
    corr_epoch_shifted: u64 = 0, // 216
};

comptime {
    if (@offsetOf(JitCtx, "base") != 0) @compileError("JitCtx.base");
    if (@offsetOf(JitCtx, "next32") != 8) @compileError("JitCtx.next32");
    if (@offsetOf(JitCtx, "data_watch") != 16) @compileError("JitCtx.data_watch");
    if (@offsetOf(JitCtx, "corridors") != 24) @compileError("JitCtx.corridors");
    if (@offsetOf(JitCtx, "jit") != 32) @compileError("JitCtx.jit");
    if (@offsetOf(JitCtx, "crz4") != 40) @compileError("JitCtx.crz4");
    if (@offsetOf(JitCtx, "fn_pack32") != 48) @compileError("JitCtx.fn_pack32");
    if (@offsetOf(JitCtx, "corr_hot") != 56) @compileError("JitCtx.corr_hot");
    if (@offsetOf(JitCtx, "fn_data_wr") != 64) @compileError("JitCtx.fn_data_wr");
    if (@offsetOf(JitCtx, "a") != 72) @compileError("JitCtx.a");
    if (@offsetOf(JitCtx, "d") != 76) @compileError("JitCtx.d");
    if (@offsetOf(JitCtx, "steps") != 80) @compileError("JitCtx.steps");
    if (@offsetOf(JitCtx, "bail_reason") != 88) @compileError("JitCtx.bail_reason");
    if (@offsetOf(JitCtx, "exit_c") != 92) @compileError("JitCtx.exit_c");
    if (@offsetOf(JitCtx, "dw_min") != 96) @compileError("JitCtx.dw_min");
    if (@offsetOf(JitCtx, "dw_span") != 100) @compileError("JitCtx.dw_span");
    if (@offsetOf(JitCtx, "direct_tab") != 104) @compileError("JitCtx.direct_tab");
    if (@offsetOf(JitCtx, "jump_table") != 112) @compileError("JitCtx.jump_table");
    if (@offsetOf(JitCtx, "fn_corr_step") != 120) @compileError("JitCtx.fn_corr_step");
    if (@offsetOf(JitCtx, "corr_code_owner") != 128) @compileError("JitCtx.corr_code_owner");
    if (@offsetOf(JitCtx, "corr_dcache") != 136) @compileError("JitCtx.corr_dcache");
    if (@offsetOf(JitCtx, "corr_entry_tab") != 144) @compileError("JitCtx.corr_entry_tab");
    if (@offsetOf(JitCtx, "corr_c_addr") != 152) @compileError("JitCtx.corr_c_addr");
    if (@offsetOf(JitCtx, "corr_prefix_hits") != 160) @compileError("JitCtx.corr_prefix_hits");
    if (@offsetOf(JitCtx, "corr_epoch") != 168) @compileError("JitCtx.corr_epoch");
    if (@offsetOf(JitCtx, "diag_mode") != 176) @compileError("JitCtx.diag_mode");
    if (@offsetOf(JitCtx, "corr_epoch_val") != 180) @compileError("JitCtx.corr_epoch_val");
    if (@offsetOf(JitCtx, "deferred_dirty_mask") != 184) @compileError("JitCtx.deferred_dirty_mask");
    if (@offsetOf(JitCtx, "corr_epoch_shifted") != 216) @compileError("JitCtx.corr_epoch_shifted");
}

const TrampolineFn = *const fn (*JitCtx, *const anyopaque) callconv(.c) u32;

pub const TraceRes = struct {
    a: u32,
    c: u32,
    d: u32,
    delta_steps: u64,
    ran: bool,
    bailed: bool = false,
};

fn pack32C(addr: u32, v: u32) callconv(.c) u32 {
    return tables.pack32Cold(addr, v);
}

fn dataWriteHookC(ctx: *JitCtx) callconv(.c) void {
    const corr: *Corridors32 = @ptrCast(@alignCast(ctx.corridors));
    corr.onDataPageWrite();
    ctx.corr_epoch_val = corr.data_epoch;
    ctx.corr_epoch_shifted = @as(u64, corr.data_epoch) << 43;
    ctx.dw_min = corr.data_watch_min;
    ctx.dw_span = corr.dataWatchSpan();
}

inline fn rdtscJit() u64 {
    if (comptime builtin.cpu.arch == .x86_64) {
        var lo: u32 = undefined;
        var hi: u32 = undefined;
        asm volatile ("rdtsc"
            : [lo] "={eax}" (lo),
              [hi] "={edx}" (hi),
        );
        return (@as(u64, hi) << 32) | lo;
    }
    return 0;
}

/// Native JIT -> Corridor step bridge (preserves all callee-saved VM state regs rbx/rbp/r12..r15).
fn corrStepFromJitC(ctx: *JitCtx, corr_c: u32) callconv(.c) u32 {
    const corr: *Corridors32 = @ptrCast(@alignCast(ctx.corridors));
    const jit_self: *JitTable = @ptrCast(@alignCast(ctx.jit));
    const tc0: u64 = if (jit_self.diag_enabled) rdtscJit() else 0;
    defer if (jit_self.diag_enabled) {
        jit_self.diag_tsc_corr_from_jit += rdtscJit() - tc0;
    };
    if (jit_self.diag_enabled) jit_self.stat_corr_calls += 1;
    jit_self.flushDeferred(ctx.base);
    if (corr_c >= tables.END or ctx.d >= tables.END) {
        if (jit_self.diag_enabled) jit_self.stat_corr_fails += 1;
        return 0xFFFF_FFFF;
    }
    const cell = ctx.base[corr_c];
    if (tables.kindTag32(cell) != tables.TK_NOP or (cell & tables.CORR_BIT32) == 0) {
        if (jit_self.diag_enabled) jit_self.stat_corr_fails += 1;
        return 0xFFFF_FFFF;
    }
    const cres = corr.execChainFast(ctx.base, corr_c, ctx.d);
    if (!cres.ran) {
        if (jit_self.diag_enabled) jit_self.stat_corr_fails += 1;
        return 0xFFFF_FFFF;
    }
    ctx.d = cres.d;
    ctx.steps += cres.delta_steps;
    if (jit_self.diag_enabled) jit_self.stat_corr_steps_from_jit += cres.delta_steps;
    ctx.dw_min = corr.data_watch_min;
    ctx.dw_span = corr.dataWatchSpan();
    ctx.corr_epoch_val = corr.data_epoch;
    ctx.corr_epoch_shifted = @as(u64, corr.data_epoch) << 43;
    return cres.c;
}

// ---------------------------------------------------------------------------
// Minimal, crystal-clear x86-64 machine code emitter
// ---------------------------------------------------------------------------
const X64Asm = struct {
    buf: [*]u8,
    pos: usize,
    cap: usize,
    overflow: bool = false,

    const RAX: u8 = 0;
    const RCX: u8 = 1;
    const RDX: u8 = 2;
    const RBX: u8 = 3;
    const RSP: u8 = 4;
    const RBP: u8 = 5;
    const RSI: u8 = 6;
    const RDI: u8 = 7;
    const R8: u8 = 8;
    const R9: u8 = 9;
    const R10: u8 = 10;
    const R11: u8 = 11;
    const R12: u8 = 12;
    const R13: u8 = 13;
    const R14: u8 = 14;
    const R15: u8 = 15;

    fn emit1(self: *X64Asm, b: u8) void {
        if (self.pos + 1 > self.cap) {
            self.overflow = true;
            return;
        }
        self.buf[self.pos] = b;
        self.pos += 1;
    }

    fn emit2(self: *X64Asm, b0: u8, b1: u8) void {
        self.emit1(b0);
        self.emit1(b1);
    }

    fn emit3(self: *X64Asm, b0: u8, b1: u8, b2: u8) void {
        self.emit1(b0);
        self.emit1(b1);
        self.emit1(b2);
    }

    fn emitU32(self: *X64Asm, v: u32) void {
        if (self.pos + 4 > self.cap) {
            self.overflow = true;
            return;
        }
        std.mem.writeInt(u32, self.buf[self.pos..][0..4], v, .little);
        self.pos += 4;
    }

    fn emitI32(self: *X64Asm, v: i32) void {
        self.emitU32(@bitCast(v));
    }

    fn emitU64(self: *X64Asm, v: u64) void {
        if (self.pos + 8 > self.cap) {
            self.overflow = true;
            return;
        }
        std.mem.writeInt(u64, self.buf[self.pos..][0..8], v, .little);
        self.pos += 8;
    }

    fn emitRex(self: *X64Asm, w: bool, r: u8, x: u8, b: u8) void {
        var rex: u8 = 0x40;
        if (w) rex |= 0x08;
        if ((r & 8) != 0) rex |= 0x04;
        if ((x & 8) != 0) rex |= 0x02;
        if ((b & 8) != 0) rex |= 0x01;
        if (rex != 0x40) self.emit1(rex);
    }

    fn pushReg(self: *X64Asm, r: u8) void {
        if ((r & 8) != 0) self.emit1(0x41);
        self.emit1(0x50 + (r & 7));
    }

    fn popReg(self: *X64Asm, r: u8) void {
        if ((r & 8) != 0) self.emit1(0x41);
        self.emit1(0x58 + (r & 7));
    }

    fn ret(self: *X64Asm) void {
        self.emit1(0xC3);
    }

    fn jmpReg64(self: *X64Asm, r: u8) void {
        self.emitRex(false, 0, 0, r);
        self.emit2(0xFF, 0xE0 | (r & 7));
    }

    fn movRR64(self: *X64Asm, dst: u8, src: u8) void {
        self.emitRex(true, src, 0, dst);
        self.emit1(0x89);
        self.emit1(0xC0 | ((src & 7) << 3) | (dst & 7));
    }

    fn movRR32(self: *X64Asm, dst: u8, src: u8) void {
        self.emitRex(false, src, 0, dst);
        self.emit1(0x89);
        self.emit1(0xC0 | ((src & 7) << 3) | (dst & 7));
    }

    fn movRI32(self: *X64Asm, dst: u8, imm: u32) void {
        self.emitRex(false, 0, 0, dst);
        self.emit1(0xB8 + (dst & 7));
        self.emitU32(imm);
    }

    fn movRI64(self: *X64Asm, dst: u8, imm: u64) void {
        self.emitRex(true, 0, 0, dst);
        self.emit1(0xB8 + (dst & 7));
        self.emitU64(imm);
    }

    fn xorRR32(self: *X64Asm, dst: u8, src: u8) void {
        self.emitRex(false, src, 0, dst);
        self.emit1(0x31);
        self.emit1(0xC0 | ((src & 7) << 3) | (dst & 7));
    }

    fn xorRI32(self: *X64Asm, dst: u8, imm: u32) void {
        self.emitRex(false, 0, 0, dst);
        self.emit1(0x81);
        self.emit1(0xF0 | (dst & 7));
        self.emitU32(imm);
    }

    fn orRR32(self: *X64Asm, dst: u8, src: u8) void {
        self.emitRex(false, src, 0, dst);
        self.emit1(0x09);
        self.emit1(0xC0 | ((src & 7) << 3) | (dst & 7));
    }

    fn orRI32(self: *X64Asm, dst: u8, imm: u32) void {
        self.emitRex(false, 0, 0, dst);
        self.emit1(0x81);
        self.emit1(0xC8 | (dst & 7));
        self.emitU32(imm);
    }

    fn orRR64(self: *X64Asm, dst: u8, src: u8) void {
        self.emitRex(true, src, 0, dst);
        self.emit1(0x09);
        self.emit1(0xC0 | ((src & 7) << 3) | (dst & 7));
    }

    fn andRR64(self: *X64Asm, dst: u8, src: u8) void {
        self.emitRex(true, src, 0, dst);
        self.emit1(0x21);
        self.emit1(0xC0 | ((src & 7) << 3) | (dst & 7));
    }

    fn shlRI64(self: *X64Asm, dst: u8, imm: u8) void {
        self.emitRex(true, 0, 0, dst);
        self.emit1(0xC1);
        self.emit1(0xE0 | (dst & 7));
        self.emit1(imm);
    }

    fn cmpRR64(self: *X64Asm, lhs: u8, rhs: u8) void {
        self.emitRex(true, rhs, 0, lhs);
        self.emit1(0x39);
        self.emit1(0xC0 | ((rhs & 7) << 3) | (lhs & 7));
    }

    // bsf dst64, src64 (REX.W 0F BC /r)
    fn bsfRR64(self: *X64Asm, dst: u8, src: u8) void {
        self.emitRex(true, dst, 0, src);
        self.emit2(0x0F, 0xBC);
        self.emit1(0xC0 | ((dst & 7) << 3) | (src & 7));
    }

    // btr dst64, bit_reg64 (REX.W 0F B3 /r)
    fn btrRR64(self: *X64Asm, dst: u8, bit_reg: u8) void {
        self.emitRex(true, bit_reg, 0, dst);
        self.emit2(0x0F, 0xB3);
        self.emit1(0xC0 | ((bit_reg & 7) << 3) | (dst & 7));
    }

    fn addRI64_8(self: *X64Asm, dst: u8, imm: i8) void {
        self.emitRex(true, 0, 0, dst);
        self.emit1(0x83);
        self.emit1(0xC0 | (dst & 7));
        self.emit1(@bitCast(imm));
    }

    fn subRI64_8(self: *X64Asm, dst: u8, imm: i8) void {
        self.emitRex(true, 0, 0, dst);
        self.emit1(0x83);
        self.emit1(0xE8 | (dst & 7));
        self.emit1(@bitCast(imm));
    }

    fn addRI32(self: *X64Asm, dst: u8, imm: u32) void {
        self.emitRex(false, 0, 0, dst);
        self.emit1(0x81);
        self.emit1(0xC0 | (dst & 7));
        self.emitU32(imm);
    }

    fn subRI32(self: *X64Asm, dst: u8, imm: u32) void {
        self.emitRex(false, 0, 0, dst);
        self.emit1(0x81);
        self.emit1(0xE8 | (dst & 7));
        self.emitU32(imm);
    }

    fn andRI32(self: *X64Asm, dst: u8, imm: u32) void {
        self.emitRex(false, 0, 0, dst);
        self.emit1(0x81);
        self.emit1(0xE0 | (dst & 7));
        self.emitU32(imm);
    }

    fn testRI32(self: *X64Asm, dst: u8, imm: u32) void {
        self.emitRex(false, 0, 0, dst);
        self.emit1(0xF7);
        self.emit1(0xC0 | (dst & 7));
        self.emitU32(imm);
    }

    fn shrRI32(self: *X64Asm, dst: u8, imm: u8) void {
        self.emitRex(false, 0, 0, dst);
        self.emit1(0xC1);
        self.emit1(0xE8 | (dst & 7));
        self.emit1(imm);
    }

    fn shrRI64(self: *X64Asm, dst: u8, imm: u8) void {
        self.emitRex(true, 0, 0, dst);
        self.emit1(0xC1);
        self.emit1(0xE8 | (dst & 7));
        self.emit1(imm);
    }

    fn shlRI32(self: *X64Asm, dst: u8, imm: u8) void {
        self.emitRex(false, 0, 0, dst);
        self.emit1(0xC1);
        self.emit1(0xE0 | (dst & 7));
        self.emit1(imm);
    }

    fn shlRCl64(self: *X64Asm, dst: u8) void {
        self.emitRex(true, 0, 0, dst);
        self.emit1(0xD3);
        self.emit1(0xE0 | (dst & 7));
    }

    fn cmpRI32(self: *X64Asm, dst: u8, imm: u32) void {
        self.emitRex(false, 0, 0, dst);
        self.emit1(0x81);
        self.emit1(0xF8 | (dst & 7));
        self.emitU32(imm);
    }

    fn cmpRR32(self: *X64Asm, lhs: u8, rhs: u8) void {
        self.emitRex(false, rhs, 0, lhs);
        self.emit1(0x39);
        self.emit1(0xC0 | ((rhs & 7) << 3) | (lhs & 7));
    }

    fn testRR32(self: *X64Asm, a: u8, b: u8) void {
        self.emitRex(false, b, 0, a);
        self.emit1(0x85);
        self.emit1(0xC0 | ((b & 7) << 3) | (a & 7));
    }

    fn testRR64(self: *X64Asm, a: u8, b: u8) void {
        self.emitRex(true, b, 0, a);
        self.emit1(0x85);
        self.emit1(0xC0 | ((b & 7) << 3) | (a & 7));
    }

    // bt r/m32, r32 (0F A3 /r): tests bit (bit_reg & 31) of val_reg -> CF
    fn btRR32(self: *X64Asm, val_reg: u8, bit_reg: u8) void {
        self.emitRex(false, bit_reg, 0, val_reg);
        self.emit2(0x0F, 0xA3);
        self.emit1(0xC0 | ((bit_reg & 7) << 3) | (val_reg & 7));
    }

    // cmovae dst32, src32 (0F 43 /r): moves src into dst if CF == 0 (unsigned >=)
    fn cmovaeRR32(self: *X64Asm, dst: u8, src: u8) void {
        self.emitRex(false, dst, 0, src);
        self.emit2(0x0F, 0x43);
        self.emit1(0xC0 | ((dst & 7) << 3) | (src & 7));
    }

    // dec r32 (FF /1)
    fn decR32(self: *X64Asm, dst: u8) void {
        self.emitRex(false, 0, 0, dst);
        self.emit2(0xFF, 0xC8 | (dst & 7));
    }

    fn imulRRI32(self: *X64Asm, dst: u8, src: u8, imm: i32) void {
        self.emitRex(false, dst, 0, src);
        self.emit1(0x69);
        self.emit1(0xC0 | ((dst & 7) << 3) | (src & 7));
        self.emitI32(imm);
    }

    fn imulRR64(self: *X64Asm, dst: u8, src: u8) void {
        self.emitRex(true, dst, 0, src);
        self.emit2(0x0F, 0xAF);
        self.emit1(0xC0 | ((dst & 7) << 3) | (src & 7));
    }

    fn addRR32(self: *X64Asm, dst: u8, src: u8) void {
        self.emitRex(false, src, 0, dst);
        self.emit1(0x01);
        self.emit1(0xC0 | ((src & 7) << 3) | (dst & 7));
    }

    fn addRR64(self: *X64Asm, dst: u8, src: u8) void {
        self.emitRex(true, src, 0, dst);
        self.emit1(0x01);
        self.emit1(0xC0 | ((src & 7) << 3) | (dst & 7));
    }

    fn subRR32(self: *X64Asm, dst: u8, src: u8) void {
        self.emitRex(false, src, 0, dst);
        self.emit1(0x29);
        self.emit1(0xC0 | ((src & 7) << 3) | (dst & 7));
    }

    fn emitMemDisp(self: *X64Asm, reg_field: u8, base: u8, disp: i32) void {
        const b3 = base & 7;
        const r3 = (reg_field & 7) << 3;
        if (disp == 0 and b3 != 5) {
            self.emit1(0x00 | r3 | b3);
            if (b3 == 4) self.emit1(0x24);
        } else if (disp >= -128 and disp <= 127) {
            self.emit1(0x40 | r3 | b3);
            if (b3 == 4) self.emit1(0x24);
            self.emit1(@bitCast(@as(i8, @intCast(disp))));
        } else {
            self.emit1(0x80 | r3 | b3);
            if (b3 == 4) self.emit1(0x24);
            self.emitI32(disp);
        }
    }

    fn emitMemSIB(self: *X64Asm, reg_field: u8, base: u8, index: u8, scale: u2, disp: i32) void {
        const b3 = base & 7;
        const x3 = index & 7;
        const r3 = (reg_field & 7) << 3;
        const sib: u8 = (@as(u8, scale) << 6) | (x3 << 3) | b3;
        if (disp == 0 and b3 != 5) {
            self.emit1(0x00 | r3 | 0x04);
            self.emit1(sib);
        } else if (disp >= -128 and disp <= 127) {
            self.emit1(0x40 | r3 | 0x04);
            self.emit1(sib);
            self.emit1(@bitCast(@as(i8, @intCast(disp))));
        } else {
            self.emit1(0x80 | r3 | 0x04);
            self.emit1(sib);
            self.emitI32(disp);
        }
    }

    fn load64(self: *X64Asm, dst: u8, base: u8, disp: i32) void {
        self.emitRex(true, dst, 0, base);
        self.emit1(0x8B);
        self.emitMemDisp(dst, base, disp);
    }

    fn store64(self: *X64Asm, base: u8, disp: i32, src: u8) void {
        self.emitRex(true, src, 0, base);
        self.emit1(0x89);
        self.emitMemDisp(src, base, disp);
    }

    fn load32(self: *X64Asm, dst: u8, base: u8, disp: i32) void {
        self.emitRex(false, dst, 0, base);
        self.emit1(0x8B);
        self.emitMemDisp(dst, base, disp);
    }

    fn store32(self: *X64Asm, base: u8, disp: i32, src: u8) void {
        self.emitRex(false, src, 0, base);
        self.emit1(0x89);
        self.emitMemDisp(src, base, disp);
    }

    fn load32Idx4(self: *X64Asm, dst: u8, base: u8, idx: u8, disp: i32) void {
        self.emitRex(false, dst, idx, base);
        self.emit1(0x8B);
        self.emitMemSIB(dst, base, idx, 2, disp);
    }

    fn load32Idx8(self: *X64Asm, dst: u8, base: u8, idx: u8, disp: i32) void {
        self.emitRex(false, dst, idx, base);
        self.emit1(0x8B);
        self.emitMemSIB(dst, base, idx, 3, disp);
    }

    fn load64Idx8(self: *X64Asm, dst: u8, base: u8, idx: u8, disp: i32) void {
        self.emitRex(true, dst, idx, base);
        self.emit1(0x8B);
        self.emitMemSIB(dst, base, idx, 3, disp);
    }

    fn load64Idx4(self: *X64Asm, dst: u8, base: u8, idx: u8, disp: i32) void {
        self.emitRex(true, dst, idx, base);
        self.emit1(0x8B);
        self.emitMemSIB(dst, base, idx, 2, disp);
    }

    // add dst64, qword ptr [base + disp] (REX.W 03 /r)
    fn addReg64Mem64Disp(self: *X64Asm, dst: u8, base: u8, disp: i32) void {
        self.emitRex(true, dst, 0, base);
        self.emit1(0x03);
        self.emitMemDisp(dst, base, disp);
    }

    // or dst64, qword ptr [base + disp] (0B /r)
    fn orReg64Mem64Disp(self: *X64Asm, dst: u8, base: u8, disp: i32) void {
        self.emitRex(true, dst, 0, base);
        self.emit1(0x0B);
        self.emitMemDisp(dst, base, disp);
    }

    // lea dst32, [src + src*2] (1-cycle multiply by 3; avoids 3-cycle imul!)
    fn leaMul3(self: *X64Asm, dst: u8, src: u8) void {
        self.emitRex(false, dst, src, src);
        self.emit1(0x8D);
        if ((src & 7) == 5) {
            self.emit1(0x44 | ((dst & 7) << 3));
            self.emit1(0x40 | ((src & 7) << 3) | (src & 7));
            self.emit1(0);
        } else {
            self.emit1(0x04 | ((dst & 7) << 3));
            self.emit1(0x40 | ((src & 7) << 3) | (src & 7));
        }
    }

    // movzx dst32, word ptr [base + disp] (0F B7 /r)
    fn movzxWordDisp(self: *X64Asm, dst: u8, base: u8, disp: i32) void {
        self.emitRex(false, dst, 0, base);
        self.emit2(0x0F, 0xB7);
        self.emitMemDisp(dst, base, disp);
    }

    // movzx dst32, byte ptr [base + disp] (0F B6 /r)
    fn movzxByteDisp(self: *X64Asm, dst: u8, base: u8, disp: i32) void {
        self.emitRex(false, dst, 0, base);
        self.emit2(0x0F, 0xB6);
        self.emitMemDisp(dst, base, disp);
    }

    // mov byte ptr [base + disp], imm8 (C6 /0 ib)
    fn storeByteDispImm(self: *X64Asm, base: u8, disp: i32, imm: u8) void {
        self.emitRex(false, 0, 0, base);
        self.emit1(0xC6);
        self.emitMemDisp(0, base, disp);
        self.emit1(imm);
    }

    // mov word ptr [base + disp], src16 (66 [REX] 89 /r)
    fn storeWordDispReg(self: *X64Asm, base: u8, disp: i32, src: u8) void {
        self.emit1(0x66);
        self.emitRex(false, src, 0, base);
        self.emit1(0x89);
        self.emitMemDisp(src, base, disp);
    }

    // cmp byte ptr [base + disp], imm8 (80 /7 ib)
    fn cmpMemByteDispImm(self: *X64Asm, base: u8, disp: i32, imm: u8) void {
        self.emitRex(false, 0, 0, base);
        self.emit1(0x80);
        self.emitMemDisp(7, base, disp);
        self.emit1(imm);
    }

    // cmp dword ptr [base + disp], imm32 (81 /7 id)
    fn cmpMem32DispImm(self: *X64Asm, base: u8, disp: i32, imm: u32) void {
        self.emitRex(false, 0, 0, base);
        self.emit1(0x81);
        self.emitMemDisp(7, base, disp);
        self.emitU32(imm);
    }

    // cmp dword ptr [base + disp], reg32 (39 /r)
    fn cmpMem32DispReg(self: *X64Asm, base: u8, disp: i32, reg: u8) void {
        self.emitRex(false, reg, 0, base);
        self.emit1(0x39);
        self.emitMemDisp(reg, base, disp);
    }

    // cmp qword ptr [base + disp], reg64 (REX.W 39 /r)
    fn cmpMem64DispReg(self: *X64Asm, base: u8, disp: i32, reg: u8) void {
        self.emitRex(true, reg, 0, base);
        self.emit1(0x39);
        self.emitMemDisp(reg, base, disp);
    }

    // add qword ptr [base + disp], imm8 (REX.W 83 /0 ib)
    fn addMem64DispImm8(self: *X64Asm, base: u8, disp: i32, imm: i8) void {
        self.emitRex(true, 0, 0, base);
        self.emit1(0x83);
        self.emitMemDisp(0, base, disp);
        self.emit1(@bitCast(imm));
    }

    // add qword ptr [base + idx*8], imm8 (REX.W 83 /0 SIB ib)
    fn addMem64Idx8Imm8(self: *X64Asm, base: u8, idx: u8, imm: i8) void {
        self.emitRex(true, 0, idx, base);
        self.emit1(0x83);
        self.emitMemSIB(0, base, idx, 3, 0);
        self.emit1(@bitCast(imm));
    }

    // btr qword ptr [base + disp], bit_reg64 (REX.W 0F B3 /r)
    fn btrMem64DispReg(self: *X64Asm, base: u8, disp: i32, bit_reg: u8) void {
        self.emitRex(true, bit_reg, 0, base);
        self.emit2(0x0F, 0xB3);
        self.emitMemDisp(bit_reg, base, disp);
    }

    // or qword ptr [base + idx*1], src64 (REX.W 0x09 /r)
    fn orMem64Idx1Reg(self: *X64Asm, base: u8, idx: u8, src: u8) void {
        self.emitRex(true, src, idx, base);
        self.emit1(0x09);
        self.emitMemSIB(src, base, idx, 0, 0);
    }

    // cmp dword ptr [base + idx*8 + disp], reg32 (0x39 /r)
    fn cmpMem32Idx8Reg(self: *X64Asm, base: u8, idx: u8, disp: i32, reg: u8) void {
        self.emitRex(false, reg, idx, base);
        self.emit1(0x39);
        self.emitMemSIB(reg, base, idx, 3, disp);
    }

    fn store32Idx4(self: *X64Asm, base: u8, idx: u8, disp: i32, src: u8) void {
        self.emitRex(false, src, idx, base);
        self.emit1(0x89);
        self.emitMemSIB(src, base, idx, 2, disp);
    }

    // movzx dst32, byte ptr [base + idx*1]
    fn movzxByteIdx1(self: *X64Asm, dst: u8, base: u8, idx: u8) void {
        self.emitRex(false, dst, idx, base);
        self.emit2(0x0F, 0xB6);
        self.emitMemSIB(dst, base, idx, 0, 0);
    }

    // or byte ptr [base + disp], imm8 (0x80 /1 ib)
    fn orMem8Imm(self: *X64Asm, base: u8, disp: i32, imm: u8) void {
        self.emitRex(false, 0, 0, base);
        self.emit1(0x80);
        self.emitMemDisp(1, base, disp);
        self.emit1(imm);
    }

    fn cmpMem32Idx4Imm(self: *X64Asm, base: u8, idx: u8, disp: i32, imm: u32) void {
        self.emitRex(false, 0, idx, base);
        self.emit1(0x81);
        self.emitMemSIB(7, base, idx, 2, disp);
        self.emitU32(imm);
    }

    // xor dword ptr [base + idx*4 + disp], imm32 (0x81 /6)
    fn xorMem32Idx4Imm(self: *X64Asm, base: u8, idx: u8, disp: i32, imm: u32) void {
        self.emitRex(false, 0, idx, base);
        self.emit1(0x81);
        self.emitMemSIB(6, base, idx, 2, disp);
        self.emitU32(imm);
    }

    // inc qword ptr [base] (0x48 0xFF /0)
    fn incMem64(self: *X64Asm, base: u8) void {
        self.emitRex(true, 0, 0, base);
        self.emit1(0xFF);
        self.emitMemDisp(0, base, 0);
    }

    // add qword ptr [base], imm32 (0x48 0x81 /0 id)
    fn addMem64Imm32(self: *X64Asm, base: u8, imm: u32) void {
        self.emitRex(true, 0, 0, base);
        self.emit1(0x81);
        self.emitMemDisp(0, base, 0);
        self.emitU32(imm);
    }

    fn callMem64(self: *X64Asm, base: u8, disp: i32) void {
        self.emitRex(false, 0, 0, base);
        self.emit1(0xFF);
        self.emitMemDisp(2, base, disp);
    }

    fn decMem32(self: *X64Asm, base: u8, disp: i32) void {
        self.emitRex(false, 0, 0, base);
        self.emit1(0xFF);
        self.emitMemDisp(1, base, disp);
    }

    fn callRel32(self: *X64Asm) usize {
        self.emit1(0xE8);
        const patch = self.pos;
        self.emitI32(0);
        return patch;
    }

    fn jmpRel32(self: *X64Asm) usize {
        self.emit1(0xE9);
        const patch = self.pos;
        self.emitI32(0);
        return patch;
    }

    fn jccRel32(self: *X64Asm, cc: u8) usize {
        self.emit2(0x0F, 0x80 | cc);
        const patch = self.pos;
        self.emitI32(0);
        return patch;
    }

    const CC_C: u8 = 0x2;
    const CC_AE: u8 = 0x3;
    const CC_E: u8 = 0x4;
    const CC_NE: u8 = 0x5;
    const CC_A: u8 = 0x7;
    const CC_NS: u8 = 0x9;

    fn patchRel32(self: *X64Asm, patch_pos: usize, target_pos: usize) void {
        if (self.overflow) return;
        const rel: i64 = @as(i64, @intCast(target_pos)) - @as(i64, @intCast(patch_pos + 4));
        std.mem.writeInt(i32, self.buf[patch_pos..][0..4], @intCast(rel), .little);
    }

    fn emitJmpBack(self: *X64Asm, cc_opt: ?u8, target_pos: usize) void {
        const p = if (cc_opt) |cc| self.jccRel32(cc) else self.jmpRel32();
        self.patchRel32(p, target_pos);
    }

    // --- 128-bit VEX/AVX emitters (xmm0..xmm7, gpr0..gpr7) ---
    // vmovd xmm_dst, gpr32 (C5 F9 6E /r)
    fn vmovdXmmGpr32(self: *X64Asm, dst: u8, gpr: u8) void {
        self.emit3(0xC5, 0xF9, 0x6E);
        self.emit1(0xC0 | ((dst & 7) << 3) | (gpr & 7));
    }

    // vmovd gpr32, xmm_src (C5 F9 7E /r)
    fn vmovdGpr32Xmm(self: *X64Asm, gpr: u8, src: u8) void {
        self.emit3(0xC5, 0xF9, 0x7E);
        self.emit1(0xC0 | ((src & 7) << 3) | (gpr & 7));
    }

    // vpinsrd xmm_dst, xmm_src, gpr32, imm8 (C4 E3 [~src]1 22 /r ib)
    fn vpinsrdXmmGpr32(self: *X64Asm, dst: u8, src: u8, gpr: u8, imm8: u8) void {
        self.emit3(0xC4, 0xE3, ((~src & 0xF) << 3) | 0x01);
        self.emit2(0x22, 0xC0 | ((dst & 7) << 3) | (gpr & 7));
        self.emit1(imm8);
    }

    // vmovdqa xmm_dst, [rip + disp32] (C5 F9 6F mod=00,reg=dst,rm=5 disp32)
    fn vmovdqaXmmRip(self: *X64Asm, dst: u8, target_pos: usize) void {
        self.emit3(0xC5, 0xF9, 0x6F);
        self.emit1(((dst & 7) << 3) | 5);
        const rel: i64 = @as(i64, @intCast(target_pos)) - @as(i64, @intCast(self.pos + 4));
        self.emitI32(@intCast(rel));
    }

    // vpmuludq xmm_dst, xmm_src1, xmm_src2 (C5 [~src1]1 F4 /r)
    fn vpmuludqXmm(self: *X64Asm, dst: u8, src1: u8, src2: u8) void {
        self.emit3(0xC5, 0x81 | ((~src1 & 0xF) << 3), 0xF4);
        self.emit1(0xC0 | ((dst & 7) << 3) | (src2 & 7));
    }

    // vpmuludq xmm_dst, xmm_src1, [rip + disp32]
    fn vpmuludqXmmRip(self: *X64Asm, dst: u8, src1: u8, target_pos: usize) void {
        self.emit3(0xC5, 0x81 | ((~src1 & 0xF) << 3), 0xF4);
        self.emit1(((dst & 7) << 3) | 5);
        const rel: i64 = @as(i64, @intCast(target_pos)) - @as(i64, @intCast(self.pos + 4));
        self.emitI32(@intCast(rel));
    }

    // vpsrlq xmm_dst, xmm_src, imm8 (C5 [~dst]1 73 /2 ib)
    fn vpsrlqXmmImm(self: *X64Asm, dst: u8, src: u8, imm8: u8) void {
        self.emit3(0xC5, 0x81 | ((~dst & 0xF) << 3), 0x73);
        self.emit2(0xD0 | (src & 7), imm8);
    }

    // vpsubd xmm_dst, xmm_src1, xmm_src2 (C5 [~src1]1 FA /r)
    fn vpsubdXmm(self: *X64Asm, dst: u8, src1: u8, src2: u8) void {
        self.emit3(0xC5, 0x81 | ((~src1 & 0xF) << 3), 0xFA);
        self.emit1(0xC0 | ((dst & 7) << 3) | (src2 & 7));
    }

    // vpaddd xmm_dst, xmm_src1, xmm_src2 (C5 [~src1]1 FE /r)
    fn vpadddXmm(self: *X64Asm, dst: u8, src1: u8, src2: u8) void {
        self.emit3(0xC5, 0x81 | ((~src1 & 0xF) << 3), 0xFE);
        self.emit1(0xC0 | ((dst & 7) << 3) | (src2 & 7));
    }

    // sub reg32, dword ptr [base + disp] (2B /r)
    fn subReg32Mem32Disp(self: *X64Asm, dst: u8, base: u8, disp: i32) void {
        self.emitRex(false, dst, 0, base);
        self.emit1(0x2B);
        self.emitMemDisp(dst, base, disp);
    }

    // cmp reg32, dword ptr [base + disp] (3B /r)
    fn cmpReg32Mem32Disp(self: *X64Asm, reg: u8, base: u8, disp: i32) void {
        self.emitRex(false, reg, 0, base);
        self.emit1(0x3B);
        self.emitMemDisp(reg, base, disp);
    }

    // vpshufd xmm_dst, xmm_src, imm8 (C5 F9 70 /r ib)
    fn vpshufdXmm(self: *X64Asm, dst: u8, src: u8, imm8: u8) void {
        self.emit3(0xC5, 0xF9, 0x70);
        self.emit2(0xC0 | ((dst & 7) << 3) | (src & 7), imm8);
    }

    // --- 256-bit VEX/AVX2 emitters (ymm0..ymm7, gpr0..gpr7) ---
    // vpbroadcastq ymm_dst, xmm_src (C4 E2 7D 59 /r)
    fn vpbroadcastqYmmXmm(self: *X64Asm, dst: u8, src: u8) void {
        self.emit3(0xC4, 0xE2, 0x7D);
        self.emit2(0x59, 0xC0 | ((dst & 7) << 3) | (src & 7));
    }

    // vpmuludq ymm_dst, ymm_src1, ymm_src2 (C5 [~src1]5 F4 /r)
    fn vpmuludqYmm(self: *X64Asm, dst: u8, src1: u8, src2: u8) void {
        self.emit3(0xC5, 0x85 | ((~src1 & 0xF) << 3), 0xF4);
        self.emit1(0xC0 | ((dst & 7) << 3) | (src2 & 7));
    }

    // vpsrlvq ymm_dst, ymm_src1, ymm_src2 (C4 E2 [~src1]5 45 /r)
    fn vpsrlvqYmm(self: *X64Asm, dst: u8, src1: u8, src2: u8) void {
        self.emit3(0xC4, 0xE2, 0x85 | ((~src1 & 0xF) << 3));
        self.emit2(0x45, 0xC0 | ((dst & 7) << 3) | (src2 & 7));
    }

    // vpermq ymm_dst, ymm_src, imm8 (C4 E3 FD 00 /r ib)
    fn vpermqYmm(self: *X64Asm, dst: u8, src: u8, imm8: u8) void {
        self.emit3(0xC4, 0xE3, 0xFD);
        self.emit2(0x00, 0xC0 | ((dst & 7) << 3) | (src & 7));
        self.emit1(imm8);
    }

    // vpblendd ymm_dst, ymm_src1, ymm_src2, imm8 (C4 E3 [~src1]5 02 /r ib)
    fn vpblenddYmm(self: *X64Asm, dst: u8, src1: u8, src2: u8, imm8: u8) void {
        self.emit3(0xC4, 0xE3, 0x05 | ((~src1 & 0xF) << 3));
        self.emit2(0x02, 0xC0 | ((dst & 7) << 3) | (src2 & 7));
        self.emit1(imm8);
    }

    // vpsubd ymm_dst, ymm_src1, ymm_src2 (C5 [~src1]5 FA /r)
    fn vpsubdYmm(self: *X64Asm, dst: u8, src1: u8, src2: u8) void {
        self.emit3(0xC5, 0x85 | ((~src1 & 0xF) << 3), 0xFA);
        self.emit1(0xC0 | ((dst & 7) << 3) | (src2 & 7));
    }

    // vpmullw ymm_dst, ymm_src1, ymm_src2 (C5 [~src1]5 D5 /r)
    fn vpmullwYmm(self: *X64Asm, dst: u8, src1: u8, src2: u8) void {
        self.emit3(0xC5, 0x85 | ((~src1 & 0xF) << 3), 0xD5);
        self.emit1(0xC0 | ((dst & 7) << 3) | (src2 & 7));
    }

    // vpaddd ymm_dst, ymm_src1, ymm_src2 (C5 [~src1]5 FE /r)
    fn vpadddYmm(self: *X64Asm, dst: u8, src1: u8, src2: u8) void {
        self.emit3(0xC5, 0x85 | ((~src1 & 0xF) << 3), 0xFE);
        self.emit1(0xC0 | ((dst & 7) << 3) | (src2 & 7));
    }

    // vpshufd ymm_dst, ymm_src, imm8 (C5 FD 70 /r ib)
    fn vpshufdYmm(self: *X64Asm, dst: u8, src: u8, imm8: u8) void {
        self.emit3(0xC5, 0xFD, 0x70);
        self.emit2(0xC0 | ((dst & 7) << 3) | (src & 7), imm8);
    }

    // vextracti128 xmm_dst, ymm_src, imm8 (C4 E3 7D 39 /r ib)
    fn vextracti128XmmYmm(self: *X64Asm, dst: u8, src: u8, imm8: u8) void {
        self.emit3(0xC4, 0xE3, 0x7D);
        self.emit2(0x39, 0xC0 | ((src & 7) << 3) | (dst & 7));
        self.emit1(imm8);
    }

    // vmovq gpr64, xmm_src (C4 E1 F9 7E /r)
    fn vmovqGpr64Xmm(self: *X64Asm, gpr: u8, src: u8) void {
        self.emit3(0xC4, 0xE1, 0xF9);
        self.emit2(0x7E, 0xC0 | ((src & 7) << 3) | (gpr & 7));
    }

    // vpextrd gpr32, xmm_src, imm8 (C4 E3 79 16 /r ib)
    fn vpextrdGpr32Xmm(self: *X64Asm, gpr: u8, src: u8, imm8: u8) void {
        self.emit3(0xC4, 0xE3, 0x79);
        self.emit2(0x16, 0xC0 | ((src & 7) << 3) | (gpr & 7));
        self.emit1(imm8);
    }

    // lea dst32, [src64 + src64*8] (1-cycle *9 for gpr0..7 except rsp/rbp)
    fn leaMul9(self: *X64Asm, dst: u8, src: u8) void {
        self.emit3(0x8D, ((dst & 7) << 3) | 0x04, 0xC0 | ((src & 7) << 3) | (src & 7));
    }
};

fn patchArenaRel32(arena: [*]u8, patch_abs_off: usize, target_abs_off: usize) void {
    const rel: i64 = @as(i64, @intCast(target_abs_off)) - @as(i64, @intCast(patch_abs_off + 4));
    std.mem.writeInt(i32, arena[patch_abs_off..][0..4], @intCast(rel), .little);
}

const Block = struct {
    code_off: usize = 0,
    loop_top_off: usize = 0,
    seg1_ready_off: usize = 0,
    bail_jmp_off: usize = 0,
    bail_self_exit_off: usize = 0,
    exit_jmp_off: usize = 0,
    exit_budget_off: usize = 0,
    c0: u32 = 0,
    end_c: u32 = 0,
    slot_idx: u16 = 0,
    step_count: u8 = 0,
    watch_n: u8 = 0,
    exact_chk_n: u8 = 0,
    seg0_jmp_n: u8 = 0,
    seg1_jmp_n: u8 = 0,
    movd_off0: u8 = 0,
    num_segs: u8 = 0,
    jmp_n: u8 = 0,
    data_n: u8 = 0,
    dyn_nop_n: u8 = 0,
    ro_jmp_n: u8 = 0,
    live_enc_n: u8 = 0,
    le_p2_n: u8 = 0,
    le_exact_n: u8 = 0,
    le_next_n: u8 = 0,
    le_def_n: u8 = 0,
    le_imm_n: u8 = 0,
    le_corr_n: u8 = 0,
    defer_slot_id: u16 = EMPTY_ID,
    rot_n: u8 = 0,
    crz_n: u8 = 0,
    can_self_loop: bool = false,
    has_any_corr_owner: bool = false,
    active: bool = false,
    code_clean: bool = false,
    watch_addr: [MAX_WATCH]u32 = undefined,
    watch_exp: [MAX_WATCH]u32 = undefined,
    watch_kind: [MAX_WATCH]WatchKind = undefined,
    live_enc_addr: [MAX_LIVE_ENC]u32 = undefined,
    live_enc_kind: [MAX_LIVE_ENC]LiveEncKind = undefined,
    live_enc_corr: [MAX_LIVE_ENC]bool = undefined,
    exact_chk_addr: [MAX_EXACT_CHK]u32 = undefined,
    exact_chk_exp: [MAX_EXACT_CHK]u32 = undefined,
    seg0_jmps: [8]SegJmp = undefined,
    seg1_jmps: [8]SegJmp = undefined,
    all_jmps: [MAX_JMPS]JmpCheck = undefined,
    is_poly: bool = false,
    diag_hits: u64 = 0,
    diag_steps: u64 = 0,
    diag_verify_calls: u64 = 0,
    diag_verify_fails: u64 = 0,
    diag_invals_data: u64 = 0,

    fn verifyLiveCode(self: *const @This(), base: [*]const u32) bool {
        var i: usize = 0;
        while (i < self.watch_n) : (i += 1) {
            const wa = self.watch_addr[i];
            const cell = base[wa];
            switch (self.watch_kind[i]) {
                .p2_pair => {
                    const stripped = cell & STRIP_META_MASK;
                    if (stripped != self.watch_exp[i] and stripped != tables.encrypt32(self.watch_exp[i])) return false;
                },
                .always_nop => {
                    if (!tables.isAlwaysNop32(cell)) return false;
                },
                .is_exec => {
                    if (!tables.isExec32(cell)) return false;
                },
            }
        }
        return true;
    }

    fn matchesInlineExact(self: *const @This(), base: [*]const u32) bool {
        var i: usize = 0;
        while (i < self.exact_chk_n) : (i += 1) {
            if ((base[self.exact_chk_addr[i]] & STRIP_META_MASK) != self.exact_chk_exp[i]) return false;
        }
        return true;
    }

    fn armWatches(self: *const @This(), base: [*]u32, arm_entry: bool) void {
        var i: usize = 0;
        while (i < self.watch_n) : (i += 1) {
            const wa = self.watch_addr[i];
            if (tables.isExec32(base[wa]) and (base[wa] & tables.JIT_WATCH_BIT32) == 0) {
                base[wa] |= tables.JIT_WATCH_BIT32;
            }
        }
        if (arm_entry and tables.isExec32(base[self.c0]) and (base[self.c0] & tables.TRACE_BIT32) == 0) {
            base[self.c0] |= tables.TRACE_BIT32;
        }
    }
};

const Storage = struct {
    blocks: [MAX_TRACES]Block,
    entry_tab: [ENTRY_SIZE]EntrySlot,
    direct_tab: [ENTRY_SIZE]DirectSlot align(64),
    code_owner_tab: [CODE_OWNER_SIZE]CodeMaskSlot,
    samples: [SAMPLE_SIZE]SampleSlot,
    defer_slots: [MAX_DEFER_SLOTS]DeferSlot,
};

pub const JitTable = struct {
    storage: ?*Storage = null,
    code_arena: ?[*]u8 = null,
    code_pos: usize = 0,
    trampoline_fn: ?TrampolineFn = null,
    exit_off: usize = 0,
    crz19_fast_off: usize = 0,
    crz_c_m6561_off: usize = 0,
    crz_c_6561_off: usize = 0,
    crz_c_m81_off: usize = 0,
    crz_c_81_off: usize = 0,
    crz_avx2_m_off: usize = 0,
    crz_avx2_sh_off: usize = 0,
    crz_avx2_81_off: usize = 0,
    direct_chain_off: usize = 0,
    corr_chain_off: usize = 0,
    corr_chain_by_id_off: usize = 0,
    code_write_stub_off: usize = 0,
    active_count: u32 = 0,
    defer_count: u32 = 0,
    last_c: u32 = 0xFFFF_FFFF,
    last_slot_idx: u16 = 0xFFFF,
    ctx_init: bool = false,
    diag_enabled: bool = false,
    ctx: JitCtx = undefined,

    stat_hits: u64 = 0,
    stat_steps: u64 = 0,
    stat_compiles: u64 = 0,
    stat_poly_compiles: u64 = 0,
    stat_bails: u64 = 0,
    stat_invals: u64 = 0,
    stat_invals_data: u64 = 0,
    stat_disarmed: u64 = 0,
    stat_evictions: u64 = 0,
    stat_bail_by_reason: [8]u64 = .{ 0, 0, 0, 0, 0, 0, 0, 0 },
    stat_samples: u64 = 0,
    stat_rej_watch_conflict: u64 = 0,
    stat_rej_not_always_nop: u64 = 0,
    stat_rej_nonnop: u64 = 0,
    stat_rej_limits: u64 = 0,
    stat_rej_d_overlap: u64 = 0,
    stat_rej_short: u64 = 0,
    stat_corr_calls: u64 = 0,
    stat_corr_fails: u64 = 0,
    stat_corr_steps_from_jit: u64 = 0,
    diag_tsc_corr_from_jit: u64 = 0,
    diag_exit_c: [8192]u32 = [_]u32{0xFFFF_FFFF} ** 8192,
    diag_exit_reason: [8192]u8 = [_]u8{0} ** 8192,
    diag_exit_flags: [8192]u8 = [_]u8{0} ** 8192,
    diag_exit_kind: [8192]u8 = [_]u8{0} ** 8192,
    diag_exit_next_c: [8192]u32 = [_]u32{0xFFFF_FFFF} ** 8192,
    diag_exit_cnt: [8192]u64 = [_]u64{0} ** 8192,
    diag_exit_steps: [8192]u64 = [_]u64{0} ** 8192,

    pub fn init() JitTable {
        return .{};
    }

    pub fn deinit(self: *JitTable) void {
        if (self.storage) |st| {
            std.heap.page_allocator.destroy(st);
            self.storage = null;
        }
        if (self.code_arena) |ar| {
            _ = c_lib.munmap(@ptrCast(ar), CODE_ARENA_BYTES);
            self.code_arena = null;
        }
        self.code_pos = 0;
        self.trampoline_fn = null;
        self.exit_off = 0;
        self.crz19_fast_off = 0;
        self.direct_chain_off = 0;
        self.corr_chain_off = 0;
        self.corr_chain_by_id_off = 0;
        self.code_write_stub_off = 0;
        self.active_count = 0;
        self.defer_count = 0;
        self.last_c = 0xFFFF_FFFF;
        self.last_slot_idx = 0xFFFF;
        self.ctx_init = false;
    }

    fn emitAvx2Crz19Body(
        self: *const JitTable,
        a: *X64Asm,
        start_pos: usize,
    ) void {
        // G8v18: 256-bit AVX2 4-way parallel quotient split (1 division stage instead of 3!).
        // Computes all 4 quotients [x/81, x/6561, x/531441, x/43046721] simultaneously for a and d,
        // extracts idx4 = 81*a4 + d4 directly from the 81*qa product, computes idx0..idx3 in parallel,
        // and combines r0..r4 with parallel lea*9*9 + imul(6561) + imul(531441).
        // Expects edi = a, esi = d, r12 = ctx; returns eax = crz19(a, d).
        // Preserves rbx, rbp, r8, r9, r11..r15! Clobbers rax, rcx, rdx, rsi, rdi, r10, ymm0..ymm7.
        const vmovdqaYmmRip = struct {
            fn emit(asm_p: *X64Asm, base_pos: usize, dst: u8, arena_off: usize) void {
                asm_p.emit3(0xC5, 0xFD, 0x6F);
                asm_p.emit1(((dst & 7) << 3) | 5);
                const d: i64 = @as(i64, @intCast(arena_off)) - @as(i64, @intCast(base_pos + asm_p.pos + 4));
                asm_p.emitI32(@intCast(d));
            }
        }.emit;
        const vpbroadcastqYmmRip = struct {
            fn emit(asm_p: *X64Asm, base_pos: usize, dst: u8, arena_off: usize) void {
                asm_p.emit3(0xC4, 0xE2, 0x7D);
                asm_p.emit2(0x59, ((dst & 7) << 3) | 5);
                const d: i64 = @as(i64, @intCast(arena_off)) - @as(i64, @intCast(base_pos + asm_p.pos + 4));
                asm_p.emitI32(@intCast(d));
            }
        }.emit;

        a.load64(X64Asm.R10, X64Asm.R12, 40); // &CRZ4[0]
        a.vmovdXmmGpr32(0, X64Asm.RDI);
        a.vpbroadcastqYmmXmm(0, 0); // ymm0 = [a, a, a, a]
        a.vmovdXmmGpr32(1, X64Asm.RSI);
        a.vpbroadcastqYmmXmm(1, 1); // ymm1 = [d, d, d, d]

        // 1. All 4 quotients of a and d in ONE parallel stage
        vmovdqaYmmRip(a, start_pos, 4, self.crz_avx2_m_off);
        vmovdqaYmmRip(a, start_pos, 5, self.crz_avx2_sh_off);
        a.vpmuludqYmm(2, 0, 4);
        a.vpmuludqYmm(3, 1, 4);
        a.vpsrlvqYmm(2, 2, 5); // ymm2 = qa = [q1, q2, q3, a4]
        a.vpsrlvqYmm(3, 3, 5); // ymm3 = qd = [p1, p2, p3, d4]

        // 2. 81*qa, 81*qd, idx4 = 81*a4 + d4 (free!), and prev = [a, q1, q2, q3], [d, p1, p2, p3]
        vpbroadcastqYmmRip(a, start_pos, 4, self.crz_avx2_81_off); // ymm4 = [81, 81, 81, 81]
        a.vpmuludqYmm(5, 2, 4); // ymm5 = [81*q1, 81*q2, 81*q3, 81*a4]
        a.vpmuludqYmm(6, 3, 4); // ymm6 = [81*p1, 81*p2, 81*p3, 81*d4]
        a.vpermqYmm(7, 2, 0x90);
        a.vpblenddYmm(0, 7, 0, 0x03); // ymm0 = [a, q1, q2, q3]
        a.vpermqYmm(7, 3, 0x90);
        a.vpblenddYmm(1, 7, 1, 0x03); // ymm1 = [d, p1, p2, p3]
        a.vpadddYmm(7, 5, 3); // lane 3 of ymm7 = 81*a4 + d4 = idx4

        // 3. Remainders [a0..a3], [d0..d3] and indices [idx0..idx3]
        a.vpsubdYmm(0, 0, 5); // ymm0 = [a0, a1, a2, a3]
        a.vpsubdYmm(1, 1, 6); // ymm1 = [d0, d1, d2, d3]
        a.vpmullwYmm(0, 0, 4); // ymm0 = [81*a0, 81*a1, 81*a2, 81*a3]
        a.vpadddYmm(0, 0, 1); // ymm0 = [idx0, idx1, idx2, idx3]
        a.vpshufdYmm(0, 0, 0x08); // [idx0, idx1, ?, ? | idx2, idx3, ?, ?]

        // 4. Extract idx4 early + idx0..idx3 via 2x vmovq
        a.vextracti128XmmYmm(7, 7, 1);
        a.vpextrdGpr32Xmm(X64Asm.RDX, 7, 2); // edx = idx4
        a.vmovqGpr64Xmm(X64Asm.RDI, 0); // rdi = (idx1 << 32) | idx0
        a.vextracti128XmmYmm(0, 0, 1);
        a.vmovqGpr64Xmm(X64Asm.RCX, 0); // rcx = (idx3 << 32) | idx2

        a.movRR64(X64Asm.RSI, X64Asm.RDI);
        a.shrRI64(X64Asm.RSI, 32); // esi = idx1
        a.movRR32(X64Asm.RDI, X64Asm.RDI); // edi = idx0 (zero-extends rdi)
        a.movRR64(X64Asm.RAX, X64Asm.RCX);
        a.shrRI64(X64Asm.RAX, 32); // eax = idx3
        a.movRR32(X64Asm.RCX, X64Asm.RCX); // ecx = idx2 (zero-extends rcx)

        // 5. 5x L1D lookups + parallel combine
        a.movzxByteIdx1(X64Asm.RDX, X64Asm.R10, X64Asm.RDX); // r4 + 27
        a.subRI32(X64Asm.RDX, 27);
        a.imulRRI32(X64Asm.RDX, X64Asm.RDX, 43046721);

        a.movzxByteIdx1(X64Asm.RDI, X64Asm.R10, X64Asm.RDI); // r0
        a.movzxByteIdx1(X64Asm.RSI, X64Asm.R10, X64Asm.RSI); // r1
        a.movzxByteIdx1(X64Asm.RCX, X64Asm.R10, X64Asm.RCX); // r2
        a.movzxByteIdx1(X64Asm.RAX, X64Asm.R10, X64Asm.RAX); // r3

        a.addRR32(X64Asm.RDX, X64Asm.RDI); // r4*81^4 + r0
        a.leaMul9(X64Asm.RSI, X64Asm.RSI); // r1 * 9
        a.leaMul9(X64Asm.RSI, X64Asm.RSI); // r1 * 81
        a.addRR32(X64Asm.RDX, X64Asm.RSI); // r4*81^4 + r0 + 81*r1
        a.imulRRI32(X64Asm.RCX, X64Asm.RCX, 6561); // 81^2 * r2
        a.imulRRI32(X64Asm.RAX, X64Asm.RAX, 531441); // 81^3 * r3
        a.addRR32(X64Asm.RAX, X64Asm.RCX);
        a.addRR32(X64Asm.RAX, X64Asm.RDX);
    }

    fn emitAvxCrz19Body(
        self: *const JitTable,
        a: *X64Asm,
        start_pos: usize,
    ) void {
        // Expects edi = a, esi = d, r12 = ctx; returns eax = crz19(a, d).
        // Preserves rbx, rbp, r8, r9, r11..r15! Clobbers rax, rcx, rdx, rsi, rdi, r10, xmm0..xmm5.
        const rel = struct {
            fn target(base_pos: usize, arena_off: usize) usize {
                // X64Asm.vpmuludqXmmRip computes target_pos - (a.pos + 4);
                // when a.buf = arena + start_pos, RIP is at arena + start_pos + a.pos + 4.
                // Since arena_off < start_pos inlined, emit signed disp directly via helper below!
                _ = base_pos;
                return arena_off;
            }
        };
        _ = rel;
        const vpmulRip = struct {
            fn emit(asm_p: *X64Asm, base_pos: usize, dst: u8, src1: u8, arena_off: usize) void {
                asm_p.emit3(0xC5, 0x81 | ((~src1 & 0xF) << 3), 0xF4);
                asm_p.emit1(((dst & 7) << 3) | 5);
                const d: i64 = @as(i64, @intCast(arena_off)) - @as(i64, @intCast(base_pos + asm_p.pos + 4));
                asm_p.emitI32(@intCast(d));
            }
        }.emit;
        const vmovRip = struct {
            fn emit(asm_p: *X64Asm, base_pos: usize, dst: u8, arena_off: usize) void {
                asm_p.emit3(0xC5, 0xF9, 0x6F);
                asm_p.emit1(((dst & 7) << 3) | 5);
                const d: i64 = @as(i64, @intCast(arena_off)) - @as(i64, @intCast(base_pos + asm_p.pos + 4));
                asm_p.emitI32(@intCast(d));
            }
        }.emit;

        a.load64(X64Asm.R10, X64Asm.R12, 40); // &CRZ4[0]
        a.vmovdXmmGpr32(0, X64Asm.RDI); // xmm0 = [a, 0, 0, 0]
        a.vpinsrdXmmGpr32(0, 0, X64Asm.RSI, 2); // xmm0 = [a, 0, d, 0]

        // Split [a, d] -> xmm1=[a_hi, d_hi], xmm0=[a_lo, d_lo] by 6561
        vpmulRip(a, start_pos, 1, 0, self.crz_c_m6561_off);
        a.vpsrlqXmmImm(1, 1, 44);
        vpmulRip(a, start_pos, 2, 1, self.crz_c_6561_off);
        a.vpsubdXmm(0, 0, 2);

        // Split [a_hi, d_hi] -> xmm3=[a4, d4], xmm1=[a_mid, d_mid] by 6561
        vpmulRip(a, start_pos, 3, 1, self.crz_c_m6561_off);
        a.vpsrlqXmmImm(3, 3, 44);
        vpmulRip(a, start_pos, 4, 3, self.crz_c_6561_off);
        a.vpsubdXmm(1, 1, 4);

        // idx4 = a4*81 + d4 -> edx
        vmovRip(a, start_pos, 5, self.crz_c_81_off);
        a.vpshufdXmm(4, 3, 0x4E);
        a.vpmuludqXmm(3, 3, 5);
        a.vpadddXmm(3, 3, 4);
        a.vmovdGpr32Xmm(X64Asm.RDX, 3);

        // Split [a_lo, d_lo] -> xmm2=[a1, d1], xmm0=[a0, d0] by 81
        vpmulRip(a, start_pos, 2, 0, self.crz_c_m81_off);
        a.vpsrlqXmmImm(2, 2, 38);
        a.vpmuludqXmm(4, 2, 5);
        a.vpsubdXmm(0, 0, 4);

        // idx0 -> edi, idx1 -> esi
        a.vpshufdXmm(4, 0, 0x4E);
        a.vpmuludqXmm(0, 0, 5);
        a.vpadddXmm(0, 0, 4);
        a.vmovdGpr32Xmm(X64Asm.RDI, 0);

        a.vpshufdXmm(4, 2, 0x4E);
        a.vpmuludqXmm(2, 2, 5);
        a.vpadddXmm(2, 2, 4);
        a.vmovdGpr32Xmm(X64Asm.RSI, 2);

        // Split [a_mid, d_mid] -> xmm2=[a3, d3], xmm1=[a2, d2] by 81
        vpmulRip(a, start_pos, 2, 1, self.crz_c_m81_off);
        a.vpsrlqXmmImm(2, 2, 38);
        a.vpmuludqXmm(4, 2, 5);
        a.vpsubdXmm(1, 1, 4);

        // idx2 -> ecx, idx3 -> eax
        a.vpshufdXmm(4, 1, 0x4E);
        a.vpmuludqXmm(1, 1, 5);
        a.vpadddXmm(1, 1, 4);
        a.vmovdGpr32Xmm(X64Asm.RCX, 1);

        a.vpshufdXmm(4, 2, 0x4E);
        a.vpmuludqXmm(2, 2, 5);
        a.vpadddXmm(2, 2, 4);
        a.vmovdGpr32Xmm(X64Asm.RAX, 2);

        // 5 L1D lookups + combine into eax
        a.movzxByteIdx1(X64Asm.RDX, X64Asm.R10, X64Asm.RDX); // r4
        a.subRI32(X64Asm.RDX, 27);
        a.imulRRI32(X64Asm.RDX, X64Asm.RDX, 43046721);

        a.movzxByteIdx1(X64Asm.RDI, X64Asm.R10, X64Asm.RDI); // r0
        a.addRR32(X64Asm.RDX, X64Asm.RDI);

        a.movzxByteIdx1(X64Asm.RSI, X64Asm.R10, X64Asm.RSI); // r1
        a.imulRRI32(X64Asm.RSI, X64Asm.RSI, 81);
        a.addRR32(X64Asm.RDX, X64Asm.RSI);

        a.movzxByteIdx1(X64Asm.RCX, X64Asm.R10, X64Asm.RCX); // r2
        a.movzxByteIdx1(X64Asm.RAX, X64Asm.R10, X64Asm.RAX); // r3
        a.imulRRI32(X64Asm.RAX, X64Asm.RAX, 81);
        a.addRR32(X64Asm.RAX, X64Asm.RCX);
        a.imulRRI32(X64Asm.RAX, X64Asm.RAX, 6561);
        a.addRR32(X64Asm.RAX, X64Asm.RDX);
    }

    fn emitRuntimeStubs(self: *JitTable, arena: [*]u8) bool {
        var a = X64Asm{ .buf = arena, .pos = 0, .cap = JUMP_TABLE_OFF };

        // 1. Trampoline entry at offset 0: fn (*JitCtx, *const anyopaque) callconv(.c) u32
        a.pushReg(X64Asm.RBX);
        a.pushReg(X64Asm.RBP);
        a.pushReg(X64Asm.R12);
        a.pushReg(X64Asm.R13);
        a.pushReg(X64Asm.R14);
        a.pushReg(X64Asm.R15);
        a.subRI64_8(X64Asm.RSP, 56);

        a.movRR64(X64Asm.R12, X64Asm.RDI);
        a.load64(X64Asm.R13, X64Asm.R12, 0);
        a.load64(X64Asm.R14, X64Asm.R12, 8);
        a.load32(X64Asm.R15, X64Asm.R12, 72);
        a.load32(X64Asm.RBX, X64Asm.R12, 76);
        a.xorRR32(X64Asm.RBP, X64Asm.RBP);
        a.movRI32(X64Asm.R11, CHAIN_BUDGET);
        a.jmpReg64(X64Asm.RSI);

        // 2. Shared exit at 16-byte aligned offset:
        //    Expects eax = exit_c, edx = bail_reason, r15d = a, ebx = d, rbp = steps.
        while ((a.pos & 15) != 0) a.emit1(0x90);
        self.exit_off = a.pos;
        a.store32(X64Asm.R12, 72, X64Asm.R15);
        a.store32(X64Asm.R12, 76, X64Asm.RBX);
        a.store64(X64Asm.R12, 80, X64Asm.RBP);
        a.store32(X64Asm.R12, 88, X64Asm.RDX);
        a.store32(X64Asm.R12, 92, X64Asm.RAX);
        a.xorRR32(X64Asm.RAX, X64Asm.RAX);
        a.testRR64(X64Asm.RBP, X64Asm.RBP);
        a.emit3(0x0F, 0x95, 0xC0); // setne al
        a.addRI64_8(X64Asm.RSP, 56);
        a.popReg(X64Asm.R15);
        a.popReg(X64Asm.R14);
        a.popReg(X64Asm.R13);
        a.popReg(X64Asm.R12);
        a.popReg(X64Asm.RBP);
        a.popReg(X64Asm.RBX);
        a.ret();

        // 3. Shared custom-ABI crz19Fast(edi=a, esi=d, r12=ctx) -> eax
        //    Binary split by 81^2 = 6561 cuts serial division depth from 4 to 2!
        //    G8v12: 128-bit VEX/AVX vectorization processes (a, d) lanes in parallel with
        //    ZERO pushes/pops, ZERO red-zone spills, and only 4 scalar imuls!
        //    Preserves rbx, rbp, r8, r9, r11..r15! Clobbers only rax, rcx, rdx, rsi, rdi, r10, xmm0..xmm5!
        const has_avx2 = comptime std.Target.x86.featureSetHas(@import("builtin").cpu.features, .avx2);
        const has_avx = comptime std.Target.x86.featureSetHas(@import("builtin").cpu.features, .avx);
        if (has_avx2) {
            // G8v18: 64-byte-aligned AVX2 constant pool (C_M 32B + C_SH 32B = 1 cache line, + C_81 8B)
            while ((a.pos & 63) != 0) a.emit1(0x90);
            self.crz_avx2_m_off = a.pos;
            a.emitU32(0x1948_B0FD);
            a.emitU32(0);
            a.emitU32(0x27F4_7357);
            a.emitU32(0);
            a.emitU32(0x3F23_7A37);
            a.emitU32(0);
            a.emitU32(0x0C78_C921);
            a.emitU32(0);
            self.crz_avx2_sh_off = a.pos;
            a.emitU32(35);
            a.emitU32(0);
            a.emitU32(42);
            a.emitU32(0);
            a.emitU32(49);
            a.emitU32(0);
            a.emitU32(53);
            a.emitU32(0);
            self.crz_avx2_81_off = a.pos;
            a.emitU32(81);
            a.emitU32(0);

            while ((a.pos & 15) != 0) a.emit1(0x90);
            self.crz19_fast_off = a.pos;
            self.emitAvx2Crz19Body(&a, 0);
            a.ret();
        } else if (has_avx) {
            // 64-byte-aligned 4x16B constant pool (single L1D cache line) right before crz19_fast_off
            while ((a.pos & 63) != 0) a.emit1(0x90);
            self.crz_c_m6561_off = a.pos;
            a.emitU32(0x9FD1_CD5B);
            a.emitU32(0);
            a.emitU32(0x9FD1_CD5B);
            a.emitU32(0);
            self.crz_c_6561_off = a.pos;
            a.emitU32(6561);
            a.emitU32(0);
            a.emitU32(6561);
            a.emitU32(0);
            self.crz_c_m81_off = a.pos;
            a.emitU32(0xCA45_87E8);
            a.emitU32(0);
            a.emitU32(0xCA45_87E8);
            a.emitU32(0);
            self.crz_c_81_off = a.pos;
            a.emitU32(81);
            a.emitU32(0);
            a.emitU32(81);
            a.emitU32(0);

            self.crz19_fast_off = a.pos;
            self.emitAvxCrz19Body(&a, 0);
            a.ret();
        } else {
            while ((a.pos & 15) != 0) a.emit1(0x90);
            self.crz19_fast_off = a.pos;
            a.pushReg(X64Asm.R8);
            a.pushReg(X64Asm.R9);
            a.load64(X64Asm.R10, X64Asm.R12, 40); // &CRZ4[0]
            a.movRI32(X64Asm.R9, 0x9FD1_CD5B); // magic for div6561 (>> 44)

            // Split a -> (a_hi, a_lo) and d -> (d_hi, d_lo) by 6561
            a.movRR32(X64Asm.RAX, X64Asm.RDI);
            a.imulRR64(X64Asm.RAX, X64Asm.R9);
            a.shrRI64(X64Asm.RAX, 44); // eax = a_hi
            a.imulRRI32(X64Asm.RCX, X64Asm.RAX, 6561);
            a.subRR32(X64Asm.RDI, X64Asm.RCX); // edi = a_lo

            a.movRR32(X64Asm.RDX, X64Asm.RSI);
            a.imulRR64(X64Asm.RDX, X64Asm.R9);
            a.shrRI64(X64Asm.RDX, 44); // edx = d_hi
            a.imulRRI32(X64Asm.RCX, X64Asm.RDX, 6561);
            a.subRR32(X64Asm.RSI, X64Asm.RCX); // esi = d_lo

            // Split a_hi -> (a4, a_mid) and d_hi -> (d4, d_mid) by 6561
            a.movRR32(X64Asm.R8, X64Asm.RAX);
            a.imulRR64(X64Asm.R8, X64Asm.R9);
            a.shrRI64(X64Asm.R8, 44); // r8d = a4
            a.imulRRI32(X64Asm.RCX, X64Asm.R8, 6561);
            a.subRR32(X64Asm.RAX, X64Asm.RCX); // eax = a_mid

            a.movRR32(X64Asm.RCX, X64Asm.RDX);
            a.imulRR64(X64Asm.RCX, X64Asm.R9);
            a.shrRI64(X64Asm.RCX, 44); // ecx = d4
            a.imulRRI32(X64Asm.R9, X64Asm.RCX, 6561);
            a.subRR32(X64Asm.RDX, X64Asm.R9); // edx = d_mid

            // r8d = (CRZ4[a4 * 81 + d4] - 27) * 43046721
            a.imulRRI32(X64Asm.R8, X64Asm.R8, 81);
            a.addRR32(X64Asm.R8, X64Asm.RCX);
            a.movzxByteIdx1(X64Asm.R8, X64Asm.R10, X64Asm.R8);
            a.subRI32(X64Asm.R8, 27);
            a.imulRRI32(X64Asm.R8, X64Asm.R8, 43046721);

            // Stash a_mid, d_mid in red zone [rsp - 8], [rsp - 4]
            a.store32(X64Asm.RSP, -8, X64Asm.RAX);
            a.store32(X64Asm.RSP, -4, X64Asm.RDX);

            a.movRI32(X64Asm.R9, 0xCA45_87E8); // magic for div81 (>> 38)

            // Low 8 trits: edi = a_lo, esi = d_lo -> r0 + 81 * r1
            a.movRR32(X64Asm.RAX, X64Asm.RDI);
            a.imulRR64(X64Asm.RAX, X64Asm.R9);
            a.shrRI64(X64Asm.RAX, 38); // eax = a1
            a.imulRRI32(X64Asm.RCX, X64Asm.RAX, 81);
            a.subRR32(X64Asm.RDI, X64Asm.RCX); // edi = a0

            a.movRR32(X64Asm.RDX, X64Asm.RSI);
            a.imulRR64(X64Asm.RDX, X64Asm.R9);
            a.shrRI64(X64Asm.RDX, 38); // edx = d1
            a.imulRRI32(X64Asm.RCX, X64Asm.RDX, 81);
            a.subRR32(X64Asm.RSI, X64Asm.RCX); // esi = d0

            a.imulRRI32(X64Asm.RDI, X64Asm.RDI, 81);
            a.addRR32(X64Asm.RDI, X64Asm.RSI);
            a.movzxByteIdx1(X64Asm.RCX, X64Asm.R10, X64Asm.RDI); // ecx = r0
            a.addRR32(X64Asm.R8, X64Asm.RCX);

            a.imulRRI32(X64Asm.RAX, X64Asm.RAX, 81);
            a.addRR32(X64Asm.RAX, X64Asm.RDX);
            a.movzxByteIdx1(X64Asm.RCX, X64Asm.R10, X64Asm.RAX); // ecx = r1
            a.imulRRI32(X64Asm.RCX, X64Asm.RCX, 81);
            a.addRR32(X64Asm.R8, X64Asm.RCX);

            // Mid 8 trits: load a_mid, d_mid -> 6561 * (r2 + 81 * r3)
            a.load32(X64Asm.RDI, X64Asm.RSP, -8); // edi = a_mid
            a.load32(X64Asm.RSI, X64Asm.RSP, -4); // esi = d_mid

            a.movRR32(X64Asm.RAX, X64Asm.RDI);
            a.imulRR64(X64Asm.RAX, X64Asm.R9);
            a.shrRI64(X64Asm.RAX, 38); // eax = a3
            a.imulRRI32(X64Asm.RCX, X64Asm.RAX, 81);
            a.subRR32(X64Asm.RDI, X64Asm.RCX); // edi = a2

            a.movRR32(X64Asm.RDX, X64Asm.RSI);
            a.imulRR64(X64Asm.RDX, X64Asm.R9);
            a.shrRI64(X64Asm.RDX, 38); // edx = d3
            a.imulRRI32(X64Asm.RCX, X64Asm.RDX, 81);
            a.subRR32(X64Asm.RSI, X64Asm.RCX); // esi = d2

            a.imulRRI32(X64Asm.RDI, X64Asm.RDI, 81);
            a.addRR32(X64Asm.RDI, X64Asm.RSI);
            a.movzxByteIdx1(X64Asm.RCX, X64Asm.R10, X64Asm.RDI); // ecx = r2

            a.imulRRI32(X64Asm.RAX, X64Asm.RAX, 81);
            a.addRR32(X64Asm.RAX, X64Asm.RDX);
            a.movzxByteIdx1(X64Asm.RAX, X64Asm.R10, X64Asm.RAX); // eax = r3
            a.imulRRI32(X64Asm.RAX, X64Asm.RAX, 81);
            a.addRR32(X64Asm.RAX, X64Asm.RCX);
            a.imulRRI32(X64Asm.RAX, X64Asm.RAX, 6561);
            a.addRR32(X64Asm.RAX, X64Asm.R8);
            a.popReg(X64Asm.R9);
            a.popReg(X64Asm.R8);
            a.ret();
        }

        // 4. Shared direct-mapped indirect chain stub (`direct_chain_off`):
        //    Expects eax = target_c, ebx = d, rbp = steps, r11d = budget, r12 = ctx, r13 = base, r14 = next32.
        //    Loops natively through:
        //      (a) direct_tab[(c * 2654435761) >> 20] -> jump_table[jt_off]
        //      (b) TK_JMP (even on CODE_WATCH_BIT32 corridor exit gates!) -> encrypt target & loop
        //      (c) CORR_BIT32 NOP -> corr_chain_off
        //      (d) TK_MOVD (non-CODE_WATCH_BIT32, d != c) -> encrypt c, update d & loop
        //      (e) otherwise clean exit to exit_off(eax=c, edx=0).
        while ((a.pos & 15) != 0) a.emit1(0x90);
        self.direct_chain_off = a.pos;
        const dc_top = a.pos;
        a.decR32(X64Asm.R11);
        const dc_bud = a.jccRel32(X64Asm.CC_E);
        a.cmpRI32(X64Asm.RAX, tables.END);
        const dc_oob = a.jccRel32(X64Asm.CC_AE);
        a.imulRRI32(X64Asm.RCX, X64Asm.RAX, @bitCast(@as(u32, 2654435761)));
        a.shrRI32(X64Asm.RCX, 20);
        a.load64(X64Asm.RDX, X64Asm.R12, 104); // ctx.direct_tab
        a.cmpMem32Idx8Reg(X64Asm.RDX, X64Asm.RCX, 0, X64Asm.RAX);
        const dc_miss = a.jccRel32(X64Asm.CC_NE);
        a.load32Idx8(X64Asm.RCX, X64Asm.RDX, X64Asm.RCX, 4); // jt_off (zero-extended)
        a.load64(X64Asm.RDX, X64Asm.R12, 112); // ctx.jump_table
        a.addRR64(X64Asm.RDX, X64Asm.RCX);
        a.jmpReg64(X64Asm.RDX);

        a.patchRel32(dc_miss, a.pos);
        a.load32Idx4(X64Asm.RCX, X64Asm.R13, X64Asm.RAX, 0); // ecx = base[c]

        // (b) Inline TK_JMP check: (ecx & 0xF800_0000) == (TK_JMP << 27)
        a.movRR32(X64Asm.RDX, X64Asm.RCX);
        a.andRI32(X64Asm.RDX, 0xF800_0000);
        a.cmpRI32(X64Asm.RDX, tables.TK_JMP << tables.KIND_SHIFT32);
        const dc_not_jmp = a.jccRel32(X64Asm.CC_NE);

        a.cmpRI32(X64Asm.RBX, tables.END);
        const dc_jmp_f0 = a.jccRel32(X64Asm.CC_AE);
        a.load32Idx4(X64Asm.RDX, X64Asm.R13, X64Asm.RBX, 0); // p = base[d]
        a.testRR32(X64Asm.RDX, X64Asm.RDX);
        const dc_jmp_f1 = a.jccRel32(X64Asm.CC_E);
        const dc_jmp_raw = a.jccRel32(X64Asm.CC_NS);
        a.testRI32(X64Asm.RDX, tables.JIT_WATCH_BIT32);
        const dc_jmp_f4 = a.jccRel32(X64Asm.CC_NE);
        a.shrRI32(X64Asm.RDX, tables.VAL_SHIFT32);
        a.andRI32(X64Asm.RDX, 0xFF);
        a.patchRel32(dc_jmp_raw, a.pos);
        a.cmpRI32(X64Asm.RDX, tables.END);
        const dc_jmp_f2 = a.jccRel32(X64Asm.CC_AE);
        a.load32Idx4(X64Asm.RSI, X64Asm.R13, X64Asm.RDX, 0); // t = base[target]
        a.testRR32(X64Asm.RSI, X64Asm.RSI);
        const dc_jmp_f3 = a.jccRel32(X64Asm.CC_NS); // !isExec32(t)
        a.movRR32(X64Asm.R8, X64Asm.RSI); // save orig t for CODE_WATCH_BIT32 notification
        a.movRR32(X64Asm.RDI, X64Asm.RSI);
        a.andRI32(X64Asm.RDI, tables.JIT_META_MASK32);
        a.andRI32(X64Asm.RSI, tables.STATE_MASK32);
        a.load32Idx4(X64Asm.RSI, X64Asm.R14, X64Asm.RSI, 0);
        a.orRR32(X64Asm.RSI, X64Asm.RDI);
        a.store32Idx4(X64Asm.R13, X64Asm.RDX, 0, X64Asm.RSI);
        a.testRI32(X64Asm.R8, tables.CODE_WATCH_BIT32);
        const dc_jmp_no_cw = a.jccRel32(X64Asm.CC_E);
        a.movRR32(X64Asm.RDI, X64Asm.RDX);
        const dc_jmp_cw_call = a.callRel32();
        a.patchRel32(dc_jmp_no_cw, a.pos);
        a.movRR32(X64Asm.RAX, X64Asm.RDX);
        a.addRI32(X64Asm.RAX, 1);
        a.addRI32(X64Asm.RBX, 1);
        a.addRI64_8(X64Asm.RBP, 1);
        a.emitJmpBack(null, dc_top);

        // (c) Super-Corridor entry check: (ecx & 0xFA00_0000) == ((TK_NOP << 27) | CORR_BIT32)
        a.patchRel32(dc_not_jmp, a.pos);
        a.movRR32(X64Asm.RDX, X64Asm.RCX);
        a.andRI32(X64Asm.RDX, 0xFA00_0000);
        a.cmpRI32(X64Asm.RDX, 0x8A00_0000);
        const dc_to_corr = a.jccRel32(X64Asm.CC_E);

        // (d) Inline TK_MOVD (including CODE_WATCH_BIT32 via native stub, d != c):
        a.movRR32(X64Asm.RDX, X64Asm.RCX);
        a.andRI32(X64Asm.RDX, 0xF800_0000);
        a.cmpRI32(X64Asm.RDX, tables.TK_MOVD << tables.KIND_SHIFT32);
        const dc_not_movd = a.jccRel32(X64Asm.CC_NE);
        a.cmpRI32(X64Asm.RBX, tables.END);
        const dc_movd_f0 = a.jccRel32(X64Asm.CC_AE);
        a.cmpRR32(X64Asm.RBX, X64Asm.RAX);
        const dc_movd_f1 = a.jccRel32(X64Asm.CC_E); // d == c -> slowStep
        a.load32Idx4(X64Asm.RDX, X64Asm.R13, X64Asm.RBX, 0); // x = base[d]
        a.testRR32(X64Asm.RDX, X64Asm.RDX);
        const dc_movd_f2 = a.jccRel32(X64Asm.CC_E);
        const dc_movd_raw = a.jccRel32(X64Asm.CC_NS);
        a.testRI32(X64Asm.RDX, tables.JIT_WATCH_BIT32);
        const dc_movd_f3 = a.jccRel32(X64Asm.CC_NE);
        a.shrRI32(X64Asm.RDX, tables.VAL_SHIFT32);
        a.andRI32(X64Asm.RDX, 0xFF);
        a.patchRel32(dc_movd_raw, a.pos);
        a.movRR32(X64Asm.R8, X64Asm.RCX); // save orig base[c] for CODE_WATCH_BIT32
        a.movRR32(X64Asm.RDI, X64Asm.RCX);
        a.andRI32(X64Asm.RDI, tables.JIT_META_MASK32);
        a.andRI32(X64Asm.RCX, tables.STATE_MASK32);
        a.load32Idx4(X64Asm.RCX, X64Asm.R14, X64Asm.RCX, 0);
        a.orRR32(X64Asm.RCX, X64Asm.RDI);
        a.store32Idx4(X64Asm.R13, X64Asm.RAX, 0, X64Asm.RCX);
        a.testRI32(X64Asm.R8, tables.CODE_WATCH_BIT32);
        const dc_movd_no_cw = a.jccRel32(X64Asm.CC_E);
        a.movRR32(X64Asm.RDI, X64Asm.RAX);
        const dc_movd_cw_call = a.callRel32();
        a.patchRel32(dc_movd_no_cw, a.pos);
        a.addRI32(X64Asm.RAX, 1);
        a.movRR32(X64Asm.RBX, X64Asm.RDX);
        a.addRI32(X64Asm.RBX, 1);
        a.addRI64_8(X64Asm.RBP, 1);
        a.emitJmpBack(null, dc_top);

        a.patchRel32(dc_bud, a.pos);
        a.patchRel32(dc_oob, a.pos);
        a.patchRel32(dc_jmp_f0, a.pos);
        a.patchRel32(dc_jmp_f1, a.pos);
        a.patchRel32(dc_jmp_f2, a.pos);
        a.patchRel32(dc_jmp_f3, a.pos);
        a.patchRel32(dc_jmp_f4, a.pos);
        a.patchRel32(dc_not_movd, a.pos);
        a.patchRel32(dc_movd_f0, a.pos);
        a.patchRel32(dc_movd_f1, a.pos);
        a.patchRel32(dc_movd_f2, a.pos);
        a.patchRel32(dc_movd_f3, a.pos);
        a.xorRR32(X64Asm.RDX, X64Asm.RDX);
        const dc_ex = a.jmpRel32();
        a.patchRel32(dc_ex, self.exit_off);

        // 5. Shared native x86-64 Super-Corridor engine (`corr_chain_by_id_off` + `corr_chain_off`, G8v8b):
        //    Executes clean full-block chains, part_data stops, stale-dirty re-arms, and fused dirty-gate
        //    MOVD+JMP exits directly in native x86-64 with ZERO C-ABI calls and 100% atomic fallback!
        while ((a.pos & 15) != 0) a.emit1(0x90);
        self.corr_chain_off = a.pos;
        a.patchRel32(dc_to_corr, self.corr_chain_off);

        // Fast pre-checks: diag_mode == 0, corr_hot != null, eax < END, ebx < END
        var cn_slow0: ?usize = null;
        if (self.diag_enabled) {
            a.cmpMem32DispImm(X64Asm.R12, 176, 0); // ctx.diag_mode != 0?
            cn_slow0 = a.jccRel32(X64Asm.CC_NE);
        }
        a.load64(X64Asm.R10, X64Asm.R12, 56); // r10 = ctx.corr_hot
        a.testRR64(X64Asm.R10, X64Asm.R10);
        const cn_slow1 = a.jccRel32(X64Asm.CC_E);
        a.cmpRI32(X64Asm.RAX, tables.END);
        const cn_slow2 = a.jccRel32(X64Asm.CC_AE);
        a.cmpRI32(X64Asm.RBX, tables.END);
        const cn_slow3 = a.jccRel32(X64Asm.CC_AE);

        // Probe corr_entry_tab for eax -> edi = block_id
        a.load64(X64Asm.R8, X64Asm.R12, 144); // r8 = ctx.corr_entry_tab
        a.imulRRI32(X64Asm.RCX, X64Asm.RAX, @bitCast(@as(u32, 2654435761)));
        a.shrRI32(X64Asm.RCX, 19); // 0..8191
        const cn_ep_loop = a.pos;
        a.load64Idx8(X64Asm.RSI, X64Asm.R8, X64Asm.RCX, 0);
        a.movRR64(X64Asm.RDI, X64Asm.RSI);
        a.shrRI64(X64Asm.RDI, 32);
        a.andRI32(X64Asm.RDI, 0xFFFF);
        a.cmpRI32(X64Asm.RDI, 0xFFFF); // EMPTY_ID?
        const cn_slow4 = a.jccRel32(X64Asm.CC_E);
        a.cmpRR32(X64Asm.RSI, X64Asm.RAX);
        const cn_ep_next0 = a.jccRel32(X64Asm.CC_NE);
        a.cmpRI32(X64Asm.RDI, 0xFFFE); // TOMB_ID?
        const cn_ep_found = a.jccRel32(X64Asm.CC_NE);
        a.patchRel32(cn_ep_next0, a.pos);
        a.addRI32(X64Asm.RCX, 1);
        a.andRI32(X64Asm.RCX, 0x1FFF);
        a.emitJmpBack(null, cn_ep_loop);

        a.patchRel32(cn_ep_found, a.pos);
        const cn_corr_loop = a.pos;
        // rdi = id, eax = c0, r10 = corr_hot -> r8 = &hot[id]
        a.movRR32(X64Asm.R8, X64Asm.RDI);
        a.shlRI32(X64Asm.R8, 5);
        a.addRR64(X64Asm.R8, X64Asm.R10);
        const cn_probe_go = a.jmpRel32();

        // G8v15: Hot zero-probe entry falls straight through into cn_id_go (ZERO taken jump on 110M+ calls!)
        while ((a.pos & 15) != 0) a.emit1(0x90);
        self.corr_chain_by_id_off = a.pos;
        // Zero-probe entry: eax = end_c, edi = known corr_id (validated via hot[id].active && hot[id].c0 == eax).
        var cn_id_slow0: ?usize = null;
        if (self.diag_enabled) {
            a.cmpMem32DispImm(X64Asm.R12, 176, 0); // ctx.diag_mode != 0?
            cn_id_slow0 = a.jccRel32(X64Asm.CC_NE);
        }
        a.load64(X64Asm.R10, X64Asm.R12, 56); // r10 = ctx.corr_hot
        a.testRR64(X64Asm.R10, X64Asm.R10);
        const cn_id_slow1 = a.jccRel32(X64Asm.CC_E);
        a.cmpRI32(X64Asm.RBX, tables.END);
        const cn_id_slow2 = a.jccRel32(X64Asm.CC_AE);
        a.movRR32(X64Asm.R8, X64Asm.RDI);
        a.shlRI32(X64Asm.R8, 5);
        a.addRR64(X64Asm.R8, X64Asm.R10);
        a.cmpMemByteDispImm(X64Asm.R8, 27, 0); // active?
        a.emitJmpBack(X64Asm.CC_E, self.corr_chain_off);
        a.cmpMem32DispReg(X64Asm.R8, 16, X64Asm.RAX); // hot[id].c0 == end_c?
        a.emitJmpBack(X64Asm.CC_NE, self.corr_chain_off);

        const cn_id_go = a.pos;
        a.patchRel32(cn_probe_go, cn_id_go);
        // Compute d_cache set: rcx = &d_cache[((id * 0x9E3779B9) ^ (ebx * 0x85EBCA6B)) >> 22]
        a.imulRRI32(X64Asm.RCX, X64Asm.RDI, @bitCast(@as(u32, 0x9E37_79B9)));
        a.imulRRI32(X64Asm.RDX, X64Asm.RBX, @bitCast(@as(u32, 0x85EB_CA6B)));
        a.xorRR32(X64Asm.RCX, X64Asm.RDX);
        a.shrRI32(X64Asm.RCX, 22);
        a.shlRI32(X64Asm.RCX, 5); // set_idx * 32
        a.addReg64Mem64Disp(X64Asm.RCX, X64Asm.R12, 136); // + ctx.corr_dcache

        // G8v16: Unified 64-bit tag = (epoch << 43) | (block_id << 31) | d -> 1 cmp verifies all 3!
        a.movRR64(X64Asm.RSI, X64Asm.RDI);
        a.shlRI64(X64Asm.RSI, 31);
        a.orRR64(X64Asm.RSI, X64Asm.RBX);
        a.orReg64Mem64Disp(X64Asm.RSI, X64Asm.R12, 216);

        // Way 0 check (read-only on steady-state hit: skip dirtying d_cache line if lru already == 1!)
        a.cmpMem64DispReg(X64Asm.RCX, 0, X64Asm.RSI);
        const cn_way1 = a.jccRel32(X64Asm.CC_NE);
        a.movzxByteDisp(X64Asm.R9, X64Asm.RCX, 8); // r9d = verified_len
        a.cmpMemByteDispImm(X64Asm.RCX, 9, 1);
        const cn_dc_hit0_fast = a.jccRel32(X64Asm.CC_E);
        a.storeByteDispImm(X64Asm.RCX, 9, 1); // ways[0].lru = 1
        const cn_dc_hit0 = a.jmpRel32();

        // Way 1 check
        a.patchRel32(cn_way1, a.pos);
        a.cmpMem64DispReg(X64Asm.RCX, 16, X64Asm.RSI);
        const cn_slow5 = a.jccRel32(X64Asm.CC_NE);
        a.movzxByteDisp(X64Asm.R9, X64Asm.RCX, 24); // r9d = verified_len
        a.cmpMemByteDispImm(X64Asm.RCX, 9, 0);
        const cn_dc_hit1_fast = a.jccRel32(X64Asm.CC_E);
        a.storeByteDispImm(X64Asm.RCX, 9, 0); // ways[0].lru = 0

        a.patchRel32(cn_dc_hit0_fast, a.pos);
        a.patchRel32(cn_dc_hit0, a.pos);
        a.patchRel32(cn_dc_hit1_fast, a.pos);
        // Check hot[id].dirty_mask
        a.load64(X64Asm.RDX, X64Asm.R8, 0);
        a.testRR64(X64Asm.RDX, X64Asm.RDX);
        const cn_dirty = a.jccRel32(X64Asm.CC_NE);

        // --- Clean full-block hop (dirty_mask == 0) ---
        const cn_clean_hop = a.pos;
        a.movzxByteDisp(X64Asm.RCX, X64Asm.R8, 26); // ecx = hot[id].len
        a.cmpRR32(X64Asm.R9, X64Asm.RCX); // verified_len == len?
        const cn_to_pd0 = a.jccRel32(X64Asm.CC_NE);
        a.addMem64DispImm8(X64Asm.R8, 8, 1); // hot[id].full_hits += 1
        a.load32(X64Asm.RAX, X64Asm.R8, 20); // eax = hot[id].end_c
        a.leaMul3(X64Asm.RDX, X64Asm.RCX); // edx = len * 3 (1-cycle lea, zero-extended)
        a.addRR32(X64Asm.RBX, X64Asm.RDX); // d += len * 3
        a.addRR64(X64Asm.RBP, X64Asm.RDX); // steps += len * 3

        // Follow hot[id].next_id directly!
        a.movzxWordDisp(X64Asm.RDX, X64Asm.R8, 24);
        a.cmpRI32(X64Asm.RDX, corridor_mod.MAX_BLOCKS);
        const cn_ch_lk0 = a.jccRel32(X64Asm.CC_AE);
        a.movRR32(X64Asm.RCX, X64Asm.RDX);
        a.shlRI32(X64Asm.RCX, 5);
        a.addRR64(X64Asm.RCX, X64Asm.R10);
        a.cmpMemByteDispImm(X64Asm.RCX, 27, 0); // active?
        const cn_ch_lk1 = a.jccRel32(X64Asm.CC_E);
        a.cmpMem32DispReg(X64Asm.RCX, 16, X64Asm.RAX); // hot[next_id].c0 == eax?
        const cn_ch_lk2 = a.jccRel32(X64Asm.CC_NE);
        a.movRR32(X64Asm.RDI, X64Asm.RDX);
        a.movRR64(X64Asm.R8, X64Asm.RCX); // r8 = &hot[next_id] already computed!
        a.emitJmpBack(null, cn_id_go);

        // Next block not cached in next_id: quick CORR_BIT32 test before entry_tab probe
        a.patchRel32(cn_ch_lk0, a.pos);
        a.patchRel32(cn_ch_lk1, a.pos);
        a.patchRel32(cn_ch_lk2, a.pos);
        a.cmpRI32(X64Asm.RAX, tables.END);
        const cn_to_dc0 = a.jccRel32(X64Asm.CC_AE);
        a.load32Idx4(X64Asm.RCX, X64Asm.R13, X64Asm.RAX, 0);
        a.testRI32(X64Asm.RCX, tables.CORR_BIT32);
        const cn_to_dc1 = a.jccRel32(X64Asm.CC_E);
        a.load64(X64Asm.RSI, X64Asm.R12, 144); // corr_entry_tab
        a.imulRRI32(X64Asm.RCX, X64Asm.RAX, @bitCast(@as(u32, 2654435761)));
        a.shrRI32(X64Asm.RCX, 19);
        const cn_cl_loop = a.pos;
        a.load64Idx8(X64Asm.RDX, X64Asm.RSI, X64Asm.RCX, 0);
        a.movRR64(X64Asm.R9, X64Asm.RDX);
        a.shrRI64(X64Asm.R9, 32);
        a.andRI32(X64Asm.R9, 0xFFFF);
        a.cmpRI32(X64Asm.R9, 0xFFFF);
        const cn_to_dc2 = a.jccRel32(X64Asm.CC_E);
        a.cmpRR32(X64Asm.RDX, X64Asm.RAX);
        const cn_cl_next0 = a.jccRel32(X64Asm.CC_NE);
        a.cmpRI32(X64Asm.R9, 0xFFFE);
        const cn_cl_found = a.jccRel32(X64Asm.CC_NE);
        a.patchRel32(cn_cl_next0, a.pos);
        a.addRI32(X64Asm.RCX, 1);
        a.andRI32(X64Asm.RCX, 0x1FFF);
        a.emitJmpBack(null, cn_cl_loop);
        a.patchRel32(cn_cl_found, a.pos);
        a.storeWordDispReg(X64Asm.R8, 24, X64Asm.R9); // hot[id].next_id = found
        a.movRR32(X64Asm.RDI, X64Asm.R9);
        a.emitJmpBack(null, cn_corr_loop);

        a.patchRel32(cn_to_dc0, a.pos);
        a.patchRel32(cn_to_dc1, a.pos);
        a.patchRel32(cn_to_dc2, a.pos);
        a.emitJmpBack(null, dc_top);

        // --- Dirty gate path (fused MOVD+JMP + stale-dirty-bit re-arm loop!) ---
        a.patchRel32(cn_dirty, a.pos);
        const cn_dirty_loop = a.pos;
        a.bsfRR64(X64Asm.RCX, X64Asm.RDX); // ecx = g = @ctz(dirty_mask)
        a.cmpRR32(X64Asm.RCX, X64Asm.R9); // g >= verified_len?
        const cn_to_pd1 = a.jccRel32(X64Asm.CC_AE);

        // eax = flat_idx = (id << 6) | g (preserves r9d = verified_len across check!)
        a.movRR32(X64Asm.RAX, X64Asm.RDI);
        a.shlRI32(X64Asm.RAX, 6);
        a.orRR32(X64Asm.RAX, X64Asm.RCX);

        // r10d = ca = corr_c_addr[(id << 6) | g]
        a.load64(X64Asm.RSI, X64Asm.R12, 152); // ctx.corr_c_addr
        a.load32Idx4(X64Asm.R10, X64Asm.RSI, X64Asm.RAX, 0);
        a.cmpRI32(X64Asm.R10, tables.END - 1);
        const cn_ds1 = a.jccRel32(X64Asm.CC_AE);

        // rsi = *(u64*)&base[ca] (low32 = cell_m, high32 = cell_j)
        // Require cell_j to carry CODE_WATCH_BIT32 so clearing dirty_mask bit g preserves the watch invariant.
        a.load64Idx4(X64Asm.RSI, X64Asm.R13, X64Asm.R10, 0);
        a.movRI64(X64Asm.RDX, (@as(u64, 0xF800_0000 | tables.CODE_WATCH_BIT32) << 32) | 0xF800_0000);
        a.andRR64(X64Asm.RDX, X64Asm.RSI);
        a.movRI64(X64Asm.RDI, (@as(u64, (tables.TK_JMP << tables.KIND_SHIFT32) | tables.CODE_WATCH_BIT32) << 32) | (@as(u64, tables.TK_MOVD) << @as(u6, tables.KIND_SHIFT32)));
        a.cmpRR64(X64Asm.RDX, X64Asm.RDI);
        const cn_not_mj = a.jccRel32(X64Asm.CC_NE);

        // Confirmed fused MOVD+JMP exit! Move flat_idx -> r9d (verified_len no longer needed).
        a.movRR32(X64Asm.R9, X64Asm.RAX);

        // edx = d_stop = ebx + g * 3
        a.leaMul3(X64Asm.RDX, X64Asm.RCX);
        a.addRR32(X64Asm.RDX, X64Asm.RBX);
        a.cmpRI32(X64Asm.RDX, tables.END);
        const cn_ds3 = a.jccRel32(X64Asm.CC_AE);
        a.cmpRR32(X64Asm.RDX, X64Asm.R10); // d_stop == ca?
        const cn_ds4 = a.jccRel32(X64Asm.CC_E);

        // edi = d_next = rawValue32(base[d_stop]) + 1
        a.load32Idx4(X64Asm.RDI, X64Asm.R13, X64Asm.RDX, 0);
        a.testRR32(X64Asm.RDI, X64Asm.RDI);
        const cn_ds5 = a.jccRel32(X64Asm.CC_E);
        const cn_x_raw = a.jccRel32(X64Asm.CC_NS);
        a.testRI32(X64Asm.RDI, tables.JIT_WATCH_BIT32);
        const cn_ds5b = a.jccRel32(X64Asm.CC_NE);
        a.shrRI32(X64Asm.RDI, tables.VAL_SHIFT32);
        a.andRI32(X64Asm.RDI, 0xFF);
        a.patchRel32(cn_x_raw, a.pos);
        a.addRI32(X64Asm.RDI, 1);
        a.cmpRI32(X64Asm.RDI, tables.END);
        const cn_ds6 = a.jccRel32(X64Asm.CC_AE);
        a.cmpRR32(X64Asm.RDI, X64Asm.R10); // d_next == ca?
        const cn_ds7 = a.jccRel32(X64Asm.CC_E);

        // edx = tgt = rawValue32(base[d_next])
        a.load32Idx4(X64Asm.RDX, X64Asm.R13, X64Asm.RDI, 0);
        a.testRR32(X64Asm.RDX, X64Asm.RDX);
        const cn_ds8 = a.jccRel32(X64Asm.CC_E);
        const cn_p_raw = a.jccRel32(X64Asm.CC_NS);
        a.testRI32(X64Asm.RDX, tables.JIT_WATCH_BIT32);
        const cn_ds8b = a.jccRel32(X64Asm.CC_NE);
        a.shrRI32(X64Asm.RDX, tables.VAL_SHIFT32);
        a.andRI32(X64Asm.RDX, 0xFF);
        a.patchRel32(cn_p_raw, a.pos);
        a.cmpRI32(X64Asm.RDX, tables.END);
        const cn_ds9 = a.jccRel32(X64Asm.CC_AE);
        a.cmpRR32(X64Asm.RDX, X64Asm.R10); // tgt == ca?
        const cn_ds10 = a.jccRel32(X64Asm.CC_E);
        a.movRR32(X64Asm.RAX, X64Asm.R10);
        a.addRI32(X64Asm.RAX, 1);
        a.cmpRR32(X64Asm.RDX, X64Asm.RAX); // tgt == ca + 1?
        const cn_ds11 = a.jccRel32(X64Asm.CC_E);

        // eax = tcell = base[tgt]; must be isExec32
        a.load32Idx4(X64Asm.RAX, X64Asm.R13, X64Asm.RDX, 0);
        a.testRR32(X64Asm.RAX, X64Asm.RAX);
        const cn_ds12 = a.jccRel32(X64Asm.CC_NS);

        // === ATOMIC COMMIT: fused prefix + MOVD(ca) + JMP(ca+1) ===
        // ebx = d_next + 1; rbp += g*3 + 2
        a.movRR32(X64Asm.RBX, X64Asm.RDI);
        a.addRI32(X64Asm.RBX, 1);
        a.leaMul3(X64Asm.RDI, X64Asm.RCX);
        a.addRI32(X64Asm.RDI, 2);
        a.addRR64(X64Asm.RBP, X64Asm.RDI);

        // Encrypt cell_m (esi) -> base[ca]; clear dirty_mask bit g with 1-cycle register btr if TK_NOP_P2
        a.movRR32(X64Asm.RDI, X64Asm.RSI);
        a.andRI32(X64Asm.RDI, tables.JIT_META_MASK32);
        a.orRI32(X64Asm.RDI, tables.CODE_WATCH_BIT32);
        a.andRI32(X64Asm.RSI, tables.STATE_MASK32);
        a.load32Idx4(X64Asm.RSI, X64Asm.R14, X64Asm.RSI, 0);
        a.orRR32(X64Asm.RSI, X64Asm.RDI);
        a.movRR32(X64Asm.RDI, X64Asm.RSI);
        a.shrRI32(X64Asm.RDI, tables.P2_SHIFT32);
        a.cmpRI32(X64Asm.RDI, tables.TK_NOP_P2);
        const cn_not_p2 = a.jccRel32(X64Asm.CC_NE);
        a.testRR32(X64Asm.RCX, X64Asm.RCX);
        const cn_g_nz = a.jccRel32(X64Asm.CC_NE);
        a.orRI32(X64Asm.RSI, tables.CORR_BIT32);
        a.patchRel32(cn_g_nz, a.pos);
        a.load64(X64Asm.RDI, X64Asm.R8, 0);
        a.btrRR64(X64Asm.RDI, X64Asm.RCX);
        a.store64(X64Asm.R8, 0, X64Asm.RDI);
        a.patchRel32(cn_not_p2, a.pos);
        a.store32Idx4(X64Asm.R13, X64Asm.R10, 0, X64Asm.RSI);

        // Increment prefix_hits[(id << 6) | g] if g > 0
        a.testRR32(X64Asm.RCX, X64Asm.RCX);
        const cn_skip_ph = a.jccRel32(X64Asm.CC_E);
        a.load64(X64Asm.RSI, X64Asm.R12, 160); // ctx.corr_prefix_hits
        a.addMem64Idx8Imm8(X64Asm.RSI, X64Asm.R9, 1);
        a.patchRel32(cn_skip_ph, a.pos);

        // Encrypt tcell (eax) -> base[tgt]; notify CODE_WATCH_BIT32 if set
        a.movRR32(X64Asm.R10, X64Asm.RAX); // save orig tcell
        a.movRR32(X64Asm.RDI, X64Asm.RAX);
        a.andRI32(X64Asm.RDI, tables.JIT_META_MASK32);
        a.andRI32(X64Asm.RAX, tables.STATE_MASK32);
        a.load32Idx4(X64Asm.RAX, X64Asm.R14, X64Asm.RAX, 0);
        a.orRR32(X64Asm.RAX, X64Asm.RDI);
        a.store32Idx4(X64Asm.R13, X64Asm.RDX, 0, X64Asm.RAX);
        a.movRR32(X64Asm.RAX, X64Asm.RDX);
        a.addRI32(X64Asm.RAX, 1); // eax = tgt + 1
        a.testRI32(X64Asm.R10, tables.CODE_WATCH_BIT32);
        const cn_no_cw = a.jccRel32(X64Asm.CC_E);
        a.movRR32(X64Asm.RDI, X64Asm.RDX); // edi = tgt
        const cn_cw_call = a.callRel32();
        a.patchRel32(cn_no_cw, a.pos);
        a.emitJmpBack(null, dc_top);

        // --- Native stale-dirty-bit re-arm (gate g is already clean TK_NOP_P2 + TK_JMP!) ---
        a.patchRel32(cn_not_mj, a.pos);
        a.movRI64(X64Asm.RDX, 0xF800_0000_FC00_0000);
        a.andRR64(X64Asm.RDX, X64Asm.RSI);
        a.movRI64(X64Asm.RDI, 0x9000_0000_8C00_0000);
        a.cmpRR64(X64Asm.RDX, X64Asm.RDI);
        const cn_ds2 = a.jccRel32(X64Asm.CC_NE);
        // Re-arm CODE_WATCH_BIT32 (+ CORR_BIT32 if g==0) on base[ca] and CODE_WATCH_BIT32 on base[ca+1]
        a.movRR32(X64Asm.RDX, X64Asm.RSI);
        a.orRI32(X64Asm.RDX, tables.CODE_WATCH_BIT32);
        a.testRR32(X64Asm.RCX, X64Asm.RCX);
        const cn_rearm_gnz = a.jccRel32(X64Asm.CC_NE);
        a.orRI32(X64Asm.RDX, tables.CORR_BIT32);
        a.patchRel32(cn_rearm_gnz, a.pos);
        a.store32Idx4(X64Asm.R13, X64Asm.R10, 0, X64Asm.RDX);
        a.shrRI64(X64Asm.RSI, 32);
        a.orRI32(X64Asm.RSI, tables.CODE_WATCH_BIT32);
        a.store32Idx4(X64Asm.R13, X64Asm.R10, 4, X64Asm.RSI);
        // Clear bit g in hot[id].dirty_mask, restore rdi=id, r10=corr_hot, eax=c0
        a.load64(X64Asm.RDX, X64Asm.R8, 0);
        a.btrRR64(X64Asm.RDX, X64Asm.RCX);
        a.store64(X64Asm.R8, 0, X64Asm.RDX);
        a.movRR32(X64Asm.RDI, X64Asm.RAX);
        a.shrRI32(X64Asm.RDI, 6);
        a.load64(X64Asm.R10, X64Asm.R12, 56);
        a.load32(X64Asm.RAX, X64Asm.R8, 16);
        a.testRR64(X64Asm.RDX, X64Asm.RDX);
        a.emitJmpBack(X64Asm.CC_NE, cn_dirty_loop);
        a.emitJmpBack(null, cn_clean_hop);

        // --- Native part_data exit (0 < verified_len < len, no dirty gate before verified_len!) ---
        a.patchRel32(cn_to_pd0, a.pos);
        a.patchRel32(cn_to_pd1, a.pos);
        a.testRR32(X64Asm.R9, X64Asm.R9);
        const cn_ds0 = a.jccRel32(X64Asm.CC_E);
        a.movRR32(X64Asm.RCX, X64Asm.RDI);
        a.shlRI32(X64Asm.RCX, 6);
        a.orRR32(X64Asm.RCX, X64Asm.R9); // ecx = (id << 6) | verified_len
        a.load64(X64Asm.RSI, X64Asm.R12, 160); // ctx.corr_prefix_hits
        a.addMem64Idx8Imm8(X64Asm.RSI, X64Asm.RCX, 1);
        a.load64(X64Asm.RSI, X64Asm.R12, 152); // ctx.corr_c_addr
        a.load32Idx4(X64Asm.RAX, X64Asm.RSI, X64Asm.RCX, 0);
        a.imulRRI32(X64Asm.RDX, X64Asm.R9, 3);
        a.addRR32(X64Asm.RBX, X64Asm.RDX);
        a.addRR64(X64Asm.RBP, X64Asm.RDX);
        a.emitJmpBack(null, dc_top);

        // Dirty-path fallback restores eax = hot[id].c0 before C-ABI fallback
        a.patchRel32(cn_ds0, a.pos);
        a.patchRel32(cn_ds1, a.pos);
        a.patchRel32(cn_ds2, a.pos);
        a.patchRel32(cn_ds3, a.pos);
        a.patchRel32(cn_ds4, a.pos);
        a.patchRel32(cn_ds5, a.pos);
        a.patchRel32(cn_ds5b, a.pos);
        a.patchRel32(cn_ds6, a.pos);
        a.patchRel32(cn_ds7, a.pos);
        a.patchRel32(cn_ds8, a.pos);
        a.patchRel32(cn_ds8b, a.pos);
        a.patchRel32(cn_ds9, a.pos);
        a.patchRel32(cn_ds10, a.pos);
        a.patchRel32(cn_ds11, a.pos);
        a.patchRel32(cn_ds12, a.pos);
        a.load32(X64Asm.RAX, X64Asm.R8, 16); // eax = hot[id].c0

        // Slow fallback: calls corrStepFromJitC(ctx, corr_c); on success chains via direct_chain_off!
        if (cn_id_slow0) |p| a.patchRel32(p, a.pos);
        a.patchRel32(cn_id_slow1, a.pos);
        a.patchRel32(cn_id_slow2, a.pos);
        if (cn_slow0) |p| a.patchRel32(p, a.pos);
        a.patchRel32(cn_slow1, a.pos);
        a.patchRel32(cn_slow2, a.pos);
        a.patchRel32(cn_slow3, a.pos);
        a.patchRel32(cn_slow4, a.pos);
        a.patchRel32(cn_slow5, a.pos);
        a.store32(X64Asm.RSP, 32, X64Asm.R11);
        a.store32(X64Asm.RSP, 36, X64Asm.RAX); // save orig corr_c
        a.store32(X64Asm.R12, 76, X64Asm.RBX); // ctx.d = ebx
        a.store64(X64Asm.R12, 80, X64Asm.RBP); // ctx.steps = rbp
        a.movRR64(X64Asm.RDI, X64Asm.R12); // arg0 = ctx
        a.movRR32(X64Asm.RSI, X64Asm.RAX); // arg1 = corr_c
        a.callMem64(X64Asm.R12, 120); // corrStepFromJitC -> eax = new_c or 0xFFFF_FFFF
        a.load32(X64Asm.R11, X64Asm.RSP, 32);
        a.load32(X64Asm.RBX, X64Asm.R12, 76);
        a.load64(X64Asm.RBP, X64Asm.R12, 80);
        a.cmpRI32(X64Asm.RAX, 0xFFFF_FFFF);
        const cc_fail = a.jccRel32(X64Asm.CC_E);
        const cc_chain = a.jmpRel32();
        a.patchRel32(cc_chain, self.direct_chain_off);

        a.patchRel32(cc_fail, a.pos);
        a.load32(X64Asm.RAX, X64Asm.RSP, 36); // restore orig corr_c
        a.xorRR32(X64Asm.RDX, X64Asm.RDX);
        const cc_ex = a.jmpRel32();
        a.patchRel32(cc_ex, self.exit_off);

        // 6. Shared custom-ABI corridor CODE_WATCH notification stub (`code_write_stub_off`):
        //    Input: edi = addr, r12 = ctx.
        //    Preserves: rax, rbx, rdx, rbp, r11, r12, r13, r14, r15.
        //    Clobbers:  rcx, rsi, rdi, r8, r9, r10.
        while ((a.pos & 15) != 0) a.emit1(0x90);
        self.code_write_stub_off = a.pos;
        a.patchRel32(dc_jmp_cw_call, self.code_write_stub_off);
        a.patchRel32(dc_movd_cw_call, self.code_write_stub_off);
        a.patchRel32(cn_cw_call, self.code_write_stub_off);
        a.load64(X64Asm.R8, X64Asm.R12, 128); // r8 = ctx.corr_code_owner
        a.testRR64(X64Asm.R8, X64Asm.R8);
        const cw_done0 = a.jccRel32(X64Asm.CC_E);
        a.imulRRI32(X64Asm.RCX, X64Asm.RDI, @bitCast(@as(u32, 2654435761)));
        a.shrRI32(X64Asm.RCX, 15); // 17 bits -> 0..0x1FFFF = CODE_OWNER_MASK
        const cw_loop = a.pos;
        a.load64Idx8(X64Asm.RSI, X64Asm.R8, X64Asm.RCX, 0);
        a.movRR64(X64Asm.R9, X64Asm.RSI);
        a.shrRI64(X64Asm.R9, 32); // low 16 = block_id, bits 16..23 = gate_idx
        a.movRR32(X64Asm.R10, X64Asm.R9);
        a.andRI32(X64Asm.R10, 0xFFFF);
        a.cmpRI32(X64Asm.R10, 0xFFFF); // EMPTY_ID?
        const cw_done1 = a.jccRel32(X64Asm.CC_E);
        a.cmpRR32(X64Asm.RSI, X64Asm.RDI); // slot.addr == addr?
        const cw_next0 = a.jccRel32(X64Asm.CC_NE);
        a.cmpRI32(X64Asm.R10, 0xFFFE); // TOMB_ID?
        const cw_next1 = a.jccRel32(X64Asm.CC_E);
        a.load64(X64Asm.R8, X64Asm.R12, 56); // r8 = ctx.corr_hot
        a.testRR64(X64Asm.R8, X64Asm.R8);
        const cw_done2 = a.jccRel32(X64Asm.CC_E);
        a.shlRI32(X64Asm.R10, 5); // block_id * 32
        a.shrRI32(X64Asm.R9, 16);
        a.andRI32(X64Asm.R9, 63);
        a.movRR32(X64Asm.RCX, X64Asm.R9);
        a.movRI32(X64Asm.RSI, 1);
        a.shlRCl64(X64Asm.RSI);
        a.orMem64Idx1Reg(X64Asm.R8, X64Asm.R10, X64Asm.RSI);
        a.patchRel32(cw_done0, a.pos);
        a.patchRel32(cw_done1, a.pos);
        a.patchRel32(cw_done2, a.pos);
        a.ret();

        a.patchRel32(cw_next0, a.pos);
        a.patchRel32(cw_next1, a.pos);
        a.addRI32(X64Asm.RCX, 1);
        a.andRI32(X64Asm.RCX, 0x1FFFF);
        a.emitJmpBack(null, cw_loop);

        if (a.overflow) return false;
        self.trampoline_fn = @ptrFromInt(@intFromPtr(arena));
        return true;
    }

    fn ensureStorage(self: *JitTable) ?*Storage {
        if (self.storage) |st| return st;
        if (!SUPPORTED) return null;
        const st = std.heap.page_allocator.create(Storage) catch return null;
        const raw = c_lib.mmap(
            null,
            CODE_ARENA_BYTES,
            c_lib.PROT_READ | c_lib.PROT_WRITE | c_lib.PROT_EXEC,
            c_lib.MAP_PRIVATE | c_lib.MAP_ANONYMOUS,
            -1,
            0,
        );
        if (raw == c_lib.MAP_FAILED) {
            std.heap.page_allocator.destroy(st);
            return null;
        }
        const arena: [*]u8 = @ptrCast(raw);
        if (!self.emitRuntimeStubs(arena)) {
            _ = c_lib.munmap(raw, CODE_ARENA_BYTES);
            std.heap.page_allocator.destroy(st);
            return null;
        }
        for (&st.blocks) |*b| b.* = .{};
        @memset(&st.entry_tab, .{});
        @memset(&st.direct_tab, .{});
        @memset(&st.code_owner_tab, .{});
        @memset(&st.samples, .{});
        for (&st.defer_slots) |*ds| ds.* = .{};
        self.code_arena = arena;
        self.code_pos = CODE_START_OFF;
        self.storage = st;
        return st;
    }

    /// Direct unit-test entrypoint verifying emitted x86-64 crz19Fast against oracle.
    pub fn testCrz19Fast(a_in: u32, d_in: u32) ?u32 {
        if (!SUPPORTED) return null;
        tables.ensureTables();
        var jt = JitTable.init();
        defer jt.deinit();
        _ = jt.ensureStorage() orelse return null;
        const arena = jt.code_arena.?;
        const wrap_off = (jt.code_pos + 15) & ~@as(usize, 15);
        var a = X64Asm{ .buf = arena + wrap_off, .pos = 0, .cap = 128 };
        // fn (ctx: *JitCtx, a: u32, d: u32) callconv(.c) u32  (rdi=ctx, esi=a, edx=d)
        a.pushReg(X64Asm.R12);
        a.movRR64(X64Asm.R12, X64Asm.RDI);
        a.movRR32(X64Asm.RDI, X64Asm.RSI);
        a.movRR32(X64Asm.RSI, X64Asm.RDX);
        const cp = a.callRel32();
        patchArenaRel32(arena, wrap_off + cp, jt.crz19_fast_off);
        a.popReg(X64Asm.R12);
        a.ret();
        if (a.overflow) return null;
        const FnT = *const fn (*JitCtx, u32, u32) callconv(.c) u32;
        const f: FnT = @ptrFromInt(@intFromPtr(arena + wrap_off));
        var dummy_cell: u32 = 0;
        var ctx = JitCtx{
            .base = @ptrCast(&dummy_cell),
            .next32 = &tables.NEXT32,
            .data_watch = null,
            .corridors = @ptrCast(&jt),
            .jit = @ptrCast(&jt),
            .crz4 = &tables.CRZ4,
            .fn_pack32 = @ptrCast(&pack32C),
            .corr_hot = null,
            .fn_data_wr = @ptrCast(&dataWriteHookC),
            .a = 0,
            .d = 0,
            .steps = 0,
            .bail_reason = 0,
            .exit_c = 0,
            .dw_min = tables.END,
            .dw_span = 0,
            .direct_tab = &jt.storage.?.direct_tab,
            .jump_table = arena,
            .fn_corr_step = @ptrCast(&corrStepFromJitC),
            .corr_code_owner = null,
            .corr_dcache = null,
            .corr_entry_tab = null,
            .corr_c_addr = null,
            .corr_prefix_hits = null,
            .corr_epoch = null,
            .diag_mode = 0,
        };
        return f(&ctx, a_in, d_in);
    }

    inline fn jumpTableOff(slot_idx: usize) usize {
        return JUMP_TABLE_OFF + slot_idx * JUMP_SLOT_BYTES;
    }

    fn setJumpTableActive(self: *JitTable, slot_idx: usize, target_abs_off: usize) void {
        const arena = self.code_arena orelse return;
        const jt_off = jumpTableOff(slot_idx);
        var a = X64Asm{ .buf = arena + jt_off, .pos = 0, .cap = JUMP_SLOT_BYTES };
        const p = a.jmpRel32();
        patchArenaRel32(arena, jt_off + p, target_abs_off);
        if (self.storage) |st| {
            const c0 = st.entry_tab[slot_idx].addr;
            if (c0 != 0xFFFF_FFFF) {
                const h: usize = (hashAddr(c0) >> 20) & ENTRY_MASK;
                st.direct_tab[h] = .{ .addr = c0, .jt_off = @intCast(target_abs_off) };
            }
        }
    }

    fn setJumpTableExit(self: *JitTable, slot_idx: usize, c0: u32) void {
        const arena = self.code_arena orelse return;
        const jt_off = jumpTableOff(slot_idx);
        var a = X64Asm{ .buf = arena + jt_off, .pos = 0, .cap = JUMP_SLOT_BYTES };
        a.movRI32(X64Asm.RAX, c0);
        a.xorRR32(X64Asm.RDX, X64Asm.RDX);
        const p = a.jmpRel32();
        patchArenaRel32(arena, jt_off + p, self.exit_off);
        if (self.storage) |st| {
            if (c0 != 0xFFFF_FFFF) {
                const h: usize = (hashAddr(c0) >> 20) & ENTRY_MASK;
                if (st.direct_tab[h].addr == c0) st.direct_tab[h].addr = 0xFFFF_FFFF;
            }
        }
    }

    fn setJumpTableDisabled(self: *JitTable, slot_idx: usize, c0: u32) void {
        const arena = self.code_arena orelse return;
        const jt_off = jumpTableOff(slot_idx);
        var a = X64Asm{ .buf = arena + jt_off, .pos = 0, .cap = JUMP_SLOT_BYTES };
        a.movRI32(X64Asm.RAX, c0);
        const p = a.jmpRel32();
        patchArenaRel32(arena, jt_off + p, self.direct_chain_off);
        if (self.storage) |st| {
            if (c0 != 0xFFFF_FFFF) {
                const h: usize = (hashAddr(c0) >> 20) & ENTRY_MASK;
                if (st.direct_tab[h].addr == c0) st.direct_tab[h].addr = 0xFFFF_FFFF;
            }
        }
    }

    fn ensureEntrySlot(st: *Storage, c: u32) ?struct { slot: *EntrySlot, idx: u16, is_new: bool } {
        var idx: usize = (hashAddr(c) >> 20) & ENTRY_MASK;
        var probes: usize = 0;
        while (probes < ENTRY_SIZE) : (probes += 1) {
            const slot = &st.entry_tab[idx];
            if (slot.addr == 0xFFFF_FFFF) {
                slot.* = .{ .addr = c, .var_count = 0 };
                return .{ .slot = slot, .idx = @intCast(idx), .is_new = true };
            }
            if (slot.addr == c) {
                if (slot.var_count >= MAX_VARIANTS) return null;
                return .{ .slot = slot, .idx = @intCast(idx), .is_new = false };
            }
            idx = (idx + 1) & ENTRY_MASK;
        }
        return null;
    }

    inline fn findEntryIdx(st: *Storage, c: u32) ?u16 {
        var idx: usize = (hashAddr(c) >> 20) & ENTRY_MASK;
        var probes: usize = 0;
        while (probes < ENTRY_SIZE) : (probes += 1) {
            const slot = &st.entry_tab[idx];
            if (slot.addr == 0xFFFF_FFFF) return null;
            if (slot.addr == c) return @intCast(idx);
            idx = (idx + 1) & ENTRY_MASK;
        }
        return null;
    }

    fn insertEntry(st: *Storage, c: u32, id: u16) ?struct { slot: *EntrySlot, idx: u16, is_new: bool } {
        var idx: usize = (hashAddr(c) >> 20) & ENTRY_MASK;
        var probes: usize = 0;
        while (probes < ENTRY_SIZE) : (probes += 1) {
            const slot = &st.entry_tab[idx];
            if (slot.addr == 0xFFFF_FFFF) {
                slot.* = .{ .addr = c, .var_count = 1 };
                slot.ids[0] = id;
                return .{ .slot = slot, .idx = @intCast(idx), .is_new = true };
            }
            if (slot.addr == c) {
                if (slot.var_count >= MAX_VARIANTS) return null;
                slot.ids[slot.var_count] = id;
                slot.var_count += 1;
                return .{ .slot = slot, .idx = @intCast(idx), .is_new = false };
            }
            idx = (idx + 1) & ENTRY_MASK;
        }
        return null;
    }

    fn cycleHasNoJmpMovd(init_cell: u32) bool {
        var cur = init_cell;
        const start_state = cur & tables.STATE_MASK32;
        var steps: usize = 0;
        while (steps < 94) : (steps += 1) {
            const k = tables.kindTag32(cur);
            if (k == tables.TK_JMP or k == tables.TK_MOVD) return false;
            cur = tables.encrypt32(cur);
            if ((cur & tables.STATE_MASK32) == start_state) return true;
        }
        return false;
    }

    fn findCodeSlot(st: *const Storage, addr: u32) ?*const CodeMaskSlot {
        var idx: usize = (hashAddr(addr) >> 17) & CODE_OWNER_MASK;
        var probes: usize = 0;
        while (probes < CODE_OWNER_SIZE) : (probes += 1) {
            const slot = &st.code_owner_tab[idx];
            if (slot.isEmpty() and slot.addr == 0) return null;
            if (!slot.isEmpty() and slot.addr == addr) return slot;
            idx = (idx + 1) & CODE_OWNER_MASK;
        }
        return null;
    }

    fn findCodeSlotMut(st: *Storage, addr: u32) ?*CodeMaskSlot {
        var idx: usize = (hashAddr(addr) >> 17) & CODE_OWNER_MASK;
        var probes: usize = 0;
        while (probes < CODE_OWNER_SIZE) : (probes += 1) {
            const slot = &st.code_owner_tab[idx];
            if (slot.isEmpty() and slot.addr == 0) return null;
            if (!slot.isEmpty() and slot.addr == addr) return slot;
            idx = (idx + 1) & CODE_OWNER_MASK;
        }
        return null;
    }

    /// Evict ONLY active JIT traces that deferred `addr` as a non-always_nop JMP target.
    fn evictDeferredNonNop(self: *JitTable, base: [*]u32, addr: u32) void {
        const st = self.storage orelse return;
        const cslot = findCodeSlotMut(st, addr) orelse return;
        if (!cslot.deferred_non_nop) return;

        var dirty_slots: [64]u16 = undefined;
        var dirty_n: usize = 0;
        var ids_to_evict: [MAX_TRACES]u16 = undefined;
        var ev_n: usize = 0;

        for (0..MASK_WORDS) |w| {
            var m = cslot.any_watch[w];
            while (m != 0) {
                const id: u16 = @intCast(w * 64 + @ctz(m));
                const b = &st.blocks[id];
                if (b.active and b.defer_slot_id != EMPTY_ID) {
                    const ds = &st.defer_slots[b.defer_slot_id];
                    for (ds.encs[0..ds.len]) |de| {
                        if (de.addr == addr) {
                            ids_to_evict[ev_n] = id;
                            ev_n += 1;
                            break;
                        }
                    }
                }
                m &= m - 1;
            }
        }
        cslot.deferred_non_nop = false;

        for (0..ev_n) |ei| {
            const id = ids_to_evict[ei];
            const b = &st.blocks[id];
            if (!b.active) continue;
            b.active = false;
            b.code_clean = false;
            self.stat_evictions += 1;
            const word: usize = @intCast(id >> 6);
            const bit: u64 = @as(u64, 1) << @intCast(id & 63);
            for (0..b.watch_n) |wi| {
                const wa = b.watch_addr[wi];
                if (findCodeSlotMut(st, wa)) |wslot| {
                    wslot.any_watch[word] &= ~bit;
                    if (wslot.isEmpty()) {
                        wslot.inspected = false;
                        wslot.deferred_non_nop = false;
                        if (wslot.addr == 0) wslot.addr = 0xFFFF_FFFF;
                        if (wa < tables.END and tables.isExec32(base[wa])) {
                            base[wa] &= ~tables.JIT_WATCH_BIT32;
                        }
                    }
                }
            }
            var seen = false;
            for (0..dirty_n) |di| {
                if (dirty_slots[di] == b.slot_idx) {
                    seen = true;
                    break;
                }
            }
            if (!seen and dirty_n < dirty_slots.len) {
                dirty_slots[dirty_n] = b.slot_idx;
                dirty_n += 1;
            }
        }
        for (0..dirty_n) |di| {
            self.rebuildEntryStub(st, dirty_slots[di]);
        }
    }

    /// Evict all JIT traces watching `addr` (called when a Super-Corridor claims `addr`).
    pub noinline fn evictAddr(self: *JitTable, base: [*]u32, addr: u32) void {
        const st = self.storage orelse return;
        var dirty_slots: [256]u16 = undefined;
        var dirty_n: usize = 0;

        if (findCodeSlotMut(st, addr)) |cslot| {
            var ids_to_evict: [MAX_TRACES]u16 = undefined;
            var ev_n: usize = 0;
            for (0..MASK_WORDS) |w| {
                var m = cslot.any_watch[w];
                while (m != 0) {
                    const id: u16 = @intCast(w * 64 + @ctz(m));
                    ids_to_evict[ev_n] = id;
                    ev_n += 1;
                    m &= m - 1;
                }
            }
            for (0..ev_n) |ei| {
                const id = ids_to_evict[ei];
                const b = &st.blocks[id];
                if (!b.active) continue;
                b.active = false;
                b.code_clean = false;
                self.stat_evictions += 1;
                const word: usize = @intCast(id >> 6);
                const bit: u64 = @as(u64, 1) << @intCast(id & 63);
                for (0..b.watch_n) |wi| {
                    const wa = b.watch_addr[wi];
                    if (findCodeSlotMut(st, wa)) |wslot| {
                        wslot.any_watch[word] &= ~bit;
                        if (wslot.isEmpty()) {
                            wslot.inspected = false;
                            wslot.deferred_non_nop = false;
                            if (wslot.addr == 0) wslot.addr = 0xFFFF_FFFF;
                            if (wa < tables.END and tables.isExec32(base[wa])) {
                                base[wa] &= ~tables.JIT_WATCH_BIT32;
                            }
                        }
                    }
                }
                var seen = false;
                for (0..dirty_n) |di| {
                    if (dirty_slots[di] == b.slot_idx) {
                        seen = true;
                        break;
                    }
                }
                if (!seen and dirty_n < dirty_slots.len) {
                    dirty_slots[dirty_n] = b.slot_idx;
                    dirty_n += 1;
                }
            }
        }
        if (findEntryIdx(st, addr)) |sidx| {
            var seen = false;
            for (0..dirty_n) |di| {
                if (dirty_slots[di] == sidx) {
                    seen = true;
                    break;
                }
            }
            if (!seen and dirty_n < dirty_slots.len) {
                dirty_slots[dirty_n] = sidx;
                dirty_n += 1;
            }
        }
        for (0..dirty_n) |di| {
            const sidx = dirty_slots[di];
            const eslot = &st.entry_tab[sidx];
            self.rebuildEntryStub(st, sidx);
            if (eslot.stub_kind == .none and eslot.addr < tables.END and tables.isExec32(base[eslot.addr])) {
                base[eslot.addr] &= ~tables.TRACE_BIT32;
            }
        }
        if (addr < tables.END and tables.isExec32(base[addr])) {
            base[addr] &= ~(tables.TRACE_BIT32 | tables.JIT_WATCH_BIT32);
        }
    }

    fn registerCodeCell(st: *Storage, addr: u32, id: u16) void {
        var idx: usize = (hashAddr(addr) >> 17) & CODE_OWNER_MASK;
        var first_free: ?usize = null;
        var probes: usize = 0;
        const word: usize = @intCast(id >> 6);
        const bit: u64 = @as(u64, 1) << @intCast(id & 63);
        while (probes < CODE_OWNER_SIZE) : (probes += 1) {
            const slot = &st.code_owner_tab[idx];
            if (slot.isEmpty()) {
                if (slot.addr == 0) {
                    const dst = first_free orelse idx;
                    st.code_owner_tab[dst] = .{ .addr = addr };
                    st.code_owner_tab[dst].any_watch[word] |= bit;
                    return;
                }
                if (first_free == null) first_free = idx;
            } else if (slot.addr == addr) {
                slot.any_watch[word] |= bit;
                return;
            }
            idx = (idx + 1) & CODE_OWNER_MASK;
        }
    }

    /// Rebuilds the Native Dispatch Stub for `slot_idx` and updates `jump_table[slot_idx]`.
    fn rebuildEntryStub(self: *JitTable, st: *Storage, slot_idx: u16) void {
        const arena = self.code_arena orelse return;
        const slot = &st.entry_tab[slot_idx];
        if (slot.disabled) {
            slot.stub_kind = .none;
            self.setJumpTableDisabled(slot_idx, slot.addr);
            return;
        }
        if (slot.dirty) {
            slot.stub_kind = .none;
            self.setJumpTableExit(slot_idx, slot.addr);
            return;
        }

        var act_ids: [MAX_VARIANTS]u16 = undefined;
        var act_n: usize = 0;
        for (0..slot.var_count) |vi| {
            const bid = slot.ids[vi];
            const b = &st.blocks[bid];
            if (!b.active) continue;
            if (!b.code_clean) {
                slot.dirty = true;
                slot.stub_kind = .none;
                self.setJumpTableExit(slot_idx, slot.addr);
                return;
            }
            act_ids[act_n] = bid;
            act_n += 1;
        }

        // Check optional polymorphic dynamic-JMP fallback block for this slot!
        var poly_off: ?usize = null;
        if (slot.poly_id != EMPTY_ID) {
            const pb = &st.blocks[slot.poly_id];
            if (pb.active) {
                if (!pb.code_clean) {
                    slot.dirty = true;
                    slot.stub_kind = .none;
                    self.setJumpTableExit(slot_idx, slot.addr);
                    return;
                }
                patchArenaRel32(arena, pb.bail_jmp_off, pb.bail_self_exit_off);
                poly_off = pb.code_off;
            } else {
                slot.poly_id = EMPTY_ID;
            }
        }

        if (act_n == 0) {
            if (poly_off) |po| {
                slot.stub_kind = .single;
                self.setJumpTableActive(slot_idx, po);
                return;
            }
            slot.stub_kind = .none;
            self.setJumpTableExit(slot_idx, slot.addr);
            return;
        }

        if (act_n == 1) {
            const b0 = &st.blocks[act_ids[0]];
            patchArenaRel32(arena, b0.bail_jmp_off, poly_off orelse b0.bail_self_exit_off);
            if (b0.can_self_loop) {
                patchArenaRel32(arena, b0.exit_jmp_off, if (poly_off == null) b0.loop_top_off else jumpTableOff(slot_idx));
            }
            slot.stub_kind = .single;
            self.setJumpTableActive(slot_idx, b0.code_off);
            return;
        }

        // For multi-variant slots, route self-looping c0->c0 traces through jump_table[slot_idx]
        // instead of their own loop_top so state-machine phase transitions chain natively with ZERO bails!
        for (0..act_n) |vi| {
            const bv = &st.blocks[act_ids[vi]];
            if (bv.can_self_loop) {
                patchArenaRel32(arena, bv.exit_jmp_off, jumpTableOff(slot_idx));
            }
        }

        // Strategy 1: Common `exact_chk` discriminator address across ALL active variants!
        {
            const b0 = &st.blocks[act_ids[0]];
            var best_addr: u32 = 0;
            var best_distinct: usize = 0;
            var best_exps: [MAX_VARIANTS]u32 = undefined;

            for (0..b0.exact_chk_n) |ei| {
                const cand_addr = b0.exact_chk_addr[ei];
                var vals: [MAX_VARIANTS]u32 = undefined;
                var all_have = true;
                for (0..act_n) |vi| {
                    const bv = &st.blocks[act_ids[vi]];
                    var found: ?u32 = null;
                    for (0..bv.exact_chk_n) |ej| {
                        if (bv.exact_chk_addr[ej] == cand_addr) {
                            found = bv.exact_chk_exp[ej];
                            break;
                        }
                    }
                    if (found) |fv| {
                        vals[vi] = fv;
                    } else {
                        all_have = false;
                        break;
                    }
                }
                if (!all_have) continue;
                var uniq: [MAX_VARIANTS]u32 = undefined;
                var uniq_n: usize = 0;
                for (0..act_n) |vi| {
                    var dup = false;
                    for (0..uniq_n) |ui| {
                        if (uniq[ui] == vals[vi]) {
                            dup = true;
                            break;
                        }
                    }
                    if (!dup) {
                        uniq[uniq_n] = vals[vi];
                        uniq_n += 1;
                    }
                }
                if (uniq_n > best_distinct) {
                    best_distinct = uniq_n;
                    best_addr = cand_addr;
                    best_exps = vals;
                }
            }

            if (best_distinct >= 2) {
                const start_pos = (self.code_pos + 15) & ~@as(usize, 15);
                if (start_pos + 2048 <= CODE_ARENA_BYTES) {
                    var a = X64Asm{
                        .buf = arena + start_pos,
                        .pos = 0,
                        .cap = CODE_ARENA_BYTES - start_pos,
                    };
                    a.movRI32(X64Asm.R10, best_addr);
                    a.load32Idx4(X64Asm.RAX, X64Asm.R13, X64Asm.R10, 0);
                    a.andRI32(X64Asm.RAX, STRIP_META_MASK);

                    var used = [_]bool{false} ** MAX_VARIANTS;
                    for (0..act_n) |vi| {
                        if (used[vi]) continue;
                        const gexp = best_exps[vi];
                        var grp: [MAX_VARIANTS]u16 = undefined;
                        var gn: usize = 0;
                        for (vi..act_n) |vj| {
                            if (!used[vj] and best_exps[vj] == gexp) {
                                used[vj] = true;
                                grp[gn] = act_ids[vj];
                                gn += 1;
                            }
                        }
                        // Chain variants inside this group natively
                        for (0..gn) |gi| {
                            const bg = &st.blocks[grp[gi]];
                            if (gi + 1 < gn) {
                                patchArenaRel32(arena, bg.bail_jmp_off, st.blocks[grp[gi + 1]].code_off);
                            } else {
                                patchArenaRel32(arena, bg.bail_jmp_off, poly_off orelse bg.bail_self_exit_off);
                            }
                        }
                        a.cmpRI32(X64Asm.RAX, gexp);
                        const jp = a.jccRel32(X64Asm.CC_E);
                        patchArenaRel32(arena, start_pos + jp, st.blocks[grp[0]].code_off);
                    }
                    if (poly_off) |po| {
                        const ep = a.jmpRel32();
                        patchArenaRel32(arena, start_pos + ep, po);
                    } else {
                        a.movRI32(X64Asm.RAX, slot.addr);
                        a.movRI32(X64Asm.RDX, 1);
                        const ep = a.jmpRel32();
                        patchArenaRel32(arena, start_pos + ep, self.exit_off);
                    }

                    if (!a.overflow) {
                        self.code_pos = start_pos + a.pos;
                        slot.stub_kind = .exact_switch;
                        self.setJumpTableActive(slot_idx, start_pos);
                        return;
                    }
                }
            }
        }

        // Strategy 2a: Common seg-0 JMP offset across ALL active variants (supports small & raw targets!).
        {
            const b0 = &st.blocks[act_ids[0]];
            var best_off: u8 = 0;
            var best_distinct: usize = 0;
            var best_any_small = false;
            var best_targets: [MAX_VARIANTS]u32 = undefined;

            for (0..b0.seg0_jmp_n) |ji| {
                const cand_off = b0.seg0_jmps[ji].off;
                var vals: [MAX_VARIANTS]u32 = undefined;
                var any_small = false;
                var all_have = true;
                for (0..act_n) |vi| {
                    const bv = &st.blocks[act_ids[vi]];
                    var found: ?SegJmp = null;
                    for (0..bv.seg0_jmp_n) |jj| {
                        if (bv.seg0_jmps[jj].off == cand_off) {
                            found = bv.seg0_jmps[jj];
                            break;
                        }
                    }
                    if (found) |fj| {
                        vals[vi] = fj.target;
                        if (fj.small) any_small = true;
                    } else {
                        all_have = false;
                        break;
                    }
                }
                if (!all_have) continue;
                var uniq: [MAX_VARIANTS]u32 = undefined;
                var uniq_n: usize = 0;
                for (0..act_n) |vi| {
                    var dup = false;
                    for (0..uniq_n) |ui| {
                        if (uniq[ui] == vals[vi]) {
                            dup = true;
                            break;
                        }
                    }
                    if (!dup) {
                        uniq[uniq_n] = vals[vi];
                        uniq_n += 1;
                    }
                }
                if (uniq_n > best_distinct) {
                    best_distinct = uniq_n;
                    best_off = cand_off;
                    best_any_small = any_small;
                    best_targets = vals;
                }
            }

            if (best_distinct >= 2) {
                const start_pos = (self.code_pos + 15) & ~@as(usize, 15);
                if (start_pos + 2048 <= CODE_ARENA_BYTES) {
                    var a = X64Asm{
                        .buf = arena + start_pos,
                        .pos = 0,
                        .cap = CODE_ARENA_BYTES - start_pos,
                    };
                    a.cmpRI32(X64Asm.RBX, tables.END - MAX_STEPS);
                    const p_oob = a.jccRel32(X64Asm.CC_AE);
                    a.load32Idx4(X64Asm.RAX, X64Asm.R13, X64Asm.RBX, @as(i32, best_off) * 4);

                    var p_zero: ?usize = null;
                    var p_jw: ?usize = null;
                    if (best_any_small) {
                        a.testRR32(X64Asm.RAX, X64Asm.RAX);
                        p_zero = a.jccRel32(X64Asm.CC_E);
                        const is_raw = a.jccRel32(X64Asm.CC_NS);
                        a.testRI32(X64Asm.RAX, tables.JIT_WATCH_BIT32);
                        p_jw = a.jccRel32(X64Asm.CC_NE);
                        a.shrRI32(X64Asm.RAX, tables.VAL_SHIFT32);
                        a.andRI32(X64Asm.RAX, 0xFF);
                        a.patchRel32(is_raw, a.pos);
                    }

                    var used = [_]bool{false} ** MAX_VARIANTS;
                    for (0..act_n) |vi| {
                        if (used[vi]) continue;
                        const gtgt = best_targets[vi];
                        var grp: [MAX_VARIANTS]u16 = undefined;
                        var gn: usize = 0;
                        for (vi..act_n) |vj| {
                            if (!used[vj] and best_targets[vj] == gtgt) {
                                used[vj] = true;
                                grp[gn] = act_ids[vj];
                                gn += 1;
                            }
                        }
                        for (0..gn) |gi| {
                            const bg = &st.blocks[grp[gi]];
                            if (gi + 1 < gn) {
                                patchArenaRel32(arena, bg.bail_jmp_off, st.blocks[grp[gi + 1]].code_off);
                            } else {
                                patchArenaRel32(arena, bg.bail_jmp_off, poly_off orelse bg.bail_self_exit_off);
                            }
                        }
                        a.cmpRI32(X64Asm.RAX, gtgt);
                        const jp = a.jccRel32(X64Asm.CC_E);
                        patchArenaRel32(arena, start_pos + jp, st.blocks[grp[0]].code_off);
                    }
                    if (poly_off) |po| {
                        const ep = a.jmpRel32();
                        patchArenaRel32(arena, start_pos + ep, po);
                        if (p_zero) |pz| {
                            a.patchRel32(pz, a.pos);
                            a.movRI32(X64Asm.RAX, slot.addr);
                            a.movRI32(X64Asm.RDX, 5);
                            const epz = a.jmpRel32();
                            patchArenaRel32(arena, start_pos + epz, self.exit_off);
                        }
                    } else {
                        if (p_zero) |pz| a.patchRel32(pz, a.pos);
                        a.movRI32(X64Asm.RAX, slot.addr);
                        a.movRI32(X64Asm.RDX, 5);
                        const ep = a.jmpRel32();
                        patchArenaRel32(arena, start_pos + ep, self.exit_off);
                    }

                    a.patchRel32(p_oob, a.pos);
                    if (p_jw) |pjw| a.patchRel32(pjw, a.pos);
                    a.movRI32(X64Asm.RAX, slot.addr);
                    a.movRI32(X64Asm.RDX, 3);
                    const ep2 = a.jmpRel32();
                    patchArenaRel32(arena, start_pos + ep2, self.exit_off);

                    if (!a.overflow) {
                        self.code_pos = start_pos + a.pos;
                        slot.stub_kind = .jmp_switch;
                        self.setJumpTableActive(slot_idx, start_pos);
                        return;
                    }
                }
            }
        }

        // Strategy 2b: Common seg-1 JMP offset across ALL active variants (e.g. c0=581143103 starting with MOVD!).
        {
            const b0 = &st.blocks[act_ids[0]];
            var all_seg1 = (b0.num_segs >= 2 and b0.seg1_jmp_n > 0);
            const common_moff = b0.movd_off0;
            if (all_seg1) {
                for (1..act_n) |vi| {
                    const bv = &st.blocks[act_ids[vi]];
                    if (bv.num_segs < 2 or bv.movd_off0 != common_moff or bv.seg1_jmp_n == 0) {
                        all_seg1 = false;
                        break;
                    }
                }
            }
            if (all_seg1) {
                var best_off: u8 = 0;
                var best_distinct: usize = 0;
                var best_any_small = false;
                var best_targets: [MAX_VARIANTS]u32 = undefined;

                for (0..b0.seg1_jmp_n) |ji| {
                    const cand_off = b0.seg1_jmps[ji].off;
                    var vals: [MAX_VARIANTS]u32 = undefined;
                    var any_small = false;
                    var all_have = true;
                    for (0..act_n) |vi| {
                        const bv = &st.blocks[act_ids[vi]];
                        var found: ?SegJmp = null;
                        for (0..bv.seg1_jmp_n) |jj| {
                            if (bv.seg1_jmps[jj].off == cand_off) {
                                found = bv.seg1_jmps[jj];
                                break;
                            }
                        }
                        if (found) |fj| {
                            vals[vi] = fj.target;
                            if (fj.small) any_small = true;
                        } else {
                            all_have = false;
                            break;
                        }
                    }
                    if (!all_have) continue;
                    var uniq: [MAX_VARIANTS]u32 = undefined;
                    var uniq_n: usize = 0;
                    for (0..act_n) |vi| {
                        var dup = false;
                        for (0..uniq_n) |ui| {
                            if (uniq[ui] == vals[vi]) {
                                dup = true;
                                break;
                            }
                        }
                        if (!dup) {
                            uniq[uniq_n] = vals[vi];
                            uniq_n += 1;
                        }
                    }
                    if (uniq_n > best_distinct) {
                        best_distinct = uniq_n;
                        best_off = cand_off;
                        best_any_small = any_small;
                        best_targets = vals;
                    }
                }

                if (best_distinct >= 2) {
                    const start_pos = (self.code_pos + 15) & ~@as(usize, 15);
                    if (start_pos + 2048 <= CODE_ARENA_BYTES) {
                        var a = X64Asm{
                            .buf = arena + start_pos,
                            .pos = 0,
                            .cap = CODE_ARENA_BYTES - start_pos,
                        };
                        // G8v17: Compute seg1 directly into R9 so 2-seg traces enter at seg1_ready_off (skips duplicate seg0->seg1 load!)
                        a.cmpRI32(X64Asm.RBX, tables.END - MAX_STEPS);
                        const p_oob0 = a.jccRel32(X64Asm.CC_AE);
                        a.load32Idx4(X64Asm.R9, X64Asm.R13, X64Asm.RBX, @as(i32, common_moff) * 4);
                        a.testRR32(X64Asm.R9, X64Asm.R9);
                        const p_m0 = a.jccRel32(X64Asm.CC_E);
                        const m_raw = a.jccRel32(X64Asm.CC_NS);
                        a.testRI32(X64Asm.R9, tables.JIT_WATCH_BIT32);
                        const p_mjw = a.jccRel32(X64Asm.CC_NE);
                        a.shrRI32(X64Asm.R9, tables.VAL_SHIFT32);
                        a.andRI32(X64Asm.R9, 0xFF);
                        a.patchRel32(m_raw, a.pos);
                        a.addRI32(X64Asm.R9, 1);
                        a.cmpRI32(X64Asm.R9, tables.END - MAX_STEPS);
                        const p_oob1 = a.jccRel32(X64Asm.CC_AE);
                        a.load32Idx4(X64Asm.RAX, X64Asm.R13, X64Asm.R9, @as(i32, best_off) * 4);

                        var p_zero: ?usize = null;
                        var p_jw: ?usize = null;
                        if (best_any_small) {
                            a.testRR32(X64Asm.RAX, X64Asm.RAX);
                            p_zero = a.jccRel32(X64Asm.CC_E);
                            const is_raw = a.jccRel32(X64Asm.CC_NS);
                            a.testRI32(X64Asm.RAX, tables.JIT_WATCH_BIT32);
                            p_jw = a.jccRel32(X64Asm.CC_NE);
                            a.shrRI32(X64Asm.RAX, tables.VAL_SHIFT32);
                            a.andRI32(X64Asm.RAX, 0xFF);
                            a.patchRel32(is_raw, a.pos);
                        }

                        var used = [_]bool{false} ** MAX_VARIANTS;
                        for (0..act_n) |vi| {
                            if (used[vi]) continue;
                            const gtgt = best_targets[vi];
                            var grp: [MAX_VARIANTS]u16 = undefined;
                            var gn: usize = 0;
                            for (vi..act_n) |vj| {
                                if (!used[vj] and best_targets[vj] == gtgt) {
                                    used[vj] = true;
                                    grp[gn] = act_ids[vj];
                                    gn += 1;
                                }
                            }
                            for (0..gn) |gi| {
                                const bg = &st.blocks[grp[gi]];
                                if (gi + 1 < gn) {
                                    patchArenaRel32(arena, bg.bail_jmp_off, st.blocks[grp[gi + 1]].code_off);
                                } else {
                                    patchArenaRel32(arena, bg.bail_jmp_off, poly_off orelse bg.bail_self_exit_off);
                                }
                            }
                            a.cmpRI32(X64Asm.RAX, gtgt);
                            const jp = a.jccRel32(X64Asm.CC_E);
                            const b_head = &st.blocks[grp[0]];
                            const target_off = if (b_head.seg1_ready_off != 0) b_head.seg1_ready_off else b_head.code_off;
                            patchArenaRel32(arena, start_pos + jp, target_off);
                        }
                        if (poly_off) |po| {
                            const poly_target = blk: {
                                if (slot.poly_id != EMPTY_ID) {
                                    const pb = &st.blocks[slot.poly_id];
                                    if (pb.num_segs == 2 and pb.movd_off0 == common_moff and pb.seg1_ready_off != 0) {
                                        break :blk pb.seg1_ready_off;
                                    }
                                }
                                break :blk po;
                            };
                            const ep = a.jmpRel32();
                            patchArenaRel32(arena, start_pos + ep, poly_target);
                            if (p_zero) |pz| {
                                a.patchRel32(pz, a.pos);
                                a.movRI32(X64Asm.RAX, slot.addr);
                                a.movRI32(X64Asm.RDX, 5);
                                const epz = a.jmpRel32();
                                patchArenaRel32(arena, start_pos + epz, self.exit_off);
                            }
                        } else {
                            if (p_zero) |pz| a.patchRel32(pz, a.pos);
                            a.movRI32(X64Asm.RAX, slot.addr);
                            a.movRI32(X64Asm.RDX, 5);
                            const ep = a.jmpRel32();
                            patchArenaRel32(arena, start_pos + ep, self.exit_off);
                        }

                        a.patchRel32(p_m0, a.pos);
                        a.movRI32(X64Asm.RAX, slot.addr);
                        a.movRI32(X64Asm.RDX, 4);
                        const ep_m0 = a.jmpRel32();
                        patchArenaRel32(arena, start_pos + ep_m0, self.exit_off);

                        a.patchRel32(p_oob0, a.pos);
                        a.patchRel32(p_mjw, a.pos);
                        a.patchRel32(p_oob1, a.pos);
                        if (p_jw) |pjw| a.patchRel32(pjw, a.pos);
                        a.movRI32(X64Asm.RAX, slot.addr);
                        a.movRI32(X64Asm.RDX, 3);
                        const ep2 = a.jmpRel32();
                        patchArenaRel32(arena, start_pos + ep2, self.exit_off);

                        if (!a.overflow) {
                            self.code_pos = start_pos + a.pos;
                            slot.stub_kind = .seg1_jmp_switch;
                            self.setJumpTableActive(slot_idx, start_pos);
                            return;
                        }
                    }
                }
            }
        }

        // Strategy 3: Zero-prologue native bail-chain v0 -> v1 -> ... -> poly/exit!
        for (0..act_n) |vi| {
            const b = &st.blocks[act_ids[vi]];
            if (vi + 1 < act_n) {
                patchArenaRel32(arena, b.bail_jmp_off, st.blocks[act_ids[vi + 1]].code_off);
            } else {
                patchArenaRel32(arena, b.bail_jmp_off, poly_off orelse b.bail_self_exit_off);
            }
        }
        slot.stub_kind = .chain;
        self.setJumpTableActive(slot_idx, st.blocks[act_ids[0]].code_off);
    }

    /// Invoked ONLY on ROT/CRZ data write to a JIT_WATCH_BIT32 executable cell!
    pub noinline fn onCodeDataWrite(self: *JitTable, addr: u32) void {
        if (self.active_count == 0) return;
        const st = self.storage orelse return;
        const slot = findCodeSlot(st, addr) orelse return;
        var any = false;
        for (0..MASK_WORDS) |w| {
            var m = slot.any_watch[w];
            while (m != 0) {
                const id: usize = w * 64 + @ctz(m);
                const b = &st.blocks[id];
                b.code_clean = false;
                b.diag_invals_data += 1;
                const sidx = b.slot_idx;
                if (!st.entry_tab[sidx].dirty) {
                    st.entry_tab[sidx].dirty = true;
                    self.setJumpTableExit(sidx, b.c0);
                }
                m &= m - 1;
                any = true;
            }
        }
        if (any) {
            self.stat_invals += 1;
            self.stat_invals_data += 1;
        }
    }

    pub noinline fn markAllDirty(self: *JitTable) void {
        if (self.active_count == 0) return;
        const st = self.storage orelse return;
        for (0..self.active_count) |id| {
            const b = &st.blocks[id];
            if (b.active) {
                b.code_clean = false;
                const sidx = b.slot_idx;
                if (!st.entry_tab[sidx].dirty) {
                    st.entry_tab[sidx].dirty = true;
                    self.setJumpTableExit(sidx, b.c0);
                }
            }
        }
    }

    const TouchEntry = struct {
        addr: u32,
        init_cell: u32,
        cur_cell: u32,
        count: u8,
        used_non_nop_exec: bool,
        used_nop: bool,
        used_ro_jmp: bool,
    };

    /// Periodic cold sampler invoked from `fastLoopFlat` at JMP targets and Corridor exits.
    pub noinline fn sampleAndCompile(
        self: *JitTable,
        base: [*]u32,
        corridors: *const Corridors32,
        c_in: u32,
        d_in: u32,
    ) bool {
        if (!SUPPORTED) return false;
        if (c_in >= tables.END or d_in >= tables.END) return false;
        const st = self.ensureStorage() orelse return false;

        if (findEntryIdx(st, c_in)) |sidx| {
            const eslot = &st.entry_tab[sidx];
            if (eslot.disabled) return false;
            if (eslot.dirty) {
                self.reverifySlot(st, sidx, base);
            }
            for (0..eslot.var_count) |vi| {
                const eid = eslot.ids[vi];
                const eb = &st.blocks[eid];
                if (eb.active and eb.code_clean and eb.matchesInlineExact(base)) {
                    eb.armWatches(base, true);
                    return true;
                }
            }
            if (eslot.var_count >= MAX_VARIANTS or eslot.compile_attempts >= 96) return false;
        }

        if (self.active_count >= MAX_TRACES) return false;

        const sidx: usize = (hashAddr(c_in) >> 20) & SAMPLE_MASK;
        const sslot = &st.samples[sidx];
        if (sslot.addr != c_in) {
            sslot.addr = c_in;
            sslot.hits = 1;
            sslot.fails = 0;
            return false;
        }
        if (sslot.fails >= 8) return false;
        sslot.hits +|= 1;
        if (sslot.hits < 4) return false;

        if (!self.compileAt(st, base, corridors, c_in, d_in)) {
            sslot.fails +|= 1;
            return false;
        }
        return true;
    }

    fn reverifySlot(self: *JitTable, st: *Storage, slot_idx: u16, base: [*]u32) void {
        const slot = &st.entry_tab[slot_idx];
        var any_clean = false;
        for (0..slot.var_count) |vi| {
            const b = &st.blocks[slot.ids[vi]];
            if (!b.active) continue;
            if (!b.code_clean) {
                b.diag_verify_calls += 1;
                if (!b.has_any_corr_owner and b.verifyLiveCode(base)) {
                    b.code_clean = true;
                    b.armWatches(base, !slot.disabled);
                    any_clean = true;
                } else {
                    b.diag_verify_fails += 1;
                    b.active = false;
                }
            } else {
                any_clean = true;
            }
        }
        if (slot.poly_id != EMPTY_ID) {
            const pb = &st.blocks[slot.poly_id];
            if (pb.active) {
                if (!pb.code_clean) {
                    pb.diag_verify_calls += 1;
                    if (!pb.has_any_corr_owner and pb.verifyLiveCode(base)) {
                        pb.code_clean = true;
                        pb.armWatches(base, !slot.disabled);
                        any_clean = true;
                    } else {
                        pb.diag_verify_fails += 1;
                        pb.active = false;
                        slot.poly_id = EMPTY_ID;
                    }
                } else {
                    any_clean = true;
                }
            } else {
                slot.poly_id = EMPTY_ID;
            }
        }
        slot.dirty = false;
        if (any_clean and !slot.disabled) {
            self.rebuildEntryStub(st, slot_idx);
        } else {
            self.setJumpTableExit(slot_idx, slot.addr);
        }
    }

    inline fn isLongSuper3(base: [*]const u32, c_in: u32, d_in: u32) bool {
        var c = c_in;
        var d = d_in;
        var gates: usize = 0;
        while (gates < corridor_mod.MIN_GATES) : (gates += 1) {
            if (c < tables.XLAT_N or c + 1 >= tables.END or d + 2 >= tables.END) return false;
            const cc = base[c];
            if ((cc >> tables.P2_SHIFT32) != tables.TK_NOP_P2) return false;
            if ((cc & (tables.CORR_BIT32 | tables.CODE_WATCH_BIT32)) != 0) return false;
            const c1 = base[c + 1];
            if (tables.kindTag32(c1) != tables.TK_JMP) return false;
            if ((c1 & tables.CODE_WATCH_BIT32) != 0) return false;
            if (base[d + 1] != c) return false;
            const p2 = base[d + 2];
            if (p2 < tables.XLAT_N or p2 >= tables.END) return false;
            const tc = base[p2];
            if (!tables.isExec32(tc) or (tc & (tables.CORR_BIT32 | tables.CODE_WATCH_BIT32)) != 0) return false;
            c = p2 + 1;
            d += 3;
        }
        return true;
    }

    fn compileAt(
        self: *JitTable,
        st: *Storage,
        base: [*]u32,
        corridors: *const Corridors32,
        c_in: u32,
        d_in: u32,
    ) bool {
        if (self.active_count >= MAX_TRACES) return false;
        self.stat_samples += 1;

        const c0_raw = base[c_in];
        if (!tables.isExec32(c0_raw)) return false;
        // Strict Corridor-JIT separation: never start on corridor-owned code or Super3 gates!
        if ((c0_raw & (tables.CORR_BIT32 | tables.CODE_WATCH_BIT32)) != 0) return false;
        if (isLongSuper3(base, c_in, d_in)) return false;

        // Dry-run up to MAX_STEPS without mutating base[].
        var touches: [MAX_STEPS * 2]TouchEntry = undefined;
        var touch_n: usize = 0;

        var jmps: [MAX_JMPS]JmpCheck = undefined;
        var jmp_n: usize = 0;
        var data_ops: [MAX_DATA_OPS]DataOp = undefined;
        var data_n: usize = 0;
        var data_addrs: [MAX_DATA_OPS]u32 = undefined;
        var exec_read_addrs: [MAX_JMPS + MAX_SEGS]u32 = undefined;
        var exec_read_n: usize = 0;

        var seg_lens: [MAX_SEGS]u8 = [_]u8{0} ** MAX_SEGS;
        var movd_offs: [MAX_SEGS]u8 = [_]u8{0} ** MAX_SEGS;
        var d_bases: [MAX_SEGS]u32 = [_]u32{0} ** MAX_SEGS;
        d_bases[0] = d_in;
        var cur_seg: u8 = 0;
        var d_off: u8 = 0;
        var c: u32 = c_in;

        var best_L: u8 = 0;
        var best_end_c: u32 = 0;
        var best_num_segs: u8 = 0;
        var best_seg_lens: [MAX_SEGS]u8 = [_]u8{0} ** MAX_SEGS;
        var best_movd_offs: [MAX_SEGS]u8 = [_]u8{0} ** MAX_SEGS;
        var best_jmp_n: u8 = 0;
        var best_data_n: u8 = 0;
        var best_touches: [MAX_STEPS * 2]TouchEntry = undefined;
        var best_touch_n: usize = 0;
        var last_rej: u8 = 0;

        var s: u8 = 0;
        while (s < MAX_STEPS) : (s += 1) {
            if (c >= tables.END) break;
            const d_cur = d_bases[cur_seg] + d_off;
            if (d_cur >= tables.END - MAX_STEPS) break;

            var ti: ?usize = null;
            for (0..touch_n) |k| {
                if (touches[k].addr == c) {
                    ti = k;
                    break;
                }
            }
            const cell: u32 = if (ti) |k| touches[k].cur_cell else base[c];
            if (!tables.isExec32(cell)) break;
            if ((cell & (tables.CORR_BIT32 | tables.CODE_WATCH_BIT32)) != 0) break;
            if (s > 0 and isLongSuper3(base, c, d_cur)) break;

            const kind = tables.kind32(cell);
            switch (kind) {
                .nop => {
                    const k_idx = ti orelse blk: {
                        if (touch_n >= touches.len) break;
                        touches[touch_n] = .{
                            .addr = c,
                            .init_cell = cell,
                            .cur_cell = cell,
                            .count = 0,
                            .used_non_nop_exec = false,
                            .used_nop = false,
                            .used_ro_jmp = false,
                        };
                        touch_n += 1;
                        break :blk touch_n - 1;
                    };
                    touches[k_idx].cur_cell = tables.encrypt32(cell);
                    touches[k_idx].count += 1;
                    touches[k_idx].used_nop = true;
                    c += 1;
                    d_off += 1;
                },
                .jmp => {
                    if (jmp_n >= MAX_JMPS) break;
                    var aliased = false;
                    for (0..data_n) |dk| {
                        if (data_addrs[dk] == d_cur) {
                            aliased = true;
                            break;
                        }
                    }
                    if (aliased) break;

                    const p = base[d_cur];
                    if (p == 0) break;
                    const target = tables.rawValue32(p);
                    if (target >= tables.END) break;
                    if (tables.isExec32(p)) {
                        if ((p & tables.JIT_WATCH_BIT32) != 0) {
                            last_rej = 5;
                            break;
                        }
                        if (exec_read_n < exec_read_addrs.len) {
                            exec_read_addrs[exec_read_n] = d_cur;
                            exec_read_n += 1;
                        }
                    }

                    const j_idx = ti orelse blk: {
                        if (touch_n >= touches.len) break;
                        touches[touch_n] = .{
                            .addr = c,
                            .init_cell = cell,
                            .cur_cell = cell,
                            .count = 0,
                            .used_non_nop_exec = false,
                            .used_nop = false,
                            .used_ro_jmp = true,
                        };
                        touch_n += 1;
                        break :blk touch_n - 1;
                    };
                    touches[j_idx].used_ro_jmp = true;

                    var tti: ?usize = null;
                    for (0..touch_n) |k| {
                        if (touches[k].addr == target) {
                            tti = k;
                            break;
                        }
                    }
                    const tcell: u32 = if (tti) |k| touches[k].cur_cell else base[target];
                    if (!tables.isExec32(tcell)) break;
                    if ((tcell & tables.CODE_WATCH_BIT32) != 0 and corridors.findCodeOwnerInfo(target) == null) break;
                    const tk_idx = tti orelse blk: {
                        if (touch_n >= touches.len) break;
                        touches[touch_n] = .{
                            .addr = target,
                            .init_cell = tcell,
                            .cur_cell = tcell,
                            .count = 0,
                            .used_non_nop_exec = false,
                            .used_nop = false,
                            .used_ro_jmp = false,
                        };
                        touch_n += 1;
                        break :blk touch_n - 1;
                    };
                    touches[tk_idx].cur_cell = tables.encrypt32(tcell);
                    touches[tk_idx].count += 1;

                    jmps[jmp_n] = .{
                        .seg = cur_seg,
                        .off = d_off,
                        .small = target < tables.XLAT_N,
                        .target = target,
                    };
                    jmp_n += 1;
                    c = target + 1;
                    d_off += 1;
                },
                .movd => {
                    if (cur_seg + 1 >= MAX_SEGS) break;
                    if (d_cur == c) break;
                    var aliased = false;
                    for (0..data_n) |dk| {
                        if (data_addrs[dk] == d_cur) {
                            aliased = true;
                            break;
                        }
                    }
                    if (aliased) break;
                    const x = base[d_cur];
                    if (x == 0) break;
                    if (tables.isExec32(x)) {
                        if ((x & tables.JIT_WATCH_BIT32) != 0) {
                            last_rej = 5;
                            break;
                        }
                        if (exec_read_n < exec_read_addrs.len) {
                            exec_read_addrs[exec_read_n] = d_cur;
                            exec_read_n += 1;
                        }
                    }

                    const k_idx = ti orelse blk: {
                        if (touch_n >= touches.len) break;
                        touches[touch_n] = .{
                            .addr = c,
                            .init_cell = cell,
                            .cur_cell = cell,
                            .count = 0,
                            .used_non_nop_exec = false,
                            .used_nop = false,
                            .used_ro_jmp = false,
                        };
                        touch_n += 1;
                        break :blk touch_n - 1;
                    };
                    touches[k_idx].cur_cell = tables.encrypt32(cell);
                    touches[k_idx].count += 1;
                    touches[k_idx].used_non_nop_exec = true;

                    movd_offs[cur_seg] = d_off;
                    seg_lens[cur_seg] = d_off + 1;
                    cur_seg += 1;
                    d_bases[cur_seg] = tables.rawValue32(x) + 1;
                    d_off = 0;
                    c += 1;
                },
                .rot, .crz => {
                    if (data_n >= MAX_DATA_OPS) break;
                    if (d_cur == c) break;
                    const x = base[d_cur];
                    if (x == 0) break;
                    if ((x & (tables.TAG_EXEC32 | tables.CODE_WATCH_BIT32 | tables.JIT_WATCH_BIT32)) > tables.TAG_EXEC32) {
                        last_rej = 5;
                        break;
                    }

                    const k_idx = ti orelse blk: {
                        if (touch_n >= touches.len) break;
                        touches[touch_n] = .{
                            .addr = c,
                            .init_cell = cell,
                            .cur_cell = cell,
                            .count = 0,
                            .used_non_nop_exec = false,
                            .used_nop = false,
                            .used_ro_jmp = false,
                        };
                        touch_n += 1;
                        break :blk touch_n - 1;
                    };
                    touches[k_idx].cur_cell = tables.encrypt32(cell);
                    touches[k_idx].count += 1;
                    touches[k_idx].used_non_nop_exec = true;

                    data_ops[data_n] = .{
                        .seg = cur_seg,
                        .off = d_off,
                        .kind = if (kind == .rot) .rot else .crz,
                    };
                    data_addrs[data_n] = d_cur;
                    data_n += 1;
                    c += 1;
                    d_off += 1;
                },
                else => break,
            }

            // Evaluate whether prefix 0..s is a valid G8v5 Live-Memory Trace!
            const cur_len: u8 = s + 1;
            const is_closed_loop = (c == c_in);
            var is_clean_loop = false;
            if (is_closed_loop) {
                is_clean_loop = true;
                for (0..touch_n) |k| {
                    const te = touches[k];
                    if (te.used_non_nop_exec or te.used_ro_jmp) {
                        const is_p2 = (te.init_cell & tables.P2_BIT32) != 0;
                        const sr = (te.count == 0) or (is_p2 and (te.count & 1) == 0);
                        if (!sr) {
                            is_clean_loop = false;
                            break;
                        }
                    }
                }
            }
            const next_d_cur = d_bases[cur_seg] + d_off;
            const hits_corridor = (c < tables.END and ((base[c] & (tables.CORR_BIT32 | tables.CODE_WATCH_BIT32)) != 0 or isLongSuper3(base, c, next_d_cur)));
            if (cur_len >= 2 and (cur_len >= 4 or is_closed_loop or data_n > 0 or cur_seg > 0 or hits_corridor)) {
                var valid = true;
                var w_cnt: usize = 0;
                var le_cnt: usize = 0;
                var dn_cnt: usize = 0;
                var rj_cnt: usize = 0;
                var ec_cnt: usize = 0;

                for (0..touch_n) |k| {
                    const te = touches[k];
                    const is_p2 = (te.init_cell & tables.P2_BIT32) != 0;
                    const self_restored = (te.count == 0) or (is_p2 and (te.count & 1) == 0);
                    w_cnt += 1;
                    if (self_restored) {
                        if (te.count == 0 and te.used_ro_jmp and !te.used_nop and !te.used_non_nop_exec) {
                            rj_cnt += 1;
                        } else if (!te.used_non_nop_exec and !te.used_ro_jmp and (!te.used_nop or tables.isAlwaysNop32(te.init_cell))) {
                            // Pure P2_ZERO always_nop or pure_target: ZERO check, ZERO write!
                        } else {
                            ec_cnt += 1;
                        }
                    } else {
                        // Mutating cell: corridor-watched code cells are natively supported via 1-insn dirty_mask bit OR!
                        if (!te.used_non_nop_exec and !te.used_ro_jmp) {
                            if (te.used_nop and !tables.isAlwaysNop32(te.init_cell)) {
                                if (te.count == 1) {
                                    dn_cnt += 1;
                                    le_cnt += 1;
                                } else {
                                    ec_cnt += 1;
                                    le_cnt += 1;
                                }
                            } else {
                                le_cnt += 1;
                            }
                        } else {
                            ec_cnt += 1;
                            le_cnt += 1;
                        }
                    }
                }

                if (valid and (w_cnt > MAX_WATCH or le_cnt > MAX_LIVE_ENC or dn_cnt > MAX_DYN_NOP or rj_cnt > MAX_RO_JMP or ec_cnt > MAX_EXACT_CHK)) {
                    valid = false;
                    last_rej = 4;
                }
                if (valid) {
                    for (0..touch_n) |k| {
                        const wa = touches[k].addr;
                        for (0..data_n) |dk| {
                            if (data_addrs[dk] == wa) {
                                valid = false;
                                last_rej = 5;
                                break;
                            }
                        }
                        if (!valid) break;
                        for (0..exec_read_n) |ek| {
                            if (exec_read_addrs[ek] == wa) {
                                valid = false;
                                last_rej = 5;
                                break;
                            }
                        }
                        if (!valid) break;
                    }

                    if (valid) {
                        const num_segs: usize = @as(usize, cur_seg) + 1;
                        var tmp_lens = seg_lens;
                        tmp_lens[cur_seg] = d_off;

                        best_L = cur_len;
                        best_end_c = c;
                        best_num_segs = @intCast(num_segs);
                        best_seg_lens = tmp_lens;
                        best_movd_offs = movd_offs;
                        best_jmp_n = @intCast(jmp_n);
                        best_data_n = @intCast(data_n);
                        best_touch_n = touch_n;
                        for (0..touch_n) |k| best_touches[k] = touches[k];
                    }
                }
            }

            if (is_clean_loop or hits_corridor) break;
        }

        if (best_L == 0) {
            switch (last_rej) {
                1 => self.stat_rej_watch_conflict += 1,
                2 => self.stat_rej_not_always_nop += 1,
                3 => self.stat_rej_nonnop += 1,
                4 => self.stat_rej_limits += 1,
                5 => self.stat_rej_d_overlap += 1,
                else => self.stat_rej_short += 1,
            }
            return false;
        }

        const id: u16 = @intCast(self.active_count);
        if (id >= MAX_TRACES) return false;

        const b = &st.blocks[id];
        var wn: u8 = 0;
        var len_live: u8 = 0;
        var dn_n: u8 = 0;
        var rj_n: u8 = 0;
        var ec_n: u8 = 0;
        var le_p2_n: u8 = 0;
        var le_exact_n: u8 = 0;
        var le_next_n: u8 = 0;
        var has_exact_mutating = false;
        var has_any_corr_owner = false;

        var live_encs: [MAX_LIVE_ENC]LiveEnc = undefined;
        var dyn_nops: [MAX_DYN_NOP]u32 = undefined;
        var ro_jmps: [MAX_RO_JMP]u32 = undefined;
        var exact_chks: [MAX_EXACT_CHK]ExactCheck = undefined;

        for (0..best_touch_n) |k| {
            const te = best_touches[k];
            const is_p2 = (te.init_cell & tables.P2_BIT32) != 0;
            const self_restored = (te.count == 0) or (is_p2 and (te.count & 1) == 0);
            const init_stripped = te.init_cell & STRIP_META_MASK;
            const final_stripped = te.cur_cell & STRIP_META_MASK;

            if (self_restored) {
                if (te.count == 0 and te.used_ro_jmp and !te.used_nop and !te.used_non_nop_exec) {
                    b.watch_addr[wn] = te.addr;
                    b.watch_exp[wn] = 0;
                    b.watch_kind[wn] = .is_exec;
                    wn += 1;
                    ro_jmps[rj_n] = te.addr;
                    rj_n += 1;
                } else if (!te.used_non_nop_exec and !te.used_ro_jmp and (!te.used_nop or tables.isAlwaysNop32(te.init_cell))) {
                    b.watch_addr[wn] = te.addr;
                    b.watch_exp[wn] = 0;
                    b.watch_kind[wn] = if (te.used_nop) .always_nop else .is_exec;
                    wn += 1;
                } else {
                    b.watch_addr[wn] = te.addr;
                    b.watch_exp[wn] = 0;
                    b.watch_kind[wn] = .is_exec;
                    wn += 1;
                    exact_chks[ec_n] = .{ .addr = te.addr, .exp = init_stripped };
                    b.exact_chk_addr[ec_n] = te.addr;
                    b.exact_chk_exp[ec_n] = init_stripped;
                    ec_n += 1;
                }
            } else {
                const cowner = corridors.findCodeOwnerInfo(te.addr);
                if (cowner != null) has_any_corr_owner = true;
                if (!te.used_non_nop_exec and !te.used_ro_jmp) {
                    if (te.used_nop and !tables.isAlwaysNop32(te.init_cell)) {
                        if (te.count == 1) {
                            b.watch_addr[wn] = te.addr;
                            b.watch_exp[wn] = 0;
                            b.watch_kind[wn] = .is_exec;
                            wn += 1;
                            dyn_nops[dn_n] = te.addr;
                            dn_n += 1;
                            live_encs[len_live] = .{
                                .addr = te.addr,
                                .kind = .next_step,
                                .count = 1,
                                .val = 0,
                                .has_corr_owner = cowner != null,
                                .corr_block_id = if (cowner) |co| co.block_id else 0,
                                .corr_gate_idx = if (cowner) |co| co.gate_idx else 0,
                            };
                            len_live += 1;
                            le_next_n += 1;
                        } else {
                            b.watch_addr[wn] = te.addr;
                            b.watch_exp[wn] = 0;
                            b.watch_kind[wn] = .is_exec;
                            wn += 1;
                            exact_chks[ec_n] = .{ .addr = te.addr, .exp = init_stripped };
                            b.exact_chk_addr[ec_n] = te.addr;
                            b.exact_chk_exp[ec_n] = init_stripped;
                            ec_n += 1;
                            live_encs[len_live] = .{
                                .addr = te.addr,
                                .kind = .exact_xor,
                                .count = te.count,
                                .val = init_stripped ^ final_stripped,
                                .has_corr_owner = cowner != null,
                                .corr_block_id = if (cowner) |co| co.block_id else 0,
                                .corr_gate_idx = if (cowner) |co| co.gate_idx else 0,
                            };
                            len_live += 1;
                            le_exact_n += 1;
                            has_exact_mutating = true;
                        }
                    } else if (is_p2) {
                        const cA = init_stripped;
                        const cB = tables.encrypt32(cA);
                        const raw_v = tables.rawValue32(te.init_cell);
                        const is_always_nop = tables.isAlwaysNop32(te.init_cell);
                        const is_pure_jmp_tgt = !is_always_nop and !te.used_nop and !te.used_non_nop_exec and !te.used_ro_jmp and
                            raw_v >= 33 and raw_v <= 126 and
                            cycleHasNoJmpMovd(te.init_cell) and
                            findEntryIdx(st, te.addr) == null and
                            (if (findCodeSlot(st, te.addr)) |cs| !cs.inspected else true);
                        const deferrable = (cowner == null) and raw_v >= 33 and raw_v <= 126 and (is_always_nop or is_pure_jmp_tgt);
                        b.watch_addr[wn] = te.addr;
                        b.watch_exp[wn] = cA;
                        b.watch_kind[wn] = .p2_pair;
                        wn += 1;
                        live_encs[len_live] = .{
                            .addr = te.addr,
                            .kind = .p2_xor,
                            .count = 1,
                            .val = cA ^ cB,
                            .has_corr_owner = cowner != null,
                            .can_defer = deferrable,
                            .defer_non_nop = deferrable and !is_always_nop,
                            .corr_block_id = if (cowner) |co| co.block_id else 0,
                            .corr_gate_idx = if (cowner) |co| co.gate_idx else 0,
                        };
                        len_live += 1;
                        le_p2_n += 1;
                    } else {
                        const raw_v = tables.rawValue32(te.init_cell);
                        const is_always_nop = tables.isAlwaysNop32(te.init_cell);
                        const is_pure_jmp_tgt = !is_always_nop and !te.used_nop and !te.used_non_nop_exec and !te.used_ro_jmp and
                            raw_v >= 33 and raw_v <= 126 and
                            cycleHasNoJmpMovd(te.init_cell) and
                            findEntryIdx(st, te.addr) == null and
                            (if (findCodeSlot(st, te.addr)) |cs| !cs.inspected else true);
                        const deferrable = (cowner == null) and raw_v >= 33 and raw_v <= 126 and (is_always_nop or is_pure_jmp_tgt);
                        b.watch_addr[wn] = te.addr;
                        b.watch_exp[wn] = 0;
                        b.watch_kind[wn] = if (te.used_nop or (deferrable and is_always_nop)) .always_nop else .is_exec;
                        wn += 1;
                        live_encs[len_live] = .{
                            .addr = te.addr,
                            .kind = .next_step,
                            .count = te.count,
                            .val = 0,
                            .has_corr_owner = cowner != null,
                            .can_defer = deferrable,
                            .defer_non_nop = deferrable and !is_always_nop,
                            .corr_block_id = if (cowner) |co| co.block_id else 0,
                            .corr_gate_idx = if (cowner) |co| co.gate_idx else 0,
                        };
                        len_live += 1;
                        le_next_n += 1;
                    }
                } else {
                    b.watch_addr[wn] = te.addr;
                    b.watch_exp[wn] = 0;
                    b.watch_kind[wn] = .is_exec;
                    wn += 1;
                    exact_chks[ec_n] = .{ .addr = te.addr, .exp = init_stripped };
                    b.exact_chk_addr[ec_n] = te.addr;
                    b.exact_chk_exp[ec_n] = init_stripped;
                    ec_n += 1;
                    live_encs[len_live] = .{
                        .addr = te.addr,
                        .kind = .exact_xor,
                        .count = te.count,
                        .val = init_stripped ^ final_stripped,
                        .has_corr_owner = cowner != null,
                        .corr_block_id = if (cowner) |co| co.block_id else 0,
                        .corr_gate_idx = if (cowner) |co| co.gate_idx else 0,
                    };
                    len_live += 1;
                    le_exact_n += 1;
                    has_exact_mutating = true;
                }
            }
        }

        // Capture up to 8 seg-0 and seg-1 JMPs (including small targets!) for native O(1) dispatch stubs,
        // plus full JMP list for polymorphic divergence detection.
        var s0_jn: u8 = 0;
        var s1_jn: u8 = 0;
        for (jmps[0..best_jmp_n], 0..) |jc, ji| {
            b.all_jmps[ji] = jc;
            if (jc.seg == 0 and s0_jn < 8) {
                b.seg0_jmps[s0_jn] = .{ .off = jc.off, .small = jc.small, .target = jc.target };
                s0_jn += 1;
            } else if (jc.seg == 1 and s1_jn < 8) {
                b.seg1_jmps[s1_jn] = .{ .off = jc.off, .small = jc.small, .target = jc.target };
                s1_jn += 1;
            }
        }

        sortU32(ro_jmps[0..rj_n]);
        sortU32(dyn_nops[0..dn_n]);
        sortExactChks(exact_chks[0..ec_n]);
        sortLiveEncs(live_encs[0..len_live]);

        const can_self_loop = (best_end_c == c_in) and !has_exact_mutating;
        const end_is_corr = (best_end_c < tables.END) and ((base[best_end_c] & tables.CORR_BIT32) != 0);
        const end_corr_id: u16 = if (end_is_corr) corridors.findEntryId(best_end_c) else EMPTY_ID;

        const ins = ensureEntrySlot(st, c_in) orelse return false;
        const slot = ins.slot;
        const slot_idx = ins.idx;

        var imm_encs: [MAX_LIVE_ENC]LiveEnc = undefined;
        var imm_n: usize = 0;
        var defer_slot_idx: ?u8 = null;
        var def_cnt: usize = 0;
        for (live_encs[0..len_live]) |le| {
            if (le.can_defer) def_cnt += 1;
        }
        if (def_cnt >= 2 and self.defer_count < MAX_DEFER_SLOTS) {
            const ds_idx: u8 = @intCast(self.defer_count);
            const ds = &st.defer_slots[ds_idx];
            ds.hits = 0;
            var dn: u8 = 0;
            for (live_encs[0..len_live]) |le| {
                if (le.can_defer) {
                    ds.encs[dn] = .{
                        .addr = le.addr,
                        .val = le.val,
                        .count = le.count,
                        .is_p2 = (le.kind == .p2_xor),
                    };
                    dn += 1;
                } else {
                    imm_encs[imm_n] = le;
                    imm_n += 1;
                }
            }
            ds.len = dn;
            defer_slot_idx = ds_idx;
        } else {
            @memcpy(imm_encs[0..len_live], live_encs[0..len_live]);
            imm_n = len_live;
        }

        const emit_slot_steps = self.diag_enabled or slot.var_count >= 4 or slot.compile_attempts >= 16;
        const emitted = self.emitTraceX64(
            b,
            &slot.steps,
            emit_slot_steps,
            c_in,
            best_end_c,
            can_self_loop,
            end_is_corr,
            end_corr_id,
            null,
            defer_slot_idx,
            best_L,
            best_num_segs,
            &best_seg_lens,
            &best_movd_offs,
            jmps[0..best_jmp_n],
            data_ops[0..best_data_n],
            ro_jmps[0..rj_n],
            dyn_nops[0..dn_n],
            exact_chks[0..ec_n],
            imm_encs[0..imm_n],
        ) orelse return false;
        if (defer_slot_idx != null) self.defer_count += 1;

        slot.ids[slot.var_count] = id;
        slot.var_count += 1;

        b.code_off = emitted.code_off;
        b.loop_top_off = emitted.loop_top_off;
        b.seg1_ready_off = emitted.seg1_ready_off;
        b.bail_jmp_off = emitted.bail_jmp_off;
        b.bail_self_exit_off = emitted.bail_self_exit_off;
        b.exit_jmp_off = emitted.exit_jmp_off;
        b.exit_budget_off = emitted.exit_budget_off;
        b.c0 = c_in;
        b.end_c = best_end_c;
        b.slot_idx = slot_idx;
        b.step_count = best_L;
        b.watch_n = wn;
        b.exact_chk_n = ec_n;
        b.seg0_jmp_n = s0_jn;
        b.seg1_jmp_n = s1_jn;
        b.movd_off0 = best_movd_offs[0];
        b.num_segs = best_num_segs;
        b.jmp_n = best_jmp_n;
        b.data_n = best_data_n;
        b.dyn_nop_n = dn_n;
        b.ro_jmp_n = rj_n;
        b.live_enc_n = len_live;
        b.le_p2_n = le_p2_n;
        b.le_exact_n = le_exact_n;
        b.le_next_n = le_next_n;
        b.le_def_n = if (defer_slot_idx) |ds_idx| st.defer_slots[ds_idx].len else 0;
        b.le_imm_n = @intCast(imm_n);
        b.defer_slot_id = if (defer_slot_idx) |ds_idx| ds_idx else EMPTY_ID;
        var corr_cnt: u8 = 0;
        for (live_encs[0..len_live]) |le| {
            if (le.has_corr_owner) corr_cnt += 1;
        }
        b.le_corr_n = corr_cnt;
        var rn: u8 = 0;
        var cn: u8 = 0;
        for (data_ops[0..best_data_n]) |dop| {
            if (dop.kind == .rot) rn += 1 else cn += 1;
        }
        b.rot_n = rn;
        b.crz_n = cn;
        for (0..len_live) |li| {
            b.live_enc_addr[li] = live_encs[li].addr;
            b.live_enc_kind[li] = live_encs[li].kind;
            b.live_enc_corr[li] = live_encs[li].has_corr_owner;
        }
        b.can_self_loop = can_self_loop;
        b.has_any_corr_owner = has_any_corr_owner;
        b.is_poly = false;
        b.active = true;
        b.code_clean = true;

        // Evict any earlier trace that deferred a non-always_nop cell we now inspect!
        if (findCodeSlot(st, c_in)) |cs| {
            if (cs.deferred_non_nop) self.evictDeferredNonNop(base, c_in);
        }
        for (exact_chks[0..ec_n]) |ec| {
            if (findCodeSlot(st, ec.addr)) |cs| {
                if (cs.deferred_non_nop) self.evictDeferredNonNop(base, ec.addr);
            }
        }
        for (ro_jmps[0..rj_n]) |rj| {
            if (findCodeSlot(st, rj)) |cs| {
                if (cs.deferred_non_nop) self.evictDeferredNonNop(base, rj);
            }
        }
        for (dyn_nops[0..dn_n]) |dn| {
            if (findCodeSlot(st, dn)) |cs| {
                if (cs.deferred_non_nop) self.evictDeferredNonNop(base, dn);
            }
        }

        for (0..wn) |i| {
            registerCodeCell(st, b.watch_addr[i], id);
        }
        if (findCodeSlotMut(st, c_in)) |cs| cs.inspected = true;
        for (exact_chks[0..ec_n]) |ec| {
            if (findCodeSlotMut(st, ec.addr)) |cs| cs.inspected = true;
        }
        for (ro_jmps[0..rj_n]) |rj| {
            if (findCodeSlotMut(st, rj)) |cs| cs.inspected = true;
        }
        for (dyn_nops[0..dn_n]) |dn| {
            if (findCodeSlotMut(st, dn)) |cs| cs.inspected = true;
        }
        if (defer_slot_idx != null) {
            for (live_encs[0..len_live]) |le| {
                if (le.defer_non_nop) {
                    if (findCodeSlotMut(st, le.addr)) |cs| cs.deferred_non_nop = true;
                }
            }
        }
        b.armWatches(base, !slot.disabled);

        // Direct native chaining:
        // (1) If `best_end_c` already has an EntrySlot (including `best_end_c == c_in`!), patch this block's exit_jmp!
        const arena = self.code_arena.?;
        if (!can_self_loop) {
            if (findEntryIdx(st, best_end_c)) |target_sidx| {
                patchArenaRel32(arena, b.exit_jmp_off, jumpTableOff(target_sidx));
            }
        }
        // (2) If this created a new EntrySlot at `c_in`, patch all existing blocks ending at `c_in`!
        if (ins.is_new) {
            for (0..self.active_count) |oid| {
                const ob = &st.blocks[oid];
                if (ob.active and !ob.can_self_loop and !ob.is_poly and ob.end_c == c_in) {
                    patchArenaRel32(arena, ob.exit_jmp_off, jumpTableOff(slot_idx));
                }
            }
        }

        // Rebuild this slot's Native Dispatch Stub and update jump_table[slot_idx]!
        self.rebuildEntryStub(st, slot_idx);

        if (self.last_c == c_in) self.last_slot_idx = slot_idx;

        self.active_count += 1;
        self.stat_compiles += 1;
        return true;
    }

    /// Compile a polymorphic fallback trace for a megamorphic EntrySlot (`var_count >= 6`).
    /// Traces the shared prefix up to the first diverging JMP (`>= 3` distinct targets across variants),
    /// then emits a native dynamic-JMP terminator that chains via `direct_chain_off` with ZERO bails!
    fn tryCompilePoly(
        self: *JitTable,
        st: *Storage,
        base: [*]u32,
        corridors: *const Corridors32,
        slot_idx: u16,
        c_in: u32,
        d_in: u32,
    ) bool {
        if (self.active_count >= MAX_TRACES) return false;
        const eslot = &st.entry_tab[slot_idx];
        if (eslot.poly_id != EMPTY_ID or eslot.disabled) return false;
        if (c_in >= tables.END or d_in >= tables.END) return false;
        const c0_raw = base[c_in];
        if (!tables.isExec32(c0_raw)) return false;
        if ((c0_raw & (tables.CORR_BIT32 | tables.CODE_WATCH_BIT32)) != 0) return false;

        var touches: [MAX_STEPS * 2]TouchEntry = undefined;
        var touch_n: usize = 0;
        var jmps: [MAX_JMPS]JmpCheck = undefined;
        var jmp_n: usize = 0;
        var data_ops: [MAX_DATA_OPS]DataOp = undefined;
        var data_n: usize = 0;
        var data_addrs: [MAX_DATA_OPS]u32 = undefined;
        var exec_read_addrs: [MAX_JMPS + MAX_SEGS]u32 = undefined;
        var exec_read_n: usize = 0;

        var seg_lens: [MAX_SEGS]u8 = [_]u8{0} ** MAX_SEGS;
        var movd_offs: [MAX_SEGS]u8 = [_]u8{0} ** MAX_SEGS;
        var d_bases: [MAX_SEGS]u32 = [_]u32{0} ** MAX_SEGS;
        d_bases[0] = d_in;
        var cur_seg: u8 = 0;
        var d_off: u8 = 0;
        var c: u32 = c_in;

        var found_dyn = false;
        var dyn_c: u32 = 0;
        var prefix_L: u8 = 0;

        var s: u8 = 0;
        while (s < MAX_STEPS) : (s += 1) {
            if (c >= tables.END) break;
            const d_cur = d_bases[cur_seg] + d_off;
            if (d_cur >= tables.END - MAX_STEPS) break;

            var ti: ?usize = null;
            for (0..touch_n) |k| {
                if (touches[k].addr == c) {
                    ti = k;
                    break;
                }
            }
            const cell: u32 = if (ti) |k| touches[k].cur_cell else base[c];
            if (!tables.isExec32(cell)) break;
            if ((cell & (tables.CORR_BIT32 | tables.CODE_WATCH_BIT32)) != 0) break;

            const kind = tables.kind32(cell);
            switch (kind) {
                .nop => {
                    const k_idx = ti orelse blk: {
                        if (touch_n >= touches.len) break;
                        touches[touch_n] = .{
                            .addr = c,
                            .init_cell = cell,
                            .cur_cell = cell,
                            .count = 0,
                            .used_non_nop_exec = false,
                            .used_nop = false,
                            .used_ro_jmp = false,
                        };
                        touch_n += 1;
                        break :blk touch_n - 1;
                    };
                    touches[k_idx].cur_cell = tables.encrypt32(cell);
                    touches[k_idx].count += 1;
                    touches[k_idx].used_nop = true;
                    c += 1;
                    d_off += 1;
                },
                .jmp => {
                    const p = base[d_cur];
                    if (p == 0) break;
                    const target = tables.rawValue32(p);
                    if (target >= tables.END) break;

                    // Count distinct targets at (cur_seg, d_off) across existing variants + current target!
                    var uniq: [MAX_VARIANTS + 1]u32 = undefined;
                    uniq[0] = target;
                    var uniq_n: usize = 1;
                    for (0..eslot.var_count) |vi| {
                        const bv = &st.blocks[eslot.ids[vi]];
                        if (!bv.active) continue;
                        for (0..bv.jmp_n) |ji| {
                            const vj = bv.all_jmps[ji];
                            if (vj.seg == cur_seg and vj.off == d_off) {
                                var dup = false;
                                for (0..uniq_n) |ui| {
                                    if (uniq[ui] == vj.target) {
                                        dup = true;
                                        break;
                                    }
                                }
                                if (!dup and uniq_n < uniq.len) {
                                    uniq[uniq_n] = vj.target;
                                    uniq_n += 1;
                                }
                                break;
                            }
                        }
                    }

                    if (uniq_n >= 3) {
                        // Found the megamorphic JMP! Stop prefix right here and emit dynamic JMP!
                        found_dyn = true;
                        dyn_c = c;
                        prefix_L = s;
                        break;
                    }

                    // Non-diverging internal JMP: specialize as usual
                    if (jmp_n >= MAX_JMPS) break;
                    var aliased = false;
                    for (0..data_n) |dk| {
                        if (data_addrs[dk] == d_cur) {
                            aliased = true;
                            break;
                        }
                    }
                    if (aliased) break;
                    if (tables.isExec32(p)) {
                        if ((p & tables.JIT_WATCH_BIT32) != 0) break;
                        if (exec_read_n < exec_read_addrs.len) {
                            exec_read_addrs[exec_read_n] = d_cur;
                            exec_read_n += 1;
                        }
                    }
                    const j_idx = ti orelse blk: {
                        if (touch_n >= touches.len) break;
                        touches[touch_n] = .{
                            .addr = c,
                            .init_cell = cell,
                            .cur_cell = cell,
                            .count = 0,
                            .used_non_nop_exec = false,
                            .used_nop = false,
                            .used_ro_jmp = true,
                        };
                        touch_n += 1;
                        break :blk touch_n - 1;
                    };
                    touches[j_idx].used_ro_jmp = true;

                    var tti: ?usize = null;
                    for (0..touch_n) |k| {
                        if (touches[k].addr == target) {
                            tti = k;
                            break;
                        }
                    }
                    const tcell: u32 = if (tti) |k| touches[k].cur_cell else base[target];
                    if (!tables.isExec32(tcell)) break;
                    if ((tcell & tables.CODE_WATCH_BIT32) != 0 and corridors.findCodeOwnerInfo(target) == null) break;
                    const tk_idx = tti orelse blk: {
                        if (touch_n >= touches.len) break;
                        touches[touch_n] = .{
                            .addr = target,
                            .init_cell = tcell,
                            .cur_cell = tcell,
                            .count = 0,
                            .used_non_nop_exec = false,
                            .used_nop = false,
                            .used_ro_jmp = false,
                        };
                        touch_n += 1;
                        break :blk touch_n - 1;
                    };
                    touches[tk_idx].cur_cell = tables.encrypt32(tcell);
                    touches[tk_idx].count += 1;

                    jmps[jmp_n] = .{
                        .seg = cur_seg,
                        .off = d_off,
                        .small = target < tables.XLAT_N,
                        .target = target,
                    };
                    jmp_n += 1;
                    c = target + 1;
                    d_off += 1;
                },
                .movd => {
                    if (cur_seg + 1 >= MAX_SEGS) break;
                    if (d_cur == c) break;
                    var aliased = false;
                    for (0..data_n) |dk| {
                        if (data_addrs[dk] == d_cur) {
                            aliased = true;
                            break;
                        }
                    }
                    if (aliased) break;
                    const x = base[d_cur];
                    if (x == 0) break;
                    if (tables.isExec32(x)) {
                        if ((x & tables.JIT_WATCH_BIT32) != 0) break;
                        if (exec_read_n < exec_read_addrs.len) {
                            exec_read_addrs[exec_read_n] = d_cur;
                            exec_read_n += 1;
                        }
                    }
                    const k_idx = ti orelse blk: {
                        if (touch_n >= touches.len) break;
                        touches[touch_n] = .{
                            .addr = c,
                            .init_cell = cell,
                            .cur_cell = cell,
                            .count = 0,
                            .used_non_nop_exec = false,
                            .used_nop = false,
                            .used_ro_jmp = false,
                        };
                        touch_n += 1;
                        break :blk touch_n - 1;
                    };
                    touches[k_idx].cur_cell = tables.encrypt32(cell);
                    touches[k_idx].count += 1;
                    touches[k_idx].used_non_nop_exec = true;

                    movd_offs[cur_seg] = d_off;
                    seg_lens[cur_seg] = d_off + 1;
                    cur_seg += 1;
                    d_bases[cur_seg] = tables.rawValue32(x) + 1;
                    d_off = 0;
                    c += 1;
                },
                .rot, .crz => {
                    if (data_n >= MAX_DATA_OPS) break;
                    if (d_cur == c) break;
                    const x = base[d_cur];
                    if (x == 0) break;
                    if ((x & (tables.TAG_EXEC32 | tables.CODE_WATCH_BIT32 | tables.JIT_WATCH_BIT32)) > tables.TAG_EXEC32) break;
                    const k_idx = ti orelse blk: {
                        if (touch_n >= touches.len) break;
                        touches[touch_n] = .{
                            .addr = c,
                            .init_cell = cell,
                            .cur_cell = cell,
                            .count = 0,
                            .used_non_nop_exec = false,
                            .used_nop = false,
                            .used_ro_jmp = false,
                        };
                        touch_n += 1;
                        break :blk touch_n - 1;
                    };
                    touches[k_idx].cur_cell = tables.encrypt32(cell);
                    touches[k_idx].count += 1;
                    touches[k_idx].used_non_nop_exec = true;

                    data_ops[data_n] = .{
                        .seg = cur_seg,
                        .off = d_off,
                        .kind = if (kind == .rot) .rot else .crz,
                    };
                    data_addrs[data_n] = d_cur;
                    data_n += 1;
                    c += 1;
                    d_off += 1;
                },
                else => break,
            }
        }

        if (!found_dyn) {
            eslot.diag_poly_fail = 1;
            return false;
        }
        seg_lens[cur_seg] = d_off;
        const num_segs: u8 = cur_seg + 1;

        // Validate prefix watch/live limits and data/exec_read disjointness
        for (0..touch_n) |k| {
            const wa = touches[k].addr;
            for (0..data_n) |dk| {
                if (data_addrs[dk] == wa) {
                    eslot.diag_poly_fail = 2;
                    return false;
                }
            }
            for (0..exec_read_n) |ek| {
                if (exec_read_addrs[ek] == wa) {
                    eslot.diag_poly_fail = 3;
                    return false;
                }
            }
        }

        const id: u16 = @intCast(self.active_count);
        if (id >= MAX_TRACES) return false;
        const b = &st.blocks[id];

        var wn: u8 = 0;
        var len_live: u8 = 0;
        var dn_n: u8 = 0;
        var rj_n: u8 = 0;
        var ec_n: u8 = 0;
        var le_p2_n: u8 = 0;
        var le_exact_n: u8 = 0;
        var le_next_n: u8 = 0;
        var has_any_corr_owner = false;
        var has_dyn_c_watch = false;

        var live_encs: [MAX_LIVE_ENC]LiveEnc = undefined;
        var dyn_nops: [MAX_DYN_NOP]u32 = undefined;
        var ro_jmps: [MAX_RO_JMP]u32 = undefined;
        var exact_chks: [MAX_EXACT_CHK]ExactCheck = undefined;

        for (0..touch_n) |k| {
            const te = touches[k];
            if (te.addr == dyn_c) has_dyn_c_watch = true;
            const is_p2 = (te.init_cell & tables.P2_BIT32) != 0;
            const self_restored = (te.count == 0) or (is_p2 and (te.count & 1) == 0);
            const init_stripped = te.init_cell & STRIP_META_MASK;
            const final_stripped = te.cur_cell & STRIP_META_MASK;
            if (wn >= MAX_WATCH) return false;

            if (self_restored) {
                if (te.count == 0 and te.used_ro_jmp and !te.used_nop and !te.used_non_nop_exec) {
                    if (rj_n >= MAX_RO_JMP) return false;
                    b.watch_addr[wn] = te.addr;
                    b.watch_exp[wn] = 0;
                    b.watch_kind[wn] = .is_exec;
                    wn += 1;
                    ro_jmps[rj_n] = te.addr;
                    rj_n += 1;
                } else if (!te.used_non_nop_exec and !te.used_ro_jmp and (!te.used_nop or tables.isAlwaysNop32(te.init_cell))) {
                    b.watch_addr[wn] = te.addr;
                    b.watch_exp[wn] = 0;
                    b.watch_kind[wn] = if (te.used_nop) .always_nop else .is_exec;
                    wn += 1;
                } else {
                    if (ec_n >= MAX_EXACT_CHK) return false;
                    b.watch_addr[wn] = te.addr;
                    b.watch_exp[wn] = 0;
                    b.watch_kind[wn] = .is_exec;
                    wn += 1;
                    exact_chks[ec_n] = .{ .addr = te.addr, .exp = init_stripped };
                    b.exact_chk_addr[ec_n] = te.addr;
                    b.exact_chk_exp[ec_n] = init_stripped;
                    ec_n += 1;
                }
            } else {
                if (len_live >= MAX_LIVE_ENC) return false;
                const cowner = corridors.findCodeOwnerInfo(te.addr);
                if (cowner != null) has_any_corr_owner = true;
                if (!te.used_non_nop_exec and !te.used_ro_jmp) {
                    if (te.used_nop and !tables.isAlwaysNop32(te.init_cell)) {
                        if (te.count == 1) {
                            if (dn_n >= MAX_DYN_NOP) return false;
                            b.watch_addr[wn] = te.addr;
                            b.watch_exp[wn] = 0;
                            b.watch_kind[wn] = .is_exec;
                            wn += 1;
                            dyn_nops[dn_n] = te.addr;
                            dn_n += 1;
                            live_encs[len_live] = .{
                                .addr = te.addr,
                                .kind = .next_step,
                                .count = 1,
                                .val = 0,
                                .has_corr_owner = cowner != null,
                                .corr_block_id = if (cowner) |co| co.block_id else 0,
                                .corr_gate_idx = if (cowner) |co| co.gate_idx else 0,
                            };
                            len_live += 1;
                            le_next_n += 1;
                        } else {
                            if (ec_n >= MAX_EXACT_CHK) return false;
                            b.watch_addr[wn] = te.addr;
                            b.watch_exp[wn] = 0;
                            b.watch_kind[wn] = .is_exec;
                            wn += 1;
                            exact_chks[ec_n] = .{ .addr = te.addr, .exp = init_stripped };
                            b.exact_chk_addr[ec_n] = te.addr;
                            b.exact_chk_exp[ec_n] = init_stripped;
                            ec_n += 1;
                            live_encs[len_live] = .{
                                .addr = te.addr,
                                .kind = .exact_xor,
                                .count = te.count,
                                .val = init_stripped ^ final_stripped,
                                .has_corr_owner = cowner != null,
                                .corr_block_id = if (cowner) |co| co.block_id else 0,
                                .corr_gate_idx = if (cowner) |co| co.gate_idx else 0,
                            };
                            len_live += 1;
                            le_exact_n += 1;
                        }
                    } else if (is_p2) {
                        const cA = init_stripped;
                        const cB = tables.encrypt32(cA);
                        const raw_v = tables.rawValue32(te.init_cell);
                        const is_always_nop = tables.isAlwaysNop32(te.init_cell);
                        const is_pure_jmp_tgt = !is_always_nop and !te.used_nop and !te.used_non_nop_exec and !te.used_ro_jmp and
                            raw_v >= 33 and raw_v <= 126 and
                            cycleHasNoJmpMovd(te.init_cell) and
                            findEntryIdx(st, te.addr) == null and
                            (if (findCodeSlot(st, te.addr)) |cs| !cs.inspected else true);
                        const deferrable = (cowner == null) and raw_v >= 33 and raw_v <= 126 and (is_always_nop or is_pure_jmp_tgt);
                        b.watch_addr[wn] = te.addr;
                        b.watch_exp[wn] = cA;
                        b.watch_kind[wn] = .p2_pair;
                        wn += 1;
                        live_encs[len_live] = .{
                            .addr = te.addr,
                            .kind = .p2_xor,
                            .count = 1,
                            .val = cA ^ cB,
                            .has_corr_owner = cowner != null,
                            .can_defer = deferrable,
                            .defer_non_nop = deferrable and !is_always_nop,
                            .corr_block_id = if (cowner) |co| co.block_id else 0,
                            .corr_gate_idx = if (cowner) |co| co.gate_idx else 0,
                        };
                        len_live += 1;
                        le_p2_n += 1;
                    } else {
                        const raw_v = tables.rawValue32(te.init_cell);
                        const is_always_nop = tables.isAlwaysNop32(te.init_cell);
                        const is_pure_jmp_tgt = !is_always_nop and !te.used_nop and !te.used_non_nop_exec and !te.used_ro_jmp and
                            raw_v >= 33 and raw_v <= 126 and
                            cycleHasNoJmpMovd(te.init_cell) and
                            findEntryIdx(st, te.addr) == null and
                            (if (findCodeSlot(st, te.addr)) |cs| !cs.inspected else true);
                        const deferrable = (cowner == null) and raw_v >= 33 and raw_v <= 126 and (is_always_nop or is_pure_jmp_tgt);
                        b.watch_addr[wn] = te.addr;
                        b.watch_exp[wn] = 0;
                        b.watch_kind[wn] = if (te.used_nop or (deferrable and is_always_nop)) .always_nop else .is_exec;
                        wn += 1;
                        live_encs[len_live] = .{
                            .addr = te.addr,
                            .kind = .next_step,
                            .count = te.count,
                            .val = 0,
                            .has_corr_owner = cowner != null,
                            .can_defer = deferrable,
                            .defer_non_nop = deferrable and !is_always_nop,
                            .corr_block_id = if (cowner) |co| co.block_id else 0,
                            .corr_gate_idx = if (cowner) |co| co.gate_idx else 0,
                        };
                        len_live += 1;
                        le_next_n += 1;
                    }
                } else {
                    if (ec_n >= MAX_EXACT_CHK) return false;
                    b.watch_addr[wn] = te.addr;
                    b.watch_exp[wn] = 0;
                    b.watch_kind[wn] = .is_exec;
                    wn += 1;
                    exact_chks[ec_n] = .{ .addr = te.addr, .exp = init_stripped };
                    b.exact_chk_addr[ec_n] = te.addr;
                    b.exact_chk_exp[ec_n] = init_stripped;
                    ec_n += 1;
                    live_encs[len_live] = .{
                        .addr = te.addr,
                        .kind = .exact_xor,
                        .count = te.count,
                        .val = init_stripped ^ final_stripped,
                        .has_corr_owner = cowner != null,
                        .corr_block_id = if (cowner) |co| co.block_id else 0,
                        .corr_gate_idx = if (cowner) |co| co.gate_idx else 0,
                    };
                    len_live += 1;
                    le_exact_n += 1;
                }
            }
        }
        if (!has_dyn_c_watch) {
            if (wn >= MAX_WATCH) return false;
            b.watch_addr[wn] = dyn_c;
            b.watch_exp[wn] = 0;
            b.watch_kind[wn] = .is_exec;
            wn += 1;
        }

        sortU32(ro_jmps[0..rj_n]);
        sortU32(dyn_nops[0..dn_n]);
        sortExactChks(exact_chks[0..ec_n]);
        sortLiveEncs(live_encs[0..len_live]);

        const emit_slot_steps = self.diag_enabled or eslot.var_count >= 4 or eslot.compile_attempts >= 16;
        const emitted = self.emitTraceX64(
            b,
            &eslot.steps,
            emit_slot_steps,
            c_in,
            dyn_c,
            false,
            false,
            EMPTY_ID,
            dyn_c,
            null,
            prefix_L,
            num_segs,
            &seg_lens,
            &movd_offs,
            jmps[0..jmp_n],
            data_ops[0..data_n],
            ro_jmps[0..rj_n],
            dyn_nops[0..dn_n],
            exact_chks[0..ec_n],
            live_encs[0..len_live],
        ) orelse return false;

        b.code_off = emitted.code_off;
        b.loop_top_off = emitted.loop_top_off;
        b.seg1_ready_off = emitted.seg1_ready_off;
        b.bail_jmp_off = emitted.bail_jmp_off;
        b.bail_self_exit_off = emitted.bail_self_exit_off;
        b.exit_jmp_off = emitted.exit_jmp_off;
        b.exit_budget_off = emitted.exit_budget_off;
        b.c0 = c_in;
        b.end_c = dyn_c;
        b.slot_idx = slot_idx;
        b.step_count = prefix_L + 1;
        b.watch_n = wn;
        b.exact_chk_n = ec_n;
        b.seg0_jmp_n = 0;
        b.seg1_jmp_n = 0;
        b.movd_off0 = movd_offs[0];
        b.num_segs = num_segs;
        b.jmp_n = @intCast(jmp_n);
        b.data_n = @intCast(data_n);
        b.dyn_nop_n = dn_n;
        b.ro_jmp_n = rj_n;
        b.live_enc_n = len_live;
        b.le_p2_n = le_p2_n;
        b.le_exact_n = le_exact_n;
        b.le_next_n = le_next_n;
        b.le_def_n = 0;
        b.le_imm_n = len_live;
        var corr_cnt: u8 = 0;
        for (live_encs[0..len_live]) |le| {
            if (le.has_corr_owner) corr_cnt += 1;
        }
        b.le_corr_n = corr_cnt;
        var rn: u8 = 0;
        var cn: u8 = 0;
        for (data_ops[0..data_n]) |dop| {
            if (dop.kind == .rot) rn += 1 else cn += 1;
        }
        b.rot_n = rn;
        b.crz_n = cn;
        for (0..len_live) |li| {
            b.live_enc_addr[li] = live_encs[li].addr;
            b.live_enc_kind[li] = live_encs[li].kind;
            b.live_enc_corr[li] = live_encs[li].has_corr_owner;
        }
        b.can_self_loop = false;
        b.has_any_corr_owner = has_any_corr_owner;
        b.is_poly = true;
        b.active = true;
        b.code_clean = true;

        if (findCodeSlot(st, c_in)) |cs| {
            if (cs.deferred_non_nop) self.evictDeferredNonNop(base, c_in);
        }
        if (findCodeSlot(st, dyn_c)) |cs| {
            if (cs.deferred_non_nop) self.evictDeferredNonNop(base, dyn_c);
        }
        for (exact_chks[0..ec_n]) |ec| {
            if (findCodeSlot(st, ec.addr)) |cs| {
                if (cs.deferred_non_nop) self.evictDeferredNonNop(base, ec.addr);
            }
        }
        for (ro_jmps[0..rj_n]) |rj| {
            if (findCodeSlot(st, rj)) |cs| {
                if (cs.deferred_non_nop) self.evictDeferredNonNop(base, rj);
            }
        }
        for (dyn_nops[0..dn_n]) |dn| {
            if (findCodeSlot(st, dn)) |cs| {
                if (cs.deferred_non_nop) self.evictDeferredNonNop(base, dn);
            }
        }

        for (0..wn) |i| {
            registerCodeCell(st, b.watch_addr[i], id);
        }
        if (findCodeSlotMut(st, c_in)) |cs| cs.inspected = true;
        if (findCodeSlotMut(st, dyn_c)) |cs| cs.inspected = true;
        for (exact_chks[0..ec_n]) |ec| {
            if (findCodeSlotMut(st, ec.addr)) |cs| cs.inspected = true;
        }
        for (ro_jmps[0..rj_n]) |rj| {
            if (findCodeSlotMut(st, rj)) |cs| cs.inspected = true;
        }
        for (dyn_nops[0..dn_n]) |dn| {
            if (findCodeSlotMut(st, dn)) |cs| cs.inspected = true;
        }
        b.armWatches(base, !eslot.disabled);

        eslot.poly_id = id;
        self.rebuildEntryStub(st, slot_idx);

        self.active_count += 1;
        self.stat_compiles += 1;
        self.stat_poly_compiles += 1;
        return true;
    }

    fn sortU32(arr: []u32) void {
        if (arr.len < 2) return;
        for (1..arr.len) |i| {
            const v = arr[i];
            var j = i;
            while (j > 0 and arr[j - 1] > v) : (j -= 1) arr[j] = arr[j - 1];
            arr[j] = v;
        }
    }

    fn sortExactChks(arr: []ExactCheck) void {
        if (arr.len < 2) return;
        for (1..arr.len) |i| {
            const v = arr[i];
            var j = i;
            while (j > 0 and arr[j - 1].addr > v.addr) : (j -= 1) arr[j] = arr[j - 1];
            arr[j] = v;
        }
    }

    fn sortLiveEncs(arr: []LiveEnc) void {
        if (arr.len < 2) return;
        for (1..arr.len) |i| {
            const v = arr[i];
            var j = i;
            while (j > 0 and arr[j - 1].addr > v.addr) : (j -= 1) arr[j] = arr[j - 1];
            arr[j] = v;
        }
    }

    const EmitInfo = struct {
        code_off: usize,
        loop_top_off: usize,
        seg1_ready_off: usize,
        bail_jmp_off: usize,
        bail_self_exit_off: usize,
        exit_jmp_off: usize,
        exit_budget_off: usize,
    };

    fn emitTraceX64(
        self: *JitTable,
        block_ptr: *Block,
        slot_steps_ptr: *u64,
        emit_slot_steps: bool,
        c0: u32,
        end_c: u32,
        can_self_loop: bool,
        end_is_corr: bool,
        end_corr_id: u16,
        dyn_jmp_c: ?u32,
        defer_slot_idx: ?u8,
        step_count: u8,
        num_segs: u8,
        seg_lens: *const [MAX_SEGS]u8,
        movd_offs: *const [MAX_SEGS]u8,
        jmps: []const JmpCheck,
        data_ops: []const DataOp,
        ro_jmps: []const u32,
        dyn_nops: []const u32,
        exact_chks: []const ExactCheck,
        live_encs: []const LiveEnc,
    ) ?EmitInfo {
        const arena = self.code_arena orelse return null;
        const start_pos = (self.code_pos + 15) & ~@as(usize, 15);
        if (start_pos + 8192 > CODE_ARENA_BYTES) return null;

        var a = X64Asm{
            .buf = arena + start_pos,
            .pos = 0,
            .cap = CODE_ARENA_BYTES - start_pos,
        };

        const BailPatch = struct { pos: usize, reason: u8 };
        var bail_patches: [768]BailPatch = undefined;
        var bail_n: usize = 0;

        // ZERO-PROLOGUE TRACE BODY!
        // Persistent frame from jitTrampoline:
        //   r12 = ctx, r13 = base, r14 = next32, r15d = a, ebx = d, rbp = steps
        //   [rsp +  0..31]: d_seg[0..7]
        //   [rsp + 32]:     chain_budget
        //   [rsp + 36]:     dop_addr

        // G8v17: For non-self-looping 2-segment traces, emit seg0->seg1 validation FIRST so
        // `seg1_jmp_switch` can pass validated `r9d = seg1` directly into `seg1_ready_off`!
        const hoist_seg1 = (num_segs == 2 and !can_self_loop);
        var seg1_ready_off: usize = 0;
        if (hoist_seg1) {
            if (bail_n + 12 >= bail_patches.len) return null;
            a.cmpRI32(X64Asm.RBX, tables.END - MAX_STEPS);
            bail_patches[bail_n] = .{ .pos = a.jccRel32(X64Asm.CC_AE), .reason = 3 };
            bail_n += 1;
            const moff: i32 = @as(i32, movd_offs[0]) * 4;
            a.load32Idx4(X64Asm.R9, X64Asm.R13, X64Asm.RBX, moff);
            a.testRR32(X64Asm.R9, X64Asm.R9);
            bail_patches[bail_n] = .{ .pos = a.jccRel32(X64Asm.CC_E), .reason = 4 };
            bail_n += 1;
            const is_raw = a.jccRel32(X64Asm.CC_NS);
            a.testRI32(X64Asm.R9, tables.JIT_WATCH_BIT32);
            bail_patches[bail_n] = .{ .pos = a.jccRel32(X64Asm.CC_NE), .reason = 3 };
            bail_n += 1;
            a.shrRI32(X64Asm.R9, tables.VAL_SHIFT32);
            a.andRI32(X64Asm.R9, 0xFF);
            a.patchRel32(is_raw, a.pos);
            a.addRI32(X64Asm.R9, 1);
            a.cmpRI32(X64Asm.R9, tables.END - MAX_STEPS);
            bail_patches[bail_n] = .{ .pos = a.jccRel32(X64Asm.CC_AE), .reason = 3 };
            bail_n += 1;
            seg1_ready_off = start_pos + a.pos;
        }

        // 0a. Loop-invariant inline exact checks (branchless xor+or fold -> 1 branch!).
        if (exact_chks.len > 0) {
            if (bail_n + 2 >= bail_patches.len) return null;
            var cur_base: u32 = 0xFFFF_FFFF;
            for (exact_chks, 0..) |ec, idx| {
                var disp: i32 = 0;
                if (cur_base != 0xFFFF_FFFF and ec.addr >= cur_base and (ec.addr - cur_base) <= 30) {
                    disp = @as(i32, @intCast(ec.addr - cur_base)) * 4;
                } else {
                    a.movRI32(X64Asm.R10, ec.addr);
                    cur_base = ec.addr;
                }
                if (idx == 0) {
                    a.load32Idx4(X64Asm.RAX, X64Asm.R13, X64Asm.R10, disp);
                    a.xorRI32(X64Asm.RAX, ec.exp);
                } else {
                    a.load32Idx4(X64Asm.RDX, X64Asm.R13, X64Asm.R10, disp);
                    a.xorRI32(X64Asm.RDX, ec.exp);
                    a.orRR32(X64Asm.RAX, X64Asm.RDX);
                }
            }
            a.testRI32(X64Asm.RAX, STRIP_META_MASK);
            bail_patches[bail_n] = .{ .pos = a.jccRel32(X64Asm.CC_NE), .reason = 1 };
            bail_n += 1;
        }

        // 0b. Loop-invariant RO JMP kind checks (branchless xor+or fold -> 1 branch!).
        //     TK_JMP = 18 << 27 = 0x9000_0000; mask = 0xF800_0000.
        if (ro_jmps.len > 0) {
            if (bail_n + 2 >= bail_patches.len) return null;
            const tk_jmp_bits: u32 = tables.TK_JMP << tables.KIND_SHIFT32;
            const kind_mask: u32 = 0xF800_0000;
            var cur_base: u32 = 0xFFFF_FFFF;
            for (ro_jmps, 0..) |rj_addr, idx| {
                var disp: i32 = 0;
                if (cur_base != 0xFFFF_FFFF and rj_addr >= cur_base and (rj_addr - cur_base) <= 30) {
                    disp = @as(i32, @intCast(rj_addr - cur_base)) * 4;
                } else {
                    a.movRI32(X64Asm.R10, rj_addr);
                    cur_base = rj_addr;
                }
                if (idx == 0) {
                    a.load32Idx4(X64Asm.RAX, X64Asm.R13, X64Asm.R10, disp);
                    a.xorRI32(X64Asm.RAX, tk_jmp_bits);
                } else {
                    a.load32Idx4(X64Asm.RDX, X64Asm.R13, X64Asm.R10, disp);
                    a.xorRI32(X64Asm.RDX, tk_jmp_bits);
                    a.orRR32(X64Asm.RAX, X64Asm.RDX);
                }
            }
            a.testRI32(X64Asm.RAX, kind_mask);
            bail_patches[bail_n] = .{ .pos = a.jccRel32(X64Asm.CC_NE), .reason = 1 };
            bail_n += 1;
        }

        const loop_top = a.pos;

        // 0c. Verify dynamic-NOP cells are currently TK_NOP (branchless xor+or fold -> 1 branch!).
        if (dyn_nops.len > 0) {
            if (bail_n + 2 >= bail_patches.len) return null;
            const tk_nop_bits: u32 = tables.TK_NOP << tables.KIND_SHIFT32;
            const kind_mask: u32 = 0xF800_0000;
            var cur_base: u32 = 0xFFFF_FFFF;
            for (dyn_nops, 0..) |dn_addr, idx| {
                var disp: i32 = 0;
                if (cur_base != 0xFFFF_FFFF and dn_addr >= cur_base and (dn_addr - cur_base) <= 30) {
                    disp = @as(i32, @intCast(dn_addr - cur_base)) * 4;
                } else {
                    a.movRI32(X64Asm.R10, dn_addr);
                    cur_base = dn_addr;
                }
                if (idx == 0) {
                    a.load32Idx4(X64Asm.RAX, X64Asm.R13, X64Asm.R10, disp);
                    a.xorRI32(X64Asm.RAX, tk_nop_bits);
                } else {
                    a.load32Idx4(X64Asm.RDX, X64Asm.R13, X64Asm.R10, disp);
                    a.xorRI32(X64Asm.RDX, tk_nop_bits);
                    a.orRR32(X64Asm.RAX, X64Asm.RDX);
                }
            }
            a.testRI32(X64Asm.RAX, kind_mask);
            bail_patches[bail_n] = .{ .pos = a.jccRel32(X64Asm.CC_NE), .reason = 2 };
            bail_n += 1;
        }

        // Keep seg0 in ebx, seg1 in r9d (stack copies only needed when num_segs > 2;
        // cold C-ABI calls pack32C/dataWriteHookC preserve r9d at [rsp + 4] when num_segs == 2).
        const need_seg_stack = (num_segs > 2);

        // 1. Validate all segments: bounds + MOVD chain! (Skipped when already hoisted for 2-seg traces.)
        if (!hoist_seg1) {
            for (0..num_segs) |sg| {
                if (bail_n + 6 >= bail_patches.len) return null;
                if (sg == 0) {
                    a.movRR32(X64Asm.RCX, X64Asm.RBX);
                } else if (sg == 1) {
                    a.movRR32(X64Asm.R9, X64Asm.RCX);
                }
                if (need_seg_stack) {
                    a.store32(X64Asm.RSP, @intCast(sg * 4), X64Asm.RCX);
                }

                a.cmpRI32(X64Asm.RCX, tables.END - MAX_STEPS);
                bail_patches[bail_n] = .{ .pos = a.jccRel32(X64Asm.CC_AE), .reason = 3 };
                bail_n += 1;

                if (sg + 1 < num_segs) {
                    const moff: i32 = @as(i32, movd_offs[sg]) * 4;
                    a.load32Idx4(X64Asm.RAX, X64Asm.R13, X64Asm.RCX, moff);
                    a.testRR32(X64Asm.RAX, X64Asm.RAX);
                    bail_patches[bail_n] = .{ .pos = a.jccRel32(X64Asm.CC_E), .reason = 4 };
                    bail_n += 1;
                    const is_raw = a.jccRel32(X64Asm.CC_NS);
                    a.testRI32(X64Asm.RAX, tables.JIT_WATCH_BIT32);
                    bail_patches[bail_n] = .{ .pos = a.jccRel32(X64Asm.CC_NE), .reason = 3 };
                    bail_n += 1;
                    a.shrRI32(X64Asm.RAX, tables.VAL_SHIFT32);
                    a.andRI32(X64Asm.RAX, 0xFF);
                    a.patchRel32(is_raw, a.pos);
                    a.movRR32(X64Asm.RCX, X64Asm.RAX);
                    a.addRI32(X64Asm.RCX, 1);
                }
            }
        }

        // 2. Verify ALL JMP targets BEFORE any mutation!
        var loaded_seg: i32 = -1;
        for (jmps) |jc| {
            if (bail_n + 4 >= bail_patches.len) return null;
            var seg_reg: u8 = X64Asm.RCX;
            if (jc.seg == 0) {
                seg_reg = X64Asm.RBX;
            } else if (jc.seg == 1) {
                seg_reg = X64Asm.R9;
            } else {
                if (@as(i32, jc.seg) != loaded_seg) {
                    a.load32(X64Asm.RCX, X64Asm.RSP, @as(i32, jc.seg) * 4);
                    loaded_seg = jc.seg;
                }
                seg_reg = X64Asm.RCX;
            }
            const disp: i32 = @as(i32, jc.off) * 4;
            if (!jc.small) {
                a.cmpMem32Idx4Imm(X64Asm.R13, seg_reg, disp, jc.target);
                bail_patches[bail_n] = .{ .pos = a.jccRel32(X64Asm.CC_NE), .reason = 5 };
                bail_n += 1;
            } else {
                a.load32Idx4(X64Asm.RAX, X64Asm.R13, seg_reg, disp);
                a.testRR32(X64Asm.RAX, X64Asm.RAX);
                bail_patches[bail_n] = .{ .pos = a.jccRel32(X64Asm.CC_E), .reason = 5 };
                bail_n += 1;
                const is_raw = a.jccRel32(X64Asm.CC_NS);
                a.testRI32(X64Asm.RAX, tables.JIT_WATCH_BIT32);
                bail_patches[bail_n] = .{ .pos = a.jccRel32(X64Asm.CC_NE), .reason = 3 };
                bail_n += 1;
                a.shrRI32(X64Asm.RAX, tables.VAL_SHIFT32);
                a.andRI32(X64Asm.RAX, 0xFF);
                a.patchRel32(is_raw, a.pos);
                a.cmpRI32(X64Asm.RAX, jc.target);
                bail_patches[bail_n] = .{ .pos = a.jccRel32(X64Asm.CC_NE), .reason = 5 };
                bail_n += 1;
            }
        }

        // 3. Verify all ROT/CRZ data cells are live (!= 0), NOT watched code cells, AND do not alias later MOVD/JMP reads!
        //    G8v10: when data_ops.len == 1, keep addr in r8d and loaded cell in esi for Step 4 (zero recompute/reload!).
        const single_dop = (data_ops.len == 1);
        for (data_ops) |dop| {
            if (bail_n + 6 >= bail_patches.len) return null;
            const addr_reg: u8 = if (single_dop) X64Asm.R8 else X64Asm.RCX;
            if (dop.seg == 0) {
                a.movRR32(addr_reg, X64Asm.RBX);
            } else if (dop.seg == 1) {
                a.movRR32(addr_reg, X64Asm.R9);
            } else {
                a.load32(addr_reg, X64Asm.RSP, @as(i32, dop.seg) * 4);
            }
            if (dop.off != 0) a.addRI32(addr_reg, dop.off);
            if (single_dop) {
                a.load32Idx4(X64Asm.RSI, X64Asm.R13, X64Asm.R8, 0);
                a.testRR32(X64Asm.RSI, X64Asm.RSI);
                bail_patches[bail_n] = .{ .pos = a.jccRel32(X64Asm.CC_E), .reason = 6 };
                bail_n += 1;
                a.movRR32(X64Asm.RAX, X64Asm.RSI);
            } else {
                a.load32Idx4(X64Asm.RAX, X64Asm.R13, X64Asm.RCX, 0);
                a.testRR32(X64Asm.RAX, X64Asm.RAX);
                bail_patches[bail_n] = .{ .pos = a.jccRel32(X64Asm.CC_E), .reason = 6 };
                bail_n += 1;
            }
            a.andRI32(X64Asm.RAX, tables.TAG_EXEC32 | tables.CODE_WATCH_BIT32 | tables.JIT_WATCH_BIT32);
            a.cmpRI32(X64Asm.RAX, tables.TAG_EXEC32);
            bail_patches[bail_n] = .{ .pos = a.jccRel32(X64Asm.CC_A), .reason = 3 };
            bail_n += 1;

            // G8v16: Range pre-filter per later segment s2 > dop.seg (collapses N alias checks into 1 sub+cmp+ja!)
            var s2: usize = @as(usize, dop.seg) + 1;
            while (s2 < num_segs) : (s2 += 1) {
                var off_cnt: usize = 0;
                var min_off: u32 = 0xFFFF_FFFF;
                var max_off: u32 = 0;
                if (s2 + 1 < num_segs) {
                    const mo: u32 = movd_offs[s2];
                    off_cnt += 1;
                    if (mo < min_off) min_off = mo;
                    if (mo > max_off) max_off = mo;
                }
                for (jmps) |jc| {
                    if (jc.seg == s2) {
                        const jo: u32 = jc.off;
                        off_cnt += 1;
                        if (jo < min_off) min_off = jo;
                        if (jo > max_off) max_off = jo;
                    }
                }
                if (off_cnt == 0) continue;

                if (off_cnt == 1) {
                    if (bail_n + 2 >= bail_patches.len) return null;
                    if (s2 == 1) a.movRR32(X64Asm.RDX, X64Asm.R9) else a.load32(X64Asm.RDX, X64Asm.RSP, @intCast(s2 * 4));
                    if (min_off != 0) a.addRI32(X64Asm.RDX, min_off);
                    a.cmpRR32(addr_reg, X64Asm.RDX);
                    bail_patches[bail_n] = .{ .pos = a.jccRel32(X64Asm.CC_E), .reason = 6 };
                    bail_n += 1;
                } else {
                    // Range pre-filter: edx = addr_reg - seg_base; if (edx - min_off) > (max_off - min_off) skip!
                    a.movRR32(X64Asm.RDX, addr_reg);
                    if (s2 == 1) {
                        a.subRR32(X64Asm.RDX, X64Asm.R9);
                    } else {
                        a.subReg32Mem32Disp(X64Asm.RDX, X64Asm.RSP, @intCast(s2 * 4));
                    }
                    if (min_off != 0) a.subRI32(X64Asm.RDX, min_off);
                    a.cmpRI32(X64Asm.RDX, max_off - min_off);
                    const skip_s2 = a.jccRel32(X64Asm.CC_A);
                    if (s2 + 1 < num_segs) {
                        if (bail_n + 2 >= bail_patches.len) return null;
                        a.cmpRI32(X64Asm.RDX, @as(u32, movd_offs[s2]) - min_off);
                        bail_patches[bail_n] = .{ .pos = a.jccRel32(X64Asm.CC_E), .reason = 6 };
                        bail_n += 1;
                    }
                    for (jmps) |jc| {
                        if (jc.seg == s2) {
                            if (bail_n + 2 >= bail_patches.len) return null;
                            a.cmpRI32(X64Asm.RDX, @as(u32, jc.off) - min_off);
                            bail_patches[bail_n] = .{ .pos = a.jccRel32(X64Asm.CC_E), .reason = 6 };
                            bail_n += 1;
                        }
                    }
                    a.patchRel32(skip_s2, a.pos);
                }
            }
        }

        // --- ALL PRECONDITIONS PASSED! ATOMIC NATIVE EXECUTION ---

        // 4. Execute ROT / CRZ data ops in exact program order!
        for (data_ops) |dop| {
            if (!single_dop) {
                if (dop.seg == 0) {
                    a.movRR32(X64Asm.R8, X64Asm.RBX);
                } else if (dop.seg == 1) {
                    a.movRR32(X64Asm.R8, X64Asm.R9);
                } else {
                    a.load32(X64Asm.R8, X64Asm.RSP, @as(i32, dop.seg) * 4);
                }
                if (dop.off != 0) a.addRI32(X64Asm.R8, dop.off);

                a.load32Idx4(X64Asm.RSI, X64Asm.R13, X64Asm.R8, 0);
            }
            a.testRR32(X64Asm.RSI, X64Asm.RSI);
            const raw_xv = a.jccRel32(X64Asm.CC_NS);
            a.shrRI32(X64Asm.RSI, tables.VAL_SHIFT32);
            a.andRI32(X64Asm.RSI, 0xFF);
            a.patchRel32(raw_xv, a.pos);

            if (dop.kind == .rot) {
                // Branchless top-trit selection via cmovae (eliminates 2 unpredictable branches!)
                a.xorRR32(X64Asm.RCX, X64Asm.RCX);
                a.movRI32(X64Asm.RAX, tables.THIRD);
                a.cmpRI32(X64Asm.RSI, tables.THIRD);
                a.cmovaeRR32(X64Asm.RCX, X64Asm.RAX);
                a.movRI32(X64Asm.RAX, 2 * tables.THIRD);
                a.cmpRI32(X64Asm.RSI, 2 * tables.THIRD);
                a.cmovaeRR32(X64Asm.RCX, X64Asm.RAX);

                a.movRR32(X64Asm.RDX, X64Asm.RSI);
                a.subRR32(X64Asm.RDX, X64Asm.RCX);
                a.movRI32(X64Asm.RAX, 0xAAAA_AAAB);
                a.imulRR64(X64Asm.RAX, X64Asm.RDX);
                a.shrRI64(X64Asm.RAX, 33);
                a.imulRRI32(X64Asm.RSI, X64Asm.RAX, 3);
                a.subRR32(X64Asm.RDX, X64Asm.RSI);
                a.imulRRI32(X64Asm.RDX, X64Asm.RDX, @intCast(tables.POW17));
                a.addRR32(X64Asm.RAX, X64Asm.RCX);
                a.addRR32(X64Asm.RAX, X64Asm.RDX);
                a.movRR32(X64Asm.R15, X64Asm.RAX);
            } else {
                const has_avx2 = comptime std.Target.x86.featureSetHas(@import("builtin").cpu.features, .avx2);
                const has_avx = comptime std.Target.x86.featureSetHas(@import("builtin").cpu.features, .avx);
                a.movRR32(X64Asm.RDI, X64Asm.R15);
                if (has_avx2 and data_ops.len <= 2) {
                    // G8v18: inline 256-bit AVX2 4-way parallel crz19Fast in 1- and 2-data-op traces
                    self.emitAvx2Crz19Body(&a, start_pos);
                } else if (has_avx and data_ops.len <= 2) {
                    // G8v16: inline AVX crz19Fast in 1- and 2-data-op traces (eliminates call/ret!)
                    self.emitAvxCrz19Body(&a, start_pos);
                } else {
                    // Direct call to custom-ABI crz19Fast (preserves r8, r9, r10..r15, rbx, rbp!)
                    const cp = a.callRel32();
                    patchArenaRel32(arena, start_pos + cp, self.crz19_fast_off);
                }
                a.movRR32(X64Asm.R15, X64Asm.RAX);
            }

            a.movRR32(X64Asm.RAX, X64Asm.R15);
            a.cmpRI32(X64Asm.R15, tables.XLAT_N);
            const fast_pack = a.jccRel32(X64Asm.CC_AE);
            a.store32(X64Asm.RSP, 32, X64Asm.R11);
            a.store32(X64Asm.RSP, 36, X64Asm.R8);
            if (num_segs >= 2 and !need_seg_stack) a.store32(X64Asm.RSP, 4, X64Asm.R9);
            a.movRR32(X64Asm.RDI, X64Asm.R8);
            a.movRR32(X64Asm.RSI, X64Asm.R15);
            a.callMem64(X64Asm.R12, 48); // pack32C
            if (num_segs >= 2 and !need_seg_stack) a.load32(X64Asm.R9, X64Asm.RSP, 4);
            a.load32(X64Asm.R8, X64Asm.RSP, 36);
            a.load32(X64Asm.R11, X64Asm.RSP, 32);
            a.patchRel32(fast_pack, a.pos);

            a.store32Idx4(X64Asm.R13, X64Asm.R8, 0, X64Asm.RAX);

            // Zero-TLB-miss unsigned range pre-filter before touching 138 MiB corridor data_watch bitmap!
            a.movRR32(X64Asm.RAX, X64Asm.R8);
            a.subReg32Mem32Disp(X64Asm.RAX, X64Asm.R12, 96); // - ctx.dw_min
            a.cmpReg32Mem32Disp(X64Asm.RAX, X64Asm.R12, 100); // vs ctx.dw_span
            const skip_dw0 = a.jccRel32(X64Asm.CC_A);
            a.load64(X64Asm.RCX, X64Asm.R12, 16);
            a.testRR64(X64Asm.RCX, X64Asm.RCX);
            const skip_dw1 = a.jccRel32(X64Asm.CC_E);
            a.movRR32(X64Asm.RAX, X64Asm.R8);
            a.shrRI32(X64Asm.RAX, 5);
            a.load32Idx4(X64Asm.RAX, X64Asm.RCX, X64Asm.RAX, 0);
            a.btRR32(X64Asm.RAX, X64Asm.R8);
            const skip_dw2 = a.jccRel32(X64Asm.CC_AE); // JNC
            a.store32(X64Asm.RSP, 32, X64Asm.R11);
            if (num_segs >= 2 and !need_seg_stack) a.store32(X64Asm.RSP, 4, X64Asm.R9);
            a.movRR64(X64Asm.RDI, X64Asm.R12);
            a.callMem64(X64Asm.R12, 64); // dataWriteHookC(ctx)
            if (num_segs >= 2 and !need_seg_stack) a.load32(X64Asm.R9, X64Asm.RSP, 4);
            a.load32(X64Asm.R11, X64Asm.RSP, 32);
            a.patchRel32(skip_dw0, a.pos);
            a.patchRel32(skip_dw1, a.pos);
            a.patchRel32(skip_dw2, a.pos);
        }

        // 5. Execute live code updates + 1-instruction corridor dirty_mask notifications!
        var loaded_corr_hot = false;
        var cur_base_addr: u32 = 0xFFFF_FFFF;
        for (live_encs) |le| {
            var disp: i32 = 0;
            if (cur_base_addr != 0xFFFF_FFFF and le.addr >= cur_base_addr and (le.addr - cur_base_addr) <= 30) {
                disp = @as(i32, @intCast(le.addr - cur_base_addr)) * 4;
            } else {
                a.movRI32(X64Asm.R10, le.addr);
                cur_base_addr = le.addr;
                disp = 0;
            }
            switch (le.kind) {
                .p2_xor, .exact_xor => {
                    if (le.val != 0) {
                        a.xorMem32Idx4Imm(X64Asm.R13, X64Asm.R10, disp, le.val);
                    }
                },
                .next_step => {
                    a.load32Idx4(X64Asm.RAX, X64Asm.R13, X64Asm.R10, disp);
                    a.movRR32(X64Asm.RDX, X64Asm.RAX);
                    a.andRI32(X64Asm.RDX, META_MASK);
                    var cnt: u8 = 0;
                    while (cnt < le.count) : (cnt += 1) {
                        a.andRI32(X64Asm.RAX, tables.STATE_MASK32);
                        a.load32Idx4(X64Asm.RAX, X64Asm.R14, X64Asm.RAX, 0);
                    }
                    a.orRR32(X64Asm.RAX, X64Asm.RDX);
                    a.store32Idx4(X64Asm.R13, X64Asm.R10, disp, X64Asm.RAX);
                },
            }
            if (le.has_corr_owner) {
                if (!loaded_corr_hot) {
                    a.load64(X64Asm.RCX, X64Asm.R12, 56); // ctx.corr_hot
                    loaded_corr_hot = true;
                }
                const byte_off: i32 = @as(i32, le.corr_block_id) * 32 + @as(i32, le.corr_gate_idx >> 3);
                const bit_mask: u8 = @as(u8, 1) << @intCast(le.corr_gate_idx & 7);
                a.orMem8Imm(X64Asm.RCX, byte_off, bit_mask);
            }
        }
        if (defer_slot_idx) |ds_idx| {
            const ds_hits_ptr = &self.storage.?.defer_slots[ds_idx].hits;
            a.movRI64(X64Asm.RAX, @intFromPtr(ds_hits_ptr));
            a.incMem64(X64Asm.RAX);
            const byte_off: i32 = 184 + @as(i32, ds_idx >> 3);
            const bit_mask: u8 = @as(u8, 1) << @intCast(ds_idx & 7);
            a.orMem8Imm(X64Asm.R12, byte_off, bit_mask);
        }

        // Exact per-slot step accounting (G8v16: only emit in-trace RMW for diag or multi-variant/high-attempt slots;
        // trampoline exit accounts for entry-slot steps in release with 200x fewer writes!).
        if (emit_slot_steps and dyn_jmp_c == null and step_count > 0) {
            a.movRI64(X64Asm.RAX, @intFromPtr(slot_steps_ptr));
            a.addMem64Imm32(X64Asm.RAX, step_count);
        }

        // Optional per-trace counters ONLY when --diag is enabled!
        if (self.diag_enabled and (dyn_jmp_c == null or step_count > 0)) {
            a.movRI64(X64Asm.RAX, @intFromPtr(&block_ptr.diag_hits));
            a.incMem64(X64Asm.RAX);
            if (step_count > 0) {
                a.movRI64(X64Asm.RAX, @intFromPtr(&block_ptr.diag_steps));
                a.addMem64Imm32(X64Asm.RAX, step_count);
            }
        }

        // 6. Advance d = d_last + seg_lens[last] and steps += step_count!
        const last_seg: usize = num_segs - 1;
        if (last_seg == 0) {
            // ebx already holds d_seg[0]!
        } else if (last_seg == 1 and !need_seg_stack) {
            a.movRR32(X64Asm.RBX, X64Asm.R9);
        } else {
            a.load32(X64Asm.RBX, X64Asm.RSP, @intCast(last_seg * 4));
        }
        if (seg_lens[last_seg] != 0) {
            a.addRI32(X64Asm.RBX, seg_lens[last_seg]);
        }
        if (step_count != 0) {
            a.addRI64_8(X64Asm.RBP, @intCast(step_count));
        }

        var exit_jmp_off: usize = 0;
        var exit_budget_off: usize = 0;

        if (dyn_jmp_c) |c_jmp| {
            // G8v6b Polymorphic Dynamic-JMP Terminator:
            // Executes the megamorphic JMP at (c_jmp, ebx) live in native x86-64, then chains via direct_chain_off!
            a.movRI32(X64Asm.R10, c_jmp);
            a.load32Idx4(X64Asm.RAX, X64Asm.R13, X64Asm.R10, 0);
            a.andRI32(X64Asm.RAX, 0xF800_0000);
            a.cmpRI32(X64Asm.RAX, tables.TK_JMP << tables.KIND_SHIFT32);
            const dj_f0 = a.jccRel32(X64Asm.CC_NE);

            a.cmpRI32(X64Asm.RBX, tables.END - 1);
            const dj_f1 = a.jccRel32(X64Asm.CC_AE);

            a.load32Idx4(X64Asm.RAX, X64Asm.R13, X64Asm.RBX, 0);
            a.testRR32(X64Asm.RAX, X64Asm.RAX);
            const dj_f2 = a.jccRel32(X64Asm.CC_E);
            const dj_raw = a.jccRel32(X64Asm.CC_NS);
            a.testRI32(X64Asm.RAX, tables.JIT_WATCH_BIT32);
            const dj_f5 = a.jccRel32(X64Asm.CC_NE);
            a.shrRI32(X64Asm.RAX, tables.VAL_SHIFT32);
            a.andRI32(X64Asm.RAX, 0xFF);
            a.patchRel32(dj_raw, a.pos);

            a.cmpRI32(X64Asm.RAX, tables.END);
            const dj_f3 = a.jccRel32(X64Asm.CC_AE);

            a.load32Idx4(X64Asm.RDX, X64Asm.R13, X64Asm.RAX, 0);
            a.testRR32(X64Asm.RDX, X64Asm.RDX);
            const dj_f4 = a.jccRel32(X64Asm.CC_NS);
            a.movRR32(X64Asm.R8, X64Asm.RDX); // save orig t for CODE_WATCH_BIT32 notification
            a.movRR32(X64Asm.RCX, X64Asm.RDX);
            a.andRI32(X64Asm.RCX, tables.JIT_META_MASK32);
            a.andRI32(X64Asm.RDX, tables.STATE_MASK32);
            a.load32Idx4(X64Asm.RDX, X64Asm.R14, X64Asm.RDX, 0);
            a.orRR32(X64Asm.RDX, X64Asm.RCX);
            a.store32Idx4(X64Asm.R13, X64Asm.RAX, 0, X64Asm.RDX);
            a.testRI32(X64Asm.R8, tables.CODE_WATCH_BIT32);
            const dj_no_cw = a.jccRel32(X64Asm.CC_E);
            a.movRR32(X64Asm.RDI, X64Asm.RAX);
            const dj_cw_call = a.callRel32();
            patchArenaRel32(arena, start_pos + dj_cw_call, self.code_write_stub_off);
            a.patchRel32(dj_no_cw, a.pos);

            a.addRI32(X64Asm.RAX, 1);
            a.addRI32(X64Asm.RBX, 1);
            a.addRI64_8(X64Asm.RBP, 1);
            if (emit_slot_steps) {
                a.movRI64(X64Asm.RDX, @intFromPtr(slot_steps_ptr));
                a.addMem64Imm32(X64Asm.RDX, @as(u32, step_count) + 1);
            }
            if (self.diag_enabled) {
                if (step_count == 0) {
                    a.movRI64(X64Asm.RDX, @intFromPtr(&block_ptr.diag_hits));
                    a.incMem64(X64Asm.RDX);
                }
                a.movRI64(X64Asm.RDX, @intFromPtr(&block_ptr.diag_steps));
                a.addMem64Imm32(X64Asm.RDX, 1);
            }
            const dj_chain = a.jmpRel32();
            patchArenaRel32(arena, start_pos + dj_chain, self.direct_chain_off);

            a.patchRel32(dj_f0, a.pos);
            a.patchRel32(dj_f1, a.pos);
            a.patchRel32(dj_f2, a.pos);
            a.patchRel32(dj_f3, a.pos);
            a.patchRel32(dj_f4, a.pos);
            a.patchRel32(dj_f5, a.pos);
            exit_budget_off = start_pos + a.pos;
            a.movRI32(X64Asm.RAX, c_jmp);
            a.xorRR32(X64Asm.RDX, X64Asm.RDX);
            const dj_ex = a.jmpRel32();
            patchArenaRel32(arena, start_pos + dj_ex, self.exit_off);
        } else {
            // Unified patchable chain exit using register r11d for CHAIN_BUDGET!
            // If end_c is a Super-Corridor entry, chains via corr_chain_off; otherwise routes
            // unpatched exits through direct_chain_off (handling inline TK_JMP/TK_MOVD/late corridors!).
            a.decR32(X64Asm.R11);
            const p_budget = a.jccRel32(X64Asm.CC_E);
            const ej = a.jmpRel32();
            exit_jmp_off = start_pos + ej;
            const chain_stub_off = start_pos + a.pos;
            a.movRI32(X64Asm.RAX, end_c);
            if (end_corr_id != EMPTY_ID) {
                a.movRI32(X64Asm.RDI, end_corr_id);
                const cp_chain = a.jmpRel32();
                patchArenaRel32(arena, start_pos + cp_chain, self.corr_chain_by_id_off);
            } else {
                const cp_chain = a.jmpRel32();
                patchArenaRel32(arena, start_pos + cp_chain, if (end_is_corr) self.corr_chain_off else self.direct_chain_off);
            }
            patchArenaRel32(arena, exit_jmp_off, chain_stub_off);
            a.patchRel32(p_budget, a.pos);
            exit_budget_off = start_pos + a.pos;
            a.movRI32(X64Asm.RAX, end_c);
            a.xorRR32(X64Asm.RDX, X64Asm.RDX);
            const ep = a.jmpRel32();
            patchArenaRel32(arena, start_pos + ep, self.exit_off);
        }

        // Bail reason stubs -> jump to patchable bail_fail!
        var reason_pos: [7]usize = [_]usize{0} ** 7;
        var reason_jump: [7]usize = [_]usize{0} ** 7;
        var used_reason = [_]bool{false} ** 7;
        for (0..bail_n) |bi| used_reason[bail_patches[bi].reason] = true;

        for (1..7) |r| {
            if (!used_reason[r]) continue;
            reason_pos[r] = a.pos;
            a.movRI32(X64Asm.RDX, @intCast(r));
            reason_jump[r] = a.jmpRel32();
        }

        const bail_fail_pos = a.pos;
        for (1..7) |r| {
            if (used_reason[r]) a.patchRel32(reason_jump[r], bail_fail_pos);
        }
        for (0..bail_n) |bi| {
            a.patchRel32(bail_patches[bi].pos, reason_pos[bail_patches[bi].reason]);
        }

        // Patchable bail-chain jump (targets next variant or bail_self_exit_off)!
        const bj = a.jmpRel32();
        const bail_jmp_off = start_pos + bj;

        const bail_self_exit_off = start_pos + a.pos;
        patchArenaRel32(arena, bail_jmp_off, bail_self_exit_off);
        a.movRI32(X64Asm.RAX, c0);
        const bep = a.jmpRel32();
        patchArenaRel32(arena, start_pos + bep, self.exit_off);

        if (a.overflow) return null;
        self.code_pos = start_pos + a.pos;
        return .{
            .code_off = start_pos,
            .loop_top_off = start_pos + loop_top,
            .seg1_ready_off = seg1_ready_off,
            .bail_jmp_off = bail_jmp_off,
            .bail_self_exit_off = bail_self_exit_off,
            .exit_jmp_off = exit_jmp_off,
            .exit_budget_off = exit_budget_off,
        };
    }

    inline fn flushDeferred(self: *JitTable, base: [*]u32) void {
        const m = self.ctx.deferred_dirty_mask;
        if ((m[0] | m[1] | m[2] | m[3]) != 0) {
            self.flushDeferredSlow(base);
        }
    }

    noinline fn flushDeferredSlow(self: *JitTable, base: [*]u32) void {
        const st = self.storage orelse return;
        for (0..4) |w| {
            var m = self.ctx.deferred_dirty_mask[w];
            if (m == 0) continue;
            self.ctx.deferred_dirty_mask[w] = 0;
            while (m != 0) {
                const bit: usize = @ctz(m);
                m &= m - 1;
                const ds_idx = w * 64 + bit;
                const ds = &st.defer_slots[ds_idx];
                const hits = ds.hits;
                if (hits == 0) continue;
                ds.hits = 0;
                for (ds.encs[0..ds.len]) |de| {
                    if (de.is_p2) {
                        if ((hits & 1) != 0) {
                            base[de.addr] ^= de.val;
                        }
                    } else {
                        var total: u64 = hits * @as(u64, de.count);
                        var cell = base[de.addr];
                        const meta = cell & META_MASK;
                        var v: u32 = (cell >> tables.VAL_SHIFT32) & 0xFF;
                        while (total > 0 and (v < 33 or v > 126)) {
                            cell = tables.NEXT32[cell & tables.STATE_MASK32];
                            v = (cell >> tables.VAL_SHIFT32) & 0xFF;
                            total -= 1;
                        }
                        if (total > 0) {
                            const clen: u32 = tables.CYCLE_LEN[v];
                            var rem: u32 = if (total < clen)
                                @intCast(total)
                            else if ((clen & (clen - 1)) == 0)
                                @as(u32, @truncate(total)) & (clen - 1)
                            else if (total <= std.math.maxInt(u32))
                                @as(u32, @truncate(total)) % clen
                            else
                                @intCast(total % @as(u64, clen));
                            while (rem > 0) : (rem -= 1) {
                                cell = tables.NEXT32[cell & tables.STATE_MASK32];
                            }
                        }
                        base[de.addr] = cell | meta;
                    }
                }
            }
        }
    }

    /// Execute compiled native x86-64 trace chain starting at live `c_in`!
    pub noinline fn execTrace(
        self: *JitTable,
        base: [*]u32,
        corridors: *Corridors32,
        a_in: u32,
        c_in: u32,
        d_in: u32,
    ) TraceRes {
        const st = self.storage orelse return .{ .a = a_in, .c = c_in, .d = d_in, .delta_steps = 0, .ran = false };
        const tramp = self.trampoline_fn orelse return .{ .a = a_in, .c = c_in, .d = d_in, .delta_steps = 0, .ran = false };
        const arena = self.code_arena orelse return .{ .a = a_in, .c = c_in, .d = d_in, .delta_steps = 0, .ran = false };

        const slot_idx: u16 = if (self.last_c == c_in and self.last_slot_idx != 0xFFFF)
            self.last_slot_idx
        else blk: {
            const found = findEntryIdx(st, c_in) orelse return .{ .a = a_in, .c = c_in, .d = d_in, .delta_steps = 0, .ran = false };
            self.last_c = c_in;
            self.last_slot_idx = found;
            break :blk found;
        };

        const slot = &st.entry_tab[slot_idx];
        if (slot.disabled) {
            if (tables.isExec32(base[c_in])) base[c_in] &= ~tables.TRACE_BIT32;
            return .{ .a = a_in, .c = c_in, .d = d_in, .delta_steps = 0, .ran = false };
        }
        if (slot.dirty) {
            self.reverifySlot(st, slot_idx, base);
            if (slot.stub_kind == .none) {
                return .{ .a = a_in, .c = c_in, .d = d_in, .delta_steps = 0, .ran = false };
            }
        }

        if (!self.ctx_init) {
            self.ctx = .{
                .base = base,
                .next32 = &tables.NEXT32,
                .data_watch = corridors.data_watch_bits,
                .corridors = @ptrCast(corridors),
                .jit = @ptrCast(self),
                .crz4 = &tables.CRZ4,
                .fn_pack32 = @ptrCast(&pack32C),
                .corr_hot = corridors.hotBasePtr(),
                .fn_data_wr = @ptrCast(&dataWriteHookC),
                .a = a_in,
                .d = d_in,
                .steps = 0,
                .bail_reason = 0,
                .exit_c = c_in,
                .dw_min = corridors.data_watch_min,
                .dw_span = corridors.dataWatchSpan(),
                .direct_tab = &st.direct_tab,
                .jump_table = arena,
                .fn_corr_step = @ptrCast(&corrStepFromJitC),
                .corr_code_owner = corridors.codeOwnerBasePtr(),
                .corr_dcache = corridors.dcacheBasePtr(),
                .corr_entry_tab = corridors.entryTabBasePtr(),
                .corr_c_addr = corridors.cAddrBasePtr(),
                .corr_prefix_hits = corridors.prefixHitsBasePtr(),
                .corr_epoch = corridors.epochPtr(),
                .diag_mode = if (self.diag_enabled) 1 else 0,
                .corr_epoch_val = corridors.data_epoch,
                .corr_epoch_shifted = @as(u64, corridors.data_epoch) << 43,
            };
            self.ctx_init = true;
        } else {
            if (self.ctx.corr_hot == null and corridors.storage != null) {
                self.ctx.data_watch = corridors.data_watch_bits;
                self.ctx.corr_hot = corridors.hotBasePtr();
                self.ctx.corr_code_owner = corridors.codeOwnerBasePtr();
                self.ctx.corr_dcache = corridors.dcacheBasePtr();
                self.ctx.corr_entry_tab = corridors.entryTabBasePtr();
                self.ctx.corr_c_addr = corridors.cAddrBasePtr();
                self.ctx.corr_prefix_hits = corridors.prefixHitsBasePtr();
                self.ctx.corr_epoch = corridors.epochPtr();
            }
            self.ctx.diag_mode = if (self.diag_enabled) 1 else 0;
            self.ctx.corr_epoch_val = corridors.data_epoch;
            self.ctx.corr_epoch_shifted = @as(u64, corridors.data_epoch) << 43;
            self.ctx.a = a_in;
            self.ctx.d = d_in;
            self.ctx.dw_min = corridors.data_watch_min;
            self.ctx.dw_span = corridors.dataWatchSpan();
        }

        const stub_ptr: *const anyopaque = @ptrCast(arena + jumpTableOff(slot_idx));
        const ran_u32 = tramp(&self.ctx, stub_ptr);
        self.flushDeferred(base);

        const steps_done = self.ctx.steps;
        const exit_c = self.ctx.exit_c;
        const reason = self.ctx.bail_reason;

        if (reason != 0) {
            // Identify the slot that bailed (either `slot` itself or a chained destination slot!).
            const b_sidx: ?u16 = if (exit_c == c_in) slot_idx else findEntryIdx(st, exit_c);
            if (b_sidx) |bsi| {
                const bslot = &st.entry_tab[bsi];
                bslot.bails += 1;
                // Trigger polymorphic dynamic-JMP fallback once a slot shows >=2 specialized variants & JMP bails!
                if (reason == 5 and !bslot.poly_tried and (bslot.var_count >= 4 or (bslot.var_count >= 2 and bslot.bails >= 16))) {
                    bslot.poly_tried = true;
                    _ = self.tryCompilePoly(st, base, corridors, bsi, exit_c, self.ctx.d);
                }
                // Only compile new variants on structural phase/branch mismatches (r=1,2,5)!
                // Grow past 24 variants only for genuinely hot slots (bails >= 1024, every 256 bails)
                // so short workloads (startup) avoid cold compilation overhead!
                const allow_compile = if (bslot.var_count < 24)
                    (bslot.bails == 4 or (bslot.bails & 0x1F) == 0)
                else
                    (bslot.bails >= 1024 and (bslot.bails & 0xFF) == 0);
                if ((reason == 1 or reason == 2 or reason == 5) and
                    bslot.var_count < MAX_VARIANTS and bslot.compile_attempts < 96 and
                    allow_compile)
                {
                    bslot.compile_attempts += 1;
                    _ = self.compileAt(st, base, corridors, exit_c, self.ctx.d);
                }
                if (bslot.bails >= 256 and (bslot.bails & 0xFF) == 0) {
                    if (bslot.var_count >= MAX_VARIANTS or bslot.compile_attempts >= 96) {
                        if (bslot.steps < bslot.bails * 8) {
                            bslot.disabled = true;
                            self.setJumpTableDisabled(bsi, exit_c);
                            if (exit_c < tables.END and tables.isExec32(base[exit_c])) {
                                base[exit_c] &= ~tables.TRACE_BIT32;
                            }
                            self.stat_disarmed += 1;
                        }
                    }
                }
            }
            if (ran_u32 == 0) {
                self.stat_bails += 1;
                self.stat_bail_by_reason[@min(reason, 7)] += 1;
            }
        }

        if (ran_u32 != 0) {
            self.stat_hits += 1;
            self.stat_steps += steps_done;
            if (!self.diag_enabled) {
                st.entry_tab[slot_idx].steps += steps_done;
            }
            if (self.diag_enabled) {
                const fl: u8 = if (exit_c < tables.END) blk: {
                    const ec = base[exit_c];
                    var f: u8 = 0;
                    if ((ec & tables.TRACE_BIT32) != 0) f |= 1;
                    if ((ec & tables.CORR_BIT32) != 0) f |= 2;
                    if ((ec & tables.CODE_WATCH_BIT32) != 0) f |= 4;
                    if ((ec & tables.JIT_WATCH_BIT32) != 0) f |= 8;
                    if (findEntryIdx(st, exit_c)) |esi| {
                        if (st.entry_tab[esi].disabled) f |= 16 else f |= 32;
                    }
                    break :blk f;
                } else 0;
                const k8: u8 = if (exit_c < tables.END) @truncate(tables.kindTag32(base[exit_c])) else 0;
                const next_c_sample: u32 = if (k8 == tables.TK_JMP and self.ctx.d < tables.END and base[self.ctx.d] != 0)
                    tables.rawValue32(base[self.ctx.d]) + 1
                else
                    0xFFFF_FFFF;
                const r8: u8 = @truncate(@min(reason, 255));
                var idx: usize = ((exit_c *% 2654435761 ^ (@as(u32, r8) *% 0x9E37_79B9)) >> 19) & 8191;
                var min_idx: usize = idx;
                var min_cnt: u64 = std.math.maxInt(u64);
                var matched = false;
                var p: usize = 0;
                while (p < 16) : (p += 1) {
                    if (self.diag_exit_c[idx] == exit_c and self.diag_exit_reason[idx] == r8) {
                        self.diag_exit_cnt[idx] += 1;
                        self.diag_exit_steps[idx] += steps_done;
                        self.diag_exit_flags[idx] = fl;
                        self.diag_exit_kind[idx] = k8;
                        self.diag_exit_next_c[idx] = next_c_sample;
                        matched = true;
                        break;
                    }
                    if (self.diag_exit_c[idx] == 0xFFFF_FFFF) {
                        min_idx = idx;
                        min_cnt = 0;
                        break;
                    }
                    if (self.diag_exit_cnt[idx] < min_cnt) {
                        min_cnt = self.diag_exit_cnt[idx];
                        min_idx = idx;
                    }
                    idx = (idx + 1) & 8191;
                }
                if (!matched and min_cnt <= 2) {
                    self.diag_exit_c[min_idx] = exit_c;
                    self.diag_exit_reason[min_idx] = r8;
                    self.diag_exit_flags[min_idx] = fl;
                    self.diag_exit_kind[min_idx] = k8;
                    self.diag_exit_next_c[min_idx] = next_c_sample;
                    self.diag_exit_cnt[min_idx] = 1;
                    self.diag_exit_steps[min_idx] = steps_done;
                }
            }
            return .{
                .a = self.ctx.a,
                .c = exit_c,
                .d = self.ctx.d,
                .delta_steps = steps_done,
                .ran = true,
                .bailed = (reason != 0),
            };
        }
        return .{ .a = a_in, .c = c_in, .d = d_in, .delta_steps = 0, .ran = false };
    }

    pub fn dumpDiag(self: *const JitTable) void {
        const st = self.storage orelse return;
        std.debug.print(
            "=== JIT DIAG (G8v9) === active={} poly={} defer={} code_bytes={} invals_data={} disarmed={} evictions={}\n",
            .{ self.active_count, self.stat_poly_compiles, self.defer_count, self.code_pos, self.stat_invals_data, self.stat_disarmed, self.stat_evictions },
        );
        std.debug.print(
            "  bail_reasons(top): exact/rojmp={} dyn_nop={} seg/watch={} movd0={} jmp={} data={} verify_fail={}\n",
            .{
                self.stat_bail_by_reason[1],
                self.stat_bail_by_reason[2],
                self.stat_bail_by_reason[3],
                self.stat_bail_by_reason[4],
                self.stat_bail_by_reason[5],
                self.stat_bail_by_reason[6],
                self.stat_bail_by_reason[7],
            },
        );
        // Count dispatch stub kinds across active EntrySlots
        var sk_cnt = [_]u32{0} ** 6;
        var slot_idxs: [ENTRY_SIZE]usize = undefined;
        var slot_n: usize = 0;
        for (0..ENTRY_SIZE) |si| {
            const es = &st.entry_tab[si];
            if (es.addr != 0xFFFF_FFFF) {
                sk_cnt[@intFromEnum(es.stub_kind)] += 1;
                slot_idxs[slot_n] = si;
                slot_n += 1;
            }
        }
        std.debug.print(
            "  entry_stubs(total={}): single={} exact_sw={} jmp_sw={} s1_jmp_sw={} chain={} none={}\n",
            .{ slot_n, sk_cnt[1], sk_cnt[2], sk_cnt[3], sk_cnt[5], sk_cnt[4], sk_cnt[0] },
        );
        // Top 15 EntrySlots by bails
        for (1..slot_n) |i| {
            const key = slot_idxs[i];
            const kb = st.entry_tab[key].bails;
            var j = i;
            while (j > 0 and st.entry_tab[slot_idxs[j - 1]].bails < kb) : (j -= 1) slot_idxs[j] = slot_idxs[j - 1];
            slot_idxs[j] = key;
        }
        std.debug.print("  TOP 15 ENTRIES BY BAILS:\n", .{});
        for (0..@min(slot_n, 15)) |rank| {
            const es = &st.entry_tab[slot_idxs[rank]];
            if (es.bails == 0) break;
            std.debug.print(
                "    c0={} vars={} att={} poly={} ptry={} pfail={} stub={s} dis={} | steps={} bails={}\n",
                .{ es.addr, es.var_count, es.compile_attempts, @intFromBool(es.poly_id != EMPTY_ID), @intFromBool(es.poly_tried), es.diag_poly_fail, @tagName(es.stub_kind), @intFromBool(es.disabled), es.steps, es.bails },
            );
        }
        var idxs: [MAX_TRACES]usize = undefined;
        const n: usize = self.active_count;
        for (0..n) |i| idxs[i] = i;
        for (1..n) |i| {
            const key = idxs[i];
            const ks = st.blocks[key].diag_steps;
            var j = i;
            while (j > 0) : (j -= 1) {
                if (st.blocks[idxs[j - 1]].diag_steps >= ks) break;
                idxs[j] = idxs[j - 1];
            }
            idxs[j] = key;
        }
        var total_blk_hits: u64 = 0;
        var total_blk_steps: u64 = 0;
        for (0..n) |i| {
            total_blk_hits += st.blocks[i].diag_hits;
            total_blk_steps += st.blocks[i].diag_steps;
        }
        std.debug.print(
            "  TRAMPOLINE: entries={} pure_jit_hits={} pure_jit_steps={} corr_from_jit={} (fails={}, steps={})\n",
            .{ self.stat_hits, total_blk_hits, total_blk_steps, self.stat_corr_calls, self.stat_corr_fails, self.stat_corr_steps_from_jit },
        );
        {
            var eord: [8192]usize = undefined;
            var ecnt: usize = 0;
            var total_exits: u64 = 0;
            for (0..8192) |k| {
                if (self.diag_exit_c[k] != 0xFFFF_FFFF) {
                    eord[ecnt] = k;
                    ecnt += 1;
                    total_exits += self.diag_exit_cnt[k];
                }
            }
            for (1..ecnt) |i| {
                const key = eord[i];
                const kc = self.diag_exit_cnt[key];
                var j = i;
                while (j > 0 and self.diag_exit_cnt[eord[j - 1]] < kc) : (j -= 1) eord[j] = eord[j - 1];
                eord[j] = key;
            }
            std.debug.print("  TOP 25 TRAMPOLINE EXITS (uniq={} sum={} fl:1=TR 2=CR 4=CW 8=JW 16=DIS 32=ESLOT; k:17=NOP 18=JMP 19=MOVD 20=ROT 21=CRZ):\n", .{ ecnt, total_exits });
            for (0..@min(ecnt, 25)) |rank| {
                const k = eord[rank];
                const avg = if (self.diag_exit_cnt[k] > 0) self.diag_exit_steps[k] / self.diag_exit_cnt[k] else 0;
                std.debug.print("    exit_c={} r={} fl=0x{x} k={} jmp_to={} | cnt={} avg_steps={}\n", .{
                    self.diag_exit_c[k], self.diag_exit_reason[k], self.diag_exit_flags[k], self.diag_exit_kind[k], self.diag_exit_next_c[k], self.diag_exit_cnt[k], avg,
                });
            }
        }
        std.debug.print("  TOP 15 TRACES BY STEPS:\n", .{});
        for (0..@min(n, 15)) |rank| {
            const id = idxs[rank];
            const b = &st.blocks[id];
            if (b.diag_steps == 0) break;
            const es = &st.entry_tab[b.slot_idx];
            var vpos: i32 = -1;
            if (es.poly_id == id) {
                vpos = 99;
            } else {
                for (0..es.var_count) |vi| {
                    if (es.ids[vi] == id) {
                        vpos = @intCast(vi);
                        break;
                    }
                }
            }
            var excl_le: u32 = 0;
            var defer_le: u32 = 0;
            for (0..b.live_enc_n) |li| {
                const la = b.live_enc_addr[li];
                const lk = b.live_enc_kind[li];
                const is_corr = b.live_enc_corr[li];
                var owners: u32 = 0;
                if (findCodeSlot(st, la)) |cs| {
                    for (0..MASK_WORDS) |w| owners += @popCount(cs.any_watch[w]);
                }
                if (owners <= 1) excl_le += 1;
                if (!is_corr and lk != .exact_xor and owners <= 1) defer_le += 1;
            }
            std.debug.print(
                "    #{:4} c0={}->{} v={}/{s} L={} seg={} jmp={} dat={}({}r/{}c) ec={} rj={} dn={} w={} le={}({}/{}/{},def={},imm={},corr={}) sl={} | hits={} steps={}\n",
                .{
                    id, b.c0, b.end_c, vpos, @tagName(es.stub_kind), b.step_count, b.num_segs, b.jmp_n, b.data_n, b.rot_n, b.crz_n,
                    b.exact_chk_n, b.ro_jmp_n, b.dyn_nop_n, b.watch_n, b.live_enc_n,
                    b.le_p2_n, b.le_exact_n, b.le_next_n, b.le_def_n, b.le_imm_n, b.le_corr_n,
                    @intFromBool(b.can_self_loop), b.diag_hits, b.diag_steps,
                },
            );
        }
    }
};
