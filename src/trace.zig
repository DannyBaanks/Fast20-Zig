//! G6 General Zero-Write Linear Trace Corridors.
//!
//! Automatically discovers and compiles hot straight-line Malbolge traces
//! (3..24 steps of NOP/JMP/MOVD/ROT/CRZ) where every modified code cell is either:
//!   (A) Self-restoring period-2 (touched 2m times, net zero memory change, watched via CODE_WATCH_BIT),
//!   (B) Always-NOP entry cell c_0 (advanced live by c0_mult encrypts), or
//!   (C) Pure deferred-encrypt cell (Always-NOP or pure JMP target; set to 0 sentinel in base[]
//!       and materialized lazily via exact encryptN(orig, pending * mult) on any external access).
//!
//! Zero hardcoded addresses; 100% semantically exact for any Fast20 program.

const std = @import("std");
const tables = @import("tables.zig");
const corridor_mod = @import("corridor.zig");

pub const MAX_TRACES: usize = 64;
pub const MAX_STEPS: usize = 24;
pub const MAX_JMPS: usize = 10;
pub const MAX_DATA_OPS: usize = 4;
pub const MAX_WATCH: usize = 14;
pub const MAX_DEFERRED: usize = 20;

const ENTRY_SIZE: usize = 256;
const ENTRY_MASK: usize = ENTRY_SIZE - 1;
const OWNER_SIZE: usize = 4096;
const OWNER_MASK: usize = OWNER_SIZE - 1;
const CODE_OWNER_SIZE: usize = 2048;
const CODE_OWNER_MASK: usize = CODE_OWNER_SIZE - 1;
const SAMPLE_SIZE: usize = 256;
const SAMPLE_MASK: usize = SAMPLE_SIZE - 1;

const EMPTY_ID: u16 = 0xFFFF;
const TOMB_ID: u16 = 0xFFFE;

inline fn hashAddr(addr: u32) u32 {
    return addr *% 2654435761;
}

const HashSlot = struct {
    addr: u32 = 0,
    id: u16 = EMPTY_ID,
};

const CodeMaskSlot = struct {
    addr: u32 = 0,
    mask: u64 = 0,
};

const SampleSlot = struct {
    addr: u32 = 0xFFFF_FFFF,
    hits: u16 = 0,
    fails: u16 = 0,
};

pub const DataOpKind = enum(u8) { rot = 0, crz = 1 };

pub const DataOp = struct {
    seg: u8,
    off: u8,
    kind: DataOpKind,
};

pub const JmpCheck = struct {
    seg: u8,
    off: u8,
    small: bool,
    target: u32,
};

pub const TraceRes = struct {
    a: u32,
    c: u32,
    d: u32,
    delta_steps: u64,
    ran: bool,
};

pub fn TraceTable(comptime Cell: type) type {
    const is_u32 = (Cell == u32);
    const CORR_BIT: Cell = if (is_u32) tables.CORR_BIT32 else tables.CORR_BIT64;
    const CODE_WATCH_BIT: Cell = if (is_u32) tables.CODE_WATCH_BIT32 else tables.CODE_WATCH_BIT64;
    const TRACE_BIT: Cell = if (is_u32) tables.TRACE_BIT32 else tables.TRACE_BIT64;
    const P2_BIT: Cell = if (is_u32) tables.P2_BIT32 else tables.P2_BIT64;
    const STRIP_META_MASK: Cell = ~(CORR_BIT | CODE_WATCH_BIT | TRACE_BIT);
    const Corridors = corridor_mod.CorridorTable(Cell);

    const Block = struct {
        c0: u32,
        end_c: u32,
        watch_min: u32,
        watch_max: u32,
        block_pending: u64,

        step_count: u8,
        seg0_len: u8,
        seg1_len: u8,
        movd_off: u8,
        has_movd: bool,
        c0_always_nop: bool,
        c0_mult: u8,
        jmp_n: u8,
        data_n: u8,
        watch_n: u8,
        def_n: u8,
        next_id: u16,
        active: bool,
        code_clean: bool,

        jmps: [MAX_JMPS]JmpCheck,
        data_ops: [MAX_DATA_OPS]DataOp,

        watch_addr: [MAX_WATCH]u32,
        watch_exp: [MAX_WATCH]Cell,

        def_addr: [MAX_DEFERRED]u32,
        def_orig: [MAX_DEFERRED]Cell,
        def_mult: [MAX_DEFERRED]u8,

        inline fn rangeDisjointFromWatch(self: *const @This(), d_base: u32, len: u8) bool {
            if (len == 0) return true;
            if (d_base > self.watch_max or d_base + len <= self.watch_min) return true;
            var i: usize = 0;
            while (i < self.watch_n) : (i += 1) {
                const wa = self.watch_addr[i];
                if (wa >= d_base and wa < d_base + len) return false;
            }
            return true;
        }

        fn verifyLiveCode(self: *const @This(), base: [*]const Cell) bool {
            if (self.c0_always_nop) {
                const c0_cell = base[self.c0];
                const ok = if (comptime is_u32) tables.isAlwaysNop32(c0_cell) else tables.isAlwaysNop64(c0_cell);
                if (!ok) return false;
            }
            var i: usize = 0;
            while (i < self.watch_n) : (i += 1) {
                const wa = self.watch_addr[i];
                if (self.c0_always_nop and wa == self.c0) continue;
                const cur = base[wa] & STRIP_META_MASK;
                if (cur != self.watch_exp[i]) return false;
            }
            return true;
        }
    };

    const Storage = struct {
        blocks: [MAX_TRACES]Block,
        entry_tab: [ENTRY_SIZE]HashSlot,
        owner_tab: [OWNER_SIZE]HashSlot,
        code_owner_tab: [CODE_OWNER_SIZE]CodeMaskSlot,
        samples: [SAMPLE_SIZE]SampleSlot,
    };

    return struct {
        const Self = @This();

        storage: ?*Storage = null,
        active_count: u32 = 0,
        active_mask: u64 = 0,
        last_c: u32 = 0xFFFF_FFFF,
        last_id: u16 = EMPTY_ID,

        stat_hits: u64 = 0,
        stat_steps: u64 = 0,
        stat_activations: u64 = 0,
        stat_materializes: u64 = 0,
        stat_flushes: u64 = 0,

        pub fn init() Self {
            return .{};
        }

        pub fn deinit(self: *Self) void {
            if (self.storage) |st| {
                std.heap.page_allocator.destroy(st);
                self.storage = null;
            }
            self.active_count = 0;
            self.active_mask = 0;
            self.last_c = 0xFFFF_FFFF;
            self.last_id = EMPTY_ID;
        }

        fn ensureStorage(self: *Self) ?*Storage {
            if (self.storage) |st| return st;
            const st = std.heap.page_allocator.create(Storage) catch return null;
            for (&st.blocks) |*b| b.active = false;
            @memset(&st.entry_tab, .{});
            @memset(&st.owner_tab, .{});
            @memset(&st.code_owner_tab, .{});
            @memset(&st.samples, .{});
            self.storage = st;
            return st;
        }

        inline fn cellVal(cell: Cell) u32 {
            return if (comptime is_u32) tables.rawValue32(cell) else @truncate(cell);
        }

        inline fn cellIsExec(cell: Cell) bool {
            return if (comptime is_u32) tables.isExec32(cell) else cell >= tables.KIND_ONE64;
        }

        inline fn cellKind(cell: Cell) tables.Kind {
            return if (comptime is_u32) tables.kind32(cell) else tables.kind64(cell);
        }

        inline fn cellEncrypt(cell: Cell) Cell {
            return if (comptime is_u32) tables.encrypt32(cell) else tables.encrypt64(cell);
        }

        inline fn cellPack(addr: u32, v: u32) Cell {
            return if (comptime is_u32) tables.pack32(addr, v) else tables.pack64(addr, v);
        }

        inline fn findEntry(st: *const Storage, c: u32) ?u16 {
            var idx: usize = (hashAddr(c) >> 24) & ENTRY_MASK;
            var probes: usize = 0;
            while (probes < ENTRY_SIZE) : (probes += 1) {
                const slot = st.entry_tab[idx];
                if (slot.id == EMPTY_ID) return null;
                if (slot.id != TOMB_ID and slot.addr == c) return slot.id;
                idx = (idx + 1) & ENTRY_MASK;
            }
            return null;
        }

        fn insertEntry(st: *Storage, c: u32, id: u16) void {
            var idx: usize = (hashAddr(c) >> 24) & ENTRY_MASK;
            var first_tomb: ?usize = null;
            var probes: usize = 0;
            while (probes < ENTRY_SIZE) : (probes += 1) {
                const slot = st.entry_tab[idx];
                if (slot.id == EMPTY_ID) {
                    const dst = first_tomb orelse idx;
                    st.entry_tab[dst] = .{ .addr = c, .id = id };
                    return;
                }
                if (slot.id == TOMB_ID) {
                    if (first_tomb == null) first_tomb = idx;
                } else if (slot.addr == c) {
                    st.entry_tab[idx].id = id;
                    return;
                }
                idx = (idx + 1) & ENTRY_MASK;
            }
        }

        fn removeEntry(st: *Storage, c: u32) void {
            var idx: usize = (hashAddr(c) >> 24) & ENTRY_MASK;
            var probes: usize = 0;
            while (probes < ENTRY_SIZE) : (probes += 1) {
                const slot = st.entry_tab[idx];
                if (slot.id == EMPTY_ID) return;
                if (slot.id != TOMB_ID and slot.addr == c) {
                    st.entry_tab[idx].id = TOMB_ID;
                    return;
                }
                idx = (idx + 1) & ENTRY_MASK;
            }
        }

        fn findOwner(st: *const Storage, addr: u32) ?u16 {
            var idx: usize = (hashAddr(addr) >> 20) & OWNER_MASK;
            var probes: usize = 0;
            while (probes < OWNER_SIZE) : (probes += 1) {
                const slot = st.owner_tab[idx];
                if (slot.id == EMPTY_ID) return null;
                if (slot.id != TOMB_ID and slot.addr == addr) return slot.id;
                idx = (idx + 1) & OWNER_MASK;
            }
            return null;
        }

        fn insertOwner(st: *Storage, addr: u32, id: u16) void {
            var idx: usize = (hashAddr(addr) >> 20) & OWNER_MASK;
            var first_tomb: ?usize = null;
            var probes: usize = 0;
            while (probes < OWNER_SIZE) : (probes += 1) {
                const slot = st.owner_tab[idx];
                if (slot.id == EMPTY_ID) {
                    const dst = first_tomb orelse idx;
                    st.owner_tab[dst] = .{ .addr = addr, .id = id };
                    return;
                }
                if (slot.id == TOMB_ID) {
                    if (first_tomb == null) first_tomb = idx;
                } else if (slot.addr == addr) {
                    st.owner_tab[idx].id = id;
                    return;
                }
                idx = (idx + 1) & OWNER_MASK;
            }
        }

        fn removeOwner(st: *Storage, addr: u32) void {
            var idx: usize = (hashAddr(addr) >> 20) & OWNER_MASK;
            var probes: usize = 0;
            while (probes < OWNER_SIZE) : (probes += 1) {
                const slot = st.owner_tab[idx];
                if (slot.id == EMPTY_ID) return;
                if (slot.id != TOMB_ID and slot.addr == addr) {
                    st.owner_tab[idx].id = TOMB_ID;
                    return;
                }
                idx = (idx + 1) & OWNER_MASK;
            }
        }

        fn addCodeWatch(st: *Storage, addr: u32, bit: u64) void {
            var idx: usize = (hashAddr(addr) >> 21) & CODE_OWNER_MASK;
            var first_empty: ?usize = null;
            var probes: usize = 0;
            while (probes < CODE_OWNER_SIZE) : (probes += 1) {
                const slot = &st.code_owner_tab[idx];
                if (slot.mask == 0) {
                    if (slot.addr == 0) {
                        const dst = first_empty orelse idx;
                        st.code_owner_tab[dst] = .{ .addr = addr, .mask = bit };
                        return;
                    }
                    if (first_empty == null) first_empty = idx;
                } else if (slot.addr == addr) {
                    slot.mask |= bit;
                    return;
                }
                idx = (idx + 1) & CODE_OWNER_MASK;
            }
        }

        fn clearCodeWatch(st: *Storage, addr: u32, bit: u64) void {
            var idx: usize = (hashAddr(addr) >> 21) & CODE_OWNER_MASK;
            var probes: usize = 0;
            while (probes < CODE_OWNER_SIZE) : (probes += 1) {
                const slot = &st.code_owner_tab[idx];
                if (slot.mask == 0 and slot.addr == 0) return;
                if (slot.mask != 0 and slot.addr == addr) {
                    slot.mask &= ~bit;
                    return;
                }
                idx = (idx + 1) & CODE_OWNER_MASK;
            }
        }

        pub noinline fn onCodeWrite(self: *Self, addr: u32) void {
            if (self.active_count == 0) return;
            const st = self.storage orelse return;
            var idx: usize = (hashAddr(addr) >> 21) & CODE_OWNER_MASK;
            var probes: usize = 0;
            while (probes < CODE_OWNER_SIZE) : (probes += 1) {
                const slot = st.code_owner_tab[idx];
                if (slot.mask == 0 and slot.addr == 0) return;
                if (slot.mask != 0 and slot.addr == addr) {
                    var m = slot.mask;
                    while (m != 0) {
                        const id: usize = @ctz(m);
                        st.blocks[id].code_clean = false;
                        m &= m - 1;
                    }
                    return;
                }
                idx = (idx + 1) & CODE_OWNER_MASK;
            }
        }

        fn deactivateBlock(self: *Self, st: *Storage, base: [*]Cell, id: u16) void {
            const b = &st.blocks[id];
            if (!b.active) return;

            const bp = b.block_pending;
            var i: usize = 0;
            while (i < b.def_n) : (i += 1) {
                const da = b.def_addr[i];
                const total_n = bp * @as(u64, b.def_mult[i]);
                base[da] = if (comptime is_u32)
                    tables.encryptN32(b.def_orig[i], total_n)
                else
                    tables.encryptN64(b.def_orig[i], total_n);
                removeOwner(st, da);
            }

            const bit = @as(u64, 1) << @intCast(id);
            i = 0;
            while (i < b.watch_n) : (i += 1) {
                clearCodeWatch(st, b.watch_addr[i], bit);
            }
            const cur_c0 = base[b.c0];
            if (cellIsExec(cur_c0)) {
                base[b.c0] = cur_c0 & ~TRACE_BIT;
            }

            removeEntry(st, b.c0);
            if (self.last_id == id) {
                self.last_c = 0xFFFF_FFFF;
                self.last_id = EMPTY_ID;
            }
            b.active = false;
            b.block_pending = 0;
            b.next_id = EMPTY_ID;
            self.active_mask &= ~bit;
            self.active_count -= 1;
        }

        pub noinline fn flushAll(self: *Self, base: [*]Cell) void {
            if (self.active_count == 0) return;
            self.stat_flushes += 1;
            const st = self.storage orelse return;
            for (&st.blocks, 0..) |*b, bi| {
                if (b.active) {
                    self.deactivateBlock(st, base, @intCast(bi));
                }
            }
            @memset(&st.entry_tab, .{});
            @memset(&st.owner_tab, .{});
            @memset(&st.code_owner_tab, .{});
            self.last_c = 0xFFFF_FFFF;
            self.last_id = EMPTY_ID;
        }

        pub noinline fn materializeAddr(self: *Self, base: [*]Cell, addr: u32) bool {
            if (self.active_count == 0) return false;
            const st = self.storage orelse return false;
            const id = findOwner(st, addr) orelse return false;
            if (!st.blocks[id].active) return false;
            self.stat_materializes += 1;
            self.deactivateBlock(st, base, id);
            return true;
        }

        const TouchEntry = struct {
            addr: u32,
            init_cell: Cell,
            cur_cell: Cell,
            count: u8,
            used_non_nop_exec: bool,
            used_nop: bool,
            used_ro_jmp: bool,
        };

        /// Low-frequency sampled trace compiler (called on (steps & 0xFFFF) == 0).
        /// Dry-runs up to MAX_STEPS from live (c_in, d_in) without mutating memory.
        pub noinline fn sampleAndCompile(self: *Self, base: [*]Cell, c_in: u32, d_in: u32) bool {
            if (c_in >= tables.END or d_in >= tables.END) return false;
            const st = self.ensureStorage() orelse return false;

            // If c_in ALREADY has an active TraceBlock whose TRACE_BIT was cleared, re-arm if live code matches!
            if (findEntry(st, c_in)) |existing_id| {
                const b = &st.blocks[existing_id];
                if (b.active and b.verifyLiveCode(base)) {
                    b.code_clean = true;
                    var wi: usize = 0;
                    while (wi < b.watch_n) : (wi += 1) {
                        base[b.watch_addr[wi]] |= CODE_WATCH_BIT;
                    }
                    base[c_in] |= TRACE_BIT | CODE_WATCH_BIT;
                    return true;
                }
                return false;
            }

            if (self.active_count >= MAX_TRACES) return false;

            // Require >= 2 samples before compiling so cold addresses are ignored.
            const sidx: usize = (hashAddr(c_in) >> 24) & SAMPLE_MASK;
            const sslot = &st.samples[sidx];
            if (sslot.addr != c_in) {
                sslot.addr = c_in;
                sslot.hits = 1;
                sslot.fails = 0;
                return false;
            }
            if (sslot.fails >= 4) return false;
            sslot.hits +|= 1;
            if (sslot.hits < 2) return false;

            const c0_raw = base[c_in];
            if (!cellIsExec(c0_raw) or (c0_raw & (CORR_BIT | TRACE_BIT)) != 0) return false;

            // Dry-run up to MAX_STEPS without mutating base[].
            var touches: [MAX_STEPS * 2]TouchEntry = undefined;
            var touch_n: usize = 0;

            var jmps: [MAX_JMPS]JmpCheck = undefined;
            var jmp_n: usize = 0;
            var data_ops: [MAX_DATA_OPS]DataOp = undefined;
            var data_n: usize = 0;

            var c: u32 = c_in;
            var d_seg: u8 = 0;
            var d_base: [2]u32 = .{ d_in, 0 };
            var d_off: u8 = 0;
            var has_movd: bool = false;
            var movd_off: u8 = 0;
            var seg0_len: u8 = 0;

            // Track best valid closed trace prefix.
            var best_L: u8 = 0;
            var best_end_c: u32 = 0;
            var best_jmp_n: u8 = 0;
            var best_data_n: u8 = 0;
            var best_has_movd: bool = false;
            var best_movd_off: u8 = 0;
            var best_seg0_len: u8 = 0;
            var best_seg1_len: u8 = 0;
            var best_touches: [MAX_STEPS * 2]TouchEntry = undefined;
            var best_touch_n: usize = 0;
            var best_c0_always_nop: bool = false;
            var best_c0_mult: u8 = 0;

            var s: u8 = 0;
            while (s < MAX_STEPS) : (s += 1) {
                if (c >= tables.END) break;
                const d_cur = d_base[d_seg] + d_off;
                if (d_cur >= tables.END - 32) break;

                // Look up virtual cell at c.
                var ti: ?usize = null;
                for (0..touch_n) |k| {
                    if (touches[k].addr == c) {
                        ti = k;
                        break;
                    }
                }
                const cell: Cell = if (ti) |k| touches[k].cur_cell else base[c];
                if (!cellIsExec(cell)) break;
                if (s > 0 and (cell & (CORR_BIT | TRACE_BIT)) != 0) break;

                const kind = cellKind(cell);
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
                        touches[k_idx].cur_cell = cellEncrypt(cell);
                        touches[k_idx].count += 1;
                        touches[k_idx].used_nop = true;
                        c += 1;
                        d_off += 1;
                    },
                    .jmp => {
                        if (jmp_n >= MAX_JMPS) break;
                        // Record JMP instruction cell as read-only watched cell.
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

                        // Read jump target from base[d_cur] (must not be zero or aliased with seg0 data ops).
                        if (d_seg == 1) {
                            var aliased = false;
                            for (0..data_n) |dk| {
                                if (data_ops[dk].seg == 0 and d_base[0] + data_ops[dk].off == d_cur) {
                                    aliased = true;
                                    break;
                                }
                            }
                            if (aliased) break;
                        }
                        const p = base[d_cur];
                        if (p == 0) break;
                        const target = cellVal(p);
                        if (target >= tables.END) break;

                        // Look up virtual target cell.
                        var tti: ?usize = null;
                        for (0..touch_n) |k| {
                            if (touches[k].addr == target) {
                                tti = k;
                                break;
                            }
                        }
                        const tcell: Cell = if (tti) |k| touches[k].cur_cell else base[target];
                        if (!cellIsExec(tcell)) break;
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
                        touches[tk_idx].cur_cell = cellEncrypt(tcell);
                        touches[tk_idx].count += 1;

                        jmps[jmp_n] = .{
                            .seg = d_seg,
                            .off = d_off,
                            .small = target < tables.XLAT_N,
                            .target = target,
                        };
                        jmp_n += 1;
                        c = target + 1;
                        d_off += 1;
                    },
                    .movd => {
                        if (has_movd) break;
                        if (d_cur == c) break;
                        const x = base[d_cur];
                        if (x == 0) break;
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
                        touches[k_idx].cur_cell = cellEncrypt(cell);
                        touches[k_idx].count += 1;
                        touches[k_idx].used_non_nop_exec = true;

                        has_movd = true;
                        movd_off = d_off;
                        seg0_len = d_off + 1;
                        d_seg = 1;
                        d_base[1] = cellVal(x) + 1;
                        d_off = 0;
                        c += 1;
                    },
                    .rot, .crz => {
                        if (data_n >= MAX_DATA_OPS) break;
                        if (d_cur == c) break;
                        if (base[d_cur] == 0) break;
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
                        touches[k_idx].cur_cell = cellEncrypt(cell);
                        touches[k_idx].count += 1;
                        touches[k_idx].used_non_nop_exec = true;

                        data_ops[data_n] = .{
                            .seg = d_seg,
                            .off = d_off,
                            .kind = if (kind == .rot) .rot else .crz,
                        };
                        data_n += 1;
                        c += 1;
                        d_off += 1;
                    },
                    else => break,
                }

                // Check if prefix 0..s is a valid closed zero-write TraceBlock!
                const cur_len: u8 = s + 1;
                if (cur_len >= 3 and (cur_len >= 4 or has_movd or data_n > 0)) {
                    var valid = true;
                    var w_cnt: usize = 0;
                    var d_cnt: usize = 0;
                    var c0_anop = false;
                    var c0_m: u8 = 0;

                    for (0..touch_n) |k| {
                        const te = touches[k];
                        if (te.count == 0) {
                            // Pure read-only JMP cell
                            w_cnt += 1;
                        } else if ((te.init_cell & P2_BIT) != 0 and (te.count & 1) == 0) {
                            // Self-restoring period-2 live cell!
                            w_cnt += 1;
                        } else if (te.addr == c_in and !te.used_non_nop_exec and !te.used_ro_jmp and
                            (te.init_cell & CODE_WATCH_BIT) == 0 and
                            (if (comptime is_u32) tables.isAlwaysNop32(te.init_cell) else tables.isAlwaysNop64(te.init_cell)))
                        {
                            // Entry cell c_0 is always-NOP: keep live & advance c0_mult encrypts per hit!
                            c0_anop = true;
                            c0_m = te.count;
                            w_cnt += 1;
                        } else if (!te.used_non_nop_exec and !te.used_ro_jmp and te.addr != c_in and
                            (te.init_cell & (CORR_BIT | TRACE_BIT | CODE_WATCH_BIT)) == 0)
                        {
                            // Pure deferred-encrypt cell (never executed as non-NOP, not watched by any corridor/trace)
                            if (te.used_nop) {
                                const anop = if (comptime is_u32) tables.isAlwaysNop32(te.init_cell) else tables.isAlwaysNop64(te.init_cell);
                                if (!anop) {
                                    valid = false;
                                    break;
                                }
                            }
                            d_cnt += 1;
                        } else {
                            valid = false;
                            break;
                        }
                    }

                    // Also ensure no watched cell collides with the sampled d ranges.
                    if (valid and w_cnt <= MAX_WATCH and d_cnt <= MAX_DEFERRED) {
                        const s0_l: u8 = if (has_movd) seg0_len else d_off;
                        const s1_l: u8 = if (has_movd) d_off else 0;
                        for (0..touch_n) |k| {
                            const wa = touches[k].addr;
                            if (wa >= d_base[0] and wa < d_base[0] + s0_l) {
                                valid = false;
                                break;
                            }
                            if (has_movd and wa >= d_base[1] and wa < d_base[1] + s1_l) {
                                valid = false;
                                break;
                            }
                        }
                        if (valid and has_movd) {
                            for (0..data_n) |dk| {
                                if (data_ops[dk].seg == 0) {
                                    const waddr = d_base[0] + data_ops[dk].off;
                                    if (waddr >= d_base[1] and waddr < d_base[1] + s1_l) {
                                        valid = false;
                                        break;
                                    }
                                }
                            }
                        }
                        if (valid) {
                            best_L = cur_len;
                            best_end_c = c;
                            best_jmp_n = @intCast(jmp_n);
                            best_data_n = @intCast(data_n);
                            best_has_movd = has_movd;
                            best_movd_off = movd_off;
                            best_seg0_len = s0_l;
                            best_seg1_len = s1_l;
                            best_touch_n = touch_n;
                            best_c0_always_nop = c0_anop;
                            best_c0_mult = c0_m;
                            for (0..touch_n) |k| best_touches[k] = touches[k];
                        }
                    }
                }

                // Stop at natural loop closure back to c_in!
                if (c == c_in) break;
            }

            if (best_L == 0) {
                sslot.fails +|= 1;
                return false;
            }

            // Allocate a free block ID in 0..MAX_TRACES-1.
            var free_id: ?u16 = null;
            for (0..MAX_TRACES) |bi| {
                if (!st.blocks[bi].active) {
                    free_id = @intCast(bi);
                    break;
                }
            }
            const id = free_id orelse return false;
            const b = &st.blocks[id];
            b.c0 = c_in;
            b.end_c = best_end_c;
            b.block_pending = 0;
            b.step_count = best_L;
            b.seg0_len = best_seg0_len;
            b.seg1_len = best_seg1_len;
            b.movd_off = best_movd_off;
            b.has_movd = best_has_movd;
            b.c0_always_nop = best_c0_always_nop;
            b.c0_mult = best_c0_mult;
            b.jmp_n = best_jmp_n;
            b.data_n = best_data_n;
            b.next_id = EMPTY_ID;
            b.active = true;
            b.code_clean = true;
            for (0..best_jmp_n) |i| b.jmps[i] = jmps[i];
            for (0..best_data_n) |i| b.data_ops[i] = data_ops[i];

            var wn: u8 = 0;
            var dn: u8 = 0;
            var wmin: u32 = 0xFFFF_FFFF;
            var wmax: u32 = 0;
            const bit = @as(u64, 1) << @intCast(id);

            for (0..best_touch_n) |k| {
                const te = best_touches[k];
                const is_live = (te.count == 0) or
                    ((te.init_cell & P2_BIT) != 0 and (te.count & 1) == 0) or
                    (te.addr == c_in and best_c0_always_nop);
                if (is_live) {
                    b.watch_addr[wn] = te.addr;
                    b.watch_exp[wn] = te.init_cell & STRIP_META_MASK;
                    wn += 1;
                    if (te.addr < wmin) wmin = te.addr;
                    if (te.addr > wmax) wmax = te.addr;
                } else {
                    b.def_addr[dn] = te.addr;
                    b.def_orig[dn] = te.init_cell & STRIP_META_MASK;
                    b.def_mult[dn] = te.count;
                    dn += 1;
                }
            }
            b.watch_n = wn;
            b.def_n = dn;
            b.watch_min = wmin;
            b.watch_max = wmax;

            // Activate: zero deferred cells, arm CODE_WATCH_BIT on watched cells, arm TRACE_BIT on c_0!
            for (0..dn) |i| {
                const da = b.def_addr[i];
                base[da] = 0;
                insertOwner(st, da, id);
            }
            for (0..wn) |i| {
                const wa = b.watch_addr[i];
                base[wa] |= CODE_WATCH_BIT;
                addCodeWatch(st, wa, bit);
            }
            base[c_in] |= TRACE_BIT | CODE_WATCH_BIT;
            insertEntry(st, c_in, id);
            self.active_mask |= bit;
            self.active_count += 1;
            self.stat_activations += 1;
            return true;
        }

        /// Execute compiled TraceBlock(s) starting at c_in (supports direct chaining & self-loops!).
        pub noinline fn execTrace(
            self: *Self,
            base: [*]Cell,
            corridors: *Corridors,
            a_in: u32,
            c_in: u32,
            d_in: u32,
        ) TraceRes {
            const st = self.storage orelse return .{ .a = a_in, .c = c_in, .d = d_in, .delta_steps = 0, .ran = false };
            var a = a_in;
            var c = c_in;
            var d = d_in;
            var total_steps: u64 = 0;
            var local_hits: u64 = 0;

            var id: u16 = if (self.last_c == c and self.last_id < MAX_TRACES)
                self.last_id
            else blk: {
                const found = findEntry(st, c) orelse return .{ .a = a, .c = c, .d = d, .delta_steps = 0, .ran = false };
                self.last_c = c;
                self.last_id = found;
                break :blk found;
            };

            while (true) {
                const b = &st.blocks[id];
                if (!b.active) break;

                if (!b.code_clean) {
                    if (!b.verifyLiveCode(base)) break;
                    b.code_clean = true;
                    var wi: usize = 0;
                    while (wi < b.watch_n) : (wi += 1) {
                        base[b.watch_addr[wi]] |= CODE_WATCH_BIT;
                    }
                    base[b.c0] |= TRACE_BIT;
                }

                // 1. Validate d_seg 0 bounds and watch disjointness.
                if (d >= tables.END - 32) break;
                if (!b.rangeDisjointFromWatch(d, b.seg0_len)) break;

                var d_segs: [2]u32 = .{ d, 0 };
                if (b.has_movd) {
                    const mx = base[d + b.movd_off];
                    if (mx == 0) break;
                    const d1 = cellVal(mx) + 1;
                    if (d1 >= tables.END - 32) break;
                    if (!b.rangeDisjointFromWatch(d1, b.seg1_len)) break;
                    d_segs[1] = d1;
                }

                // 2. Verify ALL JMP targets across both segments BEFORE any state mutation.
                var j_ok = true;
                var ji: usize = 0;
                while (ji < b.jmp_n) : (ji += 1) {
                    const jc = b.jmps[ji];
                    const p = base[d_segs[jc.seg] + jc.off];
                    if (comptime is_u32) {
                        if (!jc.small) {
                            if (p != jc.target) {
                                j_ok = false;
                                break;
                            }
                        } else {
                            if (p == 0 or tables.rawValue32(p) != jc.target) {
                                j_ok = false;
                                break;
                            }
                        }
                    } else {
                        if (p == 0 or @as(u32, @truncate(p)) != jc.target) {
                            j_ok = false;
                            break;
                        }
                    }
                }
                if (!j_ok) break;

                // 3. Verify all ROT/CRZ data cells are live (!= 0) and seg0 writes don't alias seg1.
                var d_ok = true;
                var di: usize = 0;
                while (di < b.data_n) : (di += 1) {
                    const dop = b.data_ops[di];
                    const addr = d_segs[dop.seg] + dop.off;
                    if (base[addr] == 0) {
                        d_ok = false;
                        break;
                    }
                    if (b.has_movd and dop.seg == 0) {
                        if (addr >= d_segs[1] and addr < d_segs[1] + b.seg1_len) {
                            d_ok = false;
                            break;
                        }
                    }
                }
                if (!d_ok) break;

                // --- ALL PRECONDITIONS PASSED! ATOMIC EXECUTION OF ALL b.step_count STEPS ---
                di = 0;
                while (di < b.data_n) : (di += 1) {
                    const dop = b.data_ops[di];
                    const addr = d_segs[dop.seg] + dop.off;
                    const old_x = base[addr];
                    const xv = cellVal(old_x);
                    if (dop.kind == .rot) {
                        a = tables.rot18(xv);
                    } else {
                        a = tables.crz19(a, xv);
                    }
                    base[addr] = cellPack(addr, a);
                    if ((old_x & CODE_WATCH_BIT) != 0 and cellIsExec(old_x)) {
                        @branchHint(.unlikely);
                        corridors.onCodeWrite(addr);
                        self.onCodeWrite(addr);
                    }
                }

                if (b.c0_always_nop) {
                    var cur0 = base[b.c0];
                    var m: u8 = 0;
                    while (m < b.c0_mult) : (m += 1) {
                        cur0 = cellEncrypt(cur0);
                    }
                    base[b.c0] = cur0 | TRACE_BIT | CODE_WATCH_BIT;
                }

                b.block_pending += 1;
                local_hits += 1;
                total_steps += b.step_count;
                c = b.end_c;
                d = if (b.has_movd) d_segs[1] + b.seg1_len else d + b.seg0_len;

                // Chain directly if end_c is self-loop or another active TraceBlock!
                if (c == b.c0) continue;
                const nid = b.next_id;
                if (nid < MAX_TRACES and st.blocks[nid].active and st.blocks[nid].c0 == c) {
                    id = nid;
                    continue;
                }
                const nc = base[c];
                if (cellIsExec(nc) and (nc & TRACE_BIT) != 0) {
                    if (findEntry(st, c)) |found| {
                        b.next_id = found;
                        id = found;
                        continue;
                    }
                }
                break;
            }

            if (local_hits > 0) {
                self.stat_hits += local_hits;
                self.stat_steps += total_steps;
                return .{ .a = a, .c = c, .d = d, .delta_steps = total_steps, .ran = true };
            }
            return .{ .a = a, .c = c, .d = d, .delta_steps = 0, .ran = false };
        }
    };
}
