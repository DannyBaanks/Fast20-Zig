//! G7 O(1) Super-Corridor Engine (Live-Code + Watched-Data Cache + Per-Gate dirty_mask).
//!
//! Architecture & Soundness Invariants:
//! - A Super-Corridor Block represents `len` consecutive Super3 gates (MIN_GATES..=MAX_GATES,
//!   up to 64 gates = 192 Malbolge steps in a single O(1) jump):
//!     gate i: NOP(c_i, P2) -> JMP(c_i+1, target=c_i) -> JMP(c_i+1, target=t_i)
//! - Code cells `c_i` and `c_i+1` STAY LIVE in `base[]` with `CODE_WATCH_BIT`.
//!   `code_owner_tab` maps each watched code cell to `(block_id, gate_idx)`.
//!   Flipping gate `g` from NOP to MOVD via JMP sets bit `g` in `HotBlock.dirty_mask` (`u64`).
//!   On entry to `execChainFast`, `@ctz(dirty_mask)` locates the exact first dirty gate in 1 cycle:
//!   if gate `g` flipped back to NOP+P2, ONLY gate `g` is re-armed and its bit cleared;
//!   if gate `g` is currently MOVD, we jump straight to gate `g` in O(1) via `prefix_hits[g] += 1`!
//! - ONLY the deferred target cells `t_0 .. t_{len-1}` (pairwise distinct, disjoint from all
//!   `c_j, c_j+1`, and >= 141) are set to `0` (existing lazy-fill sentinel) in `base[]`.
//!   Any external access traps to `loadCell -> materializeAddr`, restoring `t_0 .. t_{len-1}`
//!   using exact suffix sums of `full_hits` + `prefix_hits[1..len]` via `encryptN`.
//! - Watched-Data Cache (`DCache`, 1024 x 2-way = 2048 entries, 16 KiB L1D-resident):
//!   Every verified `base[d0 + 3*i + 1] == c_i >= 141` and `base[d0 + 3*i + 2] == t_i >= 141`
//!   is a non-executable raw data cell. In Fast20, ONLY `ROT`, `CRZ`, and `fill` can ever
//!   modify a non-executable cell (`NOP`/`JMP`/`MOVD` cannot execute/encrypt non-exec cells).
//!   An 8.6 KiB `data_watch_bits` bitset (1 bit per 16,384 cells) watches all cached `d` pages;
//!   `ROT`/`CRZ` check 1 bit via `noteDataWrite(d)` and bump `data_epoch` on any collision.
//!   Thus repeated `(block_id, d0)` corridor entries execute with ZERO loads from `base[d]`!

const std = @import("std");
const tables = @import("tables.zig");
const c_lib = @cImport({
    @cInclude("sys/mman.h");
});

pub const MIN_GATES: usize = 6;
pub const MAX_GATES: usize = 64;
pub const MAX_BLOCKS: usize = 2048;

const ENTRY_SIZE: usize = 8192;
const ENTRY_MASK: usize = ENTRY_SIZE - 1;
const OWNER_SIZE: usize = 131072; // up to 2048 * 64 = 131072, typical active ~26k
const OWNER_MASK: usize = OWNER_SIZE - 1;
const CODE_OWNER_SIZE: usize = 131072;
const CODE_OWNER_MASK: usize = CODE_OWNER_SIZE - 1;

// 2-way set-associative L1D-resident verified-data cache: 1024 sets x 2 ways = 2048 entries (24 KiB).
const DCACHE_SETS: usize = 1024;
const DCACHE_MASK: usize = DCACHE_SETS - 1;

// Exact 1-bit-per-cell watch bitmap via mmap(MAP_NORESERVE): ~138.5 MiB virtual,
// < 16 KiB physical RSS (only pages with watched jump-table cells are ever faulted!).
// Zero false positives even when ROT/CRZ writes 1 cell away from a corridor jump table!
const DATA_WATCH_BYTES: usize = ((@as(usize, tables.END) + 63) / 64) * 8;

const EMPTY_ID: u16 = 0xFFFF;
const TOMB_ID: u16 = 0xFFFE;

// u32 combined 64-bit mask/value for verifying adjacent (base[ca], base[ca+1]):
//   low  32 bits (base[ca]):   bits 31..26 == 0x8C (TAG_EXEC32 + Kind.nop + P2_BIT32; ignores CORR_BIT32/CODE_WATCH_BIT32)
//   high 32 bits (base[ca+1]): bits 31..27 == 0x90 (TAG_EXEC32 + Kind.jmp)
const CODE_MASK32: u64 = 0xF800_0000_FC00_0000;
const CODE_WANT32: u64 = 0x9000_0000_8C00_0000;

// u64 masks for verifying base[ca] (kind == nop && P2_BIT64) and base[ca+1] (kind == jmp)
const C0_MASK64: u64 = 0xFF80_0000_0000_0000;
const C0_WANT64: u64 = (@as(u64, @intFromEnum(tables.Kind.nop)) << tables.KIND_SHIFT64) | tables.P2_BIT64;
const C1_MASK64: u64 = 0xFF00_0000_0000_0000;
const C1_WANT64: u64 = @as(u64, @intFromEnum(tables.Kind.jmp)) << tables.KIND_SHIFT64;

const HashSlot = extern struct {
    addr: u32 = 0,
    block_id: u16 = EMPTY_ID,
    _pad: u16 = 0,
};

const CodeOwnerSlot = extern struct {
    addr: u32 = 0,
    block_id: u16 = EMPTY_ID,
    gate_idx: u8 = 0,
    _pad: u8 = 0,
};

comptime {
    if (@sizeOf(HashSlot) != 8) @compileError("HashSlot must be 8 bytes");
    if (@offsetOf(HashSlot, "addr") != 0) @compileError("HashSlot.addr");
    if (@offsetOf(HashSlot, "block_id") != 4) @compileError("HashSlot.block_id");
    if (ENTRY_MASK != 0x1FFF) @compileError("ENTRY_MASK mismatch for JIT stub");
    if (@sizeOf(CodeOwnerSlot) != 8) @compileError("CodeOwnerSlot must be 8 bytes");
    if (@offsetOf(CodeOwnerSlot, "addr") != 0) @compileError("CodeOwnerSlot.addr");
    if (@offsetOf(CodeOwnerSlot, "block_id") != 4) @compileError("CodeOwnerSlot.block_id");
    if (@offsetOf(CodeOwnerSlot, "gate_idx") != 6) @compileError("CodeOwnerSlot.gate_idx");
    if (CODE_OWNER_MASK != 0x1FFFF) @compileError("CODE_OWNER_MASK mismatch for JIT stub");
}

pub const DCACHE_EPOCH_LIMIT: u32 = 1 << 21;

pub inline fn packDCacheTag(d0: u32, block_id: u16, epoch: u32) u64 {
    return (@as(u64, epoch) << 43) | (@as(u64, block_id) << 31) | @as(u64, d0);
}

const DCacheEntry = extern struct {
    // G8v16: single 64-bit tag packing d0 (31b) | block_id (12b) | epoch (21b) for 1-instruction JIT lookup!
    tag64: u64 = 0,
    verified_len: u8 = 0,
    lru: u8 = 0,
    _pad0: u16 = 0,
    _pad1: u32 = 0,
};

const DCacheSet = extern struct {
    ways: [2]DCacheEntry = .{ .{}, .{} },
};

comptime {
    if (tables.END >= (@as(u64, 1) << 31)) @compileError("tables.END exceeds 31-bit DCacheEntry tag");
    if (MAX_BLOCKS > (1 << 12)) @compileError("MAX_BLOCKS exceeds 12-bit DCacheEntry tag");
    if (@sizeOf(DCacheEntry) != 16) @compileError("DCacheEntry must be 16 bytes");
    if (@sizeOf(DCacheSet) != 32) @compileError("DCacheSet must be 32 bytes");
    if (@offsetOf(DCacheEntry, "tag64") != 0) @compileError("DCacheEntry.tag64");
    if (@offsetOf(DCacheEntry, "verified_len") != 8) @compileError("DCacheEntry.verified_len");
    if (@offsetOf(DCacheEntry, "lru") != 9) @compileError("DCacheEntry.lru");
    if (DCACHE_MASK != 0x3FF) @compileError("DCACHE_MASK mismatch for JIT stub");
}

inline fn hashAddr(addr: u32) u32 {
    return addr *% 2654435761;
}

inline fn hashPair(id: u16, d0: u32) usize {
    const h = (@as(u32, id) *% 0x9E37_79B9) ^ (d0 *% 0x85EB_CA6B);
    return @intCast((h >> 22) & DCACHE_MASK);
}

pub const ExecRes = struct {
    c: u32,
    d: u32,
    delta_steps: u64,
    ran: bool,
};

pub fn CorridorTable(comptime Cell: type) type {
    const is_u32 = (Cell == u32);
    const CORR_BIT: Cell = if (is_u32) tables.CORR_BIT32 else tables.CORR_BIT64;
    const CODE_WATCH_BIT: Cell = if (is_u32) tables.CODE_WATCH_BIT32 else tables.CODE_WATCH_BIT64;

    // 32-byte power-of-2 HotBlock (2 blocks per 64B cache line, 1-cycle shift indexing).
    const HotBlock = extern struct {
        dirty_mask: u64,
        full_hits: u64,
        c0: u32,
        end_c: u32,
        next_id: u16,
        len: u8,
        active: bool,
        _pad: [4]u8 = undefined,
    };

    comptime {
        if (@sizeOf(HotBlock) != 32) @compileError("HotBlock must be exactly 32 bytes");
        if (@offsetOf(HotBlock, "dirty_mask") != 0) @compileError("HotBlock.dirty_mask");
        if (@offsetOf(HotBlock, "full_hits") != 8) @compileError("HotBlock.full_hits");
        if (@offsetOf(HotBlock, "c0") != 16) @compileError("HotBlock.c0");
        if (@offsetOf(HotBlock, "end_c") != 20) @compileError("HotBlock.end_c");
        if (@offsetOf(HotBlock, "next_id") != 24) @compileError("HotBlock.next_id");
        if (@offsetOf(HotBlock, "len") != 26) @compileError("HotBlock.len");
        if (@offsetOf(HotBlock, "active") != 27) @compileError("HotBlock.active");
    }

    const ColdBlock = struct {
        t_addr: [MAX_GATES]u32,
        orig_t: [MAX_GATES]Cell,
    };

    const Storage = struct {
        hot: [MAX_BLOCKS]HotBlock align(64),
        d_cache: [DCACHE_SETS]DCacheSet align(64),
        c_addr: [MAX_BLOCKS * MAX_GATES]u32 align(64),
        prefix_hits: [MAX_BLOCKS * MAX_GATES]u64 align(64),
        cold: [MAX_BLOCKS]ColdBlock,
        entry_tab: [ENTRY_SIZE]HashSlot,
        owner_tab: [OWNER_SIZE]HashSlot,
        code_owner_tab: [CODE_OWNER_SIZE]CodeOwnerSlot,
        free_stack: [MAX_BLOCKS]u16,
    };

    comptime {
        if (@offsetOf(Storage, "hot") != 0) @compileError("Storage.hot must be at offset 0");
    }

    return struct {
        const Self = @This();

        storage: ?*Storage = null,
        data_watch_bits: ?[*]u8 = null,
        data_watch_min: u32 = tables.END,
        data_watch_max: u32 = 0,
        data_epoch: u32 = 1,
        active_count: u32 = 0,
        free_top: u32 = 0,
        entry_used: u32 = 0,
        owner_used: u32 = 0,
        code_owner_used: u32 = 0,
        last_c: u32 = 0xFFFF_FFFF,
        last_id: u16 = EMPTY_ID,

        stat_hits: u64 = 0,
        stat_fast_hits: u64 = 0,
        stat_partial: u64 = 0,
        stat_part_by_dirty: u64 = 0,
        stat_part_by_data: u64 = 0,
        stat_dcache_hit: u64 = 0,
        stat_dcache_miss: u64 = 0,
        stat_exec_calls: u64 = 0,
        stat_steps: u64 = 0,
        stat_activations: u64 = 0,
        stat_materializes: u64 = 0,
        stat_flushes: u64 = 0,
        stat_d_inval: u64 = 0,

        pub fn init() Self {
            return .{};
        }

        pub fn deinit(self: *Self) void {
            if (self.storage) |st| {
                std.heap.page_allocator.destroy(st);
                self.storage = null;
            }
            if (self.data_watch_bits) |dw| {
                _ = c_lib.munmap(@ptrCast(dw), DATA_WATCH_BYTES);
                self.data_watch_bits = null;
            }
            self.active_count = 0;
            self.free_top = 0;
            self.entry_used = 0;
            self.owner_used = 0;
            self.code_owner_used = 0;
        }

        fn ensureStorage(self: *Self) ?*Storage {
            if (self.storage) |st| return st;
            const st = std.heap.page_allocator.create(Storage) catch return null;
            const raw = c_lib.mmap(
                null,
                DATA_WATCH_BYTES,
                c_lib.PROT_READ | c_lib.PROT_WRITE,
                c_lib.MAP_PRIVATE | c_lib.MAP_ANONYMOUS | c_lib.MAP_NORESERVE,
                -1,
                0,
            );
            if (raw == c_lib.MAP_FAILED) {
                std.heap.page_allocator.destroy(st);
                return null;
            }
            for (&st.hot) |*b| {
                b.active = false;
                b.dirty_mask = 0;
                b.full_hits = 0;
                b.len = 0;
                b.next_id = EMPTY_ID;
            }
            @memset(&st.d_cache, .{});
            @memset(&st.entry_tab, .{});
            @memset(&st.owner_tab, .{});
            @memset(&st.code_owner_tab, .{});
            var i: usize = 0;
            while (i < MAX_BLOCKS) : (i += 1) {
                st.free_stack[i] = @intCast(MAX_BLOCKS - 1 - i);
            }
            self.free_top = MAX_BLOCKS;
            self.active_count = 0;
            self.entry_used = 0;
            self.owner_used = 0;
            self.code_owner_used = 0;
            self.data_epoch = 1;
            self.data_watch_min = tables.END;
            self.data_watch_max = 0;
            self.data_watch_bits = @ptrCast(raw);
            self.storage = st;
            return st;
        }

        inline fn watchDataCells(self: *Self, d: u32, verified: u8) void {
            const dw = self.data_watch_bits orelse return;
            const lo = d + 1;
            const hi = d + 3 * @as(u32, verified - 1) + 2;
            if (lo < self.data_watch_min) self.data_watch_min = lo;
            if (hi > self.data_watch_max) self.data_watch_max = hi;
            var k: u32 = 0;
            while (k < verified) : (k += 1) {
                const a1 = d + 3 * k + 1;
                const a2 = d + 3 * k + 2;
                dw[a1 >> 3] |= @as(u8, 1) << @intCast(a1 & 7);
                dw[a2 >> 3] |= @as(u8, 1) << @intCast(a2 & 7);
            }
        }

        pub inline fn dataWatchSpan(self: *const Self) u32 {
            return if (self.data_watch_min <= self.data_watch_max)
                self.data_watch_max - self.data_watch_min
            else
                0;
        }

        /// Exact 1-bit-per-cell check invoked when ROT/CRZ writes `base[addr]`.
        /// Unsigned range pre-filter avoids touching the 138 MiB bitmap outside watched corridor spans!
        pub inline fn noteDataWrite(self: *Self, addr: u32) void {
            if (addr >= self.data_watch_min and addr <= self.data_watch_max) {
                @branchHint(.unlikely);
                const dw = self.data_watch_bits orelse return;
                if ((dw[addr >> 3] & (@as(u8, 1) << @intCast(addr & 7))) != 0) {
                    @branchHint(.unlikely);
                    self.onDataPageWrite();
                }
            }
        }

        pub noinline fn onDataPageWrite(self: *Self) void {
            self.stat_d_inval += 1;
            self.data_watch_min = tables.END;
            self.data_watch_max = 0;
            self.data_epoch +%= 1;
            if (self.data_epoch >= DCACHE_EPOCH_LIMIT or self.data_epoch == 0) {
                self.data_epoch = 1;
                if (self.storage) |st| @memset(&st.d_cache, .{});
            }
            if (self.data_watch_bits) |dw| {
                _ = c_lib.madvise(@ptrCast(dw), DATA_WATCH_BYTES, c_lib.MADV_DONTNEED);
            }
            self.data_watch_min = tables.END;
            self.data_watch_max = 0;
        }

        inline fn findEntry(st: *const Storage, c: u32) ?u16 {
            var idx: usize = (hashAddr(c) >> 19) & ENTRY_MASK;
            while (true) {
                const slot = st.entry_tab[idx];
                if (slot.block_id == EMPTY_ID) return null;
                if (slot.block_id != TOMB_ID and slot.addr == c) return slot.block_id;
                idx = (idx + 1) & ENTRY_MASK;
            }
        }

        fn insertEntry(self: *Self, st: *Storage, c: u32, id: u16) void {
            if (self.entry_used >= ENTRY_SIZE / 2) {
                self.rebuildEntryTab(st);
            }
            var idx: usize = (hashAddr(c) >> 19) & ENTRY_MASK;
            var first_tomb: ?usize = null;
            while (true) {
                const slot = st.entry_tab[idx];
                if (slot.block_id == EMPTY_ID) {
                    const dst = first_tomb orelse idx;
                    if (first_tomb == null) self.entry_used += 1;
                    st.entry_tab[dst] = .{ .addr = c, .block_id = id };
                    return;
                }
                if (slot.block_id == TOMB_ID) {
                    if (first_tomb == null) first_tomb = idx;
                } else if (slot.addr == c) {
                    st.entry_tab[idx].block_id = id;
                    return;
                }
                idx = (idx + 1) & ENTRY_MASK;
            }
        }

        fn removeEntry(st: *Storage, c: u32) void {
            var idx: usize = (hashAddr(c) >> 19) & ENTRY_MASK;
            while (true) {
                const slot = st.entry_tab[idx];
                if (slot.block_id == EMPTY_ID) return;
                if (slot.block_id != TOMB_ID and slot.addr == c) {
                    st.entry_tab[idx].block_id = TOMB_ID;
                    return;
                }
                idx = (idx + 1) & ENTRY_MASK;
            }
        }

        fn rebuildEntryTab(self: *Self, st: *Storage) void {
            @memset(&st.entry_tab, .{});
            self.entry_used = 0;
            for (&st.hot, 0..) |*b, bi| {
                if (!b.active) continue;
                const c = b.c0;
                var idx: usize = (hashAddr(c) >> 19) & ENTRY_MASK;
                while (st.entry_tab[idx].block_id != EMPTY_ID) {
                    idx = (idx + 1) & ENTRY_MASK;
                }
                st.entry_tab[idx] = .{ .addr = c, .block_id = @intCast(bi) };
                self.entry_used += 1;
            }
        }

        fn findOwner(st: *const Storage, addr: u32) ?u16 {
            var idx: usize = (hashAddr(addr) >> 15) & OWNER_MASK;
            while (true) {
                const slot = st.owner_tab[idx];
                if (slot.block_id == EMPTY_ID) return null;
                if (slot.block_id != TOMB_ID and slot.addr == addr) return slot.block_id;
                idx = (idx + 1) & OWNER_MASK;
            }
        }

        fn insertOwner(self: *Self, st: *Storage, addr: u32, id: u16) void {
            var idx: usize = (hashAddr(addr) >> 15) & OWNER_MASK;
            var first_tomb: ?usize = null;
            while (true) {
                const slot = st.owner_tab[idx];
                if (slot.block_id == EMPTY_ID) {
                    const dst = first_tomb orelse idx;
                    if (first_tomb == null) self.owner_used += 1;
                    st.owner_tab[dst] = .{ .addr = addr, .block_id = id };
                    return;
                }
                if (slot.block_id == TOMB_ID) {
                    if (first_tomb == null) first_tomb = idx;
                } else if (slot.addr == addr) {
                    st.owner_tab[idx].block_id = id;
                    return;
                }
                idx = (idx + 1) & OWNER_MASK;
            }
        }

        fn removeOwner(st: *Storage, addr: u32) void {
            var idx: usize = (hashAddr(addr) >> 15) & OWNER_MASK;
            while (true) {
                const slot = st.owner_tab[idx];
                if (slot.block_id == EMPTY_ID) return;
                if (slot.block_id != TOMB_ID and slot.addr == addr) {
                    st.owner_tab[idx].block_id = TOMB_ID;
                    return;
                }
                idx = (idx + 1) & OWNER_MASK;
            }
        }

        fn rebuildOwnerTab(self: *Self, st: *Storage) void {
            @memset(&st.owner_tab, .{});
            self.owner_used = 0;
            for (&st.hot, 0..) |*b, bi| {
                if (!b.active) continue;
                const cb = &st.cold[bi];
                const id: u16 = @intCast(bi);
                for (0..b.len) |i| {
                    self.insertOwner(st, cb.t_addr[i], id);
                }
            }
        }

        fn findCodeOwner(st: *const Storage, addr: u32) ?CodeOwnerSlot {
            var idx: usize = (hashAddr(addr) >> 15) & CODE_OWNER_MASK;
            while (true) {
                const slot = st.code_owner_tab[idx];
                if (slot.block_id == EMPTY_ID) return null;
                if (slot.block_id != TOMB_ID and slot.addr == addr) return slot;
                idx = (idx + 1) & CODE_OWNER_MASK;
            }
        }

        fn insertCodeOwner(self: *Self, st: *Storage, addr: u32, id: u16, gate_idx: u8) void {
            var idx: usize = (hashAddr(addr) >> 15) & CODE_OWNER_MASK;
            var first_tomb: ?usize = null;
            while (true) {
                const slot = st.code_owner_tab[idx];
                if (slot.block_id == EMPTY_ID) {
                    const dst = first_tomb orelse idx;
                    if (first_tomb == null) self.code_owner_used += 1;
                    st.code_owner_tab[dst] = .{ .addr = addr, .block_id = id, .gate_idx = gate_idx };
                    return;
                }
                if (slot.block_id == TOMB_ID) {
                    if (first_tomb == null) first_tomb = idx;
                } else if (slot.addr == addr) {
                    st.code_owner_tab[idx] = .{ .addr = addr, .block_id = id, .gate_idx = gate_idx };
                    return;
                }
                idx = (idx + 1) & CODE_OWNER_MASK;
            }
        }

        fn removeCodeOwner(st: *Storage, addr: u32) void {
            var idx: usize = (hashAddr(addr) >> 15) & CODE_OWNER_MASK;
            while (true) {
                const slot = st.code_owner_tab[idx];
                if (slot.block_id == EMPTY_ID) return;
                if (slot.block_id != TOMB_ID and slot.addr == addr) {
                    st.code_owner_tab[idx].block_id = TOMB_ID;
                    return;
                }
                idx = (idx + 1) & CODE_OWNER_MASK;
            }
        }

        fn rebuildCodeOwnerTab(self: *Self, st: *Storage) void {
            @memset(&st.code_owner_tab, .{});
            self.code_owner_used = 0;
            for (&st.hot, 0..) |*b, bi| {
                if (!b.active) continue;
                const id: u16 = @intCast(bi);
                const c_base = bi * MAX_GATES;
                for (0..b.len) |i| {
                    const gi: u8 = @intCast(i);
                    const ca = st.c_addr[c_base + i];
                    self.insertCodeOwner(st, ca, id, gi);
                    self.insertCodeOwner(st, ca + 1, id, gi);
                }
            }
        }

        /// Fast register-only check invoked when writing an executable cell `old_cell` at `addr`.
        pub inline fn noteWriteExec(self: *Self, old_cell: Cell, addr: u32) void {
            if ((old_cell & CODE_WATCH_BIT) != 0) {
                @branchHint(.unlikely);
                self.onCodeWrite(addr);
            }
        }

        /// Fast register-only check invoked when overwriting an arbitrary cell `old_cell` at `addr` (ROT/CRZ).
        pub inline fn noteWriteAny(self: *Self, old_cell: Cell, addr: u32) void {
            if (comptime is_u32) {
                if ((old_cell & (tables.TAG_EXEC32 | tables.CODE_WATCH_BIT32)) == (tables.TAG_EXEC32 | tables.CODE_WATCH_BIT32)) {
                    @branchHint(.unlikely);
                    self.onCodeWrite(addr);
                }
            } else {
                if (old_cell >= tables.KIND_ONE64 and (old_cell & CODE_WATCH_BIT) != 0) {
                    @branchHint(.unlikely);
                    self.onCodeWrite(addr);
                }
            }
        }

        pub const CodeOwnerInfo = struct {
            block_id: u16,
            gate_idx: u8,
        };

        pub fn findCodeOwnerInfo(self: *const Self, addr: u32) ?CodeOwnerInfo {
            const st = self.storage orelse return null;
            const slot = findCodeOwner(st, addr) orelse return null;
            return .{ .block_id = slot.block_id, .gate_idx = slot.gate_idx };
        }

        pub fn findEntryId(self: *const Self, c0: u32) u16 {
            const st = self.storage orelse return EMPTY_ID;
            return findEntry(st, c0) orelse EMPTY_ID;
        }

        pub fn hotBasePtr(self: *const Self) ?[*]u8 {
            const st = self.storage orelse return null;
            return @ptrCast(&st.hot[0]);
        }

        pub fn codeOwnerBasePtr(self: *const Self) ?[*]const u8 {
            const st = self.storage orelse return null;
            return @ptrCast(&st.code_owner_tab[0]);
        }

        pub fn dcacheBasePtr(self: *const Self) ?[*]u8 {
            const st = self.storage orelse return null;
            return @ptrCast(&st.d_cache[0]);
        }

        pub fn entryTabBasePtr(self: *const Self) ?[*]const u8 {
            const st = self.storage orelse return null;
            return @ptrCast(&st.entry_tab[0]);
        }

        pub fn cAddrBasePtr(self: *const Self) ?[*]const u8 {
            const st = self.storage orelse return null;
            return @ptrCast(&st.c_addr[0]);
        }

        pub fn prefixHitsBasePtr(self: *const Self) ?[*]u8 {
            const st = self.storage orelse return null;
            return @ptrCast(&st.prefix_hits[0]);
        }

        pub fn epochPtr(self: *const Self) *const u32 {
            return &self.data_epoch;
        }

        pub fn isCodeWatched(self: *const Self, addr: u32) bool {
            const st = self.storage orelse return false;
            return findCodeOwner(st, addr) != null;
        }

        pub noinline fn onCodeWrite(self: *Self, addr: u32) void {
            const st = self.storage orelse return;
            if (findCodeOwner(st, addr)) |slot| {
                st.hot[slot.block_id].dirty_mask |= @as(u64, 1) << @intCast(slot.gate_idx);
            }
        }

        fn deactivateBlock(self: *Self, st: *Storage, base: [*]Cell, id: u16) void {
            const b = &st.hot[id];
            if (!b.active) return;
            const cb = &st.cold[id];

            // Exact suffix-sum restoration of t_addr[0..len]:
            //   gate i executed `full_hits + sum_{m = i+1 .. len-1} prefix_hits[m]` times!
            const flat_base = @as(usize, id) * MAX_GATES;
            var acc: u64 = b.full_hits;
            var i: usize = b.len;
            while (i > 0) {
                i -= 1;
                if (i + 1 < b.len) {
                    acc += st.prefix_hits[flat_base + i + 1];
                }
                const ta = cb.t_addr[i];
                const ca = st.c_addr[flat_base + i];
                base[ta] = if (comptime is_u32)
                    tables.encryptN32(cb.orig_t[i], acc)
                else
                    tables.encryptN64(cb.orig_t[i], acc);
                const cur_ca = base[ca];
                const cur_ca1 = base[ca + 1];
                if (comptime is_u32) {
                    if (tables.isExec32(cur_ca)) base[ca] = cur_ca & ~(CORR_BIT | CODE_WATCH_BIT);
                    if (tables.isExec32(cur_ca1)) base[ca + 1] = cur_ca1 & ~CODE_WATCH_BIT;
                } else {
                    if (cur_ca >= tables.KIND_ONE64) base[ca] = cur_ca & ~(CORR_BIT | CODE_WATCH_BIT);
                    if (cur_ca1 >= tables.KIND_ONE64) base[ca + 1] = cur_ca1 & ~CODE_WATCH_BIT;
                }
                removeOwner(st, ta);
                removeCodeOwner(st, ca);
                removeCodeOwner(st, ca + 1);
            }
            const c0 = b.c0;
            removeEntry(st, c0);
            if (self.last_id == id) {
                self.last_c = 0xFFFF_FFFF;
                self.last_id = EMPTY_ID;
            }
            b.active = false;
            b.dirty_mask = 0;
            b.full_hits = 0;
            b.len = 0;
            b.next_id = EMPTY_ID;
            self.active_count -= 1;
            st.free_stack[self.free_top] = id;
            self.free_top += 1;
            // Invalidate d_cache entries referencing this recycled block_id.
            self.onDataPageWrite();
        }

        /// Restore ALL active corridor blocks to exact memory state.
        pub noinline fn flushAll(self: *Self, base: [*]Cell) void {
            if (self.active_count == 0) return;
            self.stat_flushes += 1;
            const st = self.storage orelse return;
            for (&st.hot, 0..) |*b, bi| {
                if (b.active) {
                    self.deactivateBlock(st, base, @intCast(bi));
                }
            }
            @memset(&st.entry_tab, .{});
            @memset(&st.owner_tab, .{});
            @memset(&st.code_owner_tab, .{});
            @memset(&st.d_cache, .{});
            if (self.data_watch_bits) |dw| {
                _ = c_lib.madvise(@ptrCast(dw), DATA_WATCH_BYTES, c_lib.MADV_DONTNEED);
            }
            self.data_watch_min = tables.END;
            self.data_watch_max = 0;
            self.entry_used = 0;
            self.owner_used = 0;
            self.code_owner_used = 0;
            self.last_c = 0xFFFF_FFFF;
            self.last_id = EMPTY_ID;
        }

        /// If `addr` is a deferred target owned by an active block, materialize that block.
        pub noinline fn materializeAddr(self: *Self, base: [*]Cell, addr: u32) bool {
            if (self.active_count == 0) return false;
            const st = self.storage orelse return false;
            const id = findOwner(st, addr) orelse return false;
            if (!st.hot[id].active) return false;
            self.stat_materializes += 1;
            self.deactivateBlock(st, base, id);
            return true;
        }

        /// Attempt to activate a variable-length Super-Corridor block (MIN_GATES..=MAX_GATES).
        /// Truncates cleanly at the first gate colliding with an already-active block so chains abut!
        /// Corridors take strict priority over JIT traces: any pre-existing JIT trace watching a
        /// claimed gate cell is evicted cleanly before activating the corridor.
        pub noinline fn tryActivate(
            self: *Self,
            base: [*]Cell,
            jit: anytype,
            c_addrs: []const u32,
            t_addrs: []const u32,
        ) void {
            if (c_addrs.len < MIN_GATES) return;
            const st = self.ensureStorage() orelse return;

            // If c_addrs[0] ALREADY has an active block, simply re-arm CORR_BIT on base[c_0]!
            if (findEntry(st, c_addrs[0])) |existing_id| {
                const b = &st.hot[existing_id];
                if (b.active) {
                    const cc = base[c_addrs[0]];
                    if (comptime is_u32) {
                        if ((cc >> tables.P2_SHIFT32) == tables.TK_NOP_P2) base[c_addrs[0]] = cc | CORR_BIT;
                    } else {
                        if ((cc & C0_MASK64) == C0_WANT64) base[c_addrs[0]] = cc | CORR_BIT;
                    }
                }
                return;
            }

            if (self.free_top == 0) return;

            const max_n: usize = @min(c_addrs.len, MAX_GATES);
            var all_addrs: [3 * MAX_GATES]u32 = undefined;
            var n: usize = 0;

            while (n < max_n) : (n += 1) {
                const ca = c_addrs[n];
                const ta = t_addrs[n];
                if (ca < tables.XLAT_N or ta < tables.XLAT_N) break;
                if (ca + 1 >= tables.END or ta >= tables.END) break;
                if (n > 0 and t_addrs[n - 1] + 1 != ca) break;

                const cc = base[ca];
                const c1 = base[ca + 1];
                const tc = base[ta];
                if (comptime is_u32) {
                    if ((cc >> tables.P2_SHIFT32) != tables.TK_NOP_P2) break;
                    if (tables.kindTag32(c1) != tables.TK_JMP) break;
                    if (!tables.isExec32(tc)) break;
                } else {
                    if ((cc & C0_MASK64) != C0_WANT64) break;
                    if ((c1 & C1_MASK64) != C1_WANT64) break;
                    if (tc < tables.KIND_ONE64) break;
                }
                const forbid_t: Cell = CORR_BIT | CODE_WATCH_BIT;
                if ((tc & forbid_t) != 0) break;
                if (findCodeOwner(st, ca) != null or findCodeOwner(st, ca + 1) != null) break;

                // Ensure pairwise disjointness of (ca, ca+1, ta) against all previous gates 0..n-1.
                if (ta == ca or ta == ca + 1) break;
                var dup = false;
                for (0..3 * n) |j| {
                    const prev = all_addrs[j];
                    if (prev == ca or prev == ca + 1 or prev == ta) {
                        dup = true;
                        break;
                    }
                }
                if (dup) break;

                all_addrs[3 * n] = ca;
                all_addrs[3 * n + 1] = ca + 1;
                all_addrs[3 * n + 2] = ta;
            }

            if (n < MIN_GATES) return;

            // Evict any pre-existing JIT trace touching cells claimed by this corridor so
            // corridor blocks are NEVER truncated and never suffer untracked dirty writes.
            if (comptime (is_u32 and @TypeOf(jit) != void)) {
                const jit_bits: u32 = tables.TRACE_BIT32 | tables.JIT_WATCH_BIT32;
                for (0..n) |i| {
                    const ca = c_addrs[i];
                    const ta = t_addrs[i];
                    if ((base[ca] & jit_bits) != 0) jit.evictAddr(base, ca);
                    if ((base[ca + 1] & jit_bits) != 0) jit.evictAddr(base, ca + 1);
                    if ((base[ta] & jit_bits) != 0) jit.evictAddr(base, ta);
                }
            }

            if (self.owner_used + n >= OWNER_SIZE * 3 / 5) {
                self.rebuildOwnerTab(st);
            }
            if (self.code_owner_used + 2 * n >= CODE_OWNER_SIZE * 3 / 5) {
                self.rebuildCodeOwnerTab(st);
            }

            self.free_top -= 1;
            const id = st.free_stack[self.free_top];
            const b = &st.hot[id];
            const cb = &st.cold[id];

            b.c0 = c_addrs[0];
            b.end_c = t_addrs[n - 1] + 1;
            b.next_id = EMPTY_ID;
            b.len = @intCast(n);
            b.active = true;
            b.dirty_mask = 0;
            b.full_hits = 0;

            const flat_base = @as(usize, id) * MAX_GATES;
            for (0..n) |i| {
                const ca = c_addrs[i];
                const ta = t_addrs[i];
                const gi: u8 = @intCast(i);
                st.c_addr[flat_base + i] = ca;
                cb.t_addr[i] = ta;
                st.prefix_hits[flat_base + i] = 0;
                cb.orig_t[i] = base[ta];

                // Defer ONLY t_addr[i]; keep c_addr[i] & c_addr[i]+1 live with CODE_WATCH_BIT!
                base[ta] = 0;
                base[ca] |= CODE_WATCH_BIT;
                base[ca + 1] |= CODE_WATCH_BIT;
                self.insertOwner(st, ta, id);
                self.insertCodeOwner(st, ca, id, gi);
                self.insertCodeOwner(st, ca + 1, id, gi);
            }

            base[c_addrs[0]] |= CORR_BIT;
            self.insertEntry(st, c_addrs[0], id);
            self.active_count += 1;
            self.stat_activations += 1;
        }

        /// Verify `base[d + 3*i + 1..2] == (c_addr[i], t_addr[i])` for block `id`,
        /// mark watched data pages, and populate `st.d_cache[set_idx]`.
        noinline fn verifyAndCacheData(
            self: *Self,
            st: *Storage,
            base: [*]const Cell,
            id: u16,
            d: u32,
            set_idx: usize,
        ) u8 {
            const b = &st.hot[id];
            const cb = &st.cold[id];
            const flat_base = @as(usize, id) * MAX_GATES;
            const len: usize = b.len;
            var k: usize = 0;
            while (k < len) : (k += 1) {
                const off: u32 = @intCast(3 * k);
                if (d + off + 3 >= tables.END) break;
                const ca = st.c_addr[flat_base + k];
                const ta = cb.t_addr[k];
                // Both ca >= 141 and ta >= 141 are non-exec raw data cells!
                if (comptime is_u32) {
                    if (base[d + off + 1] != ca or base[d + off + 2] != ta) break;
                } else {
                    if (base[d + off + 1] != @as(u64, ca) or base[d + off + 2] != @as(u64, ta)) break;
                }
            }
            const verified: u8 = @intCast(k);
            if (verified > 0) {
                self.watchDataCells(d, verified);
                const set = &st.d_cache[set_idx];
                const way: usize = set.ways[0].lru;
                const next_lru: u8 = @intCast(1 - way);
                set.ways[way] = .{
                    .tag64 = packDCacheTag(d, id, self.data_epoch),
                    .verified_len = verified,
                    .lru = if (way == 0) next_lru else 0,
                };
                if (way == 1) set.ways[0].lru = next_lru;
            }
            return verified;
        }

        /// O(1) Super-Corridor execution!
        /// Uses 2-way L1D DCache + 1-cycle `@ctz(dirty_mask)` + suffix-sum `prefix_hits`!
        pub noinline fn execChainFast(
            self: *Self,
            base: [*]Cell,
            c_in: u32,
            d_in: u32,
        ) ExecRes {
            const st = self.storage orelse return .{ .c = c_in, .d = d_in, .delta_steps = 0, .ran = false };
            var c = c_in;
            var d = d_in;
            const d0 = d_in;

            var id: u16 = if (self.last_c == c and self.last_id < MAX_BLOCKS)
                self.last_id
            else blk: {
                const found = findEntry(st, c) orelse return .{ .c = c, .d = d, .delta_steps = 0, .ran = false };
                self.last_c = c;
                self.last_id = found;
                break :blk found;
            };

            if ((base[c] & CORR_BIT) == 0) {
                @branchHint(.unlikely);
                const cur0 = base[c];
                if (comptime is_u32) {
                    if ((cur0 >> tables.P2_SHIFT32) == tables.TK_NOP_P2) base[c] = cur0 | CORR_BIT;
                } else {
                    if ((cur0 & C0_MASK64) == C0_WANT64) base[c] = cur0 | CORR_BIT;
                }
            }

            var local_hits: u64 = 0;
            var local_fast: u64 = 0;
            var local_dcache_hit: u64 = 0;
            var local_dcache_miss: u64 = 0;
            const epoch = self.data_epoch;
            self.stat_exec_calls += 1;

            while (true) {
                const b = &st.hot[id];
                const set_idx = hashPair(id, d);
                const set = &st.d_cache[set_idx];
                const want_tag = packDCacheTag(d, id, epoch);
                var d_ok_len: u8 = undefined;
                if (set.ways[0].tag64 == want_tag) {
                    set.ways[0].lru = 1;
                    d_ok_len = set.ways[0].verified_len;
                    local_dcache_hit += 1;
                } else if (set.ways[1].tag64 == want_tag) {
                    set.ways[0].lru = 0;
                    d_ok_len = set.ways[1].verified_len;
                    local_dcache_hit += 1;
                } else {
                    @branchHint(.unlikely);
                    d_ok_len = self.verifyAndCacheData(st, base, id, d, set_idx);
                    local_dcache_miss += 1;
                }

                var stop_gate: u8 = d_ok_len;
                var stopped_by_dirty = false;
                var dm = b.dirty_mask;
                if (dm != 0) {
                    const flat_base = @as(usize, id) * MAX_GATES;
                    while (dm != 0) {
                        const g: u6 = @intCast(@ctz(dm));
                        if (@as(u8, g) >= d_ok_len) break;
                        const ca = st.c_addr[flat_base + g];
                        const code_ok = if (comptime is_u32)
                            ((@as(*align(1) const u64, @ptrCast(&base[ca])).* & CODE_MASK32) == CODE_WANT32)
                        else
                            ((base[ca] & C0_MASK64) == C0_WANT64 and (base[ca + 1] & C1_MASK64) == C1_WANT64);
                        if (code_ok) {
                            const want_ca: Cell = if (g == 0) (CODE_WATCH_BIT | CORR_BIT) else CODE_WATCH_BIT;
                            if ((base[ca] & want_ca) != want_ca) base[ca] |= want_ca;
                            if ((base[ca + 1] & CODE_WATCH_BIT) == 0) base[ca + 1] |= CODE_WATCH_BIT;
                            const bit = @as(u64, 1) << g;
                            b.dirty_mask &= ~bit;
                            dm &= ~bit;
                        } else {
                            stop_gate = g;
                            stopped_by_dirty = true;
                            break;
                        }
                    }
                } else {
                    local_fast += 1;
                }

                if (stop_gate == b.len) {
                    b.full_hits += 1;
                    local_hits += 1;
                    c = b.end_c;
                    d += @as(u32, b.len) * 3;

                    const nid = b.next_id;
                    if (nid < MAX_BLOCKS and st.hot[nid].active and st.hot[nid].c0 == c) {
                        id = nid;
                        continue;
                    }
                    if (findEntry(st, c)) |found| {
                        if ((base[c] & CORR_BIT) == 0) {
                            const nc = base[c];
                            if (comptime is_u32) {
                                if ((nc >> tables.P2_SHIFT32) == tables.TK_NOP_P2) base[c] = nc | CORR_BIT;
                            } else {
                                if ((nc & C0_MASK64) == C0_WANT64) base[c] = nc | CORR_BIT;
                            }
                        }
                        b.next_id = found;
                        id = found;
                        continue;
                    }
                    break;
                }

                if (stop_gate > 0 or (stopped_by_dirty and stop_gate == 0)) {
                    const flat_base = @as(usize, id) * MAX_GATES;
                    if (stop_gate > 0) st.prefix_hits[flat_base + stop_gate] += 1;
                    c = st.c_addr[flat_base + stop_gate];
                    d += @as(u32, stop_gate) * 3;
                    self.stat_partial += 1;
                    if (stopped_by_dirty) self.stat_part_by_dirty += 1 else self.stat_part_by_data += 1;
                    self.stat_hits += local_hits;
                    self.stat_fast_hits += local_fast;
                    self.stat_dcache_hit += local_dcache_hit;
                    self.stat_dcache_miss += local_dcache_miss;
                    var delta: u64 = @as(u64, d - d0);

                    // G8v6b Fused Dirty-Gate Exit: execute the flipped MOVD(c) + JMP(c+1)
                    // directly inline, re-arming gate `stop_gate` and clearing its dirty_mask bit
                    // in 1 cycle (eliminates ~213M interp steps + ~107M onCodeWrite lookups in fib4!).
                    if (stopped_by_dirty and c + 1 < tables.END and d < tables.END and d != c) {
                        const cell_m = base[c];
                        const cell_j = base[c + 1];
                        const is_movd_jmp = if (comptime is_u32)
                            (tables.kindTag32(cell_m) == tables.TK_MOVD and tables.kindTag32(cell_j) == tables.TK_JMP)
                        else
                            (tables.kindRaw64(cell_m) == @intFromEnum(tables.Kind.movd) and tables.kindRaw64(cell_j) == @intFromEnum(tables.Kind.jmp));
                        if (is_movd_jmp) {
                            const x = base[d];
                            if (x != 0) {
                                const xv: u32 = if (comptime is_u32) tables.rawValue32(x) else @truncate(x);
                                const d_next: u32 = xv + 1;
                                if (d_next < tables.END and d_next != c) {
                                    const p = base[d_next];
                                    if (p != 0) {
                                        const tgt: u32 = if (comptime is_u32) tables.rawValue32(p) else @truncate(p);
                                        if (tgt < tables.END and tgt != c and tgt != c + 1) {
                                            const tcell = base[tgt];
                                            const t_exec = if (comptime is_u32) tables.isExec32(tcell) else (tcell >= tables.KIND_ONE64);
                                            if (t_exec) {
                                                // Step 1: MOVD at c (encrypts base[c], preserving watch/meta bits)
                                                if (comptime is_u32) {
                                                    const keep_meta = cell_m & tables.JIT_META_MASK32;
                                                    var enc_m = tables.encrypt32(cell_m) | keep_meta | CODE_WATCH_BIT;
                                                    if ((enc_m >> tables.P2_SHIFT32) == tables.TK_NOP_P2) {
                                                        if (stop_gate == 0) enc_m |= CORR_BIT;
                                                        if ((cell_j & CODE_WATCH_BIT) == 0) base[c + 1] = cell_j | CODE_WATCH_BIT;
                                                        b.dirty_mask &= ~(@as(u64, 1) << @intCast(stop_gate));
                                                    }
                                                    base[c] = enc_m;
                                                    // Step 2: JMP at c+1 -> encrypts base[tgt]
                                                    base[tgt] = tables.encryptKeepJit32(tcell);
                                                } else {
                                                    var enc_m = tables.encrypt64(cell_m) | CODE_WATCH_BIT;
                                                    if ((enc_m & C0_MASK64) == C0_WANT64) {
                                                        if (stop_gate == 0) enc_m |= CORR_BIT;
                                                        if ((cell_j & CODE_WATCH_BIT) == 0) base[c + 1] = cell_j | CODE_WATCH_BIT;
                                                        b.dirty_mask &= ~(@as(u64, 1) << @intCast(stop_gate));
                                                    }
                                                    base[c] = enc_m;
                                                    base[tgt] = tables.encrypt64(tcell);
                                                }
                                                self.noteWriteExec(tcell, tgt);
                                                c = tgt + 1;
                                                d = d_next + 1;
                                                delta += 2;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }

                    self.stat_steps += delta;
                    return .{ .c = c, .d = d, .delta_steps = delta, .ran = (delta != 0) };
                }

                break;
            }

            self.stat_hits += local_hits;
            self.stat_fast_hits += local_fast;
            self.stat_dcache_hit += local_dcache_hit;
            self.stat_dcache_miss += local_dcache_miss;
            const delta: u64 = @as(u64, d - d0);
            self.stat_steps += delta;
            return .{ .c = c, .d = d, .delta_steps = delta, .ran = (d != d0) };
        }
    };
}
