//! Lazily initialised memory backends for Fast20.
//! - FlatSpace: single mmap(MAP_NORESERVE) reservation with MADV_HUGEPAGE (64-bit Linux).
//! - PagedSpace: portable on-demand chunk table backed by page_allocator (for testing & fallback).

const std = @import("std");
const c = @cImport({
    @cInclude("stdlib.h");
    @cInclude("sys/mman.h");
});

/// 2^18 cells per chunk (= 2 MiB for u64 cells, 1 MiB for u32 cells).
pub const CHUNK_BITS: u5 = 18;
pub const CHUNK: u32 = @as(u32, 1) << CHUNK_BITS;
pub const CHUNK_MASK: u32 = CHUNK - 1;

pub fn FlatSpace(comptime Cell: type) type {
    return struct {
        const Self = @This();

        base: [*]Cell,
        bytes: usize,

        pub fn init(cells: u32) !Self {
            const chunks = (@as(usize, cells) + CHUNK - 1) / CHUNK;
            const bytes = chunks * @as(usize, CHUNK) * @sizeOf(Cell);
            const raw = c.mmap(
                null,
                bytes,
                c.PROT_READ | c.PROT_WRITE,
                c.MAP_PRIVATE | c.MAP_ANONYMOUS | c.MAP_NORESERVE,
                -1,
                0,
            );
            if (raw == c.MAP_FAILED) {
                return error.OutOfMemory;
            }
            if (c.getenv("FAST20ZIG_THP") != null and c.getenv("FASTBOLGE_NO_THP") == null and c.getenv("FAST20ZIG_NO_THP") == null) {
                _ = c.madvise(raw, bytes, c.MADV_HUGEPAGE);
            }
            return .{
                .base = @ptrCast(@alignCast(raw)),
                .bytes = bytes,
            };
        }

        pub fn deinit(self: *Self) void {
            _ = c.munmap(@ptrCast(self.base), self.bytes);
            self.bytes = 0;
        }

        pub inline fn makeReady(_: *Self, _: u32) !void {}

        pub inline fn get(self: *const Self, x: u32) Cell {
            return self.base[x];
        }

        pub inline fn set(self: *Self, x: u32, v: Cell) void {
            self.base[x] = v;
        }

        pub inline fn contiguous(self: *Self, n: u32) ?[]Cell {
            return self.base[0..n];
        }
    };
}

pub fn PagedSpace(comptime Cell: type) type {
    return struct {
        const Self = @This();

        allocator: std.mem.Allocator,
        table: [][*]Cell,
        owned: []?[]Cell,
        zero: []Cell,

        pub fn init(cells: u32) !Self {
            const allocator = std.heap.page_allocator;
            const n = (@as(usize, cells) + CHUNK - 1) / CHUNK;
            const zero = try allocator.alloc(Cell, CHUNK);
            @memset(zero, 0);
            const table = try allocator.alloc([*]Cell, n);
            @memset(table, zero.ptr);
            const owned = try allocator.alloc(?[]Cell, n);
            @memset(owned, null);
            return .{
                .allocator = allocator,
                .table = table,
                .owned = owned,
                .zero = zero,
            };
        }

        pub fn deinit(self: *Self) void {
            for (self.owned) |maybe_chunk| {
                if (maybe_chunk) |chunk| {
                    self.allocator.free(chunk);
                }
            }
            self.allocator.free(self.owned);
            self.allocator.free(self.table);
            self.allocator.free(self.zero);
        }

        pub fn makeReady(self: *Self, chunk: u32) !void {
            if (self.owned[chunk] != null) return;
            const buf = try self.allocator.alloc(Cell, CHUNK);
            @memset(buf, 0);
            self.table[chunk] = buf.ptr;
            self.owned[chunk] = buf;
        }

        pub inline fn get(self: *const Self, x: u32) Cell {
            return self.table[x >> CHUNK_BITS][x & CHUNK_MASK];
        }

        pub inline fn set(self: *Self, x: u32, v: Cell) void {
            self.table[x >> CHUNK_BITS][x & CHUNK_MASK] = v;
        }

        pub inline fn contiguous(_: *Self, _: u32) ?[]Cell {
            return null;
        }
    };
}
