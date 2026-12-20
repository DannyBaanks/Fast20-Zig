//! Exhaustive, unit, and edge-case tests for fast20-zig (G1 u64 + G2 tagged u32).

const std = @import("std");
const tables = @import("tables.zig");
const fast20 = @import("fast20.zig");
const jit = @import("jit.zig");

const BufIo = struct {
    input: []const u8,
    pos: usize = 0,
    output: std.ArrayList(u8) = .empty,
    allocator: std.mem.Allocator,

    fn init(allocator: std.mem.Allocator, input: []const u8) BufIo {
        return .{ .input = input, .allocator = allocator };
    }

    fn deinit(self: *BufIo) void {
        self.output.deinit(self.allocator);
    }

    pub fn put(self: *BufIo, a: u32) void {
        self.output.append(self.allocator, @truncate(a)) catch unreachable;
    }

    pub fn get(self: *BufIo) ?u8 {
        if (self.pos >= self.input.len) return null;
        const b = self.input[self.pos];
        self.pos += 1;
        return b;
    }
};

test "XLAT printable range is a bijection on 33..=126" {
    var seen = [_]bool{false} ** 127;
    for (tables.XLAT[33..127]) |b| {
        try std.testing.expect(b >= 33 and b <= 126);
        try std.testing.expect(!seen[b]);
        seen[b] = true;
    }
}

test "crz19 matches tritwise oracle across boundaries and PRNG" {
    tables.ensureTables();
    const cases = [_][2]u32{
        .{ 0, 0 },
        .{ tables.END - 1, tables.END - 1 },
        .{ 0, tables.END - 1 },
        .{ tables.END - 1, 0 },
        .{ tables.THIRD, tables.THIRD - 1 },
        .{ 2 * tables.THIRD, tables.POW17 },
        .{ 33, 126 },
        .{ 140, 141 },
    };
    for (cases) |pair| {
        const got = tables.crz19(pair[0], pair[1]);
        const want: u32 = @intCast(tables.crzSlow(pair[0], pair[1], 19));
        try std.testing.expectEqual(want, got);
    }

    var s: u64 = 0x9e3779b97f4a7c15;
    var i: usize = 0;
    while (i < 100_000) : (i += 1) {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        const a: u32 = @intCast(s % tables.END);
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        const d: u32 = @intCast(s % tables.END);
        const got = tables.crz19(a, d);
        const want: u32 = @intCast(tables.crzSlow(a, d, 19));
        try std.testing.expectEqual(want, got);
    }
}

test "rot18 rotates low 18 trits and preserves top trit" {
    var s: u64 = 0x123456789abcdef0;
    var i: usize = 0;
    while (i < 100_000) : (i += 1) {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        const x: u32 = @intCast(s % tables.END);
        const top = x / tables.THIRD;
        const low = x % tables.THIRD;
        const want = top * tables.THIRD + low / 3 + (low % 3) * tables.POW17;
        try std.testing.expectEqual(want, tables.rot18(x));
    }
}

test "NEXT64 and NEXT32 exhaustive 141 x 94 equivalence and invariants" {
    tables.ensureTables();
    var v: u32 = 0;
    while (v < tables.XLAT_N) : (v += 1) {
        const e: u32 = tables.XLAT[v];
        var o: u32 = 0;
        while (o < 94) : (o += 1) {
            const c64 = tables.makeCell64(v, o);
            const c32 = tables.makeCell32(v, o);
            try std.testing.expect(c64 != 0);
            try std.testing.expect(c32 != 0); // sentinel invariant even for v == 0
            try std.testing.expect(tables.isExec32(c32));
            try std.testing.expectEqual(v, @as(u32, @truncate(c64)));
            try std.testing.expectEqual(v, tables.rawValue32(c32));
            try std.testing.expectEqual(tables.kind64(c64), tables.kind32(c32));
            try std.testing.expectEqual(
                16 + @as(u32, @intFromEnum(tables.kindOf(o))),
                tables.kindTag32(c32),
            );

            const n64 = tables.encrypt64(c64);
            const n32 = tables.encrypt32(c32);
            try std.testing.expectEqual(e, @as(u32, @truncate(n64)));
            try std.testing.expectEqual(e, tables.rawValue32(n32));
            try std.testing.expect(tables.isExec32(n32));
            try std.testing.expectEqual(tables.kind64(n64), tables.kind32(n32));

            const o2_64: u32 = @intCast(((n64 >> tables.STATE_SHIFT64) & 0xffff) % 94);
            const o2_32: u32 = (n32 & tables.STATE_MASK32) % 94;
            try std.testing.expectEqual(o2_64, o2_32);
            try std.testing.expectEqual(
                (o + 188 - v % 94) % 94,
                (o2_32 + 188 - e % 94) % 94,
            );
        }
    }

    // Boundary values >= 141 must be non-exec, non-zero, raw-valued, and have kindTag32 < 16.
    const raw_boundaries = [_]u32{ 141, 142, 255, 256, 4096, 59048, tables.POW17, tables.THIRD, 2 * tables.THIRD, tables.END - 1 };
    for (raw_boundaries) |bad_v| {
        const c64 = tables.makeCell64(bad_v, 0);
        const c32 = tables.makeCell32(bad_v, 0);
        try std.testing.expect(c64 != 0);
        try std.testing.expect(c32 != 0);
        try std.testing.expect(!tables.isExec32(c32));
        try std.testing.expect(tables.kindTag32(c32) < 16);
        try std.testing.expectEqual(tables.Kind.bad, tables.kind64(c64));
        try std.testing.expectEqual(tables.Kind.bad, tables.kind32(c32));
        try std.testing.expectEqual(bad_v, @as(u32, @truncate(c64)));
        try std.testing.expectEqual(bad_v, tables.rawValue32(c32));
    }

    // Uninitialized sentinel 0 must be non-exec with kind == bad.
    try std.testing.expect(!tables.isExec32(0));
    try std.testing.expectEqual(tables.Kind.bad, tables.kind32(0));
    try std.testing.expectEqual(@as(u32, 0), tables.kindTag32(0));
}

test "load errors on <2 bytes (u64 and u32)" {
    try std.testing.expectError(error.ProgramTooShort, fast20.PagedMachine64.load(""));
    try std.testing.expectError(error.ProgramTooShort, fast20.PagedMachine64.load("Q"));
    try std.testing.expectError(error.ProgramTooShort, fast20.PagedMachine32.load(""));
    try std.testing.expectError(error.ProgramTooShort, fast20.PagedMachine32.load("Q"));
}

test "value > 140 returns runtime_error (u64 and u32)" {
    const prog = [_]u8{ 200, 81 };
    inline for (.{ fast20.PagedMachine64, fast20.PagedMachine32, fast20.NativeMachine32 }) |M| {
        var m = try M.load(&prog);
        defer m.deinit();
        var io = BufIo.init(std.testing.allocator, "");
        defer io.deinit();
        const out = m.run(&io, .{});
        try std.testing.expectEqual(fast20.ExitKind.runtime_error, out.exit);
        try std.testing.expectEqual(fast20.ErrorReason.bad_cell_value, out.error_code);
        try std.testing.expectEqual(@as(u32, 0), out.error_addr);
        try std.testing.expectEqual(@as(u32, 200), out.error_val);
    }
}

test "d == c self-modification agrees across u64/u32 and Paged/Native" {
    const prog = [_]u8{ 39, 80 };
    inline for (.{ fast20.PagedMachine64, fast20.NativeMachine64, fast20.PagedMachine32, fast20.NativeMachine32 }) |M| {
        var m = try M.load(&prog);
        defer m.deinit();
        var io = BufIo.init(std.testing.allocator, "");
        defer io.deinit();
        const r = m.run(&io, .{});
        try std.testing.expectEqual(fast20.ExitKind.halted, r.exit);
        try std.testing.expectEqual(@as(u64, 2), r.steps);
        try std.testing.expectEqual(@as(u32, tables.XLAT[13]), m.cellValue(0).?);
    }
}

test "cell value 0 initialized as executable (not confused with uninit sentinel)" {
    // Byte 0 at c=0: (0 + 0) % 94 = 0 (NOP), encrypts to XLAT[0] = 'S' (83).
    // Next at c=1: (1 + 80) % 94 = 81 (HALT).
    const prog = [_]u8{ 0, 80 };
    inline for (.{ fast20.PagedMachine64, fast20.PagedMachine32, fast20.NativeMachine32 }) |M| {
        var m = try M.load(&prog);
        defer m.deinit();
        var io = BufIo.init(std.testing.allocator, "");
        defer io.deinit();
        const r = m.run(&io, .{});
        try std.testing.expectEqual(fast20.ExitKind.halted, r.exit);
        try std.testing.expectEqual(@as(u64, 2), r.steps);
        try std.testing.expectEqual(@as(u32, 'S'), m.cellValue(0).?);
    }
}

test "EOF reads END - 1 and OUT prints low byte (u64 and u32)" {
    const prog = [_]u8{ 23, 4, 79 };
    inline for (.{ fast20.PagedMachine64, fast20.PagedMachine32, fast20.NativeMachine32 }) |M| {
        var m = try M.load(&prog);
        defer m.deinit();
        var io = BufIo.init(std.testing.allocator, "");
        defer io.deinit();
        const out = m.run(&io, .{});
        try std.testing.expectEqual(fast20.ExitKind.halted, out.exit);
        try std.testing.expectEqual(@as(u64, 3), out.steps);
        try std.testing.expectEqual(@as(usize, 1), io.output.items.len);
        try std.testing.expectEqual(@as(u8, @truncate(tables.END - 1)), io.output.items[0]);
    }
}

test "phase offsets across all three thirds of memory" {
    try std.testing.expectEqual(@as(u32, 0), tables.phase(0));
    try std.testing.expectEqual(@as(u32, (tables.THIRD % 94 + 23) % 94), tables.phase(tables.THIRD));
    try std.testing.expectEqual(@as(u32, ((2 * tables.THIRD) % 94 + 46) % 94), tables.phase(2 * tables.THIRD));
}

test "encryptN32 and encryptN64 match repeated encryption exhaustively across all 141 x 94 states" {
    tables.ensureTables();
    const ns = [_]u64{ 0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 67, 68, 69, 137, 500 };
    var v: u32 = 0;
    while (v < tables.XLAT_N) : (v += 1) {
        var o: u32 = 0;
        while (o < 94) : (o += 1) {
            const c32 = tables.makeCell32(v, o);
            const c64 = tables.makeCell64(v, o);
            var cur32 = c32;
            var cur64 = c64;
            var step: u64 = 0;
            for (ns) |target_n| {
                while (step < target_n) : (step += 1) {
                    cur32 = tables.encrypt32(cur32);
                    cur64 = tables.encrypt64(cur64);
                }
                try std.testing.expectEqual(cur32, tables.encryptN32(c32, target_n));
                try std.testing.expectEqual(cur64, tables.encryptN64(c64, target_n));
            }
        }
    }
}

test "JIT x86-64 crz19Fast matches tables.crz19 across boundaries and PRNG" {
    if (!jit.SUPPORTED) return;
    tables.ensureTables();
    const cases = [_][2]u32{
        .{ 0, 0 },
        .{ tables.END - 1, tables.END - 1 },
        .{ 0, tables.END - 1 },
        .{ tables.END - 1, 0 },
        .{ tables.THIRD, tables.THIRD - 1 },
        .{ 2 * tables.THIRD, tables.POW17 },
        .{ 33, 126 },
        .{ 140, 141 },
        .{ 123456789, 987654321 },
    };
    for (cases) |pair| {
        const got = jit.JitTable.testCrz19Fast(pair[0], pair[1]).?;
        const want = tables.crz19(pair[0], pair[1]);
        try std.testing.expectEqual(want, got);
    }

    var s: u64 = 0x517cc1b727220a95;
    var i: usize = 0;
    while (i < 500) : (i += 1) {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        const a: u32 = @intCast(s % tables.END);
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        const d: u32 = @intCast(s % tables.END);
        const got = jit.JitTable.testCrz19Fast(a, d).?;
        const want = tables.crz19(a, d);
        try std.testing.expectEqual(want, got);
    }
}
