//! CLI for fast20-zig (FBZ-001 Fastbolge-Zig Arena).
//! Compatible with EastAgile/Malbolge conformance runner (-m fast20, --max-steps, --stats).

const std = @import("std");
const fast20 = @import("fast20.zig");
const c = @cImport({
    @cInclude("fcntl.h");
    @cInclude("stdio.h");
    @cInclude("stdlib.h");
    @cInclude("sys/mman.h");
    @cInclude("sys/stat.h");
    @cInclude("time.h");
    @cInclude("unistd.h");
});

const USAGE =
    \\usage: fast20-zig [options] program.mb
    \\
    \\Options:
    \\  -m, --mode fast20      dialect (fast20 supported)
    \\  --cell-bits 32|64      cell width (default: 32; 64 = G1 baseline control)
    \\  --max-steps N          stop after about N steps (exit code 4)
    \\  --stats                print load_ms, exec_ms, steps, speed to stderr
    \\  -h, --help             show this help
    \\
    \\Exit codes: 0 halted, 1 usage/IO error, 2 load error,
    \\            3 runtime UB/error, 4 step limit reached
    \\
;

fn nowNs() u64 {
    var ts: c.timespec = undefined;
    _ = c.clock_gettime(c.CLOCK_MONOTONIC, &ts);
    return @as(u64, @intCast(ts.tv_sec)) * 1_000_000_000 + @as(u64, @intCast(ts.tv_nsec));
}

const StdIo = struct {
    out_buf: [65536]u8 = undefined,
    out_len: usize = 0,
    in_buf: [65536]u8 = undefined,
    in_pos: usize = 0,
    in_len: usize = 0,
    in_eof: bool = false,
    tty: bool,

    fn init() StdIo {
        return .{
            .tty = c.isatty(c.STDOUT_FILENO) != 0,
        };
    }

    pub fn flush(self: *StdIo) void {
        if (self.out_len == 0) return;
        var written: usize = 0;
        while (written < self.out_len) {
            const n = c.write(c.STDOUT_FILENO, &self.out_buf[written], self.out_len - written);
            if (n <= 0) break;
            written += @intCast(n);
        }
        self.out_len = 0;
    }

    pub inline fn put(self: *StdIo, a: u32) void {
        if (self.out_len == self.out_buf.len) {
            self.flush();
        }
        self.out_buf[self.out_len] = @truncate(a);
        self.out_len += 1;
        if (self.tty) self.flush();
    }

    pub fn get(self: *StdIo) ?u8 {
        self.flush();
        if (self.in_pos < self.in_len) {
            const b = self.in_buf[self.in_pos];
            self.in_pos += 1;
            return b;
        }
        if (self.in_eof) return null;
        const n = c.read(c.STDIN_FILENO, &self.in_buf[0], self.in_buf.len);
        if (n <= 0) {
            self.in_eof = true;
            return null;
        }
        self.in_len = @intCast(n);
        self.in_pos = 1;
        return self.in_buf[0];
    }
};

const MappedSource = struct {
    slice: []const u8,
    is_mmap: bool,
    allocator: std.mem.Allocator,

    fn loadFromPath(path: [*:0]const u8, allocator: std.mem.Allocator) !MappedSource {
        const span = std.mem.span(path);
        if (std.mem.eql(u8, span, "-")) {
            return loadFromFd(c.STDIN_FILENO, allocator);
        }
        const fd = c.open(path, c.O_RDONLY);
        if (fd < 0) return error.CannotOpenFile;
        defer _ = c.close(fd);

        var st: c.struct_stat = undefined;
        if (c.fstat(fd, &st) != 0) return error.CannotStatFile;
        const size: usize = @intCast(st.st_size);
        if (size == 0) {
            return .{ .slice = &.{}, .is_mmap = false, .allocator = allocator };
        }
        const ptr = c.mmap(null, size, c.PROT_READ, c.MAP_PRIVATE, fd, 0);
        if (ptr != c.MAP_FAILED) {
            _ = c.madvise(ptr, size, c.MADV_SEQUENTIAL);
            const bytes: [*]const u8 = @ptrCast(ptr);
            return .{ .slice = bytes[0..size], .is_mmap = true, .allocator = allocator };
        }
        return loadFromFd(fd, allocator);
    }

    fn loadFromFd(fd: c_int, allocator: std.mem.Allocator) !MappedSource {
        var list = std.ArrayList(u8).empty;
        errdefer list.deinit(allocator);
        var buf: [65536]u8 = undefined;
        while (true) {
            const n = c.read(fd, &buf[0], buf.len);
            if (n < 0) return error.ReadError;
            if (n == 0) break;
            try list.appendSlice(allocator, buf[0..@intCast(n)]);
        }
        return .{
            .slice = try list.toOwnedSlice(allocator),
            .is_mmap = false,
            .allocator = allocator,
        };
    }

    fn deinit(self: *MappedSource) void {
        if (self.slice.len == 0) return;
        if (self.is_mmap) {
            _ = c.munmap(@constCast(@ptrCast(self.slice.ptr)), self.slice.len);
        } else {
            self.allocator.free(@constCast(self.slice));
        }
    }
};

fn runWithMachine(comptime Mach: type, src: []const u8, opts: fast20.Options, stats: bool, t0: u64) u8 {
    var machine = Mach.load(src) catch |err| {
        switch (err) {
            error.ProgramTooShort => std.debug.print("fast20-zig: program must be at least two cells long\n", .{}),
            error.InputTooLong => std.debug.print("fast20-zig: input file too long\n", .{}),
            else => std.debug.print("fast20-zig: load error: {}\n", .{err}),
        }
        return 2;
    };
    defer machine.deinit();

    const t1 = nowNs();
    var io = StdIo.init();
    const outcome = machine.run(&io, opts);
    io.flush();
    const t2 = nowNs();

    if (stats) {
        const load_ms = @as(f64, @floatFromInt(t1 - t0)) / 1e6;
        const exec_ms = @as(f64, @floatFromInt(t2 - t1)) / 1e6;
        const total_s = @as(f64, @floatFromInt(t2 - t0)) / 1e9;
        const mips = if (total_s > 0) @as(f64, @floatFromInt(outcome.steps)) / total_s / 1e6 else 0.0;
        const j_hits: u64 = if (@TypeOf(machine.jit) != void) machine.jit.stat_hits else 0;
        const j_steps: u64 = if (@TypeOf(machine.jit) != void) machine.jit.stat_steps else 0;
        const j_comp: u64 = if (@TypeOf(machine.jit) != void) machine.jit.stat_compiles else 0;
        const j_bails: u64 = if (@TypeOf(machine.jit) != void) machine.jit.stat_bails else 0;
        const j_invals: u64 = if (@TypeOf(machine.jit) != void) machine.jit.stat_invals else 0;
        std.debug.print(
            "fast20-zig: load_ms={d:.2} exec_ms={d:.2} {} steps in {d:.3}s ({d:.1} M steps/s) [corridors: steps={} hits={} fast={} part={} act={} mat={} flush={} dinval={}] [jit: comp={} hits={} steps={} bails={} invals={}]\n",
            .{
                load_ms,
                exec_ms,
                outcome.steps,
                total_s,
                mips,
                machine.corridors.stat_steps,
                machine.corridors.stat_hits,
                machine.corridors.stat_fast_hits,
                machine.corridors.stat_partial,
                machine.corridors.stat_activations,
                machine.corridors.stat_materializes,
                machine.corridors.stat_flushes,
                machine.corridors.stat_d_inval,
                j_comp,
                j_hits,
                j_steps,
                j_bails,
                j_invals,
            },
        );
        if (@TypeOf(machine.jit) != void) {
            std.debug.print(
                "  jit-rej: samples={} conflict={} not_always_nop={} nonnop_odd={} limits={} d_overlap={} short={}\n",
                .{
                    machine.jit.stat_samples,
                    machine.jit.stat_rej_watch_conflict,
                    machine.jit.stat_rej_not_always_nop,
                    machine.jit.stat_rej_nonnop,
                    machine.jit.stat_rej_limits,
                    machine.jit.stat_rej_d_overlap,
                    machine.jit.stat_rej_short,
                },
            );
        }
        if (opts.diag) {
            const dt = machine.diag_timing;
            const tot: f64 = if (dt.tsc_total > 0) @floatFromInt(dt.tsc_total) else 1.0;
            const interp_tsc = dt.tsc_total -| (dt.tsc_corridor + dt.tsc_super3 + dt.tsc_jit + dt.tsc_sample);
            const jit_corr_tsc: u64 = if (@TypeOf(machine.jit) != void) @min(machine.jit.diag_tsc_corr_from_jit, dt.tsc_jit) else 0;
            const jit_pure_tsc: u64 = dt.tsc_jit -| jit_corr_tsc;
            std.debug.print(
                "=== TIME SPLIT === corr={d:.1}% super3={d:.1}% jit={d:.1}%(pure={d:.1}%,corr={d:.1}%) sample={d:.1}% interp={d:.1}%\n",
                .{
                    100.0 * @as(f64, @floatFromInt(dt.tsc_corridor)) / tot,
                    100.0 * @as(f64, @floatFromInt(dt.tsc_super3)) / tot,
                    100.0 * @as(f64, @floatFromInt(dt.tsc_jit)) / tot,
                    100.0 * @as(f64, @floatFromInt(jit_pure_tsc)) / tot,
                    100.0 * @as(f64, @floatFromInt(jit_corr_tsc)) / tot,
                    100.0 * @as(f64, @floatFromInt(dt.tsc_sample)) / tot,
                    100.0 * @as(f64, @floatFromInt(interp_tsc)) / tot,
                },
            );
            std.debug.print(
                "=== INTERP STEPS === jmp={} nop={} nop_run={} super3={}(calls={}) movd={} rot={} crz={}\n",
                .{ dt.steps_jmp, dt.steps_nop, dt.steps_nop_run, dt.steps_super3, dt.super3_calls, dt.steps_movd, dt.steps_rot, dt.steps_crz },
            );
            {
                var order: [512]usize = undefined;
                var cnt: usize = 0;
                for (0..512) |k| {
                    if (dt.hot_c_addr[k] != 0xFFFF_FFFF) {
                        order[cnt] = k;
                        cnt += 1;
                    }
                }
                for (1..cnt) |ii| {
                    const key = order[ii];
                    const kc = dt.hot_c_cnt[key];
                    var jj = ii;
                    while (jj > 0 and dt.hot_c_cnt[order[jj - 1]] < kc) : (jj -= 1) order[jj] = order[jj - 1];
                    order[jj] = key;
                }
                std.debug.print("  TOP 15 INTERP C (1/64 sample; fl:1=TR 2=CR 4=CW 8=JW):\n", .{});
                for (0..@min(cnt, 15)) |r| {
                    const idx = order[r];
                    std.debug.print("    c={} samples={} (~{} steps) k={} fl=0x{x}\n", .{
                        dt.hot_c_addr[idx], dt.hot_c_cnt[idx], dt.hot_c_cnt[idx] * 64, dt.hot_c_kind[idx], dt.hot_c_flags[idx],
                    });
                }
            }
            std.debug.print(
                "=== CORR DIAG === calls={} dcache_hit={} dcache_miss={} part_dirty={} part_data={} dw_range=[{}..{}]\n",
                .{
                    machine.corridors.stat_exec_calls,
                    machine.corridors.stat_dcache_hit,
                    machine.corridors.stat_dcache_miss,
                    machine.corridors.stat_part_by_dirty,
                    machine.corridors.stat_part_by_data,
                    machine.corridors.data_watch_min,
                    machine.corridors.data_watch_max,
                },
            );
            if (@TypeOf(machine.jit) != void) {
                machine.jit.dumpDiag();
            }
        }
    }

    return switch (outcome.exit) {
        .halted => 0,
        .out_of_steps => blk: {
            std.debug.print("fast20-zig: step limit reached after {} steps\n", .{outcome.steps});
            break :blk 4;
        },
        .load_error => 2,
        .runtime_error => blk: {
            switch (outcome.error_code) {
                .oob_address => std.debug.print(
                    "fast20-zig: address {} out of bounds (END={})\n",
                    .{ outcome.error_addr, fast20.END },
                ),
                .bad_cell_value => std.debug.print(
                    "fast20-zig: cell [{}] = {} is outside defined range (0..=140)\n",
                    .{ outcome.error_addr, outcome.error_val },
                ),
                else => std.debug.print("fast20-zig: runtime error ({})\n", .{outcome.error_code}),
            }
            break :blk 3;
        },
    };
}

pub fn main(init: std.process.Init.Minimal) !u8 {
    const allocator = std.heap.page_allocator;
    const args = init.args.vector;

    var mode: []const u8 = "fast20";
    var cell_bits: u8 = 32;
    var opts = fast20.Options{};
    var stats = false;
    var path: ?[*:0]const u8 = null;

    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const arg = std.mem.span(args[i]);
        if (std.mem.eql(u8, arg, "-h") or std.mem.eql(u8, arg, "--help")) {
            _ = c.fwrite(USAGE.ptr, 1, USAGE.len, c.stdout);
            return 0;
        } else if (std.mem.eql(u8, arg, "-m") or std.mem.eql(u8, arg, "--mode")) {
            i += 1;
            if (i >= args.len) {
                std.debug.print("{s}", .{USAGE});
                return 1;
            }
            mode = std.mem.span(args[i]);
        } else if (std.mem.eql(u8, arg, "--cell-bits")) {
            i += 1;
            if (i >= args.len) {
                std.debug.print("{s}", .{USAGE});
                return 1;
            }
            const b = std.mem.span(args[i]);
            if (std.mem.eql(u8, b, "32")) {
                cell_bits = 32;
            } else if (std.mem.eql(u8, b, "64")) {
                cell_bits = 64;
            } else {
                std.debug.print("{s}", .{USAGE});
                return 1;
            }
        } else if (std.mem.eql(u8, arg, "--stats")) {
            stats = true;
        } else if (std.mem.eql(u8, arg, "--no-jit")) {
            opts.no_jit = true;
        } else if (std.mem.eql(u8, arg, "--diag")) {
            opts.diag = true;
        } else if (std.mem.eql(u8, arg, "--max-steps")) {
            i += 1;
            if (i >= args.len) {
                std.debug.print("{s}", .{USAGE});
                return 1;
            }
            opts.max_steps = std.fmt.parseInt(u64, std.mem.span(args[i]), 10) catch {
                std.debug.print("{s}", .{USAGE});
                return 1;
            };
        } else if (path == null) {
            path = args[i];
        } else {
            std.debug.print("{s}", .{USAGE});
            return 1;
        }
    }

    if (!std.mem.eql(u8, mode, "fast20")) {
        std.debug.print("fast20-zig: unsupported mode '{s}' (expected fast20)\n", .{mode});
        return 1;
    }

    const prog_path = path orelse {
        std.debug.print("{s}", .{USAGE});
        return 1;
    };

    const t0 = nowNs();
    var src = MappedSource.loadFromPath(prog_path, allocator) catch |err| {
        std.debug.print("fast20-zig: cannot read {s}: {}\n", .{ std.mem.span(prog_path), err });
        return 1;
    };
    defer src.deinit();

    if (cell_bits == 32) {
        return runWithMachine(fast20.NativeMachine32, src.slice, opts, stats, t0);
    } else {
        return runWithMachine(fast20.NativeMachine64, src.slice, opts, stats, t0);
    }
}
