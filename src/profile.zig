//! Execution profiler for Fast20 workloads (separate binary, zero overhead on main VM).

const std = @import("std");
const tables = @import("tables.zig");
const mem_mod = @import("mem.zig");
const fast20 = @import("fast20.zig");
const c_lib = @cImport({
    @cInclude("fcntl.h");
    @cInclude("sys/mman.h");
    @cInclude("sys/stat.h");
    @cInclude("unistd.h");
});

const BufIn = struct {
    in_buf: [65536]u8 = undefined,
    in_pos: usize = 0,
    in_len: usize = 0,
    in_eof: bool = false,
    pub fn put(_: *BufIn, _: u32) void {}
    pub fn get(self: *BufIn) ?u8 {
        if (self.in_pos < self.in_len) {
            const b = self.in_buf[self.in_pos];
            self.in_pos += 1;
            return b;
        }
        if (self.in_eof) return null;
        const n = c_lib.read(c_lib.STDIN_FILENO, &self.in_buf[0], self.in_buf.len);
        if (n <= 0) {
            self.in_eof = true;
            return null;
        }
        self.in_len = @intCast(n);
        self.in_pos = 1;
        return self.in_buf[0];
    }
};

pub fn main(init: std.process.Init.Minimal) !u8 {
    const args = init.args.vector;
    if (args.len < 2) {
        std.debug.print("usage: fast20-profile program.mb\n", .{});
        return 1;
    }
    const fd = c_lib.open(args[1], c_lib.O_RDONLY);
    if (fd < 0) return 1;
    defer _ = c_lib.close(fd);
    var st: c_lib.struct_stat = undefined;
    if (c_lib.fstat(fd, &st) != 0) return 1;
    const size: usize = @intCast(st.st_size);
    const ptr = c_lib.mmap(null, size, c_lib.PROT_READ, c_lib.MAP_PRIVATE, fd, 0);
    if (ptr == c_lib.MAP_FAILED) return 1;
    defer _ = c_lib.munmap(ptr, size);
    const src: []const u8 = @as([*]const u8, @ptrCast(ptr))[0..size];

    var m = try fast20.NativeMachine32.load(src);
    defer m.deinit();

    var io = BufIn{};

    var kind_counts = [_]u64{0} ** 9;
    var bigrams = [_][9]u64{[_]u64{0} ** 9} ** 9;
    var prev_k: usize = 0;

    var nop_run: u64 = 0;
    var nop_hist = [_]u64{0} ** 9; // 1,2,3,4,5-8,9-16,17-64,65-256,>256
    var nop_steps_hist = [_]u64{0} ** 9;

    var jmp_target_le140: u64 = 0;
    var jmp_target_gt140: u64 = 0;
    var jmp_delta_small: u64 = 0; // |target - c| < 4096
    var movd_val_le140: u64 = 0;
    var rot_val_le140: u64 = 0;
    var crz_val_le140: u64 = 0;
    var c_lt_64k: u64 = 0;
    var c_lt_1m: u64 = 0;
    var c_lt_32m: u64 = 0;
    var c_ge_32m: u64 = 0;

    // Track NOP-run self-intersection (d inside [c, c+run))
    var nop_run_start_c: u32 = 0;
    var nop_run_d_hit: u64 = 0;

    // G5 JIT feasibility telemetry: O(1) flat arrays + 1/64 sampled working-set map.
    const alloc = std.heap.page_allocator;
    const written_bytes = (@as(usize, fast20.END) + 7) / 8;
    const written_raw = c_lib.mmap(null, written_bytes, c_lib.PROT_READ | c_lib.PROT_WRITE, c_lib.MAP_PRIVATE | c_lib.MAP_ANONYMOUS | c_lib.MAP_NORESERVE, -1, 0);
    if (written_raw == c_lib.MAP_FAILED) return error.OutOfMemory;
    defer _ = c_lib.munmap(written_raw, written_bytes);
    const written: [*]u8 = @ptrCast(written_raw);

    const CACHE_BITS = 18;
    const CACHE_N = 1 << CACHE_BITS;
    const CACHE_MASK = CACHE_N - 1;
    const JmpSlot = struct { addr: u32 = 0xFFFF_FFFF, target: u32 = 0 };
    const CellSlot = struct { addr: u32 = 0xFFFF_FFFF, c0: u32 = 0, c1: u32 = 0 };
    const jmp_cache = try alloc.alloc(JmpSlot, CACHE_N);
    defer alloc.free(jmp_cache);
    @memset(jmp_cache, .{});
    const cell_cache = try alloc.alloc(CellSlot, CACHE_N);
    defer alloc.free(cell_cache);
    @memset(cell_cache, .{});

    var c_counts = std.AutoHashMap(u32, u64).init(alloc);
    defer c_counts.deinit();
    var unique_written: u64 = 0;
    var jmp_from_written: u64 = 0;
    var movd_from_written: u64 = 0;
    var exec_written_cell: u64 = 0;
    var jmp_same_target: u64 = 0;
    var c_same_cell: u64 = 0;
    var c_period2: u64 = 0;
    var sampled_steps: u64 = 0;

    // Gadget / super-instruction telemetry
    var super3_hits: u64 = 0;
    var nop_p2_count: u64 = 0;
    var nop_nonp2_count: u64 = 0;
    var jmp_back1_count: u64 = 0; // JMP whose target == c - 1 (restore gadget!)
    var jmp_back_k_hist = [_]u64{0} ** 18; // target == c - k for k in 1..16, [17] = other
    var jmp_chain_len: u64 = 0;
    var jmp_chain_hist = [_]u64{0} ** 8; // 1,2,3,4,5-8,9-16,17-64,>64
    var trace_start: u64 = 0;
    var trace_len: u64 = 0;
    var max_steps: u64 = std.math.maxInt(u64);
    var skip_super3_trace: bool = false;
    var super3_run: u64 = 0;
    var traced_events: u64 = 0;
    if (args.len >= 3) {
        trace_start = std.fmt.parseInt(u64, std.mem.span(args[2]), 10) catch 0;
    }
    if (args.len >= 4) {
        trace_len = std.fmt.parseInt(u64, std.mem.span(args[3]), 10) catch 0;
    }
    if (args.len >= 5) {
        max_steps = std.fmt.parseInt(u64, std.mem.span(args[4]), 10) catch std.math.maxInt(u64);
    }
    if (args.len >= 6) {
        skip_super3_trace = true;
    }

    var steps: u64 = 0;
    var a: u32 = 0;
    var c: u32 = 0;
    var d: u32 = 0;
    if (skip_super3_trace and trace_start > 0) {
        _ = m.run(&io, .{ .max_steps = trace_start });
        steps = m.steps;
        a = m.a;
        c = m.c;
        d = m.d;
    }
    const base = m.mem.base;

    while (steps < max_steps) {
        if (c >= fast20.END) break;
        var cell = base[c];
        if (cell == 0) {
            if (m.cellValue(c) == null) break;
            cell = base[c];
        }
        const k_enum = tables.kind32(cell);
        const k: usize = @intFromEnum(k_enum);

        if (skip_super3_trace and steps >= trace_start and traced_events < trace_len) {
            // Fast-check Super3 to collapse chains in trace
            if (k_enum == .nop and (cell & tables.P2_BIT32) != 0 and c + 1 < fast20.END and tables.kindTag32(base[c + 1]) == tables.TK_JMP) {
                const p1 = if (d + 1 < fast20.END) base[d + 1] else 0;
                if (p1 != 0 and d + 1 != c and tables.rawValue32(p1) == c) {
                    const p2 = if (d + 2 < fast20.END) base[d + 2] else 0;
                    if (p2 != 0) {
                        const target2 = tables.rawValue32(p2);
                        const t2 = base[target2];
                        if (tables.isExec32(t2)) {
                            if (super3_run == 0) {
                                std.debug.print("SUPER3_START step={d} c={d} d={d} t2={d} t2_v={d} t2_p2={c}\n", .{
                                    steps, c, d, target2, tables.rawValue32(t2), if ((t2 & tables.P2_BIT32) != 0) @as(u8, '2') else @as(u8, '-'),
                                });
                            }
                            base[target2] = tables.encrypt32(t2);
                            c = target2 + 1;
                            d += 3;
                            steps += 3;
                            super3_run += 1;
                            continue;
                        }
                    }
                }
            }
            if (super3_run > 0) {
                std.debug.print("SUPER3_END   count={d} (steps={d}) -> now c={d} d={d}\n", .{ super3_run, super3_run * 3, c, d });
                super3_run = 0;
                traced_events += 1;
            }
            const p_cell = if (d < fast20.END) base[d] else 0;
            const dv = if (p_cell != 0) tables.rawValue32(p_cell) else 0;
            const p2_flag: u8 = if ((cell & tables.P2_BIT32) != 0) '2' else '-';
            std.debug.print("EV step={d} c={d} d={d} a={d} op={s} v={d} p2={c} mem[d]={d}\n", .{
                steps, c, d, a, @tagName(k_enum), tables.rawValue32(cell), p2_flag, dv,
            });
            traced_events += 1;
            if (traced_events >= trace_len) break;
        }

        kind_counts[k] += 1;
        if (steps > 0) bigrams[prev_k][k] += 1;
        prev_k = k;

        if (!skip_super3_trace and trace_len > 0 and steps >= trace_start and steps < trace_start + trace_len) {
            const p_cell = if (d < fast20.END) base[d] else 0;
            const dv = if (p_cell != 0) tables.rawValue32(p_cell) else 0;
            const p2_flag: u8 = if ((cell & tables.P2_BIT32) != 0) '2' else '-';
            std.debug.print("TRACE step={d} c={d} d={d} a={d} op={s} v={d} p2={c} mem[d]={d}\n", .{
                steps, c, d, a, @tagName(k_enum), tables.rawValue32(cell), p2_flag, dv,
            });
        }

        if (k_enum == .nop) {
            if ((cell & tables.P2_BIT32) != 0) {
                nop_p2_count += 1;
                // Check if Super3 would trigger here
                if (c + 1 < fast20.END and tables.kindTag32(base[c + 1]) == tables.TK_JMP) {
                    const p1 = if (d + 1 < fast20.END) base[d + 1] else 0;
                    if (p1 != 0 and d + 1 != c and tables.rawValue32(p1) == c) {
                        super3_hits += 1;
                    }
                }
            } else {
                nop_nonp2_count += 1;
            }
        }
        if (k_enum == .jmp) {
            jmp_chain_len += 1;
        } else if (jmp_chain_len > 0) {
            const jb: usize = if (jmp_chain_len == 1) 0 else if (jmp_chain_len == 2) 1 else if (jmp_chain_len == 3) 2 else if (jmp_chain_len == 4) 3 else if (jmp_chain_len <= 8) 4 else if (jmp_chain_len <= 16) 5 else if (jmp_chain_len <= 64) 6 else 7;
            jmp_chain_hist[jb] += 1;
            jmp_chain_len = 0;
        }

        if ((steps & 63) == 0) {
            sampled_steps += 1;
            const cgop = try c_counts.getOrPut(c);
            if (cgop.found_existing) cgop.value_ptr.* += 1 else cgop.value_ptr.* = 1;
        }
        if ((written[c >> 3] & (@as(u8, 1) << @intCast(c & 7))) != 0) exec_written_cell += 1;
        const cslot = &cell_cache[(c *% 2654435761) & CACHE_MASK];
        if (cslot.addr == c) {
            if (cslot.c0 == cell) c_same_cell += 1 else if (cslot.c1 == cell) c_period2 += 1;
            cslot.c1 = cslot.c0;
            cslot.c0 = cell;
        } else {
            cslot.* = .{ .addr = c, .c0 = cell, .c1 = 0 };
        }

        if (c < 65536) {
            c_lt_64k += 1;
        } else if (c < 1_000_000) {
            c_lt_1m += 1;
        } else if (c < 32_000_000) {
            c_lt_32m += 1;
        } else {
            c_ge_32m += 1;
        }

        if (k_enum == .nop) {
            if (nop_run == 0) nop_run_start_c = c;
            nop_run += 1;
            if (d >= nop_run_start_c and d <= c) nop_run_d_hit += 1;
        } else if (nop_run > 0) {
            const b: usize = if (nop_run == 1) 0 else if (nop_run == 2) 1 else if (nop_run == 3) 2 else if (nop_run == 4) 3 else if (nop_run <= 8) 4 else if (nop_run <= 16) 5 else if (nop_run <= 64) 6 else if (nop_run <= 256) 7 else 8;
            nop_hist[b] += 1;
            nop_steps_hist[b] += nop_run;
            nop_run = 0;
        }

        switch (k_enum) {
            .jmp => {
                var p = base[d];
                if (p == 0) {
                    _ = m.cellValue(d);
                    p = base[d];
                }
                const target = tables.rawValue32(p);
                if (target <= 140) jmp_target_le140 += 1 else jmp_target_gt140 += 1;
                const diff = if (target > c) target - c else c - target;
                if (diff < 4096) jmp_delta_small += 1;
                if (target < c and c - target <= 16) {
                    const bk = c - target;
                    jmp_back_k_hist[bk] += 1;
                    if (bk == 1) jmp_back1_count += 1;
                } else {
                    jmp_back_k_hist[17] += 1;
                }
                if ((written[d >> 3] & (@as(u8, 1) << @intCast(d & 7))) != 0) jmp_from_written += 1;
                const jslot = &jmp_cache[(c *% 2654435761) & CACHE_MASK];
                if (jslot.addr == c) {
                    if (jslot.target == target) jmp_same_target += 1;
                    jslot.target = target;
                } else {
                    jslot.* = .{ .addr = c, .target = target };
                }
                c = target;
                var t = base[c];
                if (t == 0) {
                    _ = m.cellValue(c);
                    t = base[c];
                }
                base[c] = tables.encrypt32(t);
            },
            .nop => {
                base[c] = tables.encrypt32(cell);
            },
            .movd => {
                var x = base[d];
                if (x == 0) {
                    _ = m.cellValue(d);
                    x = base[d];
                }
                if ((written[d >> 3] & (@as(u8, 1) << @intCast(d & 7))) != 0) movd_from_written += 1;
                const xv = tables.rawValue32(x);
                if (xv <= 140) movd_val_le140 += 1;
                d = xv;
                base[c] = tables.encrypt32(base[c]);
            },
            .rot => {
                var x = base[d];
                if (x == 0) {
                    _ = m.cellValue(d);
                    x = base[d];
                }
                const xv = tables.rawValue32(x);
                if (xv <= 140) rot_val_le140 += 1;
                a = tables.rot18(xv);
                base[d] = tables.pack32(d, a);
                const mask = @as(u8, 1) << @intCast(d & 7);
                if ((written[d >> 3] & mask) == 0) {
                    written[d >> 3] |= mask;
                    unique_written += 1;
                }
                base[c] = tables.encrypt32(base[c]);
            },
            .crz => {
                var x = base[d];
                if (x == 0) {
                    _ = m.cellValue(d);
                    x = base[d];
                }
                const xv = tables.rawValue32(x);
                if (xv <= 140) crz_val_le140 += 1;
                a = tables.crz19(a, xv);
                base[d] = tables.pack32(d, a);
                const mask = @as(u8, 1) << @intCast(d & 7);
                if ((written[d >> 3] & mask) == 0) {
                    written[d >> 3] |= mask;
                    unique_written += 1;
                }
                base[c] = tables.encrypt32(base[c]);
            },
            .out => {
                io.put(a);
                base[c] = tables.encrypt32(base[c]);
            },
            .in => {
                a = if (io.get()) |b| @as(u32, b) else fast20.END - 1;
                base[c] = tables.encrypt32(base[c]);
            },
            .halt => {
                steps += 1;
                break;
            },
            .bad => break,
        }
        steps += 1;
        c += 1;
        d += 1;
    }

    const names = [_][]const u8{ "BAD", "NOP", "JMP", "MOVD", "ROT", "CRZ", "OUT", "IN", "HALT" };
    std.debug.print("Total steps: {}\n", .{steps});
    std.debug.print("\n=== Opcode distribution ===\n", .{});
    for (names, 0..) |nm, idx| {
        if (kind_counts[idx] > 0) {
            const pct = @as(f64, @floatFromInt(kind_counts[idx])) * 100.0 / @as(f64, @floatFromInt(steps));
            std.debug.print("  {s:4}: {d:13} ({d:6.2}%)\n", .{ nm, kind_counts[idx], pct });
        }
    }

    std.debug.print("\n=== NOP run length histogram ===\n", .{});
    const buckets = [_][]const u8{ "1", "2", "3", "4", "5..8", "9..16", "17..64", "65..256", ">256" };
    for (buckets, 0..) |bname, idx| {
        const pct = @as(f64, @floatFromInt(nop_steps_hist[idx])) * 100.0 / @as(f64, @floatFromInt(steps));
        std.debug.print("  len {s:7}: runs={d:11}  nop_steps={d:12} ({d:5.2}% of all steps)\n", .{
            bname, nop_hist[idx], nop_steps_hist[idx], pct,
        });
    }
    std.debug.print("  nop_run_d_hit={}\n", .{nop_run_d_hit});

    std.debug.print("\n=== Top transitions (prev -> curr, >0.5%) ===\n", .{});
    for (0..9) |i| {
        for (0..9) |j| {
            const cnt = bigrams[i][j];
            const pct = @as(f64, @floatFromInt(cnt)) * 100.0 / @as(f64, @floatFromInt(steps));
            if (pct >= 0.5) {
                std.debug.print("  {s:4} -> {s:4}: {d:13} ({d:5.2}%)\n", .{ names[i], names[j], cnt, pct });
            }
        }
    }

    std.debug.print("\n=== Value/address stats ===\n", .{});
    std.debug.print("  JMP target <=140: {}  >140: {}  delta<4096: {}\n", .{ jmp_target_le140, jmp_target_gt140, jmp_delta_small });
    std.debug.print("  MOVD <=140: {}  ROT <=140: {}  CRZ <=140: {}\n", .{ movd_val_le140, rot_val_le140, crz_val_le140 });
    std.debug.print("  c <64K: {}  <1M: {}  <32M: {}  >=32M: {}\n", .{ c_lt_64k, c_lt_1m, c_lt_32m, c_ge_32m });

    // Hot working set & JIT feasibility summary
    const AddrCnt = struct { addr: u32, cnt: u64 };
    var pairs = try alloc.alloc(AddrCnt, c_counts.count());
    defer alloc.free(pairs);
    var idx_c: usize = 0;
    var it = c_counts.iterator();
    while (it.next()) |e| : (idx_c += 1) pairs[idx_c] = .{ .addr = e.key_ptr.*, .cnt = e.value_ptr.* };
    std.mem.sort(AddrCnt, pairs, {}, struct {
        fn cmp(_: void, lhs: AddrCnt, rhs: AddrCnt) bool {
            return lhs.cnt > rhs.cnt;
        }
    }.cmp);
    var acc: u64 = 0;
    var n50: usize = 0;
    var n75: usize = 0;
    var n90: usize = 0;
    var n99: usize = 0;
    for (pairs, 1..) |p, rank| {
        acc += p.cnt;
        if (n50 == 0 and acc * 100 >= sampled_steps * 50) n50 = rank;
        if (n75 == 0 and acc * 100 >= sampled_steps * 75) n75 = rank;
        if (n90 == 0 and acc * 100 >= sampled_steps * 90) n90 = rank;
        if (n99 == 0 and acc * 100 >= sampled_steps * 99) n99 = rank;
    }
    std.debug.print("\n=== G5 JIT Feasibility Telemetry ===\n", .{});
    std.debug.print("  unique_c(1/64)={}  unique_written_d={}\n", .{ c_counts.count(), unique_written });
    std.debug.print("  hot_c_50pct={}  hot_c_75pct={}  hot_c_90pct={}  hot_c_99pct={}\n", .{ n50, n75, n90, n99 });
    std.debug.print("  top 50 hot c addresses:\n", .{});
    const top_n = @min(pairs.len, 50);
    var cum: u64 = 0;
    for (pairs[0..top_n], 1..) |p, rank| {
        cum += p.cnt;
        const pct = @as(f64, @floatFromInt(p.cnt)) * 100.0 / @as(f64, @floatFromInt(sampled_steps));
        const cpct = @as(f64, @floatFromInt(cum)) * 100.0 / @as(f64, @floatFromInt(sampled_steps));
        const final_cell = base[p.addr];
        const fk = tables.kind32(final_cell);
        std.debug.print("    #{d:2} c={d:10}  pct={d:5.2}%  cum={d:5.2}%  final_k={s}  final_v={}\n", .{
            rank, p.addr, pct, cpct, @tagName(fk), tables.rawValue32(final_cell),
        });
    }
    std.debug.print("  exec_written_cell={} ({d:.4}%)\n", .{ exec_written_cell, @as(f64, @floatFromInt(exec_written_cell)) * 100.0 / @as(f64, @floatFromInt(steps)) });
    std.debug.print("  jmp_from_written={} ({d:.2}% of JMPs)  jmp_same_target={} ({d:.2}% of JMPs)\n", .{
        jmp_from_written,
        @as(f64, @floatFromInt(jmp_from_written)) * 100.0 / @as(f64, @floatFromInt(kind_counts[2])),
        jmp_same_target,
        @as(f64, @floatFromInt(jmp_same_target)) * 100.0 / @as(f64, @floatFromInt(kind_counts[2])),
    });
    std.debug.print("  movd_from_written={} ({d:.2}% of MOVDs)\n", .{
        movd_from_written,
        @as(f64, @floatFromInt(movd_from_written)) * 100.0 / @as(f64, @floatFromInt(kind_counts[3])),
    });
    std.debug.print("  c_same_cell={} ({d:.2}%)  c_period2={} ({d:.2}%)\n", .{
        c_same_cell,
        @as(f64, @floatFromInt(c_same_cell)) * 100.0 / @as(f64, @floatFromInt(steps)),
        c_period2,
        @as(f64, @floatFromInt(c_period2)) * 100.0 / @as(f64, @floatFromInt(steps)),
    });
    std.debug.print("\n=== Gadget Telemetry ===\n", .{});
    std.debug.print("  nop_p2={} ({d:.2}% of NOP)  nop_nonp2={} ({d:.2}% of NOP)\n", .{
        nop_p2_count,
        @as(f64, @floatFromInt(nop_p2_count)) * 100.0 / @as(f64, @floatFromInt(@max(kind_counts[1], 1))),
        nop_nonp2_count,
        @as(f64, @floatFromInt(nop_nonp2_count)) * 100.0 / @as(f64, @floatFromInt(@max(kind_counts[1], 1))),
    });
    std.debug.print("  super3_hits={} (covers {} steps = {d:.2}% of all steps)\n", .{
        super3_hits,
        super3_hits * 3,
        @as(f64, @floatFromInt(super3_hits * 3)) * 100.0 / @as(f64, @floatFromInt(steps)),
    });
    std.debug.print("  jmp_back_k (target == c - k):\n", .{});
    for (1..17) |bk| {
        if (jmp_back_k_hist[bk] > 0) {
            std.debug.print("    k={d:2}: {d:12} ({d:5.2}% of JMP)\n", .{
                bk,
                jmp_back_k_hist[bk],
                @as(f64, @floatFromInt(jmp_back_k_hist[bk])) * 100.0 / @as(f64, @floatFromInt(@max(kind_counts[2], 1))),
            });
        }
    }
    std.debug.print("    other: {d:11} ({d:5.2}% of JMP)\n", .{
        jmp_back_k_hist[17],
        @as(f64, @floatFromInt(jmp_back_k_hist[17])) * 100.0 / @as(f64, @floatFromInt(@max(kind_counts[2], 1))),
    });
    const jbuckets = [_][]const u8{ "1", "2", "3", "4", "5..8", "9..16", "17..64", ">64" };
    std.debug.print("  jmp_chain_len histogram:\n", .{});
    for (jbuckets, 0..) |jb, idx| {
        std.debug.print("    len {s:6}: {d:12}\n", .{ jb, jmp_chain_hist[idx] });
    }
    return 0;
}
