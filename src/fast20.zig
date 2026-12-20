//! Fast20 (19-trit Malbolge Unshackled) VM engine.
//! Supports both G1 baseline (u64 cells) and G2 compacted tagged u32 cells.

const std = @import("std");
const tables = @import("tables.zig");
const mem_mod = @import("mem.zig");
const corridor_mod = @import("corridor.zig");
const jit_mod = @import("jit.zig");
const c_lib = @cImport({
    @cInclude("pthread.h");
    @cInclude("unistd.h");
});

pub const END = tables.END;
pub const THIRD = tables.THIRD;
pub const CHUNK = mem_mod.CHUNK;
pub const CHUNK_BITS = mem_mod.CHUNK_BITS;

/// Guard chunk past END stays zero so running off memory lands in slow path.
pub const SPACE_CELLS: u32 = END + CHUNK;

pub const ExitKind = enum {
    halted,
    out_of_steps,
    load_error,
    runtime_error,
};

pub const ErrorReason = enum {
    none,
    too_short,
    too_long,
    out_of_memory,
    oob_address,
    bad_cell_value,
};

pub const Outcome = struct {
    exit: ExitKind,
    steps: u64,
    error_code: ErrorReason = .none,
    error_addr: u32 = 0,
    error_val: u32 = 0,
};

pub const Options = struct {
    max_steps: u64 = std.math.maxInt(u64),
    no_jit: bool = false,
    diag: bool = false,
};

pub const DiagTiming = struct {
    tsc_total: u64 = 0,
    tsc_corridor: u64 = 0,
    tsc_super3: u64 = 0,
    tsc_jit: u64 = 0,
    tsc_sample: u64 = 0,
    steps_jmp: u64 = 0,
    steps_nop: u64 = 0,
    steps_nop_run: u64 = 0,
    steps_super3: u64 = 0,
    steps_movd: u64 = 0,
    steps_rot: u64 = 0,
    steps_crz: u64 = 0,
    super3_calls: u64 = 0,
    hot_c_addr: [512]u32 = [_]u32{0xFFFF_FFFF} ** 512,
    hot_c_cnt: [512]u64 = [_]u64{0} ** 512,
    hot_c_kind: [512]u8 = [_]u8{0} ** 512,
    hot_c_flags: [512]u8 = [_]u8{0} ** 512,

    pub inline fn sampleInterpC(self: *DiagTiming, c: u32, cell: u32) void {
        var idx: usize = ((c *% 2654435761) >> 23) & 511;
        var min_idx: usize = idx;
        var min_cnt: u64 = std.math.maxInt(u64);
        var p: usize = 0;
        while (p < 16) : (p += 1) {
            if (self.hot_c_addr[idx] == c) {
                self.hot_c_cnt[idx] += 1;
                return;
            }
            if (self.hot_c_addr[idx] == 0xFFFF_FFFF) {
                min_idx = idx;
                min_cnt = 0;
                break;
            }
            if (self.hot_c_cnt[idx] < min_cnt) {
                min_cnt = self.hot_c_cnt[idx];
                min_idx = idx;
            }
            idx = (idx + 1) & 511;
        }
        if (min_cnt <= 2) {
            self.hot_c_addr[min_idx] = c;
            self.hot_c_cnt[min_idx] = 1;
            self.hot_c_kind[min_idx] = @truncate(tables.kindTag32(cell));
            var fl: u8 = 0;
            if ((cell & tables.TRACE_BIT32) != 0) fl |= 1;
            if ((cell & tables.CORR_BIT32) != 0) fl |= 2;
            if ((cell & tables.CODE_WATCH_BIT32) != 0) fl |= 4;
            if ((cell & tables.JIT_WATCH_BIT32) != 0) fl |= 8;
            self.hot_c_flags[min_idx] = fl;
        }
    }
};

inline fn rdtsc() u64 {
    var lo: u32 = undefined;
    var hi: u32 = undefined;
    asm volatile ("rdtsc"
        : [lo] "={eax}" (lo),
          [hi] "={edx}" (hi),
    );
    return (@as(u64, hi) << 32) | lo;
}

const Regs = struct {
    a: u32,
    c: u32,
    d: u32,
    steps: u64,
};

fn ConvertTask(comptime Cell: type) type {
    return struct {
        src: [*]const u8,
        dst: [*]Cell,
        start: usize,
        end: usize,
    };
}

fn convertSlice(comptime Cell: type, src: [*]const u8, dst: [*]Cell, start: usize, end: usize) void {
    const tab = if (Cell == u64) &tables.PACK_TAB_64 else &tables.PACK_TAB_32;
    var ph: usize = start % 94;
    var i: usize = start;
    while (i < end) : (i += 1) {
        dst[i] = tab[ph * 256 + src[i]];
        ph += 1;
        if (ph == 94) ph = 0;
    }
}

fn convertWorker64(arg: ?*anyopaque) callconv(.c) ?*anyopaque {
    const task: *const ConvertTask(u64) = @ptrCast(@alignCast(arg.?));
    convertSlice(u64, task.src, task.dst, task.start, task.end);
    return null;
}

fn convertWorker32(arg: ?*anyopaque) callconv(.c) ?*anyopaque {
    const task: *const ConvertTask(u32) = @ptrCast(@alignCast(arg.?));
    convertSlice(u32, task.src, task.dst, task.start, task.end);
    return null;
}

pub fn Machine(comptime Cell: type, comptime Space: type) type {
    comptime {
        if (Cell != u64 and Cell != u32) @compileError("Cell must be u64 or u32");
    }

    return struct {
        const Self = @This();
        const is_u32 = (Cell == u32);
        const is_flat = @hasField(Space, "base");
        const Corridors = corridor_mod.CorridorTable(Cell);
        const has_jit = is_flat and is_u32;

        mem: Space,
        corridors: if (is_flat) Corridors else void,
        jit: if (has_jit) jit_mod.JitTable else void,
        diag_timing: DiagTiming,
        pat: [6]u32,
        a: u32,
        c: u32,
        d: u32,
        steps: u64,
        done: ?Outcome,

        inline fn packAddr(x: u32, v: u32) Cell {
            return if (is_u32) tables.pack32(x, v) else tables.pack64(x, v);
        }

        inline fn cellKind(cell: Cell) tables.Kind {
            return if (is_u32) tables.kind32(cell) else tables.kind64(cell);
        }

        inline fn cellVal(cell: Cell) u32 {
            return if (is_u32) tables.rawValue32(cell) else @truncate(cell);
        }

        inline fn cellEncrypt(cell: Cell) Cell {
            return if (is_u32) (if (comptime has_jit) tables.encryptKeepJit32(cell) else tables.encrypt32(cell)) else tables.encrypt64(cell);
        }

        pub fn load(src: []const u8) !Self {
            if (src.len > END) return error.InputTooLong;
            if (src.len < 2) return error.ProgramTooShort;

            tables.ensureTables();

            const len: u32 = @intCast(src.len);
            const sz_r_raw: u64 = ((@as(u64, len) - 1) & ~@as(u64, 4095)) + 4096;
            const sz_r: u32 = @intCast(@min(sz_r_raw, @as(u64, END)));

            var m = Self{
                .mem = try Space.init(SPACE_CELLS),
                .corridors = if (comptime is_flat) Corridors.init() else {},
                .jit = if (comptime has_jit) jit_mod.JitTable.init() else {},
                .diag_timing = .{},
                .pat = .{ 0, 0, 0, 0, 0, 0 },
                .a = 0,
                .c = 0,
                .d = 0,
                .steps = 0,
                .done = null,
            };
            errdefer m.mem.deinit();

            const eager_end_u64 = @min(
                ((@as(u64, sz_r) + 6 + CHUNK - 1) / CHUNK) * CHUNK,
                @as(u64, END),
            );
            const eager_end: u32 = @intCast(eager_end_u64);
            const eager_chunks: u32 = @intCast((eager_end_u64 + CHUNK - 1) / CHUNK);
            var ch: u32 = 0;
            while (ch < eager_chunks) : (ch += 1) {
                try m.mem.makeReady(ch);
            }

            // Compute crz tail up to sz_r + 6 to establish pat[0..6].
            var n2: u32 = src[len - 2];
            var n1: u32 = src[len - 1];
            var x64: u64 = len;
            const pat_end: u64 = sz_r_raw + 6;
            while (x64 < pat_end) : (x64 += 1) {
                const v = tables.crz19(n1, n2);
                if (x64 >= sz_r_raw) {
                    m.pat[@intCast(x64 % 6)] = v;
                }
                n2 = n1;
                n1 = v;
            }

            // Convert program bytes inside the first third of memory.
            const prog_end: usize = @min(len, THIRD);
            if (m.mem.contiguous(@intCast(prog_end))) |cells| {
                const ncpu_raw = c_lib.sysconf(c_lib._SC_NPROCESSORS_ONLN);
                const ncpu: usize = if (ncpu_raw > 1) @min(@as(usize, @intCast(ncpu_raw)), 8) else 1;
                if (ncpu > 1 and prog_end >= (1 << 22)) {
                    var tasks: [8]ConvertTask(Cell) = undefined;
                    var threads: [8]c_lib.pthread_t = undefined;
                    const worker = if (is_u32) convertWorker32 else convertWorker64;
                    const per = (prog_end + ncpu - 1) / ncpu;
                    var spawned: usize = 0;
                    var k: usize = 0;
                    while (k < ncpu) : (k += 1) {
                        const s = k * per;
                        if (s >= prog_end) break;
                        const e = @min(s + per, prog_end);
                        tasks[spawned] = .{
                            .src = src.ptr,
                            .dst = cells.ptr,
                            .start = s,
                            .end = e,
                        };
                        if (k == 0) {
                            spawned += 1;
                        } else {
                            if (c_lib.pthread_create(&threads[spawned], null, worker, @ptrCast(&tasks[spawned])) == 0) {
                                spawned += 1;
                            } else {
                                convertSlice(Cell, src.ptr, cells.ptr, s, e);
                            }
                        }
                    }
                    if (spawned > 0) {
                        convertSlice(Cell, tasks[0].src, tasks[0].dst, tasks[0].start, tasks[0].end);
                        var j: usize = 1;
                        while (j < spawned) : (j += 1) {
                            _ = c_lib.pthread_join(threads[j], null);
                        }
                    }
                } else {
                    convertSlice(Cell, src.ptr, cells.ptr, 0, prog_end);
                }
            } else {
                const tab = if (is_u32) &tables.PACK_TAB_32 else &tables.PACK_TAB_64;
                var ph: usize = 0;
                var i: usize = 0;
                while (i < prog_end) : (i += 1) {
                    m.mem.set(@intCast(i), tab[ph * 256 + src[i]]);
                    ph += 1;
                    if (ph == 94) ph = 0;
                }
            }

            // Fill remaining eager cells: program bytes >= THIRD, explicit crz tail, and pattern.
            n2 = src[len - 2];
            n1 = src[len - 1];
            var x: u32 = @intCast(prog_end);
            while (x < eager_end) : (x += 1) {
                const v: u32 = if (x < len)
                    src[x]
                else if (x < sz_r) blk: {
                    const cv = tables.crz19(n1, n2);
                    n2 = n1;
                    n1 = cv;
                    break :blk cv;
                } else m.pat[(x % THIRD) % 6];
                m.mem.set(x, packAddr(x, v));
            }

            return m;
        }

        pub fn deinit(self: *Self) void {
            if (comptime has_jit) {
                self.jit.deinit();
            }
            if (comptime is_flat) {
                self.corridors.deinit();
            }
            self.mem.deinit();
        }

        noinline fn onCodeDataWriteBoth32(corridors: *corridor_mod.CorridorTable(u32), jit: *jit_mod.JitTable, old_cell: u32, addr: u32) void {
            if ((old_cell & tables.CODE_WATCH_BIT32) != 0) {
                corridors.onCodeWrite(addr);
            }
            if ((old_cell & tables.JIT_WATCH_BIT32) != 0) {
                jit.onCodeDataWrite(addr);
            }
        }

        inline fn noteWriteAny32(corridors: *corridor_mod.CorridorTable(u32), jit: *jit_mod.JitTable, old_cell: u32, addr: u32) void {
            if ((old_cell & (tables.TAG_EXEC32 | tables.CODE_WATCH_BIT32 | tables.JIT_WATCH_BIT32)) > tables.TAG_EXEC32) {
                @branchHint(.unlikely);
                onCodeDataWriteBoth32(corridors, jit, old_cell, addr);
            }
        }

        noinline fn fill(self: *Self, x: u32) ?Outcome {
            if (comptime is_flat) {
                // Never let lazy chunk fill overwrite zero-sentinel cells of active corridors!
                self.corridors.flushAll(self.mem.base);
            }
            if (comptime has_jit) {
                self.jit.markAllDirty();
            }
            if (x >= END) {
                return Outcome{
                    .exit = .runtime_error,
                    .steps = self.steps,
                    .error_code = .oob_address,
                    .error_addr = x,
                };
            }
            const ch: u32 = x >> CHUNK_BITS;
            self.mem.makeReady(ch) catch {
                return Outcome{
                    .exit = .runtime_error,
                    .steps = self.steps,
                    .error_code = .out_of_memory,
                    .error_addr = x,
                };
            };
            const base: u32 = ch << CHUNK_BITS;
            const end_addr: u32 = @min(base +| CHUNK, END);
            var i: u32 = base;
            while (i < end_addr) : (i += 1) {
                if (self.mem.get(i) == 0) {
                    self.mem.set(i, packAddr(i, self.pat[(i % THIRD) % 6]));
                }
            }
            return null;
        }

        inline fn loadCell(self: *Self, x: u32, err_out: *?Outcome) ?Cell {
            if (x >= END) {
                err_out.* = .{
                    .exit = .runtime_error,
                    .steps = self.steps,
                    .error_code = .oob_address,
                    .error_addr = x,
                };
                return null;
            }
            const v = self.mem.get(x);
            if (v != 0) return v;
            if (comptime is_flat) {
                if (self.corridors.materializeAddr(self.mem.base, x)) {
                    if (comptime has_jit) self.jit.markAllDirty();
                    return self.mem.get(x);
                }
            }
            if (self.fill(x)) |err_outcome| {
                err_out.* = err_outcome;
                return null;
            }
            return self.mem.get(x);
        }

        pub fn cellValue(self: *Self, addr: u32) ?u32 {
            var err_out: ?Outcome = null;
            const v = self.loadCell(addr, &err_out) orelse return null;
            return cellVal(v);
        }

        pub fn run(self: *Self, io: anytype, opts: Options) Outcome {
            if (self.done) |d| return d;

            var r = Regs{
                .a = self.a,
                .c = self.c,
                .d = self.d,
                .steps = self.steps,
            };
            const limit = opts.max_steps;

            var result: Outcome = undefined;
            while (true) {
                if (r.steps >= limit) {
                    result = .{ .exit = .out_of_steps, .steps = r.steps };
                    break;
                }

                if (comptime is_flat) {
                    if (r.c < END and r.d < END) {
                        const dt_ptr: ?*DiagTiming = if (opts.diag) &self.diag_timing else null;
                        if (limit == std.math.maxInt(u64)) {
                            if (comptime has_jit) {
                                self.jit.diag_enabled = opts.diag;
                                if (opts.diag) {
                                    if (opts.no_jit) {
                                        r = fastLoopFlat(false, false, true, self.mem.base, &self.corridors, &self.jit, dt_ptr, r, limit);
                                    } else {
                                        r = fastLoopFlat(false, true, true, self.mem.base, &self.corridors, &self.jit, dt_ptr, r, limit);
                                    }
                                } else if (opts.no_jit) {
                                    r = fastLoopFlat(false, false, false, self.mem.base, &self.corridors, &self.jit, null, r, limit);
                                } else {
                                    r = fastLoopFlat(false, true, false, self.mem.base, &self.corridors, &self.jit, null, r, limit);
                                }
                            } else {
                                r = fastLoopFlat(false, false, false, self.mem.base, &self.corridors, {}, null, r, limit);
                            }
                        } else {
                            r = fastLoopFlat(true, false, false, self.mem.base, &self.corridors, if (comptime has_jit) &self.jit else {}, null, r, limit);
                        }
                    }
                } else {
                    if (limit == std.math.maxInt(u64)) {
                        r = fastLoopGeneric(false, &self.mem, r, limit);
                    } else {
                        r = fastLoopGeneric(true, &self.mem, r, limit);
                    }
                }

                if (r.steps >= limit) continue;

                self.a = r.a;
                self.steps = r.steps;
                const slow = self.slowStep(io, &r.c, &r.d);
                r.a = self.a;
                switch (slow) {
                    .stepped => r.steps += 1,
                    .retry => {},
                    .finished => |out| {
                        if (out.exit == .halted) {
                            r.steps += 1;
                            result = .{ .exit = .halted, .steps = r.steps };
                        } else {
                            var o = out;
                            o.steps = r.steps;
                            result = o;
                        }
                        break;
                    },
                }
            }

            if (comptime is_flat) {
                self.corridors.flushAll(self.mem.base);
            }
            self.a = r.a;
            self.c = r.c;
            self.d = r.d;
            self.steps = r.steps;
            if (result.exit != .out_of_steps) {
                self.done = result;
            }
            return result;
        }

        const SlowRes = union(enum) {
            stepped,
            retry,
            finished: Outcome,
        };

        fn badCell(self: *const Self, addr: u32) Outcome {
            return .{
                .exit = .runtime_error,
                .steps = self.steps,
                .error_code = .bad_cell_value,
                .error_addr = addr,
                .error_val = cellVal(self.mem.get(addr)),
            };
        }

        noinline fn slowStep(self: *Self, io: anytype, c_ptr: *u32, d_ptr: *u32) SlowRes {
            var err_out: ?Outcome = null;
            const cell = self.loadCell(c_ptr.*, &err_out) orelse return .{ .finished = err_out.? };
            switch (cellKind(cell)) {
                .jmp => {
                    const p = self.loadCell(d_ptr.*, &err_out) orelse return .{ .finished = err_out.? };
                    c_ptr.* = cellVal(p);
                    const t = self.loadCell(c_ptr.*, &err_out) orelse return .{ .finished = err_out.? };
                    if (cellKind(t) == .bad) return .{ .finished = self.badCell(c_ptr.*) };
                    self.mem.set(c_ptr.*, cellEncrypt(t));
                    if (comptime is_flat) {
                        self.corridors.noteWriteExec(t, c_ptr.*);
                    }
                    c_ptr.* += 1;
                    d_ptr.* += 1;
                    return .stepped;
                },
                .nop => {},
                .movd => {
                    const x = self.loadCell(d_ptr.*, &err_out) orelse return .{ .finished = err_out.? };
                    d_ptr.* = cellVal(x);
                },
                .rot => {
                    const x = self.loadCell(d_ptr.*, &err_out) orelse return .{ .finished = err_out.? };
                    self.a = tables.rot18(cellVal(x));
                    self.mem.set(d_ptr.*, packAddr(d_ptr.*, self.a));
                    if (comptime has_jit) {
                        noteWriteAny32(&self.corridors, &self.jit, x, d_ptr.*);
                        self.corridors.noteDataWrite(d_ptr.*);
                    } else if (comptime is_flat) {
                        self.corridors.noteWriteAny(x, d_ptr.*);
                        self.corridors.noteDataWrite(d_ptr.*);
                    }
                },
                .crz => {
                    const x = self.loadCell(d_ptr.*, &err_out) orelse return .{ .finished = err_out.? };
                    self.a = tables.crz19(self.a, cellVal(x));
                    self.mem.set(d_ptr.*, packAddr(d_ptr.*, self.a));
                    if (comptime has_jit) {
                        noteWriteAny32(&self.corridors, &self.jit, x, d_ptr.*);
                        self.corridors.noteDataWrite(d_ptr.*);
                    } else if (comptime is_flat) {
                        self.corridors.noteWriteAny(x, d_ptr.*);
                        self.corridors.noteDataWrite(d_ptr.*);
                    }
                },
                .out => io.put(self.a),
                .in => {
                    self.a = if (io.get()) |b| @as(u32, b) else END - 1;
                },
                .halt => return .{ .finished = .{ .exit = .halted, .steps = self.steps } },
                .bad => return .{ .finished = self.badCell(c_ptr.*) },
            }

            const t = self.loadCell(c_ptr.*, &err_out) orelse return .{ .finished = err_out.? };
            if (cellKind(t) == .bad) return .{ .finished = self.badCell(c_ptr.*) };
            self.mem.set(c_ptr.*, cellEncrypt(t));
            if (comptime is_flat) {
                self.corridors.noteWriteExec(t, c_ptr.*);
            }
            c_ptr.* += 1;
            d_ptr.* += 1;
            return .stepped;
        }

        const Super3Res = struct {
            c: u32,
            d: u32,
            delta_steps: u64,
            need_slow: bool,
        };

        /// Out-of-line Super3 chain engine + G7 variable-length (6..64 gate) corridor recorder.
        noinline fn super3Chain32(
            base: [*]u32,
            corridors: *corridor_mod.CorridorTable(u32),
            jit: *jit_mod.JitTable,
            first_c: u32,
            first_t: u32,
            c_in: u32,
            d_in: u32,
        ) Super3Res {
            var c = c_in;
            var d = d_in;
            const d0 = d_in;
            var rec_c: [corridor_mod.MAX_GATES]u32 = undefined;
            var rec_t: [corridor_mod.MAX_GATES]u32 = undefined;
            var rec_n: usize = 0;
            if (first_c >= tables.XLAT_N and first_t >= tables.XLAT_N) {
                rec_c[0] = first_c;
                rec_t[0] = first_t;
                rec_n = 1;
            }
            while (true) {
                const p1_0 = base[d + 1];
                const p2_0 = base[d + 2];
                if (p1_0 == 0) break;
                if (p1_0 != c) {
                    if (!tables.isExec32(p1_0) or ((p1_0 >> tables.VAL_SHIFT32) & 0xFF) != c) break;
                }
                if (d + 1 == c) break;
                if (tables.kindTag32(base[c + 1]) != tables.TK_JMP) break;
                if (p2_0 == 0) break;
                const t0: u32 = if (@as(i32, @bitCast(p2_0)) >= 0) p2_0 else blk: {
                    @branchHint(.unlikely);
                    break :blk (p2_0 >> tables.VAL_SHIFT32) & 0xFF;
                };
                const cell_t0 = base[t0];
                if (!tables.isExec32(cell_t0)) {
                    @branchHint(.unlikely);
                    if (rec_n >= corridor_mod.MIN_GATES) {
                        corridors.tryActivate(base, jit, rec_c[0..rec_n], rec_t[0..rec_n]);
                        rec_n = 0;
                    }
                    if (cell_t0 == 0 and corridors.active_count != 0) {
                        const cres = corridors.execChainFast(base, c, d);
                        if (cres.ran) {
                            return .{
                                .c = cres.c,
                                .d = cres.d,
                                .delta_steps = @as(u64, d - d0) + cres.delta_steps,
                                .need_slow = false,
                            };
                        }
                    }
                    return .{ .c = c + 1, .d = d + 2, .delta_steps = @as(u64, d - d0) + 2, .need_slow = true };
                }
                base[t0] = tables.encryptKeepJit32(cell_t0);
                corridors.noteWriteExec(cell_t0, t0);
                if (c >= tables.XLAT_N and t0 >= tables.XLAT_N) {
                    rec_c[rec_n] = c;
                    rec_t[rec_n] = t0;
                    rec_n += 1;
                    if (rec_n == corridor_mod.MAX_GATES) {
                        corridors.tryActivate(base, jit, rec_c[0..rec_n], rec_t[0..rec_n]);
                        rec_n = 0;
                    }
                } else {
                    if (rec_n >= corridor_mod.MIN_GATES) {
                        corridors.tryActivate(base, jit, rec_c[0..rec_n], rec_t[0..rec_n]);
                    }
                    rec_n = 0;
                }
                c = t0 + 1;
                d += 3;
                const nc = base[c];
                if ((nc >> tables.P2_SHIFT32) != tables.TK_NOP_P2 or (nc & tables.CORR_BIT32) != 0) break;
            }
            if (rec_n >= corridor_mod.MIN_GATES) {
                corridors.tryActivate(base, jit, rec_c[0..rec_n], rec_t[0..rec_n]);
            }
            return .{ .c = c, .d = d, .delta_steps = @as(u64, d - d0), .need_slow = false };
        }

        noinline fn super3Chain64(
            base: [*]u64,
            corridors: *corridor_mod.CorridorTable(u64),
            first_c: u32,
            first_t: u32,
            c_in: u32,
            d_in: u32,
        ) Super3Res {
            var c = c_in;
            var d = d_in;
            const d0 = d_in;
            var rec_c: [corridor_mod.MAX_GATES]u32 = undefined;
            var rec_t: [corridor_mod.MAX_GATES]u32 = undefined;
            var rec_n: usize = 0;
            if (first_c >= tables.XLAT_N and first_t >= tables.XLAT_N) {
                rec_c[0] = first_c;
                rec_t[0] = first_t;
                rec_n = 1;
            }
            while (true) {
                const p1_0 = base[d + 1];
                const p2_0 = base[d + 2];
                if (p1_0 == 0 or @as(u32, @truncate(p1_0)) != c or d + 1 == c) break;
                if (tables.kindRaw64(base[c + 1]) != @intFromEnum(tables.Kind.jmp)) break;
                if (p2_0 == 0) break;
                const t0: u32 = @truncate(p2_0);
                const cell_t0 = base[t0];
                if (cell_t0 < tables.KIND_ONE64) {
                    @branchHint(.unlikely);
                    if (rec_n >= corridor_mod.MIN_GATES) {
                        corridors.tryActivate(base, {}, rec_c[0..rec_n], rec_t[0..rec_n]);
                        rec_n = 0;
                    }
                    if (cell_t0 == 0 and corridors.active_count != 0) {
                        const cres = corridors.execChainFast(base, c, d);
                        if (cres.ran) {
                            return .{
                                .c = cres.c,
                                .d = cres.d,
                                .delta_steps = @as(u64, d - d0) + cres.delta_steps,
                                .need_slow = false,
                            };
                        }
                    }
                    return .{ .c = c + 1, .d = d + 2, .delta_steps = @as(u64, d - d0) + 2, .need_slow = true };
                }
                base[t0] = tables.encrypt64(cell_t0);
                corridors.noteWriteExec(cell_t0, t0);
                if (c >= tables.XLAT_N and t0 >= tables.XLAT_N) {
                    rec_c[rec_n] = c;
                    rec_t[rec_n] = t0;
                    rec_n += 1;
                    if (rec_n == corridor_mod.MAX_GATES) {
                        corridors.tryActivate(base, {}, rec_c[0..rec_n], rec_t[0..rec_n]);
                        rec_n = 0;
                    }
                } else {
                    if (rec_n >= corridor_mod.MIN_GATES) {
                        corridors.tryActivate(base, {}, rec_c[0..rec_n], rec_t[0..rec_n]);
                    }
                    rec_n = 0;
                }
                c = t0 + 1;
                d += 3;
                const nc = base[c];
                if (tables.kindRaw64(nc) != @intFromEnum(tables.Kind.nop) or (nc & tables.P2_BIT64) == 0 or (nc & tables.CORR_BIT64) != 0) break;
            }
            if (rec_n >= corridor_mod.MIN_GATES) {
                corridors.tryActivate(base, {}, rec_c[0..rec_n], rec_t[0..rec_n]);
            }
            return .{ .c = c, .d = d, .delta_steps = @as(u64, d - d0), .need_slow = false };
        }

        /// Hot loop taking `base: [*]Cell` directly by value so LLVM keeps it
        /// in a register and never reloads `mem.base` across memory writes.
        noinline fn fastLoopFlat(comptime LIMITED: bool, comptime USE_JIT: bool, comptime DIAG: bool, base: [*]Cell, corridors: *Corridors, jit: if (has_jit) *jit_mod.JitTable else void, diag_t: ?*DiagTiming, init_r: Regs, limit: u64) Regs {
            var a = init_r.a;
            var c = init_r.c;
            var d = init_r.d;
            var steps = init_r.steps;
            const t_loop_start: u64 = if (comptime DIAG) rdtsc() else 0;
            defer if (comptime DIAG) {
                diag_t.?.tsc_total += rdtsc() - t_loop_start;
            };

            if (comptime is_u32) {
                while (true) {
                    const cell = base[c];
                    const k = tables.kindTag32(cell);
                    if (k == tables.TK_JMP) {
                        if (comptime (!LIMITED and USE_JIT)) {
                            if ((cell & tables.TRACE_BIT32) != 0) {
                                @branchHint(.unlikely);
                                const tj0 = if (comptime DIAG) rdtsc() else 0;
                                const tres = jit.execTrace(base, corridors, a, c, d);
                                if (comptime DIAG) diag_t.?.tsc_jit += rdtsc() - tj0;
                                if (tres.ran) {
                                    a = tres.a;
                                    c = tres.c;
                                    d = tres.d;
                                    steps += tres.delta_steps;
                                    if (tres.bailed) return .{ .a = a, .c = c, .d = d, .steps = steps };
                                    if ((steps & 0xFF) == 0 and c < END and (base[c] & (tables.TAG_EXEC32 | tables.TRACE_BIT32 | tables.CORR_BIT32 | tables.CODE_WATCH_BIT32)) == tables.TAG_EXEC32) {
                                        @branchHint(.unlikely);
                                        const ts0 = if (comptime DIAG) rdtsc() else 0;
                                        _ = jit.sampleAndCompile(base, corridors, c, d);
                                        if (comptime DIAG) diag_t.?.tsc_sample += rdtsc() - ts0;
                                    }
                                    continue;
                                }
                            }
                        }
                        const p = base[d];
                        if (p == 0) {
                            @branchHint(.unlikely);
                            return .{ .a = a, .c = c, .d = d, .steps = steps };
                        }
                        const target = tables.rawValue32(p);
                        const t = base[target];
                        if (!tables.isExec32(t) or (LIMITED and steps + 1 >= limit)) {
                            @branchHint(.unlikely);
                            return .{ .a = a, .c = c, .d = d, .steps = steps };
                        }
                        c = target;
                        base[c] = if (comptime USE_JIT) tables.encryptKeepJit32(t) else tables.encrypt32(t);
                        corridors.noteWriteExec(t, c);
                        if (comptime DIAG) diag_t.?.steps_jmp += 1;
                        if (comptime (!LIMITED and USE_JIT)) {
                            if ((steps & 0xFFF) == 0) {
                                @branchHint(.unlikely);
                                const nc = c + 1;
                                if (nc < END and (base[nc] & (tables.TAG_EXEC32 | tables.TRACE_BIT32 | tables.CORR_BIT32 | tables.CODE_WATCH_BIT32)) == tables.TAG_EXEC32) {
                                    const ts0 = if (comptime DIAG) rdtsc() else 0;
                                    _ = jit.sampleAndCompile(base, corridors, nc, d + 1);
                                    if (comptime DIAG) diag_t.?.tsc_sample += rdtsc() - ts0;
                                }
                            }
                        }
                    } else if (k == tables.TK_NOP) {
                        if (!LIMITED) {
                            if (comptime USE_JIT) {
                                if ((cell & (tables.CORR_BIT32 | tables.TRACE_BIT32)) != 0) {
                                    if ((cell & tables.CORR_BIT32) != 0) {
                                        const tc0 = if (comptime DIAG) rdtsc() else 0;
                                        const cres = corridors.execChainFast(base, c, d);
                                        if (comptime DIAG) diag_t.?.tsc_corridor += rdtsc() - tc0;
                                        if (cres.ran) {
                                            c = cres.c;
                                            d = cres.d;
                                            steps += cres.delta_steps;
                                            if ((steps & 0xFF) == 0 and c < END and (base[c] & (tables.TAG_EXEC32 | tables.TRACE_BIT32 | tables.CORR_BIT32 | tables.CODE_WATCH_BIT32)) == tables.TAG_EXEC32) {
                                                @branchHint(.unlikely);
                                                const ts0 = if (comptime DIAG) rdtsc() else 0;
                                                _ = jit.sampleAndCompile(base, corridors, c, d);
                                                if (comptime DIAG) diag_t.?.tsc_sample += rdtsc() - ts0;
                                            }
                                            continue;
                                        }
                                    } else {
                                        const tj0 = if (comptime DIAG) rdtsc() else 0;
                                        const tres = jit.execTrace(base, corridors, a, c, d);
                                        if (comptime DIAG) diag_t.?.tsc_jit += rdtsc() - tj0;
                                        if (tres.ran) {
                                            a = tres.a;
                                            c = tres.c;
                                            d = tres.d;
                                            steps += tres.delta_steps;
                                            if (tres.bailed) return .{ .a = a, .c = c, .d = d, .steps = steps };
                                            if ((steps & 0xFF) == 0 and c < END and (base[c] & (tables.TAG_EXEC32 | tables.TRACE_BIT32 | tables.CORR_BIT32 | tables.CODE_WATCH_BIT32)) == tables.TAG_EXEC32) {
                                                @branchHint(.unlikely);
                                                const ts0 = if (comptime DIAG) rdtsc() else 0;
                                                _ = jit.sampleAndCompile(base, corridors, c, d);
                                                if (comptime DIAG) diag_t.?.tsc_sample += rdtsc() - ts0;
                                            }
                                            continue;
                                        }
                                    }
                                }
                            } else {
                                if ((cell & tables.CORR_BIT32) != 0) {
                                    const tc0 = if (comptime DIAG) rdtsc() else 0;
                                    const cres = corridors.execChainFast(base, c, d);
                                    if (comptime DIAG) diag_t.?.tsc_corridor += rdtsc() - tc0;
                                    if (cres.ran) {
                                        c = cres.c;
                                        d = cres.d;
                                        steps += cres.delta_steps;
                                        continue;
                                    }
                                }
                            }
                            const cell1 = base[c + 1];
                            const k1 = tables.kindTag32(cell1);
                            if (k1 == tables.TK_NOP) {
                                var cur_cell = cell;
                                var nxt_cell = cell1;
                                const c0 = c;
                                while (true) {
                                    base[c] = if (comptime USE_JIT) tables.encryptKeepJit32(cur_cell) else tables.encrypt32(cur_cell);
                                    corridors.noteWriteExec(cur_cell, c);
                                    c += 1;
                                    cur_cell = nxt_cell;
                                    nxt_cell = base[c + 1];
                                    if (tables.kindTag32(nxt_cell) != tables.TK_NOP) break;
                                }
                                const run_len = c - c0;
                                d += run_len;
                                steps += run_len;
                                if (comptime DIAG) diag_t.?.steps_nop_run += run_len;
                                if (d >= END) {
                                    @branchHint(.unlikely);
                                    return .{ .a = a, .c = c, .d = d, .steps = steps };
                                }
                                continue;
                            }
                            if (k1 == tables.TK_JMP and (cell & tables.P2_BIT32) != 0) {
                                const p1 = base[d + 1];
                                if (p1 != 0 and d + 1 != c and (p1 == c or (tables.isExec32(p1) and ((p1 >> tables.VAL_SHIFT32) & 0xFF) == c))) {
                                    const p2 = base[d + 2];
                                    if (p2 != 0) {
                                        const target2 = tables.rawValue32(p2);
                                        const t2 = base[target2];
                                        if (tables.isExec32(t2)) {
                                            const first_c = c;
                                            base[target2] = if (comptime USE_JIT) tables.encryptKeepJit32(t2) else tables.encrypt32(t2);
                                            corridors.noteWriteExec(t2, target2);
                                            c = target2 + 1;
                                            d += 3;
                                            steps += 3;
                                            if (comptime DIAG) diag_t.?.steps_super3 += 3;
                                            if ((base[c] >> tables.P2_SHIFT32) == tables.TK_NOP_P2 and (base[c] & tables.CORR_BIT32) == 0) {
                                                const ts3 = if (comptime DIAG) rdtsc() else 0;
                                                const res = super3Chain32(base, corridors, jit, first_c, target2, c, d);
                                                if (comptime DIAG) {
                                                    diag_t.?.tsc_super3 += rdtsc() - ts3;
                                                    diag_t.?.super3_calls += 1;
                                                    diag_t.?.steps_super3 += res.delta_steps;
                                                }
                                                c = res.c;
                                                d = res.d;
                                                steps += res.delta_steps;
                                                if (res.need_slow) return .{ .a = a, .c = c, .d = d, .steps = steps };
                                                if (comptime USE_JIT) {
                                                    if ((steps & 0xFF) == 0 and c < END and (base[c] & (tables.TAG_EXEC32 | tables.TRACE_BIT32 | tables.CORR_BIT32 | tables.CODE_WATCH_BIT32)) == tables.TAG_EXEC32) {
                                                        @branchHint(.unlikely);
                                                        const ts0 = if (comptime DIAG) rdtsc() else 0;
                                                        _ = jit.sampleAndCompile(base, corridors, c, d);
                                                        if (comptime DIAG) diag_t.?.tsc_sample += rdtsc() - ts0;
                                                    }
                                                }
                                            }
                                            continue;
                                        }
                                        if (t2 == 0 and corridors.active_count != 0) {
                                            const tc0 = if (comptime DIAG) rdtsc() else 0;
                                            const cres = corridors.execChainFast(base, c, d);
                                            if (comptime DIAG) diag_t.?.tsc_corridor += rdtsc() - tc0;
                                            if (cres.ran) {
                                                c = cres.c;
                                                d = cres.d;
                                                steps += cres.delta_steps;
                                                continue;
                                            }
                                        }
                                        return .{ .a = a, .c = c + 1, .d = d + 2, .steps = steps + 2 };
                                    }
                                }
                            }
                        }
                        base[c] = if (comptime USE_JIT) tables.encryptKeepJit32(cell) else tables.encrypt32(cell);
                        corridors.noteWriteExec(cell, c);
                        if (comptime DIAG) diag_t.?.steps_nop += 1;
                    } else {
                        if (comptime (!LIMITED and USE_JIT)) {
                            if ((cell & (tables.TAG_EXEC32 | tables.TRACE_BIT32)) == (tables.TAG_EXEC32 | tables.TRACE_BIT32)) {
                                @branchHint(.unlikely);
                                const tj0 = if (comptime DIAG) rdtsc() else 0;
                                const tres = jit.execTrace(base, corridors, a, c, d);
                                if (comptime DIAG) diag_t.?.tsc_jit += rdtsc() - tj0;
                                if (tres.ran) {
                                    a = tres.a;
                                    c = tres.c;
                                    d = tres.d;
                                    steps += tres.delta_steps;
                                    if (tres.bailed) return .{ .a = a, .c = c, .d = d, .steps = steps };
                                    if ((steps & 0xFF) == 0 and c < END and (base[c] & (tables.TAG_EXEC32 | tables.TRACE_BIT32 | tables.CORR_BIT32 | tables.CODE_WATCH_BIT32)) == tables.TAG_EXEC32) {
                                        @branchHint(.unlikely);
                                        const ts0 = if (comptime DIAG) rdtsc() else 0;
                                        _ = jit.sampleAndCompile(base, corridors, c, d);
                                        if (comptime DIAG) diag_t.?.tsc_sample += rdtsc() - ts0;
                                    }
                                    continue;
                                }
                            }
                        }
                        const x = base[d];
                        if (x == 0 or d == c) {
                            @branchHint(.unlikely);
                            return .{ .a = a, .c = c, .d = d, .steps = steps };
                        }
                        const xv = tables.rawValue32(x);
                        switch (k) {
                            tables.TK_MOVD => {
                                d = xv;
                                if (comptime DIAG) diag_t.?.steps_movd += 1;
                            },
                            tables.TK_ROT => {
                                a = tables.rot18(xv);
                                base[d] = tables.pack32(d, a);
                                if (comptime USE_JIT) noteWriteAny32(corridors, jit, x, d) else corridors.noteWriteAny(x, d);
                                corridors.noteDataWrite(d);
                                if (comptime DIAG) diag_t.?.steps_rot += 1;
                            },
                            tables.TK_CRZ => {
                                a = tables.crz19Cold(a, xv);
                                base[d] = tables.pack32(d, a);
                                if (comptime USE_JIT) noteWriteAny32(corridors, jit, x, d) else corridors.noteWriteAny(x, d);
                                corridors.noteDataWrite(d);
                                if (comptime DIAG) diag_t.?.steps_crz += 1;
                            },
                            else => return .{ .a = a, .c = c, .d = d, .steps = steps },
                        }
                        base[c] = if (comptime USE_JIT) tables.encryptKeepJit32(cell) else tables.encrypt32(cell);
                        corridors.noteWriteExec(cell, c);
                    }
                    steps += 1;
                    if (comptime DIAG) {
                        if ((steps & 0x3F) == 0) diag_t.?.sampleInterpC(c, cell);
                    }
                    c += 1;
                    d += 1;
                }
            } else {
                while (true) {
                    const cell = base[c];
                    const k = tables.kindRaw64(cell);
                    if (k == @intFromEnum(tables.Kind.jmp)) {
                        const p = base[d];
                        const target: u32 = @truncate(p);
                        const t = base[target];
                        if (p == 0 or t < tables.KIND_ONE64 or (LIMITED and steps + 1 >= limit)) {
                            @branchHint(.unlikely);
                            return .{ .a = a, .c = c, .d = d, .steps = steps };
                        }
                        c = target;
                        base[c] = tables.encrypt64(t);
                        corridors.noteWriteExec(t, c);
                    } else if (k == @intFromEnum(tables.Kind.nop)) {
                        if (!LIMITED) {
                            if ((cell & tables.CORR_BIT64) != 0) {
                                const cres = corridors.execChainFast(base, c, d);
                                if (cres.ran) {
                                    c = cres.c;
                                    d = cres.d;
                                    steps += cres.delta_steps;
                                    continue;
                                }
                            }
                            const cell1 = base[c + 1];
                            const k1 = tables.kindRaw64(cell1);
                            if (k1 == @intFromEnum(tables.Kind.nop)) {
                                var cur_cell = cell;
                                var nxt_cell = cell1;
                                const c0 = c;
                                while (true) {
                                    base[c] = tables.encrypt64(cur_cell);
                                    corridors.noteWriteExec(cur_cell, c);
                                    c += 1;
                                    cur_cell = nxt_cell;
                                    nxt_cell = base[c + 1];
                                    if (tables.kindRaw64(nxt_cell) != @intFromEnum(tables.Kind.nop)) break;
                                }
                                const run_len = c - c0;
                                d += run_len;
                                steps += run_len;
                                if (d >= END) {
                                    @branchHint(.unlikely);
                                    return .{ .a = a, .c = c, .d = d, .steps = steps };
                                }
                                continue;
                            }
                            if (k1 == @intFromEnum(tables.Kind.jmp) and (cell & tables.P2_BIT64) != 0) {
                                const p1 = base[d + 1];
                                if (p1 != 0 and d + 1 != c and @as(u32, @truncate(p1)) == c) {
                                    const p2 = base[d + 2];
                                    if (p2 != 0) {
                                        const target2: u32 = @truncate(p2);
                                        const t2 = base[target2];
                                        if (t2 >= tables.KIND_ONE64) {
                                            const first_c = c;
                                            base[target2] = tables.encrypt64(t2);
                                            corridors.noteWriteExec(t2, target2);
                                            c = target2 + 1;
                                            d += 3;
                                            steps += 3;
                                            const nc = base[c];
                                            if (tables.kindRaw64(nc) == @intFromEnum(tables.Kind.nop) and (nc & tables.P2_BIT64) != 0 and (nc & tables.CORR_BIT64) == 0) {
                                                const res = super3Chain64(base, corridors, first_c, target2, c, d);
                                                c = res.c;
                                                d = res.d;
                                                steps += res.delta_steps;
                                                if (res.need_slow) return .{ .a = a, .c = c, .d = d, .steps = steps };
                                            }
                                            continue;
                                        }
                                        if (t2 == 0 and corridors.active_count != 0) {
                                            const cres = corridors.execChainFast(base, c, d);
                                            if (cres.ran) {
                                                c = cres.c;
                                                d = cres.d;
                                                steps += cres.delta_steps;
                                                continue;
                                            }
                                        }
                                        return .{ .a = a, .c = c + 1, .d = d + 2, .steps = steps + 2 };
                                    }
                                }
                            }
                        }
                        base[c] = tables.encrypt64(cell);
                        corridors.noteWriteExec(cell, c);
                    } else {
                        const x = base[d];
                        if (x == 0 or d == c) {
                            @branchHint(.unlikely);
                            return .{ .a = a, .c = c, .d = d, .steps = steps };
                        }
                        const xv: u32 = @truncate(x);
                        switch (k) {
                            @intFromEnum(tables.Kind.movd) => d = xv,
                            @intFromEnum(tables.Kind.rot) => {
                                a = tables.rot18(xv);
                                base[d] = tables.pack64(d, a);
                                corridors.noteWriteAny(x, d);
                                corridors.noteDataWrite(d);
                            },
                            @intFromEnum(tables.Kind.crz) => {
                                a = tables.crz19Cold(a, xv);
                                base[d] = tables.pack64(d, a);
                                corridors.noteWriteAny(x, d);
                                corridors.noteDataWrite(d);
                            },
                            else => return .{ .a = a, .c = c, .d = d, .steps = steps },
                        }
                        base[c] = tables.encrypt64(cell);
                        corridors.noteWriteExec(cell, c);
                    }
                    steps += 1;
                    c += 1;
                    d += 1;
                }
            }
        }

        noinline fn fastLoopGeneric(comptime LIMITED: bool, mem: *Space, init_r: Regs, limit: u64) Regs {
            var a = init_r.a;
            var c = init_r.c;
            var d = init_r.d;
            var steps = init_r.steps;

            if (comptime is_u32) {
                while (true) {
                    const cell = mem.get(c);
                    const k = tables.kindTag32(cell);
                    if (k == tables.TK_JMP) {
                        const p = mem.get(d);
                        if (p == 0) return .{ .a = a, .c = c, .d = d, .steps = steps };
                        const target = tables.rawValue32(p);
                        const t = mem.get(target);
                        if (!tables.isExec32(t) or (LIMITED and steps + 1 >= limit)) {
                            return .{ .a = a, .c = c, .d = d, .steps = steps };
                        }
                        c = target;
                        mem.set(c, tables.encrypt32(t));
                    } else if (k == tables.TK_NOP) {
                        mem.set(c, tables.encrypt32(cell));
                    } else {
                        const x = mem.get(d);
                        if (x == 0 or d == c) {
                            return .{ .a = a, .c = c, .d = d, .steps = steps };
                        }
                        const xv = tables.rawValue32(x);
                        switch (k) {
                            tables.TK_MOVD => d = xv,
                            tables.TK_ROT => {
                                a = tables.rot18(xv);
                                mem.set(d, tables.pack32(d, a));
                            },
                            tables.TK_CRZ => {
                                a = tables.crz19(a, xv);
                                mem.set(d, tables.pack32(d, a));
                            },
                            else => return .{ .a = a, .c = c, .d = d, .steps = steps },
                        }
                        mem.set(c, tables.encrypt32(cell));
                    }
                    steps += 1;
                    c += 1;
                    d += 1;
                }
            } else {
                while (true) {
                    const cell = mem.get(c);
                    const k = tables.kindRaw64(cell);
                    if (k == @intFromEnum(tables.Kind.jmp)) {
                        const p = mem.get(d);
                        const target: u32 = @truncate(p);
                        const t = mem.get(target);
                        if (p == 0 or t < tables.KIND_ONE64 or (LIMITED and steps + 1 >= limit)) {
                            return .{ .a = a, .c = c, .d = d, .steps = steps };
                        }
                        c = target;
                        mem.set(c, tables.encrypt64(t));
                    } else if (k == @intFromEnum(tables.Kind.nop)) {
                        mem.set(c, tables.encrypt64(cell));
                    } else {
                        const x = mem.get(d);
                        if (x == 0 or d == c) {
                            return .{ .a = a, .c = c, .d = d, .steps = steps };
                        }
                        const xv: u32 = @truncate(x);
                        switch (k) {
                            @intFromEnum(tables.Kind.movd) => d = xv,
                            @intFromEnum(tables.Kind.rot) => {
                                a = tables.rot18(xv);
                                mem.set(d, tables.pack64(d, a));
                            },
                            @intFromEnum(tables.Kind.crz) => {
                                a = tables.crz19(a, xv);
                                mem.set(d, tables.pack64(d, a));
                            },
                            else => return .{ .a = a, .c = c, .d = d, .steps = steps },
                        }
                        mem.set(c, tables.encrypt64(cell));
                    }
                    steps += 1;
                    c += 1;
                    d += 1;
                }
            }
        }
    };
}

pub const NativeMachine64 = Machine(u64, mem_mod.FlatSpace(u64));
pub const PagedMachine64 = Machine(u64, mem_mod.PagedSpace(u64));
pub const NativeMachine32 = Machine(u32, mem_mod.FlatSpace(u32));
pub const PagedMachine32 = Machine(u32, mem_mod.PagedSpace(u32));
