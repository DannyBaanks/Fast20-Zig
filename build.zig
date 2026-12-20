const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const exe_mod = b.createModule(.{
        .root_source_file = b.path("src/main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .omit_frame_pointer = true,
    });

    const exe = b.addExecutable(.{
        .name = "fast20-zig",
        .root_module = exe_mod,
    });
    b.installArtifact(exe);

    const prof_mod = b.createModule(.{
        .root_source_file = b.path("src/profile.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    const prof_exe = b.addExecutable(.{
        .name = "fast20-profile",
        .root_module = prof_mod,
    });
    b.installArtifact(prof_exe);

    const run_cmd = b.addRunArtifact(exe);
    run_cmd.step.dependOn(b.getInstallStep());
    if (b.args) |args| {
        run_cmd.addArgs(args);
    }

    const run_step = b.step("run", "Run fast20-zig");
    run_step.dependOn(&run_cmd.step);

    const test_mod = b.createModule(.{
        .root_source_file = b.path("src/tests.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    const unit_tests = b.addTest(.{
        .root_module = test_mod,
        .use_llvm = true,
    });
    const run_tests = b.addRunArtifact(unit_tests);
    const test_step = b.step("test", "Run fast20-zig unit and exhaustive tests");
    test_step.dependOn(&run_tests.step);
}
