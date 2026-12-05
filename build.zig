const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const mod = b.addModule("media_codecs", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
    });
    _ = mod;

    const ivf = if (b.lazyDependency("media_formats", .{
        .target = target,
        .optimize = optimize,
    })) |dep| dep.module("ivf") else null;

    const mod_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/root.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    if (ivf) |m| mod_tests.root_module.addImport("ivf", m);
    const run_mod_tests = b.addRunArtifact(mod_tests);
    const test_step = b.step("test", "Run tests");
    test_step.dependOn(&run_mod_tests.step);
}
