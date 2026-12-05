const std = @import("std");

const Frame = @This();

pub const padding = 32;

buffer: []u8,
width: u16,
height: u16,
ref_count: u8,

pub const empty: Frame = .{
    .buffer = &.{},
    .width = 0,
    .height = 0,
    .ref_count = 0,
};

pub const View = struct {
    planes: [3][]const u8,
    strides: [3]u32,
    width: u32,
    height: u32,
};

pub fn ensureSize(frame: *Frame, allocator: std.mem.Allocator, width: u32, height: u32) !void {
    std.debug.assert(frame.ref_count == 0);
    const aligned_width = std.mem.alignForward(u32, width, 16);
    const aligned_height = std.mem.alignForward(u32, height, 16);
    if (frame.width == aligned_width and frame.height == aligned_height) return;

    frame.deinit(allocator);
    const luma_size = (aligned_width + padding * 2) * (aligned_height + padding * 2);
    frame.buffer = try allocator.alloc(u8, luma_size * 3 / 2);
    frame.width = @intCast(aligned_width);
    frame.height = @intCast(aligned_height);
}

pub fn deinit(frame: *Frame, allocator: std.mem.Allocator) void {
    allocator.free(frame.buffer);
    frame.* = .empty;
}

pub fn ref(frame: *Frame) void {
    frame.ref_count += 1;
}

pub fn unref(frame: *Frame) void {
    std.debug.assert(frame.ref_count > 0);
    frame.ref_count -= 1;
}

pub fn isFree(frame: *const Frame) bool {
    return frame.ref_count == 0;
}

pub fn stride(frame: *const Frame) u32 {
    return frame.width + padding * 2;
}

pub fn planes(frame: *const Frame) [3][]u8 {
    const luma_size = frame.stride() * (frame.height + padding * 2);
    const chroma_size = luma_size / 4;
    return .{
        frame.buffer[0..luma_size],
        frame.buffer[luma_size..][0..chroma_size],
        frame.buffer[luma_size + chroma_size ..][0..chroma_size],
    };
}

pub fn visiblePlanes(frame: *const Frame) [3][]u8 {
    const y_offset = padding * frame.stride() + padding;
    const uv_offset = padding * frame.stride() / 4 + padding / 2;
    const all = frame.planes();
    return .{
        all[0][y_offset..],
        all[1][uv_offset..],
        all[2][uv_offset..],
    };
}

pub fn view(frame: *const Frame, display_width: u32, display_height: u32) View {
    std.debug.assert(display_width <= frame.width and display_height <= frame.height);
    const visible = frame.visiblePlanes();
    const luma_stride = frame.stride();
    return .{
        .planes = .{ visible[0], visible[1], visible[2] },
        .strides = .{ luma_stride, luma_stride / 2, luma_stride / 2 },
        .width = display_width,
        .height = display_height,
    };
}

pub fn padLeftRight(frame: *Frame, start_row: u16, end_row: u16) void {
    const s = frame.stride();
    const p = frame.planes();

    const offset = (start_row + padding) * s;
    fillLeftRight(p[0], end_row - start_row, offset, s, padding);
    fillLeftRight(p[1], (end_row - start_row) / 2, offset / 4, s / 2, padding / 2);
    fillLeftRight(p[2], (end_row - start_row) / 2, offset / 4, s / 2, padding / 2);
}

pub fn padTopBottom(frame: *Frame) void {
    const s = frame.stride();
    const p = frame.planes();

    fillTopBottom(p[0], frame.height, s, padding);
    fillTopBottom(p[1], frame.height / 2, s / 2, padding / 2);
    fillTopBottom(p[2], frame.height / 2, s / 2, padding / 2);
}

fn fillLeftRight(plane: []u8, height: u16, offset: usize, s: u32, comptime pad_size: u8) void {
    var off = offset;
    for (0..height) |_| {
        plane[off..][0..pad_size].* = @splat(plane[off + pad_size]);
        plane[off + s - pad_size ..][0..pad_size].* = @splat(plane[off + s - pad_size - 1]);
        off += s;
    }
}

fn fillTopBottom(plane: []u8, height: u16, s: u32, comptime pad_size: u8) void {
    const top_row = plane[pad_size * s ..][0..s];
    const bottom_row = plane[(pad_size + height - 1) * s ..][0..s];

    var top_offset: usize = 0;
    var bottom_offset: usize = (pad_size + height) * s;
    for (0..pad_size) |_| {
        @memcpy(plane[top_offset..][0..s], top_row);
        @memcpy(plane[bottom_offset..][0..s], bottom_row);

        top_offset += s;
        bottom_offset += s;
    }
}

const testing = std.testing;

test "ensureSize reuses the buffer when the size matches" {
    var frame: Frame = .empty;
    defer frame.deinit(testing.allocator);

    try frame.ensureSize(testing.allocator, 33, 17);
    try testing.expectEqual(48, frame.width);
    try testing.expectEqual(32, frame.height);
    const ptr = frame.buffer.ptr;

    try frame.ensureSize(testing.allocator, 40, 20);
    try testing.expectEqual(ptr, frame.buffer.ptr);

    try frame.ensureSize(testing.allocator, 176, 144);
    try testing.expectEqual((176 + 64) * (144 + 64) * 3 / 2, frame.buffer.len);
}

test "ref counting and plane layout" {
    var frame: Frame = .empty;
    defer frame.deinit(testing.allocator);
    try frame.ensureSize(testing.allocator, 176, 144);

    frame.ref();
    frame.ref();
    try testing.expect(!frame.isFree());
    frame.unref();
    frame.unref();
    try testing.expect(frame.isFree());

    const all = frame.planes();
    try testing.expectEqual(frame.buffer.len, all[0].len + all[1].len + all[2].len);

    const visible = frame.visiblePlanes();
    try testing.expectEqual(frame.buffer.ptr + padding * frame.stride() + padding, visible[0].ptr);
    try testing.expectEqual(all[1].ptr + padding / 2 * frame.stride() / 2 + padding / 2, visible[1].ptr);
}

test "view exposes visible pixels without taking a reference" {
    var frame: Frame = .empty;
    defer frame.deinit(testing.allocator);
    try frame.ensureSize(testing.allocator, 33, 17);
    frame.ref();

    const v = frame.view(33, 17);
    try testing.expectEqual(1, frame.ref_count);
    try testing.expectEqual(33, v.width);
    try testing.expectEqual(17, v.height);
    try testing.expectEqual(.{ frame.stride(), frame.stride() / 2, frame.stride() / 2 }, v.strides);

    const chroma_width = @divCeil(v.width, 2);
    const chroma_height = @divCeil(v.height, 2);
    try testing.expect(v.planes[1].len >= (chroma_height - 1) * v.strides[1] + chroma_width);
    try testing.expect(v.planes[0].len >= (v.height - 1) * v.strides[0] + v.width);
}
