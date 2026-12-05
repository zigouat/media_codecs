const std = @import("std");
const helpers = @import("helpers.zig");
const CompressedFrame = @import("compressed_frame.zig");
const Macroblock = @import("vp8.zig").Macroblock;
const Limits = CompressedFrame.LoopFilterLimits;
const FeatureData = CompressedFrame.Header.SegmentationUpdate.FeatureData;

const VecU8 = @Vector(16, u8);

pub fn filterRow(
    planes: *[3][]u8,
    frame: *const CompressedFrame,
    bases: []const Macroblock.Base,
    lf_levels: *const [4][4][4]u7,
    row: u32,
    stride: u32,
) void {
    switch (frame.header.filter_type) {
        .simple => runSimpleFilter(planes[0], frame, bases, lf_levels, row, stride),
        .normal => runNormalFilter(planes, frame, bases, lf_levels, row, stride),
    }
}

fn runSimpleFilter(
    plane: []u8,
    frame: *const CompressedFrame,
    bases: []const Macroblock.Base,
    lf_levels: *const [4][4][4]u7,
    r: u32,
    stride: u32,
) void {
    const mb_cols = frame.mbCols();

    for (0..mb_cols) |c| {
        const base = bases[r * mb_cols + c];
        const x_mb = c * 16;
        const y_mb = r * 16;

        const lf_level = base.loopFilterLevel(lf_levels);
        if (lf_level == 0) continue;

        const limits = frame.loopFilterLimits(lf_level);
        const filter_inner_edges = base.filterInnerEdges();
        const mb_offset = y_mb * stride + x_mb;

        switch (c != 0) {
            inline else => |has_left_edge| {
                simpleEdgeVertical(
                    plane,
                    mb_offset,
                    stride,
                    has_left_edge,
                    filter_inner_edges,
                    limits,
                );
            },
        }

        if (r != 0) simpleEdgeHorizontal(plane, mb_offset, stride, limits.mbedge_limit);

        if (filter_inner_edges) for ([_]usize{ 4, 8, 12 }) |y| {
            simpleEdgeHorizontal(plane, mb_offset + y * stride, stride, limits.sub_bedge_limit);
        };
    }
}

fn runNormalFilter(
    planes: *[3][]u8,
    frame: *const CompressedFrame,
    bases: []const Macroblock.Base,
    lf_levels: *const [4][4][4]u7,
    r: u32,
    stride: u32,
) void {
    const mb_cols = frame.mbCols();
    const uv_stride: u32 = stride / 2;

    for (0..mb_cols) |c| {
        const base = bases[r * mb_cols + c];
        const x_mb = c * 16;
        const y_mb = r * 16;

        const lf_level = base.loopFilterLevel(lf_levels);
        if (lf_level == 0) continue;

        const limits = frame.loopFilterLimits(lf_level);
        const filter_inner_edges = base.filterInnerEdges();
        const mb_offset = y_mb * stride + x_mb;
        const uv_offset = (r * 8 * uv_stride) + (c * 8);

        switch (c != 0) {
            inline else => |has_left_edge| {
                normalVerticalEdge(
                    planes[0],
                    mb_offset,
                    stride,
                    limits,
                    has_left_edge,
                    filter_inner_edges,
                );

                normalVerticalEdgeUV(
                    planes[1..3],
                    uv_offset,
                    uv_stride,
                    limits,
                    has_left_edge,
                    filter_inner_edges,
                );
            },
        }

        if (r != 0) {
            normalHorizontalEdge(16, planes[0], mb_offset, stride, limits);
            normalHorizontalEdge(8, planes[1], uv_offset, uv_stride, limits);
            normalHorizontalEdge(8, planes[2], uv_offset, uv_stride, limits);
        }

        if (filter_inner_edges) {
            for ([_]usize{ 4, 8, 12 }) |y| {
                normalSubBlockHorizontalEdge(16, planes[0], mb_offset + y * stride, stride, limits);
            }

            const uv_inner = uv_offset + 4 * uv_stride;
            normalSubBlockHorizontalEdge(8, planes[1], uv_inner, uv_stride, limits);
            normalSubBlockHorizontalEdge(8, planes[2], uv_inner, uv_stride, limits);
        }
    }
}

// The vertical edge filter is applied to the macroblock edge and the three subblock edges of the Y plane.
// Each edge process 16 rows of 8 pixels (4 to the left of the edge, 4 to the right)
fn normalVerticalEdge(
    plane: []u8,
    offset: usize,
    stride: usize,
    limits: Limits,
    comptime has_left_edge: bool,
    filter_inner_edges: bool,
) void {
    if (!has_left_edge and !filter_inner_edges) return;

    // The macroblock edge reads and writes columns -4..3.
    var edge: [8]VecU8 = undefined;
    if (has_left_edge) {
        edge = helpers.loadTransposed16x8(plane, offset - 4, plane, offset - 4 + 8 * stride, stride);
        filterMB(16, &edge, limits.interior_limit, limits.mbedge_limit, limits.hev_thresh);
    }

    if (!filter_inner_edges) {
        helpers.storeTransposed16x8(plane, offset - 4, plane, offset - 4 + 8 * stride, stride, edge);
        return;
    }

    // The subblock edges read columns 0..15 after the macroblock edge. Everything is
    // loaded before anything is stored, so no store is reloaded.
    var rows: [16]VecU8 = undefined;
    for (0..16) |i| rows[i] = plane[offset + i * stride ..][0..16].*;
    var columns = helpers.transpose(16, u8, rows);
    if (has_left_edge) columns[0..4].* = edge[4..8].*;

    inline for ([_]usize{ 4, 8, 12 }) |x| {
        filterSubBlock(16, columns[x - 4 ..][0..8], limits.interior_limit, limits.sub_bedge_limit, limits.hev_thresh);
    }

    // Columns 0..3 of the edge are stored again by the block rows below.
    if (has_left_edge) helpers.storeTransposed16x8(plane, offset - 4, plane, offset - 4 + 8 * stride, stride, edge);
    rows = helpers.transpose(16, u8, columns);
    for (0..16) |i| plane[offset + i * stride ..][0..16].* = rows[i];
}

fn normalVerticalEdgeUV(
    planes: [][]u8,
    offset: usize,
    stride: usize,
    limits: Limits,
    comptime has_left_edge: bool,
    filter_inner_edges: bool,
) void {
    if (!has_left_edge and !filter_inner_edges) return;

    // Lanes 0..7 are U rows and lanes 8..15 V rows.
    if (has_left_edge and filter_inner_edges) {
        // Columns -8..7 hold the macroblock edge (-4..3) and the subblock edge (0..7).
        var rows: [16]VecU8 = undefined;
        for (0..8) |i| {
            rows[i] = planes[0][offset + i * stride - 8 ..][0..16].*;
            rows[i + 8] = planes[1][offset + i * stride - 8 ..][0..16].*;
        }
        var columns = helpers.transpose(16, u8, rows);
        filterMB(16, columns[4..12], limits.interior_limit, limits.mbedge_limit, limits.hev_thresh);
        filterSubBlock(16, columns[8..16], limits.interior_limit, limits.sub_bedge_limit, limits.hev_thresh);
        rows = helpers.transpose(16, u8, columns);
        for (0..8) |i| {
            planes[0][offset + i * stride - 8 ..][0..16].* = rows[i];
            planes[1][offset + i * stride - 8 ..][0..16].* = rows[i + 8];
        }
        return;
    }

    // One edge: the macroblock edge on columns -4..3, or the subblock edge on 0..7.
    const first = if (has_left_edge) offset - 4 else offset;
    var columns = helpers.loadTransposed16x8(planes[0], first, planes[1], first, stride);
    if (has_left_edge) {
        filterMB(16, &columns, limits.interior_limit, limits.mbedge_limit, limits.hev_thresh);
    } else {
        filterSubBlock(16, &columns, limits.interior_limit, limits.sub_bedge_limit, limits.hev_thresh);
    }
    helpers.storeTransposed16x8(planes[0], first, planes[1], first, stride, columns);
}

inline fn normalHorizontalEdge(
    comptime len: u8,
    plane: []u8,
    offset: usize,
    stride: usize,
    limits: Limits,
) void {
    const top = offset - 4 * stride;
    var rows: [8]VecN(len) = undefined;
    for (&rows, 0..) |*row, k| row.* = plane[top + k * stride ..][0..len].*;

    filterMB(len, &rows, limits.interior_limit, limits.mbedge_limit, limits.hev_thresh);

    for (rows[1..7], 1..) |row, k| plane[top + k * stride ..][0..len].* = row;
}

fn normalSubBlockHorizontalEdge(
    comptime len: u8,
    plane: []u8,
    offset: usize,
    stride: usize,
    limits: Limits,
) void {
    const top = offset - 4 * stride;
    var rows: [8]VecN(len) = undefined;
    for (&rows, 0..) |*row, k| row.* = plane[top + k * stride ..][0..len].*;

    filterSubBlock(len, &rows, limits.interior_limit, limits.sub_bedge_limit, limits.hev_thresh);

    for (rows[2..6], 2..) |row, k| plane[top + k * stride ..][0..len].* = row;
}

fn simpleEdgeVertical(
    plane: []u8,
    mb_offset: usize,
    stride: u32,
    comptime has_left_edge: bool,
    filter_inner_edges: bool,
    limits: Limits,
) void {
    // Column x of the macroblock ends up in transposed[x + first_column].
    const first_column = if (has_left_edge) 2 else 0;
    const start = mb_offset - first_column;

    var pixels: [16]VecU8 = undefined;
    for (0..16) |i| pixels[i] = plane[start + i * stride ..][0..16].*;

    var transposed = helpers.transpose(16, u8, pixels);
    if (has_left_edge) simpleSegment(transposed[0..4], limits.mbedge_limit);
    if (filter_inner_edges) inline for ([_]usize{ 4, 8, 12 }) |x| {
        simpleSegment(transposed[x - 2 + first_column ..][0..4], limits.sub_bedge_limit);
    };
    pixels = helpers.transpose(16, u8, transposed);

    for (0..16) |i| plane[start + i * stride ..][0..16].* = pixels[i];
}

fn simpleEdgeHorizontal(plane: []u8, mb_offset: usize, stride: u32, limit: u8) void {
    var pixels: [4]VecU8 = undefined;
    const offset = mb_offset - 2 * stride;
    for (0..4) |i| pixels[i] = plane[offset + i * stride ..][0..16].*;
    simpleSegment(&pixels, limit);
    plane[offset + stride ..][0..16].* = pixels[1];
    plane[offset + 2 * stride ..][0..16].* = pixels[2];
}

fn simpleSegment(pixels: *[4]VecU8, edge_limit: u8) void {
    const abs1 = absDiff(pixels[1], pixels[2]);
    const abs2 = absDiff(pixels[0], pixels[3]);

    const edge_diff = abs1 +| abs1 +| (abs2 >> @splat(1));
    const mask = edge_diff <= @as(VecU8, @splat(edge_limit));

    var updated = pixels.*;
    _ = commonAdjust(16, &updated, @splat(true));
    pixels[1] = @select(u8, mask, updated[1], pixels[1]);
    pixels[2] = @select(u8, mask, updated[2], pixels[2]);
}

fn filterMB(comptime len: u8, pixels: *[8]VecN(len), int_limit: u8, edge_limit: u8, hev_thresh: u8) void {
    const VecI8 = @Vector(len, i8);
    const VecI16 = @Vector(len, i16);
    const xor_shift: VecN(len) = @splat(0x80);
    const zero: VecI8 = @splat(0);
    const three: VecI8 = @splat(3);
    const four: VecI8 = @splat(4);
    const round: VecI16 = @splat(63);

    const mask = filterYes(len, pixels, int_limit, edge_limit);
    const hv = hev(len, pixels[2..6], hev_thresh);

    // p2, p1, p0, q0, q1, q2 as signed values.
    var s: [6]VecI8 = undefined;
    for (&s, pixels[1..7]) |*value, pixel| value.* = @bitCast(pixel ^ xor_shift);

    // w = c(c(p1 - q1) + 3 * (q0 - p0)). Adding the same step with saturation clamps
    // like the single c() at the end, and a saturated step only matters once it does.
    const diff = s[3] -| s[2];
    var w = s[1] -| s[4];
    inline for (0..3) |_| w +|= diff;
    w = @select(i8, mask, w, zero);

    // High edge variance: only p0 and q0 move, as in common_adjust. In other lanes
    // w_hev is 0, so (0 + 4) >> 3 and (0 + 3) >> 3 leave them unchanged.
    const w_hev = @select(i8, hv, w, zero);
    s[3] -|= (w_hev +| four) >> @splat(3);
    s[2] +|= (w_hev +| three) >> @splat(3);

    // Otherwise p2..q2 move by 27, 18 and 9 times w / 128. In hev lanes w_wide is 0
    // and 63 >> 7 is 0.
    const w_wide: VecI16 = @select(i8, hv, zero, w);
    inline for ([_]i16{ 27, 18, 9 }, 0..) |weight, k| {
        const scale: VecI16 = @splat(weight);
        const a: VecI8 = @intCast((w_wide * scale + round) >> @splat(7));
        s[3 + k] -|= a;
        s[2 - k] +|= a;
    }

    for (pixels[1..7], s) |*pixel, value| pixel.* = @as(VecN(len), @bitCast(value)) ^ xor_shift;
}

fn filterSubBlock(comptime len: u8, pixels: *[8]VecN(len), int_limit: u8, edge_limit: u8, hev_thresh: u8) void {
    const xor_shift: VecN(len) = @splat(0x80);
    const one: @Vector(len, i8) = @splat(1);

    var new_pixels: [4]VecN(len) = pixels[2..6].*;
    const p1: @Vector(len, i8) = @bitCast(new_pixels[0] ^ xor_shift);
    const q1: @Vector(len, i8) = @bitCast(new_pixels[3] ^ xor_shift);

    const mask = filterYes(len, pixels, int_limit, edge_limit);

    const hv = hev(len, pixels[2..6], hev_thresh);
    const a = (commonAdjust(len, &new_pixels, hv) + one) >> @splat(1);
    new_pixels[0] = @select(u8, hv, new_pixels[0], @as(VecN(len), @bitCast(p1 +| a)) ^ xor_shift);
    new_pixels[3] = @select(u8, hv, new_pixels[3], @as(VecN(len), @bitCast(q1 -| a)) ^ xor_shift);

    for (pixels[2..6], new_pixels) |*pixel, new_pixel| {
        pixel.* = @select(u8, mask, new_pixel, pixel.*);
    }
}

fn commonAdjust(comptime len: u8, pixels: *[4]VecN(len), use_outer_taps: @Vector(len, bool)) @Vector(len, i8) {
    const xor_shift: VecN(len) = @splat(0x80);
    const three: @Vector(len, i8) = @splat(3);
    const four: @Vector(len, i8) = @splat(4);

    var s: [4]@Vector(len, i8) = undefined;
    for (0..4) |i| s[i] = @bitCast(pixels[i] ^ xor_shift);

    var sum = @select(i8, use_outer_taps, s[0] -| s[3], @as(@Vector(len, i8), @splat(0)));
    const diff = s[2] -| s[1];
    sum +|= diff;
    sum +|= diff;
    sum +|= diff;

    const b: @Vector(len, i8) = (sum +| three) >> @splat(3);
    const a: @Vector(len, i8) = (sum +| four) >> @splat(3);

    pixels[2] = @as(VecN(len), @bitCast(s[2] -| a)) ^ xor_shift;
    pixels[1] = @as(VecN(len), @bitCast(s[1] +| b)) ^ xor_shift;

    return a;
}

fn filterYes(comptime len: u8, pixels: *const [8]VecN(len), int_limit: u8, edge_limit: u8) @Vector(len, bool) {
    const edge: VecN(len) = @splat(edge_limit);
    const interior: VecN(len) = @splat(int_limit);

    const abs_p0q0 = absDiff(pixels[3], pixels[4]);
    const abs_p1q1 = absDiff(pixels[2], pixels[5]);
    const sum = (abs_p0q0 +| abs_p0q0) +| (abs_p1q1 >> @splat(1));

    var max: VecN(len) = @splat(0);
    inline for ([_]u8{ 0, 1, 2, 4, 5, 6 }) |i| max = @max(max, absDiff(pixels[i], pixels[i + 1]));
    return (sum <= edge) & (max <= interior);
}

fn hev(comptime len: u8, pixels: *const [4]VecN(len), threshold: u8) @Vector(len, bool) {
    const thresh: VecN(len) = @splat(threshold);
    return @max(absDiff(pixels[0], pixels[1]), absDiff(pixels[2], pixels[3])) > thresh;
}

fn VecN(comptime len: u8) type {
    return @Vector(len, u8);
}

inline fn absDiff(a: anytype, b: @TypeOf(a)) @TypeOf(a) {
    return @max(a, b) - @min(a, b);
}

const testing = std.testing;

const simple_edge_limit = 100;

// Rows are p1, p0, q0, q1; each column is one segment.
const simple_edge_input = [4][16]u8{
    .{ 100, 0, 128, 110, 100, 100, 0, 245, 192, 63, 150, 255, 0, 100, 100, 100 },
    .{ 100, 0, 128, 110, 100, 100, 0, 245, 128, 130, 100, 250, 5, 100, 100, 102 },
    .{ 110, 200, 128, 100, 140, 140, 10, 255, 130, 128, 120, 255, 0, 101, 102, 100 },
    .{ 110, 200, 128, 100, 140, 142, 10, 255, 64, 192, 30, 100, 155, 100, 100, 100 },
};

// Lanes:
//  0 small step          1 large edge (skipped)   2 flat              3 falling step
//  4 mask == limit       5 mask == limit + 1      6 dark step         7 bright step
//  8 p1 - q1 saturates   9 p1 - q1 saturates (-)  10 filter clamps    11 p0 saturates at 255
//  12 p0 saturates at 0  13 rounds to no change   14 rounds up        15 rounds down
const simple_edge_expected = [4][16]u8{
    simple_edge_input[0],
    .{ 102, 0, 128, 107, 110, 100, 2, 247, 143, 114, 115, 255, 0, 100, 101, 101 },
    .{ 107, 200, 128, 102, 130, 140, 7, 252, 115, 144, 105, 240, 16, 101, 101, 101 },
    simple_edge_input[3],
};

const normal_int_limit = 30;
const normal_edge_limit = 180;
const normal_hev_thresh = 4;

// Rows are p3, p2, p1, p0, q0, q1, q2, q3; each column is one segment.
const normal_edge_input = [8][16]u8{
    .{ 100, 90, 0, 40, 80, 50, 100, 100, 100, 100, 230, 0, 60, 110, 100, 100 },
    .{ 100, 90, 0, 80, 80, 50, 100, 100, 100, 100, 235, 0, 60, 110, 100, 100 },
    .{ 100, 90, 0, 80, 80, 50, 100, 100, 100, 100, 240, 2, 60, 110, 60, 100 },
    .{ 100, 100, 0, 80, 80, 50, 100, 100, 104, 105, 245, 4, 60, 110, 60, 100 },
    .{ 110, 110, 80, 90, 90, 50, 170, 170, 112, 112, 255, 12, 132, 100, 62, 101 },
    .{ 110, 110, 80, 90, 90, 50, 180, 182, 116, 117, 255, 12, 132, 100, 62, 101 },
    .{ 110, 110, 80, 90, 90, 50, 180, 182, 116, 117, 255, 12, 132, 100, 62, 101 },
    .{ 110, 110, 80, 90, 130, 50, 180, 182, 116, 117, 255, 12, 132, 100, 62, 101 },
};

// Lanes:
//  0 small step             1 high edge variance      2 edge above limit      3 |p3 - p2| above interior limit
//  4 |q3 - q2| above limit  5 flat                    6 edge == limit (hev)   7 edge == limit + 1
//  8 hev == threshold       9 hev == threshold + 1    10 bright, saturates    11 dark step
//  12 w clamps (MB)         13 falling step           14 |p2 - p1| above      15 rounds to no change
const normal_mb_expected = [8][16]u8{
    normal_edge_input[0],
    .{ 101, 90, 0, 80, 80, 50, 100, 100, 101, 100, 235, 1, 69, 109, 100, 100 },
    .{ 103, 90, 0, 80, 80, 50, 100, 100, 101, 100, 240, 4, 78, 107, 60, 100 },
    .{ 104, 101, 0, 80, 80, 50, 115, 100, 106, 105, 247, 7, 87, 106, 60, 100 },
    .{ 106, 109, 80, 90, 90, 50, 155, 170, 110, 111, 253, 9, 105, 104, 62, 101 },
    .{ 107, 110, 80, 90, 90, 50, 180, 182, 115, 117, 255, 10, 114, 103, 62, 101 },
    .{ 109, 110, 80, 90, 90, 50, 180, 182, 115, 117, 255, 11, 123, 101, 62, 101 },
    normal_edge_input[7],
};

const normal_subblock_expected = [8][16]u8{
    normal_edge_input[0],
    normal_edge_input[1],
    .{ 102, 90, 0, 80, 80, 50, 100, 100, 102, 100, 240, 4, 68, 108, 60, 100 },
    .{ 104, 101, 0, 80, 80, 50, 115, 100, 107, 105, 247, 7, 75, 106, 60, 100 },
    .{ 106, 109, 80, 90, 90, 50, 155, 170, 109, 111, 253, 9, 117, 104, 62, 101 },
    .{ 108, 110, 80, 90, 90, 50, 180, 182, 114, 117, 255, 10, 124, 102, 62, 101 },
    normal_edge_input[6],
    normal_edge_input[7],
};

test "subblock filter on 16 lanes" {
    var pixels: [8]VecU8 = @bitCast(normal_edge_input);
    filterSubBlock(16, &pixels, normal_int_limit, normal_edge_limit, normal_hev_thresh);

    for (normal_subblock_expected, pixels) |expected, actual| try testing.expectEqual(@as(VecU8, expected), actual);
}

test "macroblock filter on 16 lanes" {
    var pixels: [8]VecU8 = @bitCast(normal_edge_input);
    filterMB(16, &pixels, normal_int_limit, normal_edge_limit, normal_hev_thresh);

    for (normal_mb_expected, pixels) |expected, actual| try testing.expectEqual(@as(VecU8, expected), actual);
}

test "simple segment simd filters 16 segments" {
    var pixels: [4]VecU8 = @bitCast(simple_edge_input);
    simpleSegment(&pixels, simple_edge_limit);

    for (simple_edge_expected, pixels) |expected, actual| try testing.expectEqual(@as(VecU8, expected), actual);
}
