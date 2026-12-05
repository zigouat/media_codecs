const std = @import("std");
const tables = @import("tables.zig");
const bool_codec = @import("bool_codec.zig");
const CompressedFrame = @import("compressed_frame.zig");
const helpers = @import("helpers.zig");
const prediction = @import("prediction.zig");

const PartitionDecoder = @This();
const Macroblock = @import("vp8.zig").Macroblock;
const Frame = @import("frame.zig");

const min_pix_value: @Vector(4, i16) = @splat(0);
const max_pix_value: @Vector(4, i16) = @splat(255);

const BlockType = enum(u8) {
    y,
    y2,
    u,
    v,

    fn index(bt: BlockType, has_y2: bool) u8 {
        return switch (bt) {
            .y2 => 1,
            .u, .v => 2,
            .y => if (has_y2) 0 else 3,
        };
    }
};

bool_dec: bool_codec.Decoder,
/// Quantization factors
/// Entries (DC followed by AC): 0-1 Y, 2-3 Y2, 4-5 UV.
factors: *const [4][6]u16,
coeff: *const [4][8][3][11]u8,
// Entries 0-3 luma, 4-5 U, 6-7 V, 8 Y2.
above: *[1024][9]bool,
left: [9]bool,

const above_bit = [24]u3{ 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 4, 5, 6, 7, 6, 7 };
const left_bit = [24]u3{ 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7 };

pub fn init(data: []const u8, factors: *const [4][6]u16, coeff: *const [4][8][3][11]u8, above: *[1024][9]bool) PartitionDecoder {
    return .{
        .bool_dec = .init(data),
        .factors = factors,
        .coeff = coeff,
        .above = above,
        .left = @splat(false),
    };
}

pub fn decodeMacroblock(
    pd: *PartitionDecoder,
    frame: *Frame,
    ref_frame: ?*const Frame,
    slice: Macroblock.List.Slice,
    index: usize,
    mb_cols: u32,
    version: u3,
) void {
    const base = slice.items(.base)[index];
    if (base.isInter()) {
        decodeInterMacroblock(pd, frame, ref_frame.?, slice, index, mb_cols, version);
    } else {
        decodeIntraMacroblock(pd, frame, slice, index, mb_cols);
    }
}

pub fn decodeIntraMacroblock(pd: *PartitionDecoder, frame: *Frame, slice: Macroblock.List.Slice, index: usize, mb_cols: u32) void {
    const row: u32 = @intCast(index / mb_cols);
    const col: u32 = @intCast(index % mb_cols);
    const stride = frame.stride();
    const planes = frame.visiblePlanes();

    const base = &slice.items(.base)[index];
    const intra = &slice.items(.intra)[index];

    const has_y2 = base.hasY2();
    const factors = &pd.factors[base.segment_id];

    const skip = base.skip;
    const y2 = decodeY2(pd, base, col, skip, has_y2, factors);

    const y_plane = planes[0];
    const y_mb = row * 16;
    const x_mb = col * 16;

    switch (base.luma_mode) {
        .b => {
            const offset = @as(usize, y_mb) * stride + x_mb;
            const above_right: [4]u8 = if (row == 0)
                @splat(127)
            else if (col == mb_cols - 1)
                @splat(y_plane[offset - stride + 15])
            else
                y_plane[offset - stride + 16 ..][0..4].*;

            for (intra.sub_modes, 0..) |mode, blk| {
                const y_blk: u32 = @intCast(y_mb + blk / 4 * 4);
                const x_blk: u32 = @intCast(x_mb + (blk % 4) * 4);
                var sub_offset = @as(usize, y_blk) * stride + x_blk;

                var corner: u8 = 127;
                var above_px: [8]u8 = @splat(127);
                if (y_blk != 0) {
                    const above_offset = sub_offset - stride;
                    corner = if (x_blk != 0) y_plane[above_offset - 1] else 129;
                    above_px[0..4].* = y_plane[above_offset..][0..4].*;
                    above_px[4..8].* = if (blk % 4 == 3) above_right else y_plane[above_offset + 4 ..][0..4].*;
                }

                var left_px: [4]u8 = @splat(129);
                var subblock: [4]*[4]u8 = undefined;
                for (0..4) |r| {
                    subblock[r] = y_plane[sub_offset..][0..4];
                    if (x_blk != 0) left_px[r] = y_plane[sub_offset - 1];
                    sub_offset += stride;
                }

                // Built here from the loads, so the predictor gets one vector instead of rebuilding it.
                const edge: @Vector(16, u8) = [_]u8{ left_px[3], left_px[3], left_px[2], left_px[1], left_px[0], corner } ++
                    above_px ++ [_]u8{ above_px[7], above_px[7] };
                prediction.predictIntraSubblock(mode, subblock, edge);
                if (!skip) pd.addResidual(base, blk, 0, 0, &pd.coeff[BlockType.index(.y, false)], factors[0..2].*, y_plane, stride, x_blk, y_blk);
            }
        },
        else => |mode| {
            prediction.predictBlock(
                16,
                @fromBackingInt(@intCast(@backingInt(mode))),
                y_plane,
                stride,
                row,
                col,
            );

            if (!skip) for (0..16) |blk| {
                const x: u32 = @intCast(x_mb + (blk % 4) * 4);
                const y: u32 = @intCast(y_mb + (blk / 4) * 4);
                pd.addResidual(
                    base,
                    blk,
                    1,
                    y2[blk],
                    &pd.coeff[BlockType.index(.y, true)],
                    factors[0..2].*,
                    y_plane,
                    stride,
                    x,
                    y,
                );
            };
        },
    }

    const uv_stride = stride / 2;
    prediction.predictBlock(8, intra.chroma_mode, planes[1], uv_stride, row, col);
    prediction.predictBlock(8, intra.chroma_mode, planes[2], uv_stride, row, col);

    if (!skip) for (16..24) |blk| {
        const x: u32 = @intCast(col * 8 + (blk % 2) * 4);
        const y: u32 = @intCast(row * 8 + (blk % 4 / 2) * 4);
        pd.addResidual(
            base,
            blk,
            0,
            0,
            &pd.coeff[BlockType.index(.u, has_y2)],
            factors[4..6].*,
            planes[1 + (blk - 16) / 4],
            uv_stride,
            x,
            y,
        );
    };
}

pub fn decodeInterMacroblock(
    pd: *PartitionDecoder,
    frame: *Frame,
    reference_frame: *const Frame,
    slice: Macroblock.List.Slice,
    index: usize,
    mb_cols: u32,
    version: u3,
) void {
    const row: u32 = @intCast(index / mb_cols);
    const col: u32 = @intCast(index % mb_cols);
    const stride = frame.stride();
    const planes = frame.visiblePlanes();
    const ref_planes = reference_frame.planes();

    const base = &slice.items(.base)[index];
    const inter = &slice.items(.inter)[index];

    const has_y2 = base.hasY2();
    const factors = &pd.factors[base.segment_id];

    const skip = base.skip;
    const y2 = decodeY2(pd, base, col, skip, has_y2, factors);

    const y_plane = planes[0];
    const x_mb = col * 16;
    const y_mb = row * 16;

    switch (base.mv_mode) {
        .split => {
            var mvs = inter.sub_mv;
            const mv_q1_eq = mvs[0] == mvs[1] and mvs[0] == mvs[4] and mvs[0] == mvs[5];
            const mv_q2_eq = mvs[2] == mvs[3] and mvs[2] == mvs[6] and mvs[2] == mvs[7];
            const mv_q3_eq = mvs[8] == mvs[9] and mvs[8] == mvs[12] and mvs[8] == mvs[13];
            const mv_q4_eq = mvs[10] == mvs[11] and mvs[10] == mvs[14] and mvs[10] == mvs[15];

            for (&[_]bool{ mv_q1_eq, mv_q2_eq, mv_q3_eq, mv_q4_eq }, 0..) |eq, quarter| {
                const blk_id = (quarter / 2) * 8 + (quarter % 2) * 2;

                if (eq) {
                    const mv = &mvs[blk_id];
                    mv.clampToBorder(x_mb, y_mb, reference_frame.width, reference_frame.height, false);

                    const x: u32 = @intCast(x_mb + (quarter % 2) * 8);
                    const y: u32 = @intCast(y_mb + (quarter / 2) * 8);
                    const ref_x: u32 = @bitCast(@as(i32, @bitCast(x)) + (mv.col >> 3) + Frame.padding);
                    const ref_y: u32 = @bitCast(@as(i32, @bitCast(y)) + (mv.row >> 3) + Frame.padding);

                    tapFilter(
                        1,
                        8,
                        planes[0..1],
                        y * stride + x,
                        ref_planes[0..1],
                        ref_y * stride + ref_x,
                        stride,
                        @intCast(mv.col & 7),
                        @intCast(mv.row & 7),
                        version == 0 or version > 3,
                    );
                } else for (&[_]usize{ blk_id, blk_id + 1, blk_id + 4, blk_id + 5 }) |id| {
                    var mv: Macroblock.MotionVector = mvs[id];
                    mv.clampToBorder(x_mb, y_mb, reference_frame.width, reference_frame.height, false);

                    const x: u32 = @intCast(x_mb + (id % 4) * 4);
                    const y: u32 = @intCast(y_mb + (id / 4) * 4);
                    const ref_x: u32 = @bitCast(@as(i32, @bitCast(x)) + (mv.col >> 3) + Frame.padding);
                    const ref_y: u32 = @bitCast(@as(i32, @bitCast(y)) + (mv.row >> 3) + Frame.padding);

                    tapFilter(
                        1,
                        4,
                        planes[0..1],
                        y * stride + x,
                        ref_planes[0..1],
                        ref_y * stride + ref_x,
                        stride,
                        @intCast(mv.col & 7),
                        @intCast(mv.row & 7),
                        version == 0 or version > 3,
                    );
                }
            }
        },
        else => {
            var mv: Macroblock.MotionVector = inter.mv;
            mv.clampToBorder(x_mb, y_mb, reference_frame.width, reference_frame.height, false);

            const ref_x: u32 = @bitCast(@as(i32, @bitCast(x_mb)) + (mv.col >> 3) + Frame.padding);
            const ref_y: u32 = @bitCast(@as(i32, @bitCast(y_mb)) + (mv.row >> 3) + Frame.padding);

            const x_fraction: u3 = @intCast(mv.col & 7);
            const y_fraction: u3 = @intCast(mv.row & 7);

            tapFilter(
                1,
                16,
                planes[0..1],
                y_mb * stride + x_mb,
                ref_planes[0..1],
                ref_y * stride + ref_x,
                stride,
                x_fraction,
                y_fraction,
                version == 0 or version > 3,
            );
        },
    }

    if (!skip) for (0..16) |blk| {
        const x: u32 = @intCast(x_mb + (blk % 4) * 4);
        const y: u32 = @intCast(y_mb + (blk / 4) * 4);
        pd.addResidual(
            base,
            blk,
            @intFromBool(has_y2),
            y2[blk],
            &pd.coeff[BlockType.index(.y, has_y2)],
            factors[0..2].*,
            y_plane,
            stride,
            x,
            y,
        );
    };

    const uv_stride = stride / 2;
    const uv_x = x_mb / 2;
    const uv_y = y_mb / 2;
    var mvs: [4]Macroblock.MotionVector = inter.uvMv(base.mv_mode);
    const per_block_filter = base.mv_mode == .split and !(mvs[0] == mvs[1] and mvs[0] == mvs[2] and mvs[0] == mvs[3]);
    if (per_block_filter) {
        for (&mvs, 0..) |*mv, blk_id| {
            const offset_x = (blk_id % 2) * 4;
            const offset_y = (blk_id / 2) * 4;

            const x: u32 = @intCast(uv_x + offset_x);
            const y: u32 = @intCast(uv_y + offset_y);
            mv.clampToBorder(x_mb, y_mb, reference_frame.width, reference_frame.height, true);
            if (version == 3) {
                mv.col = mv.col & ~@as(i16, 7);
                mv.row = mv.row & ~@as(i16, 7);
            }

            const ref_x: u32 = @bitCast(@as(i32, @bitCast(x)) + (mv.col >> 3) + Frame.padding / 2);
            const ref_y: u32 = @bitCast(@as(i32, @bitCast(y)) + (mv.row >> 3) + Frame.padding / 2);

            tapFilter(
                2,
                4,
                planes[1..3],
                y * uv_stride + x,
                ref_planes[1..3],
                ref_y * uv_stride + ref_x,
                uv_stride,
                @intCast(mv.col & 7),
                @intCast(mv.row & 7),
                version == 0 or version > 3,
            );
        }
    } else {
        const mv = &mvs[0];
        mv.clampToBorder(x_mb, y_mb, reference_frame.width, reference_frame.height, true);
        if (version == 3) {
            mv.col = mv.col & ~@as(i16, 7);
            mv.row = mv.row & ~@as(i16, 7);
        }

        const ref_x: u32 = @bitCast(@as(i32, @bitCast(uv_x)) + (mv.col >> 3) + Frame.padding / 2);
        const ref_y: u32 = @bitCast(@as(i32, @bitCast(uv_y)) + (mv.row >> 3) + Frame.padding / 2);

        tapFilter(
            2,
            8,
            planes[1..3],
            uv_y * uv_stride + uv_x,
            ref_planes[1..3],
            ref_y * uv_stride + ref_x,
            uv_stride,
            @intCast(mv.col & 7),
            @intCast(mv.row & 7),
            version == 0 or version > 3,
        );
    }

    if (!skip) for (16..24) |blk| {
        const x: u32 = @intCast(col * 8 + (blk % 2) * 4);
        const y: u32 = @intCast(row * 8 + (blk % 4 / 2) * 4);
        pd.addResidual(
            base,
            blk,
            0,
            0,
            &pd.coeff[BlockType.index(.u, has_y2)],
            factors[4..6].*,
            planes[1 + (blk - 16) / 4],
            uv_stride,
            x,
            y,
        );
    };
}

// Also resets the non-zero contexts of skipped macroblocks, and sets base.skip until a
// block has coefficients. skip, has_y2 and factors are the caller's, so they're computed once.
inline fn decodeY2(pd: *PartitionDecoder, base: *Macroblock.Base, col: u32, skip: bool, has_y2: bool, factors: *const [6]u16) [16]i16 {
    if (col == 0) {
        @branchHint(.unlikely);
        pd.left = @splat(false);
    }

    const above = &pd.above[col];
    base.skip = true;

    if (skip) {
        above[0..8].* = @splat(false);
        pd.left[0..8].* = @splat(false);
        if (has_y2) {
            above[8] = false;
            pd.left[8] = false;
        }
    }

    var y2: [16]i16 = @splat(0);
    if (!skip and has_y2) {
        const ctx: u2 = @as(u2, @intFromBool(above[8])) + @intFromBool(pd.left[8]);
        const tokens = decodeBlockTokens(&pd.bool_dec, &pd.coeff[BlockType.index(.y2, true)], ctx, 0, factors[2..4].*);
        const end = tokens.end;
        above[8] = end > 0;
        pd.left[8] = end > 0;
        if (end > 0) base.skip = false;
        y2 = @bitCast(helpers.iwht(@bitCast(tokens.coeffs)));
    }

    return y2;
}

// Decodes one block's tokens, inverse transforms them and adds the residual to the prediction.
inline fn addResidual(
    pd: *PartitionDecoder,
    base: *Macroblock.Base,
    blk: usize,
    start: u8,
    dc: i16,
    probs: *const [8][3][11]u8,
    factors: [2]u16,
    plane: []u8,
    stride: u32,
    x: u32,
    y: u32,
) void {
    const a = above_bit[blk];
    const l = left_bit[blk];
    const above = &pd.above[(x >> if (blk < 16) 4 else 3)];
    const ctx: u2 = @as(u2, @intFromBool(above[a])) + @intFromBool(pd.left[l]);

    const tokens = decodeBlockTokens(&pd.bool_dec, probs, ctx, start, factors);
    const end = tokens.end;
    var out = tokens.coeffs;
    above[a] = end > start;
    pd.left[l] = end > start;
    if (end > start) base.skip = false;

    if (start == 1) out[0] = dc;
    if (end == 0 or (end <= 1 and out[0] == 0)) return;

    var offset = @as(usize, y) * stride + x;
    const residuals = helpers.idct(@bitCast(out), end <= 1);
    inline for (0..4) |r| {
        const row = plane[offset..][0..4];
        row.* = @as(
            @Vector(4, u8),
            @intCast(std.math.clamp(residuals[r] + row.*, min_pix_value, max_pix_value)),
        );
        offset += stride;
    }
}

const Tokens = struct { coeffs: @Vector(16, i16), end: u8 };

inline fn decodeBlockTokens(
    bd: *bool_codec.Decoder,
    probs: *const [8][3][11]u8,
    ctx: u2,
    start: u8,
    factors: [2]u16,
) Tokens {
    if (!bd.readBoolBranchy(probs[tables.coeff_bands[start]][ctx][0])) return .{ .coeffs = @splat(0), .end = start };
    return decodeTokensAfterFirst(bd, probs, ctx, start, factors);
}

noinline fn decodeTokensAfterFirst(
    bd_ptr: *bool_codec.Decoder,
    probs: *const [8][3][11]u8,
    ctx: u2,
    start: u8,
    factors: [2]u16,
) Tokens {
    var local = bd_ptr.*;
    defer bd_ptr.* = local;
    const bd = &local;
    var out: [16]i16 = @splat(0);

    var i: u8 = start;
    var p = &probs[tables.coeff_bands[i]][ctx];
    while (true) {
        while (!bd.readBoolBranchy(p[1])) {
            i += 1;
            if (i == 16) {
                @branchHint(.unlikely);
                return .{ .coeffs = out, .end = 16 };
            }
            p = &probs[tables.coeff_bands[i]][0];
        }

        const token: CompressedFrame.Token = @fromBackingInt(bd.readTreeComptime(&tables.coeff_tree, p, 4));
        out[tables.zigzag[i]] = @truncate(token.dctValue(bd) * factors[@intFromBool(i != 0)]);
        const token_ctx = token.contextIndex();
        i += 1;
        if (i == 16) return .{ .coeffs = out, .end = 16 };

        p = &probs[tables.coeff_bands[i]][token_ctx];
        if (!bd.readBoolBranchy(p[0])) return .{ .coeffs = out, .end = i };
    }
}

fn tapFilter(
    comptime count: u8,
    comptime block_size: u8,
    planes: *const [count][]u8,
    x: u32,
    ref_planes: *const [count][]u8,
    ref_x: u32,
    stride: u32,
    x_fraction: u3,
    y_fraction: u3,
    bicubic: bool,
) void {
    @setEvalBranchQuota(5000);

    var ref_offset = ref_x - 2 * stride - 2;

    if (x_fraction == 0 and y_fraction == 0) {
        ref_offset += 2 * stride + 2;
        for (0..block_size) |r| {
            for (0..count) |p| planes[p][x + r * stride ..][0..block_size].* = ref_planes[p][ref_offset..][0..block_size].*;
            ref_offset += stride;
        }
        return;
    }

    const FilterOptions = packed struct(u4) { fraction: u3, bicubic: bool };

    var result: [block_size + 5]@Vector(block_size * count, u8) = undefined;
    if (x_fraction != 0) {
        const start_idx: u8, const end_idx: u8 = if (y_fraction == 0) .{ 2, block_size + 2 } else .{ 0, block_size + 5 };
        ref_offset += start_idx * stride;

        switch (FilterOptions{ .fraction = x_fraction, .bicubic = bicubic }) {
            FilterOptions{ .fraction = 0, .bicubic = false } => unreachable,
            FilterOptions{ .fraction = 0, .bicubic = true } => unreachable,
            inline else => |case| for (start_idx..end_idx) |i| {
                var vecs: [6]@Vector(block_size * count, i16) = undefined;
                switch (count) {
                    1 => for (0..6) |j| {
                        vecs[j] = ref_planes[0][ref_offset + j ..][0..block_size].*;
                    },
                    2 => {
                        const u: [16]u8 = ref_planes[0][ref_offset..][0..16].*;
                        const v: [16]u8 = ref_planes[1][ref_offset..][0..16].*;
                        const masks = comptime filterUVMasks(block_size);
                        inline for (0..6) |j| vecs[j] = @shuffle(u8, u, v, masks[j]);
                    },
                    else => @compileError("count must be 1 or 2"),
                }

                const res = applyFilter(block_size * count, vecs, case.fraction, case.bicubic);
                if (y_fraction == 0) {
                    inline for (0..count) |p| planes[p][x + (i - 2) * stride ..][0..block_size].* = std.simd.extract(
                        res,
                        block_size * p,
                        block_size,
                    );
                } else result[i] = res;
                ref_offset += stride;
            },
        }
    }

    // Without a vertical fraction, the horizontal pass already wrote the block.
    if (y_fraction == 0) return;

    // Loads the rows from the reference planes into result.
    var offset = ref_offset + 2;
    if (x_fraction == 0) for (0..block_size + 5) |i| {
        switch (count) {
            1 => result[i] = ref_planes[0][offset..][0..block_size].*,
            2 => result[i] = std.simd.join(ref_planes[0][offset..][0..block_size].*, ref_planes[1][offset..][0..block_size].*),
            else => @compileError("count must be 1 or 2"),
        }
        offset += stride;
    };

    offset = x;
    switch (FilterOptions{ .fraction = y_fraction, .bicubic = bicubic }) {
        FilterOptions{ .fraction = 0, .bicubic = false } => unreachable,
        FilterOptions{ .fraction = 0, .bicubic = true } => unreachable,
        inline else => |case| for (0..block_size) |r| {
            var vecs: [6]@Vector(block_size * count, i16) = undefined;
            inline for (0..6) |j| vecs[j] = result[r + j];
            const res = applyFilter(block_size * count, vecs, case.fraction, case.bicubic);
            inline for (0..count) |p| planes[p][offset..][0..block_size].* = std.simd.extract(res, block_size * p, block_size);
            offset += stride;
        },
    }
}

fn filterUVMasks(comptime block_size: u8) [6][block_size * 2]i32 {
    var masks: [6][block_size * 2]i32 = undefined;
    for (0..6) |i| {
        const c: @Vector(block_size, i32) = @splat(i);

        masks[i][0..block_size].* = std.simd.iota(i32, block_size) + c;
        masks[i][block_size..][0..block_size].* = ~std.simd.iota(i32, block_size) - c;
    }

    return masks;
}

fn applyFilter(comptime block_size: u8, vecs: [6]@Vector(block_size, i16), comptime fraction: u3, comptime bicubic: bool) @Vector(block_size, u8) {
    const min_pix: @Vector(block_size, i16) = @splat(0);
    const max_pix: @Vector(block_size, i16) = @splat(255);

    const filter = if (bicubic) tables.filters[fraction] else tables.bilinear_filters[fraction];
    const indices = if (bicubic) tables.filters_order[fraction] else [_]usize{ 0, 1, 2, 3, 4, 5 };
    var sum: @Vector(block_size, i16) = @splat(64);
    inline for (indices) |index| sum +|= vecs[index] * @as(@Vector(block_size, i16), @splat(filter[index]));
    sum >>= @splat(7);
    return @intCast(std.math.clamp(sum, min_pix, max_pix));
}
