const std = @import("std");
const tables = @import("tables.zig");

pub const bool_codec = @import("bool_codec.zig");
pub const Frame = @import("frame.zig");
pub const Decoder = @import("decoder.zig");

pub const ReferenceFrame = enum(u2) { intra, last, golden, altref };

pub const Probabilities = struct {
    coeff_probs: [4][8][3][11]u8,
    mv_probs: [2][19]u8,
    intra_16x16_probs: [4]u8,
    intra_chroma_probs: [3]u8,

    pub const default: Probabilities = .{
        .coeff_probs = tables.default_coeff_probs,
        .mv_probs = tables.default_mv_probs,
        .intra_16x16_probs = tables.ymode_probs,
        .intra_chroma_probs = tables.uv_mode_probs,
    };
};

pub const Macroblock = struct {
    base: Base,
    intra: Intra,
    inter: Inter,

    pub const Base = packed struct(u11) {
        segment_id: u2,
        skip: bool,
        luma_mode: LumaMode,
        reference_frame: ReferenceFrame,
        mv_mode: MvMode,

        pub fn isInter(base: Base) bool {
            return base.reference_frame != .intra;
        }

        pub fn filterInnerEdges(base: Base) bool {
            const split = if (base.isInter()) base.mv_mode == .split else base.luma_mode == .b;
            return split or !base.skip;
        }

        pub fn loopFilterLevel(base: Base, lf_levels: *const [4][4][4]u7) u7 {
            const last_index: usize = if (base.isInter()) switch (base.mv_mode) {
                .zero => 1,
                .split => 3,
                else => 2,
            } else @intFromBool(base.luma_mode != .b);

            return lf_levels[base.segment_id][@backingInt(base.reference_frame)][last_index];
        }

        pub fn hasY2(base: Base) bool {
            return switch (base.isInter()) {
                true => base.mv_mode != .split,
                false => base.luma_mode != .b,
            };
        }
    };

    pub const Intra = struct {
        chroma_mode: ChromaMode,
        sub_modes: [16]SubblockMode,
    };

    pub const Inter = struct {
        // For split MBs, the last sub-MV.
        mv: MotionVector,
        // Only valid when mv_mode is split.
        sub_mv: [16]MotionVector,

        // MV of subblock k as neighbors see it: zero for intra MBs, the MB's MV unless split.
        pub fn subblockMv(inter: *const Inter, base: Base, k: usize) MotionVector {
            if (!base.isInter()) return .zero;
            return if (base.mv_mode == .split) inter.sub_mv[k] else inter.mv;
        }

        /// Returns UV planes motion vector.
        pub fn uvMv(inter: *const Inter, mode: MvMode) [4]MotionVector {
            if (mode != .split) return @splat(.{ .row = inter.mv.row >> 1, .col = inter.mv.col >> 1 });

            var result: [4]MotionVector = undefined;
            for (0..4) |blk_id| {
                const p = (blk_id / 2) * 8 + (blk_id % 2) * 2;
                var sum_x: i32 = 0;
                var sum_y: i32 = 0;

                for (&[_]usize{ p, p + 1, p + 4, p + 5 }) |i| {
                    sum_x += inter.sub_mv[i].col;
                    sum_y += inter.sub_mv[i].row;
                }

                result[blk_id] = .{
                    .row = @intCast(if (sum_y >= 0) (sum_y + 4) >> 3 else -((-sum_y + 4) >> 3)),
                    .col = @intCast(if (sum_x >= 0) (sum_x + 4) >> 3 else -((-sum_x + 4) >> 3)),
                };
            }

            return result;
        }
    };

    pub const List = std.MultiArrayList(Macroblock);

    pub const LumaMode = enum(u3) { dc, v, h, tm, b };
    pub const ChromaMode = enum(u2) { dc, v, h, tm };
    pub const SubblockMode = enum(u4) { dc, tm, ve, he, ld, rd, vr, vl, hd, hu };
    pub const MvMode = enum(u3) { nearest, near, zero, new, split };
    pub const SubMvMode = enum(u2) { left4x4, above4x4, zero4x4, new4x4 };
    pub const MvPartition = enum(u3) {
        top_bottom,
        left_right,
        quarters,
        @"16",

        pub fn count(self: MvPartition) u8 {
            return switch (self) {
                .top_bottom => 2,
                .left_right => 2,
                .quarters => 4,
                .@"16" => 16,
            };
        }
    };

    /// Motion vector in 1/8-pixel units.
    pub const MotionVector = packed struct(u32) {
        row: i16,
        col: i16,

        pub const zero: MotionVector = .{ .row = 0, .col = 0 };

        pub fn clamp(mv: *MotionVector, x: u32, y: u32, w: u32, h: u32) void {
            if (mv.* == zero) return;

            const left: i32 = @intCast(x);
            const top: i32 = @intCast(y);
            const right = @as(i32, @intCast(w)) - left;
            const bottom = @as(i32, @intCast(h)) - top;
            mv.col = @intCast(std.math.clamp(@as(i32, mv.col), -(left + 16) * 8, right * 8));
            mv.row = @intCast(std.math.clamp(@as(i32, mv.row), -(top + 16) * 8, bottom * 8));
        }

        // libvpx's clamp_mv_to_umv_border: once the MB reads only border pixels (19 px past
        // left/top, 18 px past right/bottom, counting the filter taps), pull it back to 16 px
        // as a whole pixel; the prediction is the same and stays inside the padding.
        // x, y: MB position, w, h: frame size, in luma pixels. Chroma MVs are compared doubled.
        pub fn clampToBorder(mv: *MotionVector, x: u32, y: u32, w: u32, h: u32, comptime chroma: bool) void {
            mv.col = borderComponent(mv.col, x, w, @intFromBool(chroma));
            mv.row = borderComponent(mv.row, y, h, @intFromBool(chroma));
        }

        pub fn negate(self: *const MotionVector) MotionVector {
            return .{ .row = -self.row, .col = -self.col };
        }

        pub fn double(self: *const MotionVector) MotionVector {
            return .{ .row = self.row * 2, .col = self.col * 2 };
        }

        pub fn decode(dec: *bool_codec.Decoder, probs: *const [2][19]u8) MotionVector {
            return .{
                .row = decodeMvComponent(dec, &probs[0]),
                .col = decodeMvComponent(dec, &probs[1]),
            };
        }

        fn decodeMvComponent(dec: *bool_codec.Decoder, probs: *const [19]u8) i16 {
            var a: i16 = 0;
            if (dec.readBoolBranchy(probs[0])) {
                for (&[_]u4{ 0, 1, 2, 9, 8, 7, 6, 5, 4 }) |j| {
                    const prob = probs[@as(usize, 9) + j];
                    a += @as(i16, @intFromBool(dec.readBoolBranchy(prob))) << j;
                }

                if (a <= 15 or dec.readBoolBranchy(probs[12])) a += 8;
            } else a = dec.readTreeComptime(&tables.small_mvtree, probs[2..], 0);

            return if (a != 0 and dec.readBoolBranchy(probs[1])) -a else a;
        }

        fn borderComponent(v: i16, pos: u32, size: u32, comptime shift: u1) i16 {
            const p: i32 = @intCast(pos);
            const s: i32 = @intCast(size);
            const luma = @as(i32, v) << shift;
            if (luma < -(p + 19) * 8) return @intCast((-(p + 16) * 8) >> shift);
            if (luma > (s - p + 2) * 8) return @intCast(((s - p) * 8) >> shift);
            return v;
        }
    };

    pub fn impliedSubblockMode(mode: LumaMode) SubblockMode {
        return switch (mode) {
            .dc => .dc,
            .v => .ve,
            .h => .he,
            .tm => .tm,
            .b => unreachable,
        };
    }
};

test {
    _ = @import("bool_codec.zig");
    _ = @import("frame.zig");
    _ = @import("compressed_frame.zig");
    _ = @import("helpers.zig");
    _ = @import("loop_filter.zig");
    _ = @import("decoder.zig");
    _ = @import("partition_decoder.zig");
    _ = @import("prediction.zig");
}
