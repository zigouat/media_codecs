const std = @import("std");
const BoolDecoder = @import("bool_codec.zig").Decoder;
const tables = @import("tables.zig");
const vp8 = @import("vp8.zig");
const ivf = @import("ivf");
const Macroblock = vp8.Macroblock;
const ReferenceFrame = vp8.ReferenceFrame;
const Probabilities = vp8.Probabilities;

const CompressedFrame = @This();

pub const FrameType = enum(u1) { keyframe, interframe };

pub const Token = enum(u8) {
    dct_0,
    dct_1,
    dct_2,
    dct_3,
    dct_4,
    dct_cat1,
    dct_cat2,
    dct_cat3,
    dct_cat4,
    dct_cat5,
    dct_cat6,
    eob,

    pub inline fn dctValue(token: Token, dec: *BoolDecoder) i32 {
        const value: i32 = switch (token) {
            .dct_0, .dct_1, .dct_2, .dct_3, .dct_4 => @backingInt(token),
            .dct_cat1, .dct_cat2, .dct_cat3, .dct_cat4, .dct_cat5, .dct_cat6 => blk: {
                @branchHint(.unlikely);
                const index = @backingInt(token) - @backingInt(Token.dct_cat1);
                var extra: i32 = 0;
                for (tables.pcat_probs[index]) |p| extra = (extra << 1) | dec.readBool(p);
                break :blk extra + tables.dct_cat_base[index];
            },
            .eob => unreachable,
        };
        return if (value != 0 and dec.readHalf() == 1) -value else value;
    }

    pub fn contextIndex(token: Token) u8 {
        return switch (token) {
            .dct_0 => 0,
            .dct_1 => 1,
            else => 2,
        };
    }
};

pub const Tag = packed struct(u24) {
    frame_type: FrameType,
    version: u3,
    show_frame: bool,
    first_partition_size: u19,
};

pub const Dimension = packed struct(u16) {
    value: u14,
    scale: u2,

    fn parse(value: u16) Dimension {
        return Dimension{
            .value = @intCast(value & 0x3FFF),
            .scale = @intCast((value >> 14) & 0x3),
        };
    }
};

pub const Header = struct {
    color_space: u1,
    clamping_type: u1,
    segmentation_update: ?SegmentationUpdate,
    filter_type: enum(u1) { normal, simple },
    loop_filter_level: u6,
    sharpness_level: u3,
    lf_adjustments: ?LfAdjustments,
    log2_nbr_of_dct_partitions: u2,
    quant_indices: QuantIndices,
    refresh_entropy_probs: bool,
    interframe: ?Interframe,
    prob_skip_false: ?u8,
    interframe_probs: ?InterframeProbs,

    pub const InterframeProbs = struct {
        prob_intra: u8,
        prob_last: u8,
        prob_gf: u8,

        fn parse(dec: *BoolDecoder, probs: *Probabilities) InterframeProbs {
            const inter_probs: InterframeProbs = .{
                .prob_intra = dec.readLiteral(u8),
                .prob_last = dec.readLiteral(u8),
                .prob_gf = dec.readLiteral(u8),
            };
            if (dec.readFlag()) {
                for (&probs.intra_16x16_probs) |*p| p.* = dec.readLiteral(u8);
            }
            if (dec.readFlag()) {
                for (&probs.intra_chroma_probs) |*p| p.* = dec.readLiteral(u8);
            }
            for (&probs.mv_probs, &tables.mv_update_probs) |*component, *update_probs| {
                for (component, update_probs) |*p, update_prob| {
                    if (dec.readBool(update_prob) == 1) {
                        const x = dec.readLiteral(u7);
                        p.* = if (x != 0) @as(u8, x) << 1 else 1;
                    }
                }
            }
            return inter_probs;
        }
    };

    pub const Interframe = packed struct(u9) {
        refresh_golden_frame: bool,
        refresh_alternate_frame: bool,
        copy_buffer_to_golden: GoldenCopy,
        copy_buffer_to_alternate: AlternateCopy,
        sign_bias_golden: bool,
        sign_bias_alternate: bool,
        refresh_last: bool,

        pub const GoldenCopy = enum(u2) { none, last_frame, alternate_frame, not_present };
        pub const AlternateCopy = enum(u2) { none, last_frame, golden_frame, not_present };
    };

    pub const LfAdjustments = struct {
        ref_frame_deltas: [4]i7,
        mb_mode_deltas: [4]i7,

        pub const zero: LfAdjustments = .{
            .ref_frame_deltas = @splat(0),
            .mb_mode_deltas = @splat(0),
        };

        // Deltas without an update keep their value from earlier frames.
        fn parse(dec: *BoolDecoder, deltas: *LfAdjustments) LfAdjustments {
            if (dec.readFlag()) {
                for (&deltas.ref_frame_deltas) |*d| {
                    if (dec.readFlag()) d.* = dec.readSigned(i7);
                }
                for (&deltas.mb_mode_deltas) |*d| {
                    if (dec.readFlag()) d.* = dec.readSigned(i7);
                }
            }
            return deltas.*;
        }
    };

    pub const SegmentationUpdate = struct {
        tree_probs: ?[3]u8,
        feature_data: ?FeatureData,

        pub const FeatureMode = enum(u1) { delta, absolute };

        pub const FeatureData = struct {
            mode: FeatureMode,
            quantizer: [4]i8,
            loop_filter: [4]i7,

            pub const init = FeatureData{
                .mode = .delta,
                .quantizer = @splat(0),
                .loop_filter = @splat(0),
            };
        };

        fn parse(dec: *BoolDecoder) SegmentationUpdate {
            const update_map = dec.readFlag();
            const update_data = dec.readFlag();

            var update: SegmentationUpdate = .{ .tree_probs = null, .feature_data = null };

            if (update_data) {
                var data: FeatureData = .{
                    .mode = @fromBackingInt(@intCast(dec.readLiteral(u1))),
                    .quantizer = @splat(0),
                    .loop_filter = @splat(0),
                };
                for (&data.quantizer) |*q| {
                    if (dec.readFlag()) q.* = dec.readSigned(i8);
                }
                for (&data.loop_filter) |*lf| {
                    if (dec.readFlag()) lf.* = dec.readSigned(i7);
                }
                update.feature_data = data;
            }

            if (update_map) {
                var probs: [3]u8 = @splat(255);
                for (&probs) |*p| {
                    if (dec.readFlag()) p.* = dec.readLiteral(u8);
                }
                update.tree_probs = probs;
            }

            return update;
        }
    };

    pub const QuantIndices = packed struct(u32) {
        y_ac_qi: u7,
        y_dc_delta: i5,
        y2_dc_delta: i5,
        y2_ac_delta: i5,
        uv_dc_delta: i5,
        uv_ac_delta: i5,

        fn parse(dec: *BoolDecoder) QuantIndices {
            return .{
                .y_ac_qi = dec.readLiteral(u7),
                .y_dc_delta = readDelta(dec),
                .y2_dc_delta = readDelta(dec),
                .y2_ac_delta = readDelta(dec),
                .uv_dc_delta = readDelta(dec),
                .uv_ac_delta = readDelta(dec),
            };
        }

        fn readDelta(dec: *BoolDecoder) i5 {
            return if (dec.readFlag()) dec.readSigned(i5) else 0;
        }
    };

    pub fn parse(dec: *BoolDecoder, frame_type: FrameType, probs: *Probabilities, lf_deltas: *LfAdjustments, fd: *SegmentationUpdate.FeatureData) Header {
        var header: Header = undefined;
        if (frame_type == .keyframe) {
            header.color_space = dec.readLiteral(u1);
            header.clamping_type = dec.readLiteral(u1);
        } else {
            header.color_space = 0;
            header.clamping_type = 0;
        }
        header.segmentation_update = if (dec.readFlag()) SegmentationUpdate.parse(dec) else null;
        if (header.segmentation_update) |seg| if (seg.feature_data) |feature| {
            fd.* = feature;
        };

        header.filter_type = @fromBackingInt(dec.readLiteral(u1));
        header.loop_filter_level = dec.readLiteral(u6);
        header.sharpness_level = dec.readLiteral(u3);
        header.lf_adjustments = if (dec.readFlag()) LfAdjustments.parse(dec, lf_deltas) else null;
        header.log2_nbr_of_dct_partitions = dec.readLiteral(u2);
        header.quant_indices = QuantIndices.parse(dec);

        if (frame_type == .keyframe) {
            header.refresh_entropy_probs = dec.readFlag();
            header.interframe = null;
        } else {
            var inter: Interframe = undefined;
            inter.refresh_golden_frame = dec.readFlag();
            inter.refresh_alternate_frame = dec.readFlag();
            inter.copy_buffer_to_golden = if (!inter.refresh_golden_frame) @fromBackingInt(dec.readLiteral(u2)) else .not_present;
            inter.copy_buffer_to_alternate = if (!inter.refresh_alternate_frame) @fromBackingInt(dec.readLiteral(u2)) else .not_present;
            inter.sign_bias_golden = dec.readFlag();
            inter.sign_bias_alternate = dec.readFlag();
            header.refresh_entropy_probs = dec.readFlag();
            inter.refresh_last = dec.readFlag();
            header.interframe = inter;
        }

        updateCoeffProbs(dec, &probs.coeff_probs);
        header.prob_skip_false = if (dec.readFlag()) dec.readLiteral(u8) else null;
        header.interframe_probs = if (frame_type == .interframe) InterframeProbs.parse(dec, probs) else null;
        return header;
    }

    fn updateCoeffProbs(dec: *BoolDecoder, coeff_probs: *[4][8][3][11]u8) void {
        for (coeff_probs, &tables.coeff_update_probs) |*block, *update_block| {
            for (block, update_block) |*band, *update_band| {
                for (band, update_band) |*ctx, *update_ctx| {
                    for (ctx, update_ctx) |*p, update_prob| {
                        if (dec.readBool(update_prob) == 1) p.* = dec.readLiteral(u8);
                    }
                }
            }
        }
    }
};

pub const LoopFilterLimits = struct {
    mbedge_limit: u8,
    sub_bedge_limit: u8,
    interior_limit: u8,
    hev_thresh: u8,
};

tag: Tag,
width: Dimension,
height: Dimension,
header: Header,
partitions: []const u8,

pub fn parse(
    buffer: []const u8,
    dec: *BoolDecoder,
    probs: *Probabilities,
    lf_deltas: *Header.LfAdjustments,
    feature_data: *Header.SegmentationUpdate.FeatureData,
) error{ParseError}!CompressedFrame {
    if (buffer.len < 3) return error.ParseError;
    var frame: CompressedFrame = undefined;
    frame.tag = @fromBackingInt(std.mem.readInt(u24, buffer[0..3], .little));
    if (frame.tag.frame_type == .keyframe) {
        if (buffer.len < 10) return error.ParseError;
        if (buffer[3] != 0x9D or buffer[4] != 0x01 or buffer[5] != 0x2A) return error.ParseError;
        frame.width = Dimension.parse(std.mem.readInt(u16, buffer[6..8], .little));
        frame.height = Dimension.parse(std.mem.readInt(u16, buffer[8..10], .little));
        probs.* = .default;
        lf_deltas.* = .zero;
        feature_data.* = .init;
    }

    const offset: usize = if (frame.tag.frame_type == .keyframe) 10 else 3;
    const first_end = offset + frame.tag.first_partition_size;
    if (first_end > buffer.len) return error.ParseError;

    dec.* = BoolDecoder.init(buffer[offset..first_end]);
    frame.header = Header.parse(
        dec,
        frame.tag.frame_type,
        probs,
        lf_deltas,
        feature_data,
    );

    const sizes_len = 3 * ((@as(usize, 1) << frame.header.log2_nbr_of_dct_partitions) - 1);
    if (first_end + sizes_len > buffer.len) return error.ParseError;
    frame.partitions = buffer[first_end..];
    return frame;
}

pub fn getPartitions(frame: *const CompressedFrame, partitions: *[8][]const u8) error{ParseError}![]const []const u8 {
    const count = @as(usize, 1) << frame.header.log2_nbr_of_dct_partitions;
    var data = frame.partitions[(count - 1) * 3 ..];

    for (partitions[0 .. count - 1], 0..) |*partition, i| {
        const size = std.mem.readInt(u24, frame.partitions[i * 3 ..][0..3], .little);
        if (size > data.len) return error.ParseError;
        partition.* = data[0..size];
        data = data[size..];
    }
    partitions[count - 1] = data;

    return partitions[0..count];
}

pub fn mbCols(frame: *const CompressedFrame) usize {
    return @divCeil(@as(usize, frame.width.value), 16);
}

pub fn mbRows(frame: *const CompressedFrame) usize {
    return @divCeil(@as(usize, frame.height.value), 16);
}

pub fn macroblockCount(frame: *const CompressedFrame) usize {
    return frame.mbCols() * frame.mbRows();
}

pub fn parseMacroblocks(frame: *const CompressedFrame, dec: *BoolDecoder, macroblocks: Macroblock.List.Slice, probs: *const Probabilities) error{ContainerTooSmall}!void {
    const count = frame.macroblockCount();
    if (macroblocks.len < count) return error.ContainerTooSmall;

    const cols = frame.mbCols();
    const map_probs: ?[3]u8 = if (frame.header.segmentation_update) |seg| seg.tree_probs else null;
    const is_keyframe = frame.tag.frame_type == .keyframe;

    const bases = macroblocks.items(.base)[0..count];
    const intras = macroblocks.items(.intra)[0..count];
    const inters = macroblocks.items(.inter)[0..count];

    const sign_biases: [4]bool = if (frame.header.interframe) |inter| .{
        false,
        false,
        inter.sign_bias_golden,
        inter.sign_bias_alternate,
    } else @splat(false);

    for (bases, intras, 0..) |*base, *intra, i| {
        const row = i / cols;
        const col = i % cols;

        if (map_probs) |seg_probs| {
            base.segment_id = @intCast(dec.readTree(&tables.mb_segment_tree, &seg_probs));
        } else if (is_keyframe) {
            base.segment_id = 0;
        }

        base.skip = if (frame.header.prob_skip_false) |p| dec.readBoolBranchy(p) else false;
        const is_inter = !is_keyframe and dec.readBoolBranchy(frame.header.interframe_probs.?.prob_intra);
        if (is_inter) {
            const inter_probs = frame.header.interframe_probs.?;
            base.reference_frame = if (!dec.readBoolBranchy(inter_probs.prob_last))
                .last
            else if (!dec.readBoolBranchy(inter_probs.prob_gf))
                .golden
            else
                .altref;

            frame.parseMotionVectors(dec, bases, inters, i, probs, sign_biases);
        } else {
            base.reference_frame = .intra;

            const luma_value = switch (frame.tag.frame_type) {
                .keyframe => dec.readTree(&tables.kf_ymode_tree, &tables.kf_ymode_probs),
                .interframe => dec.readTree(&tables.ymode_tree, &probs.intra_16x16_probs),
            };
            base.luma_mode = @fromBackingInt(@intCast(luma_value));

            if (is_keyframe and base.luma_mode == .b) {
                for (&intra.sub_modes, 0..) |*sub, j| {
                    const above: Macroblock.SubblockMode = if (j >= 4)
                        intra.sub_modes[j - 4]
                    else if (row > 0)
                        intras[i - cols].sub_modes[j + 12]
                    else
                        .dc;
                    const left: Macroblock.SubblockMode = if (j % 4 != 0)
                        intra.sub_modes[j - 1]
                    else if (col > 0)
                        intras[i - 1].sub_modes[j + 3]
                    else
                        .dc;
                    const sub_probs = &tables.kf_bmode_probs[@backingInt(above)][@backingInt(left)];
                    sub.* = @fromBackingInt(@intCast(dec.readTree(&tables.bmode_tree, sub_probs)));
                }
            } else if (base.luma_mode == .b) {
                for (&intra.sub_modes) |*sub| {
                    sub.* = @fromBackingInt(@intCast(dec.readTree(&tables.bmode_tree, &tables.bmode_probs)));
                }
            } else intra.sub_modes = @splat(Macroblock.impliedSubblockMode(base.luma_mode));

            if (is_keyframe) {
                intra.chroma_mode = @fromBackingInt(@intCast(dec.readTree(&tables.uv_mode_tree, &tables.kf_uv_mode_probs)));
            } else {
                intra.chroma_mode = @fromBackingInt(@intCast(dec.readTree(&tables.uv_mode_tree, &probs.intra_chroma_probs)));
            }
        }
    }
}

pub fn getWidth(frame: *const CompressedFrame) u16 {
    return frame.width.value;
}

pub fn getHeight(frame: *const CompressedFrame) u16 {
    return frame.height.value;
}

pub fn isKeyframe(frame: *const CompressedFrame) bool {
    return frame.tag.frame_type == .keyframe;
}

/// Builds the quantization factors for each segment and block type (Y_DC, Y_AC, Y2_DC, Y2_AC, UV_DC, UV_AC) based
/// on the frame's quantization indices and segmentation settings.
pub fn buildQuantizationFactors(frame: *const CompressedFrame, factors: *[4][6]u16, fd: *const Header.SegmentationUpdate.FeatureData) void {
    const quant_indices = frame.header.quant_indices;

    for (0..4) |seg_id| for (0..6) |block_type| {
        var value: i8 = quant_indices.y_ac_qi;
        // Stored data only applies while segmentation is on.
        if (frame.header.segmentation_update != null) switch (fd.mode) {
            .delta => value +|= fd.quantizer[seg_id],
            .absolute => value = fd.quantizer[seg_id],
        };
        value = @max(value, 0);

        value +|= switch (block_type) {
            0 => quant_indices.y_dc_delta,
            1 => 0,
            2 => quant_indices.y2_dc_delta,
            3 => quant_indices.y2_ac_delta,
            4 => quant_indices.uv_dc_delta,
            5 => quant_indices.uv_ac_delta,
            else => unreachable,
        };

        const index: u7 = @intCast(@max(value, 0));
        factors[seg_id][block_type] = switch (block_type) {
            0 => tables.dc_qlookup[index],
            1 => tables.ac_qlookup[index],
            2 => tables.dc_qlookup[index] * 2,
            3 => @max(tables.ac_qlookup[index] * 155 / 100, 8),
            4 => @min(tables.dc_qlookup[index], 132),
            5 => tables.ac_qlookup[index],
            else => unreachable,
        };
    };
}

pub fn loopFilterLimits(frame: *const CompressedFrame, lf_level: u7) LoopFilterLimits {
    const interior_limit = frame.interiorLimit(lf_level);
    const mbedge_limit = (@as(u8, lf_level) + 2) * 2 + interior_limit;
    const sub_bedge_limit = @as(u8, lf_level) * 2 + interior_limit;
    const hev_thresh: u8 = blk: {
        if (frame.tag.frame_type == .keyframe) break :blk if (lf_level >= 40) 2 else if (lf_level >= 15) 1 else 0;
        break :blk if (lf_level >= 40) 3 else if (lf_level >= 20) 2 else if (lf_level >= 15) 1 else 0;
    };

    return LoopFilterLimits{
        .mbedge_limit = mbedge_limit,
        .sub_bedge_limit = sub_bedge_limit,
        .interior_limit = interior_limit,
        .hev_thresh = hev_thresh,
    };
}

pub fn interiorLimit(frame: *const CompressedFrame, level: u7) u8 {
    const sharpness = frame.header.sharpness_level;
    var limit: u8 = level;
    if (sharpness > 0) {
        limit >>= if (sharpness > 4) 2 else 1;
        limit = @min(limit, 9 - @as(u8, sharpness));
    }
    return @max(limit, 1);
}

pub fn buildLoopFilterLevels(frame: *const CompressedFrame, levels: *[4][4][4]u7, fd: *const Header.SegmentationUpdate.FeatureData) void {
    for (levels, 0..) |*seg_levels, seg_id| {
        var level: i16 = frame.header.loop_filter_level;
        // Stored data only applies while segmentation is on.
        if (frame.header.segmentation_update != null) switch (fd.mode) {
            .delta => level += fd.loop_filter[seg_id],
            .absolute => level = fd.loop_filter[seg_id],
        };
        level = std.math.clamp(level, 0, 63);

        const lf_adjust = frame.header.lf_adjustments orelse {
            seg_levels.* = @splat(@splat(@intCast(level)));
            continue;
        };

        for (seg_levels, lf_adjust.ref_frame_deltas, 0..) |*ref_levels, ref_delta, ref_frame| {
            var mode_deltas = lf_adjust.mb_mode_deltas;
            if (ref_frame == 0) mode_deltas[1] = 0;

            for (ref_levels, mode_deltas) |*mode_level, mode_delta| {
                mode_level.* = @intCast(std.math.clamp(level + ref_delta + mode_delta, 0, 63));
            }
        }
    }
}

pub fn updatesReference(frame: *const CompressedFrame) bool {
    if (frame.header.interframe) |inter| {
        return inter.refresh_last or inter.refresh_golden_frame or inter.refresh_alternate_frame;
    }
    return true;
}

fn parseMotionVectors(
    frame: *const CompressedFrame,
    dec: *BoolDecoder,
    bases: []Macroblock.Base,
    inters: []Macroblock.Inter,
    i: usize,
    probs: *const Probabilities,
    sign_biases: [4]bool,
) void {
    const cols = frame.mbCols();
    const row = i / cols;
    const col = i % cols;

    const scores, const mvs = frame.findMvs(bases, inters, i, sign_biases);
    const mode_probs: [4]u8 = .{
        tables.mode_contexts_probs[scores[0]][0],
        tables.mode_contexts_probs[scores[1]][1],
        tables.mode_contexts_probs[scores[2]][2],
        tables.mode_contexts_probs[scores[3]][3],
    };
    bases[i].mv_mode = @fromBackingInt(@intCast(dec.readTreeComptime(&tables.mv_ref_tree, &mode_probs, 0)));
    const inter = &inters[i];
    switch (bases[i].mv_mode) {
        .zero => inter.mv = Macroblock.MotionVector.zero,
        .nearest => inter.mv = mvs[0],
        .near => inter.mv = mvs[1],
        .new => {
            inter.mv = Macroblock.MotionVector.decode(dec, &probs.mv_probs);
            inter.mv = inter.mv.double();
            inter.mv.row += mvs[2].row;
            inter.mv.col += mvs[2].col;
        },
        .split => {
            // Only parsing needs the split type; prediction reads the 16 sub-MVs.
            const split_mode: Macroblock.MvPartition = @fromBackingInt(@intCast(dec.readTree(&tables.mv_partition_tree, &tables.mv_partition_probs)));
            for (0..split_mode.count()) |j| {
                const k = switch (split_mode) {
                    .top_bottom => j * 8,
                    .left_right => j * 2,
                    .quarters => (j / 2) * 8 + (j % 2) * 2,
                    .@"16" => j,
                };

                const above_mv = if (k >= 4)
                    inter.sub_mv[k - 4]
                else if (row > 0)
                    inters[i - cols].subblockMv(bases[i - cols], k + 12)
                else
                    Macroblock.MotionVector.zero;

                const left_mv = if (k % 4 != 0)
                    inter.sub_mv[k - 1]
                else if (col > 0)
                    inters[i - 1].subblockMv(bases[i - 1], k + 3)
                else
                    Macroblock.MotionVector.zero;

                const ctx = subMvContext(left_mv, above_mv);
                const sub_mv_mode: Macroblock.SubMvMode = @fromBackingInt(@intCast(dec.readTree(
                    &tables.sub_mv_ref_tree,
                    &tables.sub_mv_ref_prob[ctx],
                )));

                const sub_mv = switch (sub_mv_mode) {
                    .above4x4 => above_mv,
                    .left4x4 => left_mv,
                    .zero4x4 => Macroblock.MotionVector.zero,
                    .new4x4 => blk: {
                        var mv = Macroblock.MotionVector.decode(dec, &probs.mv_probs);
                        mv = mv.double();
                        mv.row += mvs[2].row;
                        mv.col += mvs[2].col;
                        break :blk mv;
                    },
                };

                switch (split_mode) {
                    .top_bottom => inter.sub_mv[k..][0..8].* = @splat(sub_mv),
                    .left_right => for (0..4) |r| {
                        inter.sub_mv[r * 4 + k ..][0..2].* = @splat(sub_mv);
                    },
                    .quarters => for (&[_]usize{ k, k + 1, k + 4, k + 5 }) |l| {
                        inter.sub_mv[l] = sub_mv;
                    },
                    .@"16" => inter.sub_mv[k] = sub_mv,
                }
            }

            inter.mv = inter.sub_mv[15];
        },
    }
}

fn findMvs(
    frame: *const CompressedFrame,
    bases: []const Macroblock.Base,
    inters: []const Macroblock.Inter,
    i: usize,
    sign_biases: [4]bool,
) struct { [4]u8, [3]Macroblock.MotionVector } {
    const cols = frame.mbCols();
    const col = i % cols;
    const row = i / cols;

    const x: u32 = @intCast(col * 16);
    const y: u32 = @intCast(row * 16);
    const w: u32 = @intCast(cols * 16);
    const h: u32 = @intCast(frame.mbRows() * 16);

    var num_candidates: usize = 0;
    var scores: [4]u8 = @splat(0);
    var mvs: [4]Macroblock.MotionVector = @splat(.zero);
    var split_score: u8 = 0;

    const base = bases[i];
    // Slot 0 stays empty so idx lines up with the candidate scores.
    const peers: [4]?usize = .{
        null,
        if (row > 0) i - cols else null,
        if (col > 0) i - 1 else null,
        if (row > 0 and col > 0) i - cols - 1 else null,
    };

    for (peers, 0..) |peer, idx| {
        const peer_index = peer orelse continue;
        const peer_base = bases[peer_index];
        if (!peer_base.isInter()) continue;
        const peer_mv = inters[peer_index].mv;

        const same_sign = sign_biases[@backingInt(base.reference_frame)] == sign_biases[@backingInt(peer_base.reference_frame)];
        const mv2 = if (same_sign) peer_mv else peer_mv.negate();

        const score: u8 = if (idx == 3) 1 else 2;
        if (peer_mv == Macroblock.MotionVector.zero) {
            scores[0] += score;
        } else {
            if (num_candidates == 0 or mv2 != mvs[num_candidates]) num_candidates += 1;
            mvs[num_candidates] = mv2;
            scores[num_candidates] += score;
        }

        if (peer_base.mv_mode == .split) split_score += score;
    }

    if (num_candidates == 3 and mvs[3] == mvs[1]) scores[1] += 1;
    scores[3] = split_score;

    if (scores[2] > scores[1]) {
        std.mem.swap(u8, &scores[1], &scores[2]);
        std.mem.swap(Macroblock.MotionVector, &mvs[1], &mvs[2]);
    }

    mvs[1].clamp(x, y, w, h);
    mvs[2].clamp(x, y, w, h);
    const best_mv = if (scores[1] >= scores[0]) mvs[1] else Macroblock.MotionVector.zero;

    return .{ scores, [_]Macroblock.MotionVector{ mvs[1], mvs[2], best_mv } };
}

fn subMvContext(left_mv: Macroblock.MotionVector, above_mv: Macroblock.MotionVector) u8 {
    const left_is_zero = left_mv == Macroblock.MotionVector.zero;
    const above_is_zero = above_mv == Macroblock.MotionVector.zero;
    const left_eq_above = left_mv == above_mv;

    return if (left_eq_above and left_is_zero)
        4
    else if (left_eq_above)
        3
    else if (above_is_zero)
        2
    else if (left_is_zero)
        1
    else
        0;
}

const testing = std.testing;

test "iterate partitions" {
    const data = try std.Io.Dir.cwd().readFileAlloc(testing.io, "fixtures/vp8/keyframe_176x144_segmentation.vp8", testing.allocator, .unlimited);
    defer testing.allocator.free(data);

    var probs = Probabilities.default;
    var lf_deltas: Header.LfAdjustments = .zero;
    var feature_data: Header.SegmentationUpdate.FeatureData = .init;
    var dec: BoolDecoder = undefined;
    const frame = try CompressedFrame.parse(data, &dec, &probs, &lf_deltas, &feature_data);

    const first_end = 10 + frame.tag.first_partition_size;
    var max_partitions: [8][]const u8 = undefined;
    const partitions = try frame.getPartitions(&max_partitions);

    try testing.expectEqual(@as(usize, 1) << frame.header.log2_nbr_of_dct_partitions, partitions.len);
    try testing.expectEqual(data.len - first_end - 3 * (partitions.len - 1), partitions[partitions.len - 1].len);
}

test "keyframe macroblocks consume the first partition" {
    const files = [_][]const u8{
        "fixtures/vp8/keyframe_176x144.vp8",
        "fixtures/vp8/keyframe_33x17.vp8",
        "fixtures/vp8/keyframe_176x144_segmentation.vp8",
        "fixtures/vp8/keyframe_176x144_testsrc2.vp8",
    };
    for (files) |path| {
        const data = try std.Io.Dir.cwd().readFileAlloc(testing.io, path, testing.allocator, .unlimited);
        defer testing.allocator.free(data);

        var probs = Probabilities.default;
        var lf_deltas: Header.LfAdjustments = .zero;
        var feature_data: Header.SegmentationUpdate.FeatureData = .init;
        var dec: BoolDecoder = undefined;
        const frame = try CompressedFrame.parse(data, &dec, &probs, &lf_deltas, &feature_data);

        var macroblocks: Macroblock.List = .empty;
        defer macroblocks.deinit(testing.allocator);
        try macroblocks.resize(testing.allocator, 99);
        try frame.parseMacroblocks(&dec, macroblocks.slice(), &probs);

        const consumed = (dec.in_pos * 8 - @as(usize, @intCast(dec.bit_count + 8))) / 8;
        try testing.expect(consumed <= frame.tag.first_partition_size);
        try testing.expect(consumed + 4 >= frame.tag.first_partition_size);
    }
}

// fixtures/vp8/interframe_176x144_intra.vp8 follows keyframe_176x144.vp8. All its macroblocks are
// intra and skipped, with luma = i % 5, sub j = (i + j) % 10 and chroma = (i / 5) % 4, and it
// replaces the 16x16 probabilities with { 100, 120, 140, 60 }.
test "interframe intra macroblocks" {
    const dir = std.Io.Dir.cwd();
    const key_data = try dir.readFileAlloc(testing.io, "fixtures/vp8/keyframe_176x144.vp8", testing.allocator, .unlimited);
    defer testing.allocator.free(key_data);
    const inter_data = try dir.readFileAlloc(testing.io, "fixtures/vp8/interframe_176x144_intra.vp8", testing.allocator, .unlimited);
    defer testing.allocator.free(inter_data);

    var probs = Probabilities.default;
    var lf_deltas: Header.LfAdjustments = .zero;
    var feature_data: Header.SegmentationUpdate.FeatureData = .init;
    var dec: BoolDecoder = undefined;
    var macroblocks: Macroblock.List = .empty;
    defer macroblocks.deinit(testing.allocator);
    try macroblocks.resize(testing.allocator, 99);

    const keyframe = try CompressedFrame.parse(key_data, &dec, &probs, &lf_deltas, &feature_data);
    try keyframe.parseMacroblocks(&dec, macroblocks.slice(), &probs);
    if (!keyframe.header.refresh_entropy_probs) probs = .default;

    var frame = try CompressedFrame.parse(inter_data, &dec, &probs, &lf_deltas, &feature_data);
    try testing.expectEqual(FrameType.interframe, frame.tag.frame_type);
    // Interframes don't carry dimensions; they come from the last keyframe.
    frame.width = keyframe.width;
    frame.height = keyframe.height;
    try frame.parseMacroblocks(&dec, macroblocks.slice(), &probs);

    try testing.expectEqual([4]u8{ 100, 120, 140, 60 }, probs.intra_16x16_probs);
    try testing.expectEqual(tables.uv_mode_probs, probs.intra_chroma_probs);

    for (0..macroblocks.len) |i| {
        const mb = macroblocks.get(i);
        try testing.expect(!mb.base.isInter());
        try testing.expect(mb.base.skip);
        try testing.expectEqual(@as(Macroblock.LumaMode, @fromBackingInt(@intCast(i % 5))), mb.base.luma_mode);
        if (mb.base.luma_mode == .b) for (mb.intra.sub_modes, 0..) |sub, j| {
            try testing.expectEqual(@as(Macroblock.SubblockMode, @fromBackingInt(@intCast((i + j) % 10))), sub);
        };
        try testing.expectEqual(@as(Macroblock.ChromaMode, @fromBackingInt(@intCast((i / 5) % 4))), mb.intra.chroma_mode);
    }

    const consumed = (dec.in_pos * 8 - @as(usize, @intCast(dec.bit_count + 8))) / 8;
    try testing.expect(consumed <= frame.tag.first_partition_size);
    try testing.expect(consumed + 4 >= frame.tag.first_partition_size);
}

test "interframe motion vectors match libvpx" {
    const dir = std.Io.Dir.cwd();
    const modes = try dir.readFileAlloc(testing.io, "fixtures/vp8/inter_176x144.modes", testing.allocator, .unlimited);
    defer testing.allocator.free(modes);
    var file = try dir.openFile(testing.io, "fixtures/vp8/inter_176x144.ivf", .{});
    defer file.close(testing.io);
    var read_buf: [4096]u8 = undefined;
    var file_reader = file.readerStreaming(testing.io, &read_buf);
    var ivf_reader: ivf.Reader = try .init(&file_reader.interface);

    var probs = Probabilities.default;
    var lf_deltas: Header.LfAdjustments = .zero;
    var feature_data: Header.SegmentationUpdate.FeatureData = .init;
    var dec: BoolDecoder = undefined;
    var macroblocks: Macroblock.List = .empty;
    defer macroblocks.deinit(testing.allocator);
    try macroblocks.resize(testing.allocator, 99);
    var lines = std.mem.tokenizeAny(u8, modes, "\r\n");
    var width: Dimension = undefined;
    var height: Dimension = undefined;

    var frame_index: usize = 0;
    while (try ivf_reader.next(testing.allocator)) |packet_| : (frame_index += 1) {
        var packet = packet_;
        defer packet.deinit(testing.allocator);
        const data = packet.data;

        const old_probs = probs;
        var frame = try CompressedFrame.parse(data, &dec, &probs, &lf_deltas, &feature_data);
        // Interframes don't carry dimensions; they come from the last keyframe.
        if (frame.isKeyframe()) {
            width = frame.width;
            height = frame.height;
        } else {
            frame.width = width;
            frame.height = height;
        }
        try frame.parseMacroblocks(&dec, macroblocks.slice(), &probs);
        if (!frame.header.refresh_entropy_probs) probs = if (frame.isKeyframe()) .default else old_probs;
        if (frame.isKeyframe()) continue;

        for (0..macroblocks.len) |i| {
            const mb = macroblocks.get(i);
            var line = lines.next().?;
            while (line[0] == '#') line = lines.next().?;

            // frame mb ref mode mv_row mv_col [16 sub-MVs "row,col" for split]
            var fields = std.mem.tokenizeScalar(u8, line, ' ');
            try testing.expectEqual(frame_index, try std.fmt.parseInt(usize, fields.next().?, 10));
            try testing.expectEqual(i, try std.fmt.parseInt(usize, fields.next().?, 10));
            const ref = try std.fmt.parseInt(u8, fields.next().?, 10);
            const mode = fields.next().?;
            errdefer std.debug.print("frame {d} macroblock {d}: {s}\n", .{ frame_index, i, line });

            if (ref == 0) {
                try testing.expect(!mb.base.isInter());
                continue;
            }

            const expected_ref: ReferenceFrame = switch (ref) {
                1 => .last,
                2 => .golden,
                else => .altref,
            };
            try testing.expectEqual(expected_ref, mb.base.reference_frame);
            try testing.expectEqualStrings(mode, @tagName(mb.base.mv_mode));
            // The fixture is in quarter pixels; MVs are stored in eighths.
            try testing.expectEqual(2 * try std.fmt.parseInt(i16, fields.next().?, 10), mb.inter.mv.row);
            try testing.expectEqual(2 * try std.fmt.parseInt(i16, fields.next().?, 10), mb.inter.mv.col);

            if (mb.base.mv_mode != .split) continue;
            for (mb.inter.sub_mv) |sub_mv| {
                var parts = std.mem.tokenizeScalar(u8, fields.next().?, ',');
                try testing.expectEqual(2 * try std.fmt.parseInt(i16, parts.next().?, 10), sub_mv.row);
                try testing.expectEqual(2 * try std.fmt.parseInt(i16, parts.next().?, 10), sub_mv.col);
            }
        }
    }
    try testing.expectEqual(6, frame_index);
    try testing.expectEqual(null, lines.next());
}
