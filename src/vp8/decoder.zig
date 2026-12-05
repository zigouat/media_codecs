const std = @import("std");
const vp8 = @import("vp8.zig");
const bool_codec = @import("bool_codec.zig");
const tables = @import("tables.zig");
const LoopFilter = @import("loop_filter.zig");

const Decoder = @This();
const CompressedFrame = @import("compressed_frame.zig");
const PartitionDecoder = @import("partition_decoder.zig");
const Frame = @import("frame.zig");
const Probabilities = vp8.Probabilities;
const Macroblock = vp8.Macroblock;

const no_frame = std.math.maxInt(u3);
const FeatureData = CompressedFrame.Header.SegmentationUpdate.FeatureData;

allocator: std.mem.Allocator,
frames: [4]Frame,
// Indexed by ReferenceFrame. Slot 0 (.intra) holds the last decoded frame so it stays
// valid for output until the next decode; `no_frame` marks an empty slot.
ref_frames: [4]u3,
probs: Probabilities,
lf_deltas: CompressedFrame.Header.LfAdjustments,
feature_data: FeatureData,
// Interframes don't carry dimensions; they reuse the last keyframe's.
width: CompressedFrame.Dimension,
height: CompressedFrame.Dimension,
macroblocks: Macroblock.List,

pub fn init(allocator: std.mem.Allocator) Decoder {
    return .{
        .allocator = allocator,
        .frames = @splat(.empty),
        .ref_frames = @splat(no_frame),
        .probs = .default,
        .lf_deltas = .zero,
        .feature_data = .init,
        // Only read after a keyframe has set them; NoReferenceFrame guards earlier interframes.
        .width = undefined,
        .height = undefined,
        .macroblocks = .empty,
    };
}

pub fn deinit(dec: *Decoder) void {
    for (&dec.frames) |*frame| frame.deinit(dec.allocator);
    dec.macroblocks.deinit(dec.allocator);
}

pub fn decode(dec: *Decoder, input: []const u8) !?Frame.View {
    var bool_dec: bool_codec.Decoder = undefined;

    const old_probs = dec.probs;
    const old_lf_deltas = dec.lf_deltas;
    const old_feature_data = dec.feature_data;

    errdefer {
        dec.probs = old_probs;
        dec.lf_deltas = old_lf_deltas;
        dec.feature_data = old_feature_data;
    }

    var compressed_frame = try CompressedFrame.parse(
        input,
        &bool_dec,
        &dec.probs,
        &dec.lf_deltas,
        &dec.feature_data,
    );

    if (compressed_frame.isKeyframe()) {
        const mbs_count = compressed_frame.macroblockCount();
        if (dec.macroblocks.len != mbs_count) {
            var macroblocks: Macroblock.List = try .initCapacity(dec.allocator, mbs_count);
            macroblocks.len = mbs_count;
            dec.macroblocks.deinit(dec.allocator);
            dec.macroblocks = macroblocks;
        }

        dec.width = compressed_frame.width;
        dec.height = compressed_frame.height;
    } else {
        // Only empty before the first keyframe; after it every reference slot is set.
        if (dec.ref_frames[@backingInt(vp8.ReferenceFrame.last)] == no_frame) return error.NoReferenceFrame;
        compressed_frame.width = dec.width;
        compressed_frame.height = dec.height;
    }

    dec.unrefFrame(.intra);
    const frame, const frame_index = try dec.allocFrame(&compressed_frame);
    errdefer frame.unref();

    const mb_cols = compressed_frame.mbCols();
    const mb_rows = compressed_frame.mbRows();
    const macroblocks = dec.macroblocks.slice();
    try compressed_frame.parseMacroblocks(&bool_dec, macroblocks, &dec.probs);
    const bases = macroblocks.items(.base);

    var max_partitions: [8][]const u8 = undefined;
    const partitions = try compressed_frame.getPartitions(&max_partitions);

    var factors: [4][6]u16 = undefined;
    compressed_frame.buildQuantizationFactors(&factors, &dec.feature_data);

    // Shared by all partitions: row r only reads what row r - 1 wrote.
    var above: [1024][9]bool = @splat(@splat(false));
    var partition_decoders: [8]@import("partition_decoder.zig") = undefined;
    for (partitions, 0..) |data, i| {
        partition_decoders[i] = .init(data, &factors, &dec.probs.coeff_probs, &above);
    }

    var lf_levels: [4][4][4]u7 = undefined;
    const apply_loop_filter = compressed_frame.header.loop_filter_level != 0;
    if (apply_loop_filter) compressed_frame.buildLoopFilterLevels(&lf_levels, &dec.feature_data);

    var planes = frame.visiblePlanes();
    const slice = dec.macroblocks.slice();
    const stride = frame.stride();
    const pad_frame = compressed_frame.updatesReference();
    for (0..mb_rows + 1) |r| {
        if (r != mb_rows) for (0..mb_cols) |c| {
            const idx = r * mb_cols + c;
            const base = bases[idx];

            const ref_frame = if (base.isInter())
                &dec.frames[dec.ref_frames[@backingInt(bases[idx].reference_frame)]]
            else
                null;

            partition_decoders[r % partitions.len].decodeMacroblock(
                frame,
                ref_frame,
                slice,
                idx,
                @intCast(mb_cols),
                compressed_frame.tag.version,
            );
        };

        if (apply_loop_filter and r > 0) {
            LoopFilter.filterRow(&planes, &compressed_frame, bases, &lf_levels, @intCast(r - 1), stride);
        }

        if (pad_frame and r > 1) {
            const row: u16 = @intCast((r - 2) * 16);
            frame.padLeftRight(row, row + 16);
        }
    }

    if (pad_frame) {
        frame.padLeftRight(@intCast((mb_rows - 1) * 16), @intCast(mb_rows * 16));
        frame.padTopBottom();
    }

    if (!compressed_frame.header.refresh_entropy_probs) {
        dec.probs = if (compressed_frame.tag.frame_type == .keyframe) .default else old_probs;
    }

    dec.refreshFrames(&compressed_frame, frame, frame_index);
    return if (compressed_frame.tag.show_frame) frame.view(
        compressed_frame.getWidth(),
        compressed_frame.getHeight(),
    ) else null;
}

fn allocFrame(dec: *Decoder, compressed_frame: *const CompressedFrame) !struct { *Frame, u2 } {
    for (&dec.frames, 0..) |*frame, idx| if (frame.isFree()) {
        try frame.ensureSize(dec.allocator, compressed_frame.getWidth(), compressed_frame.getHeight());
        frame.ref();
        return .{ frame, @intCast(idx) };
    };

    // Should never happen, since the VP8 spec only allows 3 reference frames.
    unreachable;
}

fn refreshFrames(dec: *Decoder, compressed_frame: *const CompressedFrame, frame: *Frame, frame_index: u2) void {
    if (compressed_frame.isKeyframe()) {
        dec.unrefFrame(.last);
        dec.unrefFrame(.golden);
        dec.unrefFrame(.altref);

        for (1..4) |i| {
            dec.ref_frames[i] = frame_index;
            frame.ref();
        }
    } else {
        const interframe = compressed_frame.header.interframe.?;
        switch (interframe.copy_buffer_to_alternate) {
            .last_frame => dec.copyFrame(.last, .altref),
            .golden_frame => dec.copyFrame(.golden, .altref),
            else => {},
        }

        switch (interframe.copy_buffer_to_golden) {
            .last_frame => dec.copyFrame(.last, .golden),
            .alternate_frame => dec.copyFrame(.altref, .golden),
            else => {},
        }

        if (interframe.refresh_golden_frame) dec.replaceFrame(.golden, frame_index);
        if (interframe.refresh_alternate_frame) dec.replaceFrame(.altref, frame_index);
        if (interframe.refresh_last) dec.replaceFrame(.last, frame_index);
    }

    // Takes over allocFrame's reference; released at the start of the next decode.
    dec.ref_frames[@backingInt(vp8.ReferenceFrame.intra)] = frame_index;
}

fn copyFrame(dec: *Decoder, ref1: vp8.ReferenceFrame, ref2: vp8.ReferenceFrame) void {
    // Ref the source before releasing the destination, in case they share a buffer.
    const src_index = dec.ref_frames[@backingInt(ref1)];
    dec.frames[src_index].ref();
    dec.unrefFrame(ref2);
    dec.ref_frames[@backingInt(ref2)] = src_index;
}

fn replaceFrame(dec: *Decoder, ref: vp8.ReferenceFrame, frame_index: u2) void {
    const index = @backingInt(ref);
    dec.frames[dec.ref_frames[index]].unref();
    dec.ref_frames[index] = frame_index;
    dec.frames[frame_index].ref();
}

fn unrefFrame(dec: *Decoder, ref: vp8.ReferenceFrame) void {
    const index = @backingInt(ref);
    if (dec.ref_frames[index] == no_frame) return;
    dec.frames[dec.ref_frames[index]].unref();
    dec.ref_frames[index] = no_frame;
}

const testing = std.testing;
const ivf = @import("ivf");

fn expectSequence(dec: *Decoder, sequence: []const u8, width: u32, height: u32) !void {
    var path_buf: [256]u8 = undefined;
    const dir = std.Io.Dir.cwd();
    var file = try dir.openFile(testing.io, try std.fmt.bufPrint(&path_buf, "fixtures/vp8/sequences/{s}.ivf", .{sequence}), .{});
    defer file.close(testing.io);
    var read_buf: [4096]u8 = undefined;
    var file_reader = file.readerStreaming(testing.io, &read_buf);
    var ivf_reader: ivf.Reader = try .init(&file_reader.interface);
    // One line per shown frame: MD5 of the visible Y, U and V planes.
    const md5s = try dir.readFileAlloc(testing.io, try std.fmt.bufPrint(&path_buf, "fixtures/vp8/sequences/{s}.md5", .{sequence}), testing.allocator, .unlimited);
    defer testing.allocator.free(md5s);
    var lines = std.mem.tokenizeScalar(u8, md5s, '\n');

    var frame_index: usize = 0;
    while (try ivf_reader.next(testing.allocator)) |packet_| : (frame_index += 1) {
        var packet = packet_;
        defer packet.deinit(testing.allocator);
        const data = packet.data;
        errdefer std.debug.print("{s}: frame {d}\n", .{ sequence, frame_index });

        const view = try dec.decode(data) orelse continue;
        try testing.expectEqual(width, view.width);
        try testing.expectEqual(height, view.height);

        const line = lines.next() orelse return error.TestUnexpectedResult;
        var expected = std.mem.tokenizeScalar(u8, line, ' ');
        const chroma_width = @divCeil(view.width, 2);
        const chroma_height = @divCeil(view.height, 2);
        const sizes = [3][2]u32{
            .{ view.width, view.height },
            .{ chroma_width, chroma_height },
            .{ chroma_width, chroma_height },
        };
        for (view.planes, view.strides, sizes, "YUV") |plane, stride, plane_size, name| {
            errdefer std.debug.print("plane {c}\n", .{name});
            var md5: std.crypto.hash.Md5 = .init(.{});
            for (0..plane_size[1]) |y| md5.update(plane[y * stride ..][0..plane_size[0]]);
            const digest = std.fmt.bytesToHex(md5.finalResult(), .lower);
            try testing.expectEqualStrings(expected.next().?, &digest);
        }
    }
    try testing.expectEqual(null, lines.next());
}

test "decode matches ffmpeg with loop filter" {
    const fixtures = [_]struct { name: []const u8, width: usize, height: usize }{
        .{ .name = "keyframe_176x144", .width = 176, .height = 144 },
        .{ .name = "keyframe_176x144_segmentation", .width = 176, .height = 144 },
        .{ .name = "keyframe_176x144_testsrc2", .width = 176, .height = 144 },
        .{ .name = "keyframe_33x17", .width = 33, .height = 17 },
        .{ .name = "keyframe_640x480_simple_filter", .width = 640, .height = 480 },
    };

    for (fixtures) |fixture| {
        errdefer std.debug.print("fixture: {s}\n", .{fixture.name});

        var path_buf: [256]u8 = undefined;
        const dir = std.Io.Dir.cwd();
        const data = try dir.readFileAlloc(testing.io, try std.fmt.bufPrint(&path_buf, "fixtures/vp8/{s}.vp8", .{fixture.name}), testing.allocator, .unlimited);
        defer testing.allocator.free(data);
        const yuv = try dir.readFileAlloc(testing.io, try std.fmt.bufPrint(&path_buf, "fixtures/vp8/{s}_lf.yuv", .{fixture.name}), testing.allocator, .unlimited);
        defer testing.allocator.free(yuv);

        var dec = Decoder.init(testing.allocator);
        defer dec.deinit();
        // Keyframes are always shown.
        const view = (try dec.decode(data)).?;
        try testing.expectEqual(fixture.width, view.width);
        try testing.expectEqual(fixture.height, view.height);
        const chroma_width = @divCeil(view.width, 2);
        const chroma_height = @divCeil(view.height, 2);
        const sizes = [3][2]usize{
            .{ view.width, view.height },
            .{ chroma_width, chroma_height },
            .{ chroma_width, chroma_height },
        };

        var expected: []const u8 = yuv;
        for (view.planes, view.strides, sizes) |plane, stride, size| {
            for (0..size[1]) |y| {
                try testing.expectEqualSlices(u8, expected[y * size[0] ..][0..size[0]], plane[y * stride ..][0..size[0]]);
            }
            expected = expected[size[0] * size[1] ..];
        }
        try testing.expectEqual(0, expected.len);
    }
}

// fixtures/sequences/generate.sh lists what each sequence covers. One decoder runs through
// all of them: each starts with a keyframe, so this also covers size changes and state
// left over from the previous sequence.
test "interframe sequences match the reference decoders" {
    const sequences = [_]struct { name: []const u8, width: u32, height: u32 }{
        .{ .name = "v0_altref", .width = 176, .height = 144 },
        .{ .name = "v0_layers", .width = 99, .height = 75 },
        .{ .name = "v1_segments", .width = 176, .height = 144 },
        .{ .name = "v1_altref", .width = 176, .height = 144 },
        .{ .name = "v2", .width = 99, .height = 75 },
        .{ .name = "v3", .width = 176, .height = 144 },
        .{ .name = "v0_one_row", .width = 64, .height = 16 },
        .{ .name = "segmentation_176x144", .width = 176, .height = 144 },
    };

    var dec = Decoder.init(testing.allocator);
    defer dec.deinit();

    for (sequences) |sequence| try expectSequence(&dec, sequence.name, sequence.width, sequence.height);
}

test "reference counts match the slots pointing at each frame" {
    const dir = std.Io.Dir.cwd();
    const key = try dir.readFileAlloc(testing.io, "fixtures/vp8/keyframe_176x144.vp8", testing.allocator, .unlimited);
    defer testing.allocator.free(key);
    // All its macroblocks are intra, so it decodes without inter prediction.
    const inter = try dir.readFileAlloc(testing.io, "fixtures/vp8/interframe_176x144_intra.vp8", testing.allocator, .unlimited);
    defer testing.allocator.free(inter);

    var dec = Decoder.init(testing.allocator);
    defer dec.deinit();
    try testing.expectError(error.NoReferenceFrame, dec.decode(inter));

    for ([_][]const u8{ key, inter, inter, inter, key, inter, key }) |data| {
        _ = try dec.decode(data);

        var expected: [4]u8 = @splat(0);
        for (dec.ref_frames) |index| {
            if (index != no_frame) expected[index] += 1;
        }
        for (dec.frames, expected) |frame, count| try testing.expectEqual(count, frame.ref_count);
    }
}
