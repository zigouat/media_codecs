const std = @import("std");
const Macroblock = @import("vp8.zig").Macroblock;

pub fn predictBlock(comptime block_size: u8, mb_mode: Macroblock.ChromaMode, plane: []u8, stride: u32, row: u32, col: u32) void {
    const x = col * block_size;
    const y = row * block_size;
    var offset = @as(usize, y) * stride + x;

    const mode: Macroblock.ChromaMode = switch (mb_mode) {
        .tm => if (row == 0) .h else if (col == 0) .v else .tm,
        else => |m| m,
    };

    switch (mode) {
        .v => {
            // Vertical prediction: copy the pixels from the top row of the block above
            const above: [block_size]u8 = if (row == 0) @splat(127) else plane[offset - stride ..][0..block_size].*;
            for (0..block_size) |_| {
                plane[offset..][0..block_size].* = above;
                offset += stride;
            }
        },
        .h => {
            // Horizontal prediction: copy the pixels from the left column of the block to the left
            for (0..block_size) |_| {
                const left_pixel = if (col == 0) 129 else plane[offset - 1];
                plane[offset..][0..block_size].* = @splat(left_pixel);
                offset += stride;
            }
        },
        .dc => {
            const dc_value = dCValue(block_size, plane, stride, x, y);
            for (0..block_size) |_| {
                plane[offset..][0..block_size].* = @splat(dc_value);
                offset += stride;
            }
        },
        .tm => {
            const min: @Vector(block_size, i16) = @splat(0);
            const max: @Vector(block_size, i16) = @splat(255);

            const p: @Vector(block_size, i16) = @splat(plane[offset - stride - 1]);
            const above = @as(@Vector(block_size, i16), plane[offset - stride ..][0..block_size].*) - p;

            for (0..block_size) |_| {
                const left: @Vector(block_size, i16) = @splat(plane[offset - 1]);
                plane[offset..][0..block_size].* = @as(
                    @Vector(block_size, u8),
                    @intCast(std.math.clamp(above + left, min, max)),
                );
                offset += stride;
            }
        },
    }
}

// `edge` is the whole edge, bottom-left to above-right, padded with the last pixel at both ends:
// 0: L3, 1-4: L3 L2 L1 L0, 5: corner, 6-13: A0..A7, 14-15: A7.
pub fn predictIntraSubblock(mode: Macroblock.SubblockMode, pixels: [4]*[4]u8, edge: @Vector(16, u8)) void {
    const min: @Vector(4, i16) = @splat(0);
    const max: @Vector(4, i16) = @splat(255);

    switch (mode) {
        .dc => {
            // Left and above, without the corner.
            const sides = @shuffle(u8, edge, undefined, [8]i32{ 1, 2, 3, 4, 6, 7, 8, 9 });
            const v: u16 = (@reduce(.Add, @as(@Vector(8, u16), sides)) + 4) >> 3;
            for (0..4) |r| pixels[r].* = @splat(@intCast(v));
        },
        .tm => {
            const above: @Vector(4, i16) = std.simd.extract(edge, 6, 4);
            const vec_above = above - @as(@Vector(4, i16), @splat(edge[5]));
            inline for (0..4) |r| {
                const vec_left: @Vector(4, i16) = @splat(edge[4 - r]);
                pixels[r].* = @as(
                    @Vector(4, u8),
                    @intCast(std.math.clamp(vec_above + vec_left, min, max)),
                );
            }
        },
        // Only the directional modes need the edge averages.
        else => predictDirectional(mode, pixels, edge),
    }
}

inline fn predictDirectional(mode: Macroblock.SubblockMode, pixels: [4]*[4]u8, edge: @Vector(16, u8)) void {
    const e0: @Vector(16, u16) = edge;
    const e1: @Vector(16, u16) = std.simd.shiftElementsLeft(edge, 1, edge[15]);
    const e2: @Vector(16, u16) = std.simd.shiftElementsLeft(edge, 2, edge[15]);

    // a2[i] = avg2(edge[i], edge[i+1]), a3[i] = avg3(edge[i], edge[i+1], edge[i+2]).
    // Every directional mode reads its pixels from these two vectors.
    const a2: @Vector(16, u8) = @intCast((e0 + e1 + @as(@Vector(16, u16), @splat(1))) >> @splat(1));
    const a3: @Vector(16, u8) = @intCast((e0 + e1 + e1 + e2 + @as(@Vector(16, u16), @splat(2))) >> @splat(2));

    switch (mode) {
        .dc, .tm => unreachable,
        .ve => {
            const row = std.simd.extract(a3, 5, 4);
            for (pixels) |p| p.* = row;
        },
        .he => inline for (0..4) |r| {
            pixels[r].* = @splat(a3[3 - r]);
        },
        .ld => inline for (0..4) |r| {
            pixels[r].* = std.simd.extract(a3, 6 + r, 4);
        },
        .rd => inline for (0..4) |r| {
            pixels[r].* = std.simd.extract(a3, 4 - r, 4);
        },
        .vr => {
            pixels[0].* = std.simd.extract(a2, 5, 4);
            pixels[1].* = std.simd.extract(a3, 4, 4);
            pixels[2].* = .{ a3[3], a2[5], a2[6], a2[7] };
            pixels[3].* = .{ a3[2], a3[4], a3[5], a3[6] };
        },
        .vl => {
            pixels[0].* = std.simd.extract(a2, 6, 4);
            pixels[1].* = std.simd.extract(a3, 6, 4);
            pixels[2].* = .{ a2[7], a2[8], a2[9], a3[10] };
            pixels[3].* = .{ a3[7], a3[8], a3[9], a3[11] };
        },
        .hd => {
            pixels[3].* = .{ a2[1], a3[1], a2[2], a3[2] };
            pixels[2].* = .{ a2[2], a3[2], a2[3], a3[3] };
            pixels[1].* = .{ a2[3], a3[3], a2[4], a3[4] };
            pixels[0].* = .{ a2[4], a3[4], a3[5], a3[6] };
        },
        .hu => {
            pixels[0].* = .{ a2[3], a3[2], a2[2], a3[1] };
            pixels[1].* = .{ a2[2], a3[1], a2[1], a3[0] };
            pixels[2].* = .{ a2[1], a3[0], edge[0], edge[0] };
            pixels[3].* = @splat(edge[0]);
        },
    }
}

fn dCValue(comptime block_size: u8, pixels: []const u8, stride: u32, x: u32, y: u32) u8 {
    const base_shift: u5 = comptime std.math.log2_int(u8, block_size) - 1;
    var sum: u32 = 0;
    var shift = base_shift;
    var offset = @as(usize, y) * stride + x;

    if (y > 0) {
        const vec: @Vector(block_size, u16) = pixels[offset - stride ..][0..block_size].*;
        sum += @reduce(.Add, vec);
        shift += 1;
    }

    if (x > 0) {
        for (0..block_size) |_| {
            sum += pixels[offset - 1];
            offset += stride;
        }
        shift += 1;
    }

    if (shift == base_shift) return 128;
    return @intCast((sum + (@as(u32, 1) << (shift - 1))) >> shift);
}
