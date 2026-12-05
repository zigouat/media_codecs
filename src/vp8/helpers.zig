const std = @import("std");

const interleave_mask: [16]i32 = blk: {
    var mask: [16]i32 = undefined;
    for (0..8) |i| {
        mask[2 * i] = i;
        mask[2 * i + 1] = ~@as(i32, i);
    }
    break :blk mask;
};

const deinterleave_mask: [16]i32 = blk: {
    var mask: [16]i32 = undefined;
    for (0..8) |i| {
        mask[i] = 2 * i;
        mask[i + 8] = 2 * i + 1;
    }
    break :blk mask;
};

pub fn transpose(comptime len: u8, comptime T: type, rows: [len]@Vector(len, T)) [len]@Vector(len, T) {
    const stages = comptime std.math.log2_int(u8, len);
    var vectors = rows;

    inline for (0..stages) |stage| {
        const step = len >> stage;
        const dist = 1 << (stage + 1);
        const low_mask, const high_mask = comptime blk: {
            var low: [step]i32 = undefined;
            var high: [step]i32 = undefined;

            for (0..step / 2) |lane| {
                low[2 * lane] = lane;
                low[2 * lane + 1] = ~@as(i32, lane);
                high[2 * lane] = lane + step / 2;
                high[2 * lane + 1] = ~@as(i32, lane + step / 2);
            }
            break :blk .{ low, high };
        };

        const Lane = @Int(.unsigned, @bitSizeOf(T) * dist / 2);
        inline for (0..step / 2) |i| {
            const offset = i * dist;
            inline for (0..dist / 2) |j| {
                const first_index = offset + j;
                const second_index = offset + j + dist / 2;

                const a: @Vector(step, Lane) = @bitCast(vectors[first_index]);
                const b: @Vector(step, Lane) = @bitCast(vectors[second_index]);

                vectors[first_index] = @bitCast(@shuffle(Lane, a, b, low_mask));
                vectors[second_index] = @bitCast(@shuffle(Lane, a, b, high_mask));
            }
        }
    }

    var result: [len]@Vector(len, T) = undefined;
    inline for (0..len) |i| {
        const index = @as(@Int(.unsigned, stages), i);
        result[@bitReverse(index)] = vectors[index];
    }
    return result;
}

// 16 rows of 8 pixels as 8 columns of 16 lanes, lane i being row i: rows 0..7 come from
// `top` and rows 8..15 from `bottom`. Interleaving rows 2k and 2k + 1 makes each u16 lane
// a pair of rows, so an 8x8 u16 transpose leaves the columns in row order.
pub inline fn loadTransposed16x8(top: []const u8, top_offset: usize, bottom: []const u8, bottom_offset: usize, stride: usize) [8]@Vector(16, u8) {
    var pairs: [8]@Vector(8, u16) = undefined;
    for (0..4) |k| inline for (.{ .{ top, top_offset, 0 }, .{ bottom, bottom_offset, 4 } }) |half| {
        const plane, const start, const index = half;
        const even: @Vector(8, u8) = plane[start + 2 * k * stride ..][0..8].*;
        const odd: @Vector(8, u8) = plane[start + (2 * k + 1) * stride ..][0..8].*;
        pairs[index + k] = @bitCast(@shuffle(u8, even, odd, interleave_mask));
    };
    return @bitCast(transpose(8, u16, pairs));
}

pub inline fn storeTransposed16x8(top: []u8, top_offset: usize, bottom: []u8, bottom_offset: usize, stride: usize, columns: [8]@Vector(16, u8)) void {
    const pairs = transpose(8, u16, @bitCast(columns));
    for (0..4) |k| inline for (.{ .{ top, top_offset, 0 }, .{ bottom, bottom_offset, 4 } }) |half| {
        const plane, const start, const index = half;
        const bytes: @Vector(16, u8) = @bitCast(pairs[index + k]);
        const rows = @shuffle(u8, bytes, undefined, deinterleave_mask);
        plane[start + 2 * k * stride ..][0..8].* = std.simd.extract(rows, 0, 8);
        plane[start + (2 * k + 1) * stride ..][0..8].* = std.simd.extract(rows, 8, 8);
    };
}

pub inline fn idct(vec: [4]@Vector(4, i16), only_dc: bool) [4]@Vector(4, i16) {
    if (only_dc) {
        const dc: i32 = vec[0][0];
        return @splat(@splat(@truncate((dc + 4) >> 3)));
    }

    var vec2 = transpose(4, i16, idctStage(vec, false));
    vec2 = idctStage(vec2, true);
    return transpose(4, i16, vec2);
}

pub inline fn iwht(vec: [4]@Vector(4, i16)) [4]@Vector(4, i16) {
    var vec2 = transpose(4, i16, iwhtStage(vec, false));
    vec2 = iwhtStage(vec2, true);
    return transpose(4, i16, vec2);
}

fn idctStage(vec: [4]@Vector(4, i16), comptime horz: bool) [4]@Vector(4, i16) {
    const con1: @Vector(4, i16) = @splat(-30068);
    const con2: @Vector(4, i16) = @splat(20091);

    const a = vec[0] +% vec[2];
    const b = vec[0] -% vec[2];

    // In the RFC:
    // c = (x1 * 35468 >> 16) - (x3 + (x3 * 20091 >> 16));
    // Since at the end we'll truncate to i16, let's do the math in i16
    // c will become (x1 * (65536 - 35468) >> 16) - (x3 + (x3 * 20091 >> 16));
    // c = (x1 + (x1 * -30068 >> 16)) - (x3 + (x3 * 20091 >> 16)); since x1 * 65536 >> 16 = x1
    // Same thing with d.
    // LLVM will translate to pmulhw
    const c1: @Vector(4, i16) = @truncate(@as(@Vector(4, i32), vec[1]) * con1 >> @splat(16));
    const c2: @Vector(4, i16) = @truncate(@as(@Vector(4, i32), vec[3]) * con2 >> @splat(16));
    const c = vec[1] +% c1 -% (vec[3] +% c2);

    const d1: @Vector(4, i16) = @truncate(@as(@Vector(4, i32), vec[1]) * con2 >> @splat(16));
    const d2: @Vector(4, i16) = @truncate(@as(@Vector(4, i32), vec[3]) * con1 >> @splat(16));
    const d = vec[1] +% d1 +% (vec[3] +% d2);

    var result: [4]@Vector(4, i16) = undefined;
    if (horz) {
        const round: @Vector(4, i16) = @splat(4);
        result[0] = (a +% d +% round) >> @splat(3);
        result[1] = (b +% c +% round) >> @splat(3);
        result[2] = (b -% c +% round) >> @splat(3);
        result[3] = (a -% d +% round) >> @splat(3);
    } else {
        result[0] = a +% d;
        result[1] = b +% c;
        result[2] = b -% c;
        result[3] = a -% d;
    }
    return result;
}

fn iwhtStage(vec: [4]@Vector(4, i16), comptime horz: bool) [4]@Vector(4, i16) {
    const a = vec[0] +% vec[3];
    const b = vec[1] +% vec[2];
    const c = vec[1] -% vec[2];
    const d = vec[0] -% vec[3];

    var result: [4]@Vector(4, i16) = undefined;
    if (horz) {
        const round: @Vector(4, i16) = @splat(3);
        result[0] = (a +% b +% round) >> @splat(3);
        result[1] = (c +% d +% round) >> @splat(3);
        result[2] = (a -% b +% round) >> @splat(3);
        result[3] = (d -% c +% round) >> @splat(3);
    } else {
        result[0] = a +% b;
        result[1] = c +% d;
        result[2] = a -% b;
        result[3] = d -% c;
    }
    return result;
}

test "transpose matches a naive transpose on 4, 8 and 16 rows" {
    inline for ([_]u8{ 4, 8, 16 }) |len| {
        var rows: [len]@Vector(len, u8) = undefined;
        for (&rows, 0..) |*row, r| {
            var bytes: [len]u8 = undefined;
            for (&bytes, 0..) |*byte, c| byte.* = @intCast(r * len + c);
            row.* = bytes;
        }

        const columns = transpose(len, u8, rows);

        for (columns, 0..) |column, c| {
            const bytes: [len]u8 = column;
            for (bytes, 0..) |byte, r| try std.testing.expectEqual(@as(u8, @intCast(r * len + c)), byte);
        }
    }
}
