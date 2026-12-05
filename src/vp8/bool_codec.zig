//! VP8 boolean entropy coder (RFC 6386 section 7).
//! Every bool is coded with `prob`: the probability, out of 256, that it is 0.

const std = @import("std");

/// Writes bools into a caller-provided buffer. Call `flush` once at the end.
pub const Encoder = struct {
    /// Interval size, 128..255 between calls.
    range: u8,
    /// Interval start; its top byte is the next to be written.
    low: u32,
    /// Shifts left before the next byte is written.
    bit_count: u8,
    out: []u8,
    out_pos: u32,

    pub fn init(out: []u8) Encoder {
        return .{
            .low = 0,
            .range = std.math.maxInt(u8),
            .bit_count = 24,
            .out = out,
            .out_pos = 0,
        };
    }

    /// Writes `value`, where `prob` (1..255) is the probability that it is 0.
    pub fn writeBool(self: *Encoder, value: u1, prob: u8) void {
        const split: u8 = @intCast(1 + (@as(u16, self.range - 1) * prob >> 8));
        switch (value) {
            0 => self.range = split,
            1 => {
                self.low += split;
                self.range -= split;
            },
        }

        while (self.range < 128) {
            if ((self.low & 0x80000000) != 0) self.addCarry();

            self.range <<= 1;
            self.low <<= 1;
            self.bit_count -= 1;
            if (self.bit_count == 0) {
                self.out[self.out_pos] = @intCast(self.low >> 24);
                self.low &= 0x00FFFFFF;
                self.bit_count = 8;
                self.out_pos += 1;
            }
        }
    }

    /// Writes `value` MSB first at prob 128. RFC 6386 `L(n)` is `writeLiteral(u{n}, v)`.
    pub fn writeLiteral(self: *Encoder, comptime T: type, value: T) void {
        const n = comptime literalBits(T, .unsigned);
        const v: u32 = value;
        inline for (0..n) |k| self.writeBool(@truncate(v >> (n - 1 - k)), 128);
    }

    /// Writes `flag` as one bool at prob 128.
    pub fn writeFlag(self: *Encoder, flag: bool) void {
        self.writeBool(@intFromBool(flag), 128);
    }

    /// Writes |value| then a sign bit (1 = negative). RFC 6386 `L(n)` + sign is
    /// `writeSigned(i{n+1}, v)`. `minInt(T)` can't be encoded; it panics in safe builds.
    pub fn writeSigned(self: *Encoder, comptime T: type, value: T) void {
        const Magnitude = @Int(.unsigned, literalBits(T, .signed));
        self.writeLiteral(Magnitude, @intCast(@abs(value)));
        self.writeFlag(value < 0);
    }

    /// Writes the last 4 bytes and returns the whole stream. Call once.
    pub fn flush(self: *Encoder) []const u8 {
        const c = self.bit_count;
        var v = self.low;
        if ((v & @as(u32, 1) << @intCast(32 - c)) != 0) self.addCarry();

        v <<= @intCast((c & 7) + 8 * (c >> 3));
        std.mem.writeInt(u32, self.out[self.out_pos..][0..4], v, .big);
        self.out_pos += 4;
        return self.out[0..self.out_pos];
    }

    /// Adds 1 to the bytes already written, carrying through 0xFF bytes.
    fn addCarry(self: *Encoder) void {
        var temp_pos = self.out_pos - 1;
        while (self.out[temp_pos] == 0xFF) : (temp_pos -= 1) self.out[temp_pos] = 0;
        self.out[temp_pos] += 1;
    }

    fn expectEncoding(v: TestVector) !void {
        std.debug.assert(v.bits.len == v.probs.len);
        var buf: [64]u8 = undefined;
        var encoder = Encoder.init(&buf);
        for (v.bits, v.probs) |bit, prob| encoder.writeBool(bit, prob);
        try std.testing.expectEqualSlices(u8, v.bytes, encoder.flush());
    }

    test "known vector: empty stream" {
        try expectEncoding(test_vectors.empty);
    }

    test "known vector: sparse ones, prob 192" {
        try expectEncoding(test_vectors.sparse_ones_p192);
    }

    test "known vector: all ones, prob 128" {
        try expectEncoding(test_vectors.all_ones_p128);
    }

    test "known vector: all zeros, prob 128" {
        try expectEncoding(test_vectors.all_zeros_p128);
    }

    test "known vector: alternating bits, probs spanning 1..255" {
        try expectEncoding(test_vectors.alternating_mixed_probs);
    }

    test "known vector: carry propagated during writeBool" {
        try expectEncoding(test_vectors.carry_in_write);
    }

    test "known vector: carry propagated during flush" {
        try expectEncoding(test_vectors.carry_in_flush);
    }

    test "known vector: header literals" {
        try expectEncoding(test_vectors.header_literals);
    }

    test "literal writers produce the header_literals vector" {
        var buf: [64]u8 = undefined;
        var encoder = Encoder.init(&buf);
        writeHeaderLiterals(&encoder);
        try std.testing.expectEqualSlices(u8, test_vectors.header_literals.bytes, encoder.flush());
    }

    // A carry rippling through 0xFF bytes is too rare to hit with a short stream
    // (none found in millions of random reference-encoder runs), so exercise it directly.
    test "addCarry ripples through 0xFF bytes" {
        var buf = [_]u8{ 0x12, 0xff, 0xff, 0x00 };
        var encoder = Encoder.init(&buf);
        encoder.out_pos = 3;
        encoder.addCarry();
        try std.testing.expectEqualSlices(u8, &.{ 0x13, 0x00, 0x00, 0x00 }, &buf);
    }
};

/// Reads bools from a byte slice. Reading past the end sees zero bytes.
pub const Decoder = struct {
    in: []const u8,
    in_pos: usize,
    /// Interval size, 128..255 between calls. u32 rather than u8 keeps
    /// zero-extensions off the per-bool dependency chain.
    range: u32,
    /// Input bits, MSB-aligned; the top `bit_count + 8` bits are loaded.
    value: Window,
    // Loaded bits in `value` minus 8, so a refill is due when it goes negative:
    // the subtraction in normalize sets that flag, no separate compare against 8.
    bit_count: i8,

    const Window = usize;
    const window_bits = @bitSizeOf(Window);

    pub fn init(input: []const u8) Decoder {
        var dec = Decoder{
            .in = input,
            .in_pos = 0,
            .range = std.math.maxInt(u8),
            .value = 0,
            .bit_count = -8,
        };
        dec.refill();
        return dec;
    }

    /// Reads a bool, where `prob` is the probability that it is 0.
    pub fn readBool(dec: *Decoder, prob: u8) u1 {
        if (dec.bit_count < 0) {
            @branchHint(.unlikely);
            dec.refill();
        }

        const split: u32 = 1 + ((dec.range - 1) * prob >> 8);
        const big_split = @as(Window, split) << @intCast(window_bits - 8);

        const ret: u1 = blk: {
            if (dec.value >= big_split) {
                dec.range -= split;
                dec.value -= big_split;
                break :blk 1;
            } else {
                dec.range = split;
                break :blk 0;
            }
        };

        dec.normalize();
        return ret;
    }

    /// `readBool` for callers that branch on the bit: one subtraction decides it,
    /// and each side updates and normalises only its own state.
    pub inline fn readBoolBranchy(dec: *Decoder, prob: u8) bool {
        if (dec.bit_count < 0) {
            @branchHint(.unlikely);
            dec.refill();
        }
        const split: u32 = 1 + ((dec.range - 1) * prob >> 8);
        const big_split = @as(Window, split) << @intCast(window_bits - 8);
        const diff, const borrow = @subWithOverflow(dec.value, big_split);
        if (borrow == 0) {
            dec.range -= split;
            dec.value = diff;
            dec.normalize();
            return true;
        }
        dec.range = split;
        dec.normalize();
        return false;
    }

    pub inline fn readHalf(dec: *Decoder) u1 {
        if (dec.bit_count < 0) {
            @branchHint(.unlikely);
            dec.refill();
        }
        const split: u32 = (dec.range + 1) >> 1;
        const big_split = @as(Window, split) << @intCast(window_bits - 8);
        const ret: u1 = blk: {
            if (dec.value >= big_split) {
                dec.range -= split;
                dec.value -= big_split;
                break :blk 1;
            } else {
                dec.range = split;
                break :blk 0;
            }
        };
        dec.normalize();
        return ret;
    }

    /// Reads a `T` MSB first at prob 128. RFC 6386 `L(n)` is `readLiteral(u{n})`.
    pub fn readLiteral(dec: *Decoder, comptime T: type) T {
        const n = comptime literalBits(T, .unsigned);
        var ret: u32 = 0;
        inline for (0..n) |_| ret = (ret << 1) | dec.readBool(128);
        return @intCast(ret);
    }

    /// Reads one bool at prob 128 as a flag.
    pub fn readFlag(dec: *Decoder) bool {
        return dec.readBool(128) == 1;
    }

    /// Reads a magnitude then a sign bit (1 = negative). RFC 6386 `L(n)` + sign
    /// is `readSigned(i{n+1})`, e.g. `y_dc_delta` (L(4) + sign) is `readSigned(i5)`.
    pub fn readSigned(dec: *Decoder, comptime T: type) T {
        const Magnitude = @Int(.unsigned, literalBits(T, .signed));
        const magnitude: T = dec.readLiteral(Magnitude);
        return if (dec.readFlag()) -magnitude else magnitude;
    }

    pub fn readTree(dec: *Decoder, tree: []const i8, prob: []const u8) u8 {
        return dec.readTreeFrom(tree, prob, 0);
    }

    /// `readTreeFrom` with the tree walked at compile time, so every node is a direct branch.
    pub inline fn readTreeComptime(dec: *Decoder, comptime tree: []const i8, probs: []const u8, comptime node: u8) u8 {
        if (!dec.readBoolBranchy(probs[node >> 1])) {
            const next = comptime tree[node];
            if (next <= 0) return comptime @abs(next);
            return dec.readTreeComptime(tree, probs, next);
        } else {
            const next = comptime tree[node + 1];
            if (next <= 0) return comptime @abs(next);
            return dec.readTreeComptime(tree, probs, next);
        }
    }

    pub fn readTreeFrom(dec: *Decoder, tree: []const i8, probs: []const u8, start: u8) u8 {
        var node: usize = start;
        while (true) {
            const next = tree[node + dec.readBool(probs[node >> 1])];
            if (next <= 0) return @abs(next);
            node = @intCast(next);
        }
    }

    // Normalise range back to 128..255. range is 1..255, so @clz on the u32
    // always counts 24 zeros above the low byte; the rest is the shift.
    inline fn normalize(dec: *Decoder) void {
        // Kept as u32: narrowing to u5/u6 makes LLVM mask it on every bool.
        const shift: u32 = @as(u32, @clz(dec.range)) - 24;
        dec.range <<= @intCast(shift);
        dec.value <<= @intCast(shift);
        dec.bit_count -= @intCast(shift);
    }

    /// Loads as many whole input bytes as fit below the loaded bits.
    inline fn refill(dec: *Decoder) void {
        const loaded: u8 = @intCast(dec.bit_count + 8);
        const bytes = (window_bits - loaded) / 8;
        if (dec.in_pos + bytes < dec.in.len) {
            @branchHint(.likely);
            const chunk = std.mem.readInt(Window, dec.in[dec.in_pos..][0..@sizeOf(Window)], .big);
            dec.value |= chunk >> @intCast(loaded);
        } else {
            dec.value = refillTail(dec.in, dec.in_pos, loaded, dec.value);
        }
        dec.in_pos +|= bytes;
        dec.bit_count += @intCast(bytes * 8);
    }

    // Cold tail of `refill`, kept out of line so it isn't unrolled at every inlined
    // readBool. Takes values, not `*Decoder`, so the decoder can stay in registers.
    noinline fn refillTail(in: []const u8, in_pos: usize, bit_count: u8, value: Window) Window {
        @branchHint(.cold);
        var v = value;
        const bytes = (window_bits - bit_count) / 8;
        for (0..bytes) |i| {
            const pos = in_pos + i;
            const byte: Window = if (pos < in.len) in[pos] else 0;
            const shift_pos = window_bits - 8 * (i + 1) - bit_count;
            v |= byte << @intCast(shift_pos);
        }
        return v;
    }

    fn expectDecoding(v: TestVector) !void {
        std.debug.assert(v.bits.len == v.probs.len);
        var decoder = Decoder.init(v.bytes);
        for (v.bits, v.probs, 0..) |bit, prob, i| {
            errdefer std.debug.print("mismatch at bit {d}\n", .{i});
            try std.testing.expectEqual(bit, decoder.readBool(prob));
        }
    }

    test "known vectors decode to their input bits" {
        const names = .{
            "empty",                   "sparse_ones_p192", "all_ones_p128",  "all_zeros_p128",
            "alternating_mixed_probs", "carry_in_write",   "carry_in_flush", "header_literals",
        };
        inline for (names) |name| {
            errdefer std.debug.print("vector: {s}\n", .{name});
            try expectDecoding(@field(test_vectors, name));
        }
    }

    test "round trip with random bits and probabilities" {
        const max_bits = 10_000;
        var bits: [max_bits]u1 = undefined;
        var probs: [max_bits]u8 = undefined;
        // A bool costs at most 8 bits, plus the 4-byte flush.
        var buf: [max_bits + 8]u8 = undefined;

        var prng = std.Random.DefaultPrng.init(0x5650_3800);
        const rnd = prng.random();
        for (0..200) |iter| {
            const n = rnd.uintAtMost(usize, max_bits);
            for (bits[0..n], probs[0..n]) |*bit, *prob| {
                prob.* = switch (iter % 4) {
                    0 => rnd.intRangeAtMost(u8, 1, 255),
                    1 => 1,
                    2 => 255,
                    // Bits drawn from the model's own distribution, as a real encoder would see.
                    else => rnd.intRangeAtMost(u8, 1, 255),
                };
                bit.* = if (iter % 4 == 3) @intFromBool(rnd.int(u8) >= prob.*) else rnd.int(u1);
            }

            var encoder = Encoder.init(&buf);
            for (bits[0..n], probs[0..n]) |bit, prob| encoder.writeBool(bit, prob);
            const encoded = encoder.flush();

            var decoder = Decoder.init(encoded);
            for (bits[0..n], probs[0..n], 0..) |bit, prob, i| {
                errdefer std.debug.print("iteration {d}, bit {d} of {d}\n", .{ iter, i, n });
                try std.testing.expectEqual(bit, decoder.readBool(prob));
            }
        }
    }

    test "reads past the end of input behave as zero bytes" {
        const zeros: [64]u8 = @splat(0);
        const truncated = [_]u8{ 0x12, 0x34, 0x56 };
        const padded = truncated ++ zeros;

        const cases = [_][2][]const u8{
            .{ &.{}, &zeros },
            .{ &.{0xab}, &([_]u8{0xab} ++ zeros) },
            .{ &truncated, &padded },
        };
        for (cases) |case| {
            var short = Decoder.init(case[0]);
            var full = Decoder.init(case[1]);
            for (0..200) |i| {
                const prob: u8 = @intCast(1 + (i * 97) % 255);
                try std.testing.expectEqual(full.readBool(prob), short.readBool(prob));
            }
        }
    }

    test "literal readers decode the header_literals vector" {
        var dec = Decoder.init(test_vectors.header_literals.bytes);
        try std.testing.expectEqual(@as(u7, 90), dec.readLiteral(u7));
        try std.testing.expectEqual(true, dec.readFlag());
        try std.testing.expectEqual(@as(i5, 9), dec.readSigned(i5));
        try std.testing.expectEqual(@as(i7, -37), dec.readSigned(i7));
        try std.testing.expectEqual(@as(u8, 0xc3), dec.readLiteral(u8));
        try std.testing.expectEqual(@as(i8, 0), dec.readSigned(i8));
        try std.testing.expectEqual(false, dec.readFlag());
    }

    test "literal round trip for every width, interleaved with other bools" {
        var buf: [4096]u8 = undefined;
        var encoder = Encoder.init(&buf);
        var prng = std.Random.DefaultPrng.init(0x4c49_5445);
        const rnd = prng.random();

        // The same seed replays the same values and interleaved bools when reading.
        const Pass = struct {
            fn values(comptime T: type, r: std.Random) [6]T {
                const max = std.math.maxInt(T);
                return .{ 0, 1 & max, max, max / 2, @truncate(0x5555_5555), r.int(T) };
            }
        };

        inline for (1..33) |n| {
            const T = @Int(.unsigned, n);
            for (Pass.values(T, rnd)) |v| {
                encoder.writeLiteral(T, v);
                // A bool at a non-128 probability between literals checks the
                // coder state carries over correctly.
                encoder.writeBool(rnd.int(u1), rnd.intRangeAtMost(u8, 1, 255));
            }
        }
        var dec = Decoder.init(encoder.flush());

        prng = std.Random.DefaultPrng.init(0x4c49_5445);
        inline for (1..33) |n| {
            const T = @Int(.unsigned, n);
            for (Pass.values(T, rnd)) |v| {
                errdefer std.debug.print("{s}, value {d}\n", .{ @typeName(T), v });
                try std.testing.expectEqual(v, dec.readLiteral(T));
                const bit = rnd.int(u1);
                try std.testing.expectEqual(bit, dec.readBool(rnd.intRangeAtMost(u8, 1, 255)));
            }
        }
    }

    test "signed literal round trip" {
        // Magnitudes of 1, 4, 6, 7 and 31 bits: i5, i7 and i8 are the VP8 header deltas.
        const types = .{ i2, i5, i7, i8, i32 };
        const Pass = struct {
            fn values(comptime T: type) [7]T {
                const max = std.math.maxInt(T);
                return .{ 0, 1, -1, max, -max, @divTrunc(max, 3), -@divTrunc(max, 3) };
            }
        };

        var buf: [1024]u8 = undefined;
        var encoder = Encoder.init(&buf);
        inline for (types) |T| {
            for (Pass.values(T)) |v| encoder.writeSigned(T, v);
        }
        var dec = Decoder.init(encoder.flush());
        inline for (types) |T| {
            for (Pass.values(T)) |v| {
                errdefer std.debug.print("{s}, value {d}\n", .{ @typeName(T), v });
                try std.testing.expectEqual(v, dec.readSigned(T));
            }
        }
    }

    test "signed literal with zero magnitude and sign bit set reads as 0" {
        var buf: [16]u8 = undefined;
        var encoder = Encoder.init(&buf);
        encoder.writeLiteral(u4, 0);
        encoder.writeFlag(true); // "-0": writeSigned never emits it, but a stream can.
        var dec = Decoder.init(encoder.flush());
        try std.testing.expectEqual(@as(i5, 0), dec.readSigned(i5));
    }
};

/// Magnitude bits of a literal of type `T`: all of an unsigned `T`, all but the
/// sign bit of a signed one. Rejects other types and widths outside 1..32.
fn literalBits(comptime T: type, comptime signedness: std.builtin.Signedness) u16 {
    const info = @typeInfo(T);
    if (info != .int or info.int.signedness != signedness) {
        const article = if (signedness == .signed) "a " else "an ";
        @compileError("expected " ++ article ++ @tagName(signedness) ++ " integer type, got " ++ @typeName(T));
    }
    const n = if (signedness == .signed) info.int.bits - 1 else info.int.bits;
    if (n < 1 or n > 32) {
        @compileError(@typeName(T) ++ " gives a literal outside 1..32 bits");
    }
    return n;
}

/// Writes the field sequence behind `test_vectors.header_literals`.
fn writeHeaderLiterals(encoder: *Encoder) void {
    encoder.writeLiteral(u7, 90);
    encoder.writeFlag(true);
    encoder.writeSigned(i5, 9);
    encoder.writeSigned(i7, -37);
    encoder.writeLiteral(u8, 0xc3);
    encoder.writeSigned(i8, 0);
    encoder.writeFlag(false);
}

const TestVector = struct {
    bits: []const u1,
    probs: []const u8,
    bytes: []const u8,
};

fn fill(comptime n: usize, value: anytype) [n]@TypeOf(value) {
    return @splat(value);
}

// Known-answer vectors shared by the encoder and decoder tests. Expected bytes were
// generated with the reference bool encoder from RFC 6386 section 7.3
// (write_bool / flush_bool_encoder).
const test_vectors = struct {
    pub const empty: TestVector = .{
        .bits = &.{},
        .probs = &.{},
        .bytes = &.{ 0x00, 0x00, 0x00, 0x00 },
    };

    pub const sparse_ones_p192: TestVector = blk: {
        const bits = [_]u1{
            0, 0, 0, 0, 1, 0, 1, 0, 1, 0,
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            1, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        };
        const probs = fill(bits.len, @as(u8, 192));
        break :blk .{ .bits = &bits, .probs = &probs, .bytes = &.{ 0x49, 0x61, 0x90, 0x00, 0x00 } };
    };

    pub const all_ones_p128: TestVector = blk: {
        const bits = fill(16, @as(u1, 1));
        const probs = fill(16, @as(u8, 128));
        break :blk .{ .bits = &bits, .probs = &probs, .bytes = &.{ 0xfe, 0xff, 0x02, 0x00 } };
    };

    pub const all_zeros_p128: TestVector = blk: {
        const bits = fill(16, @as(u1, 0));
        const probs = fill(16, @as(u8, 128));
        break :blk .{ .bits = &bits, .probs = &probs, .bytes = &.{ 0x00, 0x00, 0x00, 0x00 } };
    };

    pub const alternating_mixed_probs: TestVector = blk: {
        var bits: [64]u1 = undefined;
        var probs: [64]u8 = undefined;
        for (0..64) |i| {
            bits[i] = @intCast(i & 1);
            probs[i] = @intCast(1 + (i * 37) % 255);
        }
        const final_bits = bits;
        const final_probs = probs;
        break :blk .{
            .bits = &final_bits,
            .probs = &final_probs,
            .bytes = &.{ 0x00, 0x51, 0xd8, 0x09, 0x03, 0x73, 0x49, 0xa8, 0x2a, 0x67, 0x2a, 0xc3, 0xc0 },
        };
    };

    pub const carry_in_write: TestVector = .{
        .bits = &.{ 0, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 1 },
        .probs = &.{ 13, 85, 226, 136, 157, 51, 78, 235, 34, 200, 119, 138, 244, 30, 120, 70, 171, 241 },
        .bytes = &.{ 0x04, 0x00, 0x00, 0xad, 0xce, 0x00 },
    };

    pub const carry_in_flush: TestVector = .{
        .bits = &.{
            1, 0, 1, 1, 0, 0, 0, 1, 1, 1, 0, 1, 0, 0, 1, 0, 1,
            1, 1, 1, 0, 0, 0, 1, 0, 1, 1, 0, 0, 0, 0, 1, 0,
        },
        .probs = &.{
            110, 173, 102, 39,  134, 231, 173, 95, 203, 1,  37,  7,   186, 57,  120, 166, 124,
            20,  155, 157, 248, 185, 84,  178, 90, 56,  48, 151, 243, 202, 234, 95,  167,
        },
        .bytes = &.{ 0xac, 0x00, 0x00, 0x01, 0x80 },
    };

    /// Header-style fields, each bit at prob 128, most significant bit first:
    /// L(7)=90, flag 1, signed L(4)=+9, signed L(6)=-37, L(8)=0xc3,
    /// signed L(7)=0, flag 0. Signed = magnitude then sign bit (1 = negative).
    pub const header_literals: TestVector = blk: {
        const bits = [_]u1{
            1, 0, 1, 1, 0, 1, 0, // 90
            1, // flag
            1, 0, 0, 1, 0, // +9
            1, 0, 0, 1, 0, 1, 1, // -37
            1, 1, 0, 0, 0, 0, 1, 1, // 0xc3
            0, 0, 0, 0, 0, 0, 0, 0, // 0 (sign 0)
            0, // flag
        };
        const probs = fill(bits.len, @as(u8, 128));
        break :blk .{ .bits = &bits, .probs = &probs, .bytes = &.{ 0xb5, 0x29, 0x92, 0xb7, 0xa0, 0x00 } };
    };
};

test {
    std.testing.refAllDecls(@This());
}
