# Media Codecs

Audio/Video codecs implemented in pure Zig, with no C dependencies.

> [!WARNING]
> This project is a work in progress. APIs is not finalized.

## Codecs

| Codec | Reference | Decode | Encode | Notes |
|-------|-----------|--------|--------|-------|
| VP8   | [RFC 6386](https://datatracker.ietf.org/doc/html/rfc6386) | ✅ | ❌ | Single-threaded for now |

## Installation

Requires Zig 0.17.1 or later.

Add the package to your `build.zig.zon`:

```sh
zig fetch --save git+https://github.com/zigouat/media_codecs
```

Then import the module in your `build.zig`:

```zig
const media_codecs = b.dependency("media_codecs", .{
    .target = target,
    .optimize = optimize,
});
exe.root_module.addImport("media_codecs", media_codecs.module("media_codecs"));
```

## Example

Decode a VP8 keyframe and print its dimensions:

```zig
const std = @import("std");
const vp8 = @import("media_codecs").vp8;

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const io = init.io;

    const data = try std.Io.Dir.cwd().readFileAlloc(io, "keyframe.vp8", allocator, .unlimited);
    defer allocator.free(data);

    var decoder = vp8.Decoder.init(allocator);
    defer decoder.deinit();

    // A keyframe is always shown, so a frame is returned.
    const frame = (try decoder.decode(data)).?;
    std.debug.print("decoded {d}x{d}\n", .{ frame.width, frame.height });

    // frame.planes holds the Y, U and V planes; each row is frame.strides[i] bytes apart.
}
```

