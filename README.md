# oxideav-webp

[![CI](https://github.com/OxideAV/oxideav-webp/actions/workflows/ci.yml/badge.svg)](https://github.com/OxideAV/oxideav-webp/actions/workflows/ci.yml) [![crates.io](https://img.shields.io/crates/v/oxideav-webp.svg)](https://crates.io/crates/oxideav-webp) [![docs.rs](https://docs.rs/oxideav-webp/badge.svg)](https://docs.rs/oxideav-webp) [![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Pure-Rust WebP image codec (RFC 9649: RIFF + VP8 + VP8L + VP8X + ALPH +
ANIM + ANMF). Decoder and encoder are both at production status, and the
crate follows the OxideAV **image-crate API contract**
(`IMAGE_CRATE_API.md` in the workspace): the same small standalone
vocabulary every OxideAV image crate exposes, usable without the
framework.

[Engineering notes](ENGINEERING.md) cover speed, quality, the lossy encoding ladder and fuzz testing.

The default `registry` feature connects this crate to OxideAV. The optional `simd` feature requires nightly Rust. See [benchmarks](BENCHMARKS.md) for the measured effect.

## Standalone use

```toml
[dependencies]
oxideav-webp = { version = "0.3.2", default-features = false }
```

```rust
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let bytes = std::fs::read("in.webp")?;
    if oxideav_webp::probe(&bytes) {
        let info = oxideav_webp::info(&bytes)?;         // header only: width, height, format, frames, alpha, icc/exif/xmp
        let img  = oxideav_webp::decode(&bytes)?;       // WebpImage in its native layout
        let rgba: Vec<u8> = img.to_rgba8();             // tightly packed RGBA, 4 × width bytes per row
        let (w, h) = (img.width(), img.height());

        let opts = oxideav_webp::EncodeOptions::default();            // lossless (VP8L)
        let out: Vec<u8> = oxideav_webp::encode_rgba8(w, h, &rgba, &opts)?;
        std::fs::write("out.webp", out)?;

        let lossy = oxideav_webp::EncodeOptions::default().with_quality(80.0); // lossy (VP8 + ALPH)
        let small = oxideav_webp::encode_rgba8(w, h, &rgba, &lossy)?;

        // Faster for a few percent more bytes, on at most four threads
        // (the bytes never depend on the thread count).
        let quick = lossy.clone().with_effort(1).with_threads(4);
        let small_fast = oxideav_webp::encode_rgba8(w, h, &rgba, &quick)?;
    }
    Ok(())
}
```

Root items, all available with `default-features = false`:

| Item | Signature |
|---|---|
| `probe` | `fn(&[u8]) -> bool` — `RIFF????WEBP` sniff, never panics |
| `info` | `fn(&[u8]) -> Result<ImageInfo, Error>` — dimensions, native `PixelFormat`, `frames`, `has_alpha`, `color`, `has_icc` / `has_exif` / `has_xmp`, plus `is_animated`, `is_lossy`, `loop_count`, `background_rgba` |
| `decode` / `decode_with` | `fn(&[u8]) -> Result<WebpImage, Error>` / `fn(&[u8], &DecodeOptions) -> …` — the primary image (an animation's first composited frame), native layout, `color` + `metadata` filled |
| `decode_rgb8` / `decode_rgba8` | `fn(&[u8]) -> Result<RgbImage, Error>` / `Result<RgbaImage, Error>` — `{ width, height, data }`, 3 / 4 bytes per pixel, tightly packed |
| `decode_all` / `decode_all_with` | `fn(&[u8]) -> Result<Vec<Frame>, Error>` — every frame of an animation composited onto the canvas per §2.7.1.1, `Frame { image, delay: Option<Duration> }`; a still yields one frame |
| `decode_from` | `fn<R: Read>(R) -> Result<WebpImage, Error>` |
| `encode` | `fn(&WebpImage, &EncodeOptions) -> Result<Vec<u8>, Error>` — writes the image as given; `Error::Unsupported` for a layout WebP cannot carry |
| `encode_rgb8` / `encode_rgba8` | `fn(u32, u32, &[u8], &EncodeOptions) -> Result<Vec<u8>, Error>` |
| `encode_to` | `fn<W: Write>(&WebpImage, &EncodeOptions, W) -> Result<(), Error>` |
| `encode_all` | `fn(&[Frame], &EncodeOptions) -> Result<Vec<u8>, Error>` — the mirror of `decode_all`: a still for one delay-less frame, otherwise an `ANIM` + `ANMF` animation of full-canvas `Rgba` frames — lossless by default (`decode_all(encode_all(f)) == f` for `Rgba` frames with whole-millisecond delays), lossy `VP8 ` (+ `ALPH`) frames with a `quality` |
| `encode_animation` | the WebP-specific depth name under `encode_all` — always an animation (and `encode_animation_frames` for positioned `AnimFrame`s with blend / dispose flags) |
| `read_metadata` | `fn(&[u8]) -> Result<Metadata, Error>` — `ICCP` / `EXIF` / `XMP ` payloads without decoding pixels |
| `WebpImage` | `{ width, height, format: PixelFormat, planes: Vec<Plane>, color: ColorInfo, metadata: Metadata, palette: None }` with `new` / `from_rgb8` / `from_rgba8` / `from_yuv420` (each `Result`, refusing a zero dimension or planes that do not fit the layout with `InvalidData`), `as_bytes` (packed layouts), `into_raw`, `to_rgb8`, `to_rgba8` |
| `PixelFormat` | `= WebpPixelFormat { Rgb24, Rgba, Yuv420P, Yuva420P }` — names mirror `oxideav_core::PixelFormat` |
| `Error` | `= WebpError { InvalidData(String), Unsupported(String), LimitExceeded(String), Io(io::Error), Eof, NeedMore }` |

## Framework use

```toml
[dependencies]
oxideav-webp = "0.3.2"      # default `registry` feature: pulls oxideav-core
```

```rust
use oxideav_core::RuntimeContext;

let mut ctx = RuntimeContext::new();
oxideav_webp::register(&mut ctx);
// ctx now exposes the "webp" decoder (claiming the `WEBP` FourCC), the
// "webp_vp8l" (lossless) and "webp_vp8" (lossy) encoders, and the "webp"
// container — demuxer, muxer, probe and the `.webp` extension — so the
// framework (and `oxideav-image`) opens and writes WebP files through the
// registry.  Piece-wise: register_codecs(&mut ctx.codecs) /
// register_containers(&mut ctx.containers).
```

The container (`oxideav_webp::container_registry`) declares one video
stream, time base **1/1000 s** (the RFC 9649 §2.7.1.1 `Frame Duration`
unit), `codec_id` `webp_vp8l` for a `VP8L` bitstream and `webp_vp8` for
`VP8 ` (an animation: its first frame's; all three registered decoders
accept either):

| File | Stream | Packets |
|---|---|---|
| Still | `width` / `height` / `pixel_format` / `color_signal` = what `info` reports (`Rgba` sRGB; `Yuv420P` / `Yuva420P` with the §2.5 limited-range BT.601 signal) | one packet holding the whole file, `pts 0` |
| Animation (`VP8X` `A` / `ANIM`) | `Rgba` sRGB, the `VP8X` canvas; `extradata` marks the stream as an animation (`container_registry::is_animation_stream`) | one packet per `ANMF` chunk, each a complete one-frame animated file (`VP8X` + `ANIM` + the original `ANMF`; packet 0 also carries `ICCP` / `EXIF` / `XMP `); `pts` cumulative, `duration` = the frame's `Frame Duration` in ms; only the first is a keyframe |

`Demuxer::metadata()` carries `("loop_count", n)` — the number of
plays, `0` = forever, the `ANIM` `Loop Count` as it is — and
`("background_color", "#RRGGBBAA")` from `ANIM`. The decoder reads the
`extradata` record: on an animation stream it composites every packet's
`ANMF` onto one persistent canvas, so the registry yields the same
frames as `decode_all`; without the record (any other producer of
`webp` packets) every packet is a whole file and an animated one yields
its first composited frame, as before. The muxer writes one packet
verbatim and merges several into one animated file at the chunk level
(no pixel is re-encoded): a demuxed packet contributes its `ANMF` as
is, a still from either encoder becomes a full-canvas `ANMF` with
blending off, packet durations become `Frame Duration`s, each `ANIM`
field comes from the first source that states it — `Muxer::set_metadata`
(`loop_count`, `background_color`; `carries_metadata_key` answers for
both), the stream's `loop_count` / `background_color` options, the
first packet's `ANIM` — else `0` / `#00000000`, and `ICCP` /
`EXIF` / `XMP ` from the first packet. Lossy (`webp_vp8`), lossless and
mixed frames therefore mux as they are (`encode_animation` codes every
frame from RGBA, all lossless or all lossy). `demux(mux(frames)) == frames` for full-canvas `Rgba`
frames; demux → mux → demux of any file reproduces its composited
frames, delays, loop count and background.

### Animation layers

By default an animation comes out composited and is written as full
canvases. The per-frame layer record of the image gateway — a frame
metadata blob of kind `image-layer`, 28 bytes: version, disposal,
blending, canvas size (`0` = the stream's), offset, the picture's own
size; `oxideav_webp::layer::LayerRecord` reads and writes it — carries
the file's own rectangles instead:

- **Reading.** The decoder option `layers` (`"true"` in
  `CodecParameters::options`, `WebpDecoderOptions::with_layers`, or
  `WebpDecoder::with_layers`; declared in the decoder option schema of
  all three codec ids) makes an animation stream's decoder hand out
  every `ANMF` frame as its own `Rgba` rectangle with the record:
  offset `2 × Frame X`, `2 × Frame Y`; the bitstream's width and height;
  blending bit → `over` (alpha-blend) / `source` (do not blend);
  disposal bit → `none` / `background`; canvas words `0`. The stream's
  `width` / `height` stay the canvas. No canvas is kept in this mode.
  Without the option nothing changes.
- **Writing.** Both encoders list the kind in
  `CodecCapabilities::embedded_blob_kinds`. A frame that carries the
  record is coded at the record's size and placed on the stream's
  canvas with its offset, blending and disposal; the muxer merges the
  packets as they are. Frames without a record are full canvases, as
  before. The encoders read `loop_count` and `background_color` from
  their options for these frames (the same keys the muxer reads).

What an `ANMF` cannot store is written as the frame that plays the same:

| Record | Written as |
|---|---|
| odd offset x or y (`Frame X` / `Frame Y` are stored halved) | the smallest even-aligned rectangle covering the layer, holding the canvas once the layer is drawn, blending off |
| disposal `previous` (WebP has none) | disposal `none`; the next frame also repaints that rectangle (the union of both rectangles, from the canvas, blending off) |
| disposal `unspecified` | disposal `none` |
| layer partly outside the canvas | cut to the canvas |
| layer wholly outside the canvas | one transparent blended pixel (the frame and its delay stay) |

Layers that need none of this are coded from the frame's own planes.
The others are played on one `Rgba` canvas the encoder keeps per stream
(created when the first record arrives; a stream that never carries a
record never builds it).

The framework `Decoder` emits each still in its **native** layout — one
`Rgba` plane for lossless, three `Yuv420P` planes (four with `ALPH`,
`Yuva420P`) for lossy, with the Rec. 601 limited-range colour signal
attached to the frame — exactly what `decode` returns; `From<WebpImage>
for VideoFrame`, `WebpImage::from_video_frame(&frame, &params)` and
`TryFrom<(&VideoFrame, &CodecParameters)>` convert both ways and
the pixel-format enums map 1:1 by name (`From<WebpPixelFormat> for
oxideav_core::PixelFormat` / `TryFrom` back). `make_decoder` /
`make_encoder` are the direct factories; `encoder_vp8::make_encoder_with_quality`
/ `make_encoder_with_qindex` reach the lossy encoder's quantiser knobs.
The registry path is a thin adapter: one implementation, two entry
styles.

| Feature | Default | What it does |
|---|---|---|
| `registry` | ✅ on | Pulls `oxideav-core` plus the framework-trait factories and `register*`. Cascades into `oxideav-vp8/registry` for the `webp_vp8` framework encoder. Everything in the table above works with it off. |
| `simd` | off (nightly only) | Opt-in `std::simd` acceleration of the hottest pixel-repack / inverse-transform loops. Requires nightly rustc (`#![feature(portable_simd)]`). Byte-identical to the scalar path; see [`BENCHMARKS.md`](./BENCHMARKS.md). |

## Supported layouts

Decode — the native layout `decode` / `info` report:

| File | `PixelFormat` | Planes | `color` |
|---|---|---|---|
| Lossless `VP8L` (simple or `VP8X`), with or without alpha | `Rgba` | 1, stride `4 × width` | sRGB (`1 / 13 / 0`, full range) |
| Lossy `VP8 ` (simple or `VP8X`) | `Yuv420P` | Y `width × height`; Cb, Cr `⌈w/2⌉ × ⌈h/2⌉` | BT.601 limited (`1 / 13 / 6`, limited range) |
| Lossy `VP8 ` + `ALPH` | `Yuva420P` | the three above + alpha `width × height` | BT.601 limited |
| Animation (`ANIM` + `ANMF`, lossless or lossy frames, optional `ALPH`) | `Rgba` per composited frame | 1 | sRGB |

`to_rgb8` / `to_rgba8` are exact integer kernels: a copy for the packed
layouts; for Y′CbCr the limited-range Rec. ITU-R BT.601 inverse
(`R = 1.164384 (Y − 16) + 1.596027 (Cr − 128)`, …, Q16 fixed point,
round-half-up, clamped) with nearest-neighbour 4:2:0 chroma upsampling —
RFC 9649 §2.5 "To convert to RGB, Recommendation 601 SHOULD be used".
Against the reference decoder's non-fancy output every sample is within
±1 (its own fixed-point rounding; see `tests/external_oracle.rs`).

Encode — what `encode` accepts:

| `WebpImage.format` | `EncodeOptions::default()` (lossless) | `.with_quality(q)` (lossy) |
|---|---|---|
| `Rgb24` | `VP8L`, opaque | `VP8 ` (RGB → limited-range BT.601 4:2:0) |
| `Rgba` | `VP8L`, alpha in the bitstream | `VP8 ` + `ALPH` when any pixel is not opaque |
| `Yuv420P` | `Error::Unsupported` (WebP has no lossless Y′CbCr) | `VP8 ` straight through (`color.range` must not be `Full`) |
| `Yuva420P` | `Error::Unsupported` | `VP8 ` + `ALPH` |

Nothing is converted silently: a lossless request for Y′CbCr planes and
a lossy request for full-range planes are refused. Lossless round trips
are exact — `decode(encode(img)) == img` for planes and metadata, pinned
by `tests/contract_api.rs`. The `ALPH` plane of a lossy encode is itself
lossless (compression 1, a headerless VP8L stream, filtered per
§2.7.1.2 at the quick efforts; the raw plane when that is smaller).

## Options

`DecodeOptions` (`Default` + `with_*`; every limit an `Option`, `None` =
unlimited): `max_width` / `max_height` (default `Some(16384)`, the VP8L
/ VP8 per-side ceiling), `max_pixels` (default `Some(16384²)`),
`max_bytes` (default `None`), `strict` (default off — on,
a `VP8X` canvas disagreeing with its bitstream, `VP8X` reserved bits, an
`ALPH` chunk next to `VP8L`, or an `ANMF` rectangle disagreeing with its
frame bitstream are refused), `threads` (default `1`; with two or more
the alpha plane of a lossy picture is decoded next to its `VP8 ` frame;
the framework decoder takes it from the `ExecutionContext`). Limits are
checked against the headers before any pixel buffer is allocated; a hit
is `Error::LimitExceeded`.

`EncodeOptions` (`Default` + `with_*`): `quality: Option<f32>` (`None` =
lossless; `0..=100`, `100` best, mapped to the VP8 qindex and trellis
strength), `method` / `with_effort` (`0..=6`, default `4`: encoder
effort, see the table below), `alpha_effort` (lossy only: the alpha
plane's effort when it should differ from `method`), `threads` (default `1` = serial; `0` = the host's
parallelism; never changes the output bytes),
`embed_icc` / `embed_exif` / `embed_xmp` (default on — the image's
metadata is written when present), and for animations `loop_count`
(`0` = forever), `background_rgba`, `frame_mode` (`Auto` / `Delta` /
`Lossless` dirty-rectangle strategy) and `delta`. One struct for stills
and animations; behaviour variants are fields.

| Effort | Lossy (`VP8 `) | Lossless (`VP8L`, `ALPH`, animation frames) |
|---|---|---|
| `0` | cost-model mode search, hardest shortlist, plain coefficient rounding; no loop filter | two transform candidates screened with a reduced-effort parse, one prefix-code group |
| `1` | cost-model search, sub-block modes shortlisted, winners trellis-quantised; no loop filter | four candidates; multi-group entropy layouts tried |
| `2` | every prediction mode compared with the cost model, only winners coded; no loop filter | + the colour-transform candidate |
| `3` | `2` + loop-filter level and sharpness chosen on a sample of the picture | + entropy-driven predictor choices |
| `4` (default) | as `3` | + the winner re-planned with the cost-priced parse |
| `5` | exhaustive rate-distortion mode search, sampled loop-filter choice | + more colour-transform candidates |
| `6` | `5` run twice (second search against the first's fitted probabilities, smaller stream kept), every loop-filter level measured on the whole picture | exhaustive transform / colour-cache / parse search (above 2 Mpx: `5`'s screening and a second, deeper parse) |

Every lossy level fits the RFC 6386 §13.4 token-probability updates to
the picture inside its one mode search. A file written at efforts
`3..=6` asks the decoder for the §15 loop filter (level chosen by
reconstruction error, `0` when no level helps); efforts `0..=2` write
level 0. What each level costs and returns: [Lossy ladder](ENGINEERING.md#lossy-ladder).

Every lossless level is exactly lossless; every lossy level writes a
conformant key frame. The alpha plane of a lossy encode is always exact:
at efforts `0..=2` it is coded quickly (the §2.7.1.2 filter with the
cheapest residuals, then one lossless stream), at `3..=6` by the
lossless search of the same level — at the default effort about twice
as long as the `VP8 ` encode itself (800 x 533: 86 ms with the plane,
29 ms without, 40 ms with `with_alpha_effort(2)`), for an `ALPH` chunk
that is usually within a few percent either way. `with_alpha_effort(2)` picks the quick coder for
the plane and leaves the picture at its effort. Measured times and sizes: [Performance](ENGINEERING.md#performance).

The `webp_vp8l` encoder takes `Rgba` / `Rgb24` frames; the `webp_vp8`
encoder takes `Yuv420P` (limited-range BT.601, coded as given),
`Yuva420P` (the fourth plane becomes the `ALPH` chunk), and `Rgb24` /
`Rgba` (converted as `encode` does; an `Rgba` frame with a pixel that is
not opaque gets an `ALPH` chunk). Each frame is read in place at its
strides and becomes one `.webp` packet.

The registered encoders take the same controls as options
(`CodecParameters::options`, schemas published through the codec
registry): `webp_vp8` — `effort`, `threads`, `qindex`, `quality`,
`alpha_effort` (`encoder_vp8::WebpVp8EncoderOptions`); `webp_vp8l` — `effort`,
`threads` (`WebpVp8lEncoderOptions`); both also `loop_count` (plays,
`0` = forever) and `background_color` (`#rrggbbaa`), shared with the
muxer. `threads = 0` follows the
`ExecutionContext` the framework announces (serial when none is). The
decoders take `layers` (`WebpDecoderOptions`, see *Animation layers*).

```rust
fn main() -> Result<(), oxideav_core::Error> {
    use oxideav_core::{CodecId, CodecParameters, ExecutionContext, RuntimeContext};
    let mut ctx = RuntimeContext::new();
    oxideav_webp::register(&mut ctx);
    let mut params = CodecParameters::video(CodecId::new(oxideav_webp::CODEC_ID_VP8));
    params.width = Some(800);
    params.height = Some(533);
    params.options = params.options.set("quality", "80").set("effort", "2");
    let mut encoder = ctx.codecs.first_encoder(&params)?;
    encoder.set_execution_context(&ExecutionContext::with_threads(4));
    Ok(())
}
```

## Metadata and colour

`WebpImage.metadata` / `ImageInfo.has_*` carry the §2.7.1.4 `ICCP` and
§2.7.1.5 `EXIF` / `XMP ` payloads verbatim (`gamma` is always `None`;
WebP has no such field). `WebpImage.color` is a `ColorInfo { range,
primaries, transfer, matrix }` with H.273 code points: sRGB
(`Full, 1, 13, 0`) for every RGB(A) image — RFC 9649 §2.7.1.4 "If this
chunk is not present, sRGB SHOULD be assumed" — and BT.601 limited
(`Limited, 1, 13, 6`) for the lossy Y′CbCr planes. An embedded ICC
profile is carried, not applied.

## Limits

* Dimensions: 1..=16384 per side (VP8L header), 1..=16383 for a lossy
  `VP8 ` encode (RFC 6386 §9.1 14-bit size words). A `VP8X` canvas
  larger than 16384 per side is refused before allocation (no frame
  could fill it).
* Animation frames are composited onto a full canvas; each `Frame.image`
  is a canvas-sized `Rgba` snapshot (`width × height × 4` bytes per
  frame).
* An animation is coded all lossless or all lossy (`quality`); frames
  of both kinds in one file come from the container muxer, which merges
  existing bitstreams. Lossy frames are key frames (`VP8 ` has no
  inter-frame prediction inside WebP); what they save between frames is
  the dirty rectangle.
* Hostile input never panics: every entry point returns `Error`; the
  fuzz targets below cover `probe` / `info` / `decode` / `decode_all` and
  both encode paths.

## WebP specifics

* `read_metadata` reads the metadata chunks without decoding pixels;
  `encode_animation_frames` takes positioned `AnimFrame`s (even `x` / `y`
  offsets, `blend` / `dispose`, per-frame `AnimFrameMode`);
  `encode_vp8l_argb` emits a bare VP8L bitstream with no RIFF wrapper;
  `encoder_vp8::Vp8LossyEncoder` encodes 4:2:0 planes in place (any
  stride) to a lossy `.webp` without the `registry` feature;
  `animation_params` returns the `ANIM` loop count and background.
* The pre-contract surface — `decode_webp` (→ `DecodedWebpFile` with
  `WebpFrame`s), `decode_webp_image` (→ `DecodedWebp`),
  `extract_metadata`, `encode_webp_lossless`, `build_animated_webp` /
  `build_animated_webp_with_options` / `AnimEncoderOptions`,
  `WebpFileMetadata` — is kept for one release as `#[deprecated]` thin
  wrappers over the contract functions.
* The lossless encoder at `method` 6 is a byte-cost super-chooser over
  every §3 / §4 / §3.5 transform candidate, cost-priced LZ77 planning
  and §6.2.2 entropy-image clustering, run on worker threads (byte-
  identical to a one-by-one search); on a 10-image corpus its output is
  smaller than the reference encoder's best effort on 9 of 10 images (up
  to −28%). The default `method` 4 screens a short candidate list with
  one cheap parse each and plans only the winner: an 800 x 533 photo
  encodes in about 0.4 s at 1.2 % more bytes than method 6 (about 4 s);
  a 12 MP photo in 2.4 s (8-9 s on one thread, under 300 MB heap). Above
  2 Mpx method 6 runs the screened search with a second, exhaustive-shape
  parse of the winner (12 MP: 5.9 s). The framework encoder honours the
  `ExecutionContext` thread budget, and the output is byte-identical for
  every budget.
  Every level is re-verified bit-exact through black-box reference
  decodes. See [`BENCHMARKS.md`](./BENCHMARKS.md) for the
  optimisation log.

## Clean-room sources

Implementation is derived entirely from the public format specs:

* **RFC 9649** — WebP Image Format
  (`docs/image/webp/rfc9649-webp.txt`, also `rfc9649-webp.pdf`).
* **WebP Lossless Bitstream Specification** — the LZ77 + prefix-coded
  literals + color cache + spatial / color / color-indexing transforms
  (also reproduced in RFC 9649 §3).
* **RFC 6386** — VP8 Data Format and Decoding Guide
  (`docs/video/vp8/rfc6386-vp8-bitstream.txt`) for the VP8 lossy
  framing routed through the `oxideav-vp8` sibling.

The fixture corpus at `docs/image/webp/fixtures/` is consumed as opaque
byte streams; end-to-end fixture tests validate against the ARGB pixels
of each fixture's committed `expected.png`, and the §2.7.1 metadata
aux-chunk extraction paths (`ICCP` / `EXIF` / `XMP `) are each
value-validated end-to-end — `read_metadata` over the
`extended-with-icc-profile` / `extended-with-exif` / `extended-with-xmp`
fixtures must return the exact embedded payload bytes (length +
whole-payload digest + chunk-body cross-check). No third-party codec
library source is consulted.

## License

MIT. See [`LICENSE`](./LICENSE).
