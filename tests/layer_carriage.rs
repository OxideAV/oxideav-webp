//! The per-frame `image-layer` record through the registry: the
//! decoder's `layers` option, the encoders' layered frames, the muxer's
//! `ANIM` fields — round trips, the exact record bytes, hostile inputs
//! and black-box checks against installed tools.

#![cfg(feature = "registry")]

use std::io::{Cursor, Seek, SeekFrom, Write};
use std::path::PathBuf;
use std::process::Command;
use std::sync::{Arc, Mutex};

use oxideav_core::{
    CodecId, CodecParameters, Error as CoreError, Frame as CoreFrame, MetadataBlob, Muxer, Packet,
    PixelFormat, RuntimeContext, StreamInfo, VideoFrame, VideoPlane,
};
use oxideav_webp::container_registry::{self, TIME_BASE};
use oxideav_webp::layer::{LAYER_BLOB_KIND, LayerBlend, LayerDispose, LayerRecord};
use oxideav_webp::{
    AnimFrame, AnimFrameMode, BlendingMethod, CODEC_ID_VP8, CODEC_ID_VP8L, DisposalMethod,
    EncodeOptions, Metadata, decode_all, encode_animation_frames, encode_rgba8,
};

const ANIM_ALPHA: &[u8] = include_bytes!("data/animated-with-alpha.webp");

// ---- helpers ---------------------------------------------------------------

fn ctx() -> RuntimeContext {
    let mut ctx = RuntimeContext::new();
    oxideav_webp::register(&mut ctx);
    ctx
}

fn open(ctx: &RuntimeContext, bytes: &[u8]) -> Box<dyn oxideav_core::Demuxer> {
    let reader: Box<dyn oxideav_core::ReadSeek> = Box::new(Cursor::new(bytes.to_vec()));
    container_registry::open_demuxer(reader, &ctx.codecs).expect("open_demuxer")
}

/// What [`pump`] yields: the stream, the container metadata, the
/// packets and the decoded frames.
type Pumped = (
    StreamInfo,
    Vec<(String, String)>,
    Vec<Packet>,
    Vec<VideoFrame>,
);

/// Demux + decode `bytes`; `layers` sets the decoder option.
fn pump(ctx: &RuntimeContext, bytes: &[u8], layers: bool) -> Pumped {
    let mut demux = open(ctx, bytes);
    let stream = demux.streams()[0].clone();
    let metadata = demux.metadata().to_vec();
    let mut params = stream.params.clone();
    if layers {
        params.options.insert("layers", "true");
    }
    let mut dec = ctx.codecs.first_decoder(&params).expect("first_decoder");
    let (mut packets, mut frames) = (Vec::new(), Vec::new());
    loop {
        match demux.next_packet() {
            Ok(pkt) => {
                dec.send_packet(&pkt).expect("send_packet");
                packets.push(pkt);
                loop {
                    match dec.receive_frame() {
                        Ok(CoreFrame::Video(v)) => frames.push(v),
                        Ok(_) => panic!("non-video frame"),
                        Err(CoreError::NeedMore) => break,
                        Err(e) => panic!("receive_frame: {e}"),
                    }
                }
            }
            Err(CoreError::Eof) => break,
            Err(e) => panic!("next_packet: {e}"),
        }
    }
    (stream, metadata, packets, frames)
}

#[derive(Clone, Default)]
struct SharedBuf(Arc<Mutex<Cursor<Vec<u8>>>>);

impl Write for SharedBuf {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().write(buf)
    }
    fn flush(&mut self) -> std::io::Result<()> {
        self.0.lock().unwrap().flush()
    }
}

impl Seek for SharedBuf {
    fn seek(&mut self, pos: SeekFrom) -> std::io::Result<u64> {
        self.0.lock().unwrap().seek(pos)
    }
}

fn mux_with(
    stream: &StreamInfo,
    packets: &[Packet],
    setup: impl FnOnce(&mut dyn Muxer),
) -> Vec<u8> {
    let out = SharedBuf::default();
    let sink: Box<dyn oxideav_core::WriteSeek> = Box::new(out.clone());
    let mut mux =
        container_registry::open_muxer(sink, std::slice::from_ref(stream)).expect("open_muxer");
    setup(mux.as_mut());
    mux.write_header().unwrap();
    for p in packets {
        mux.write_packet(p).unwrap();
    }
    mux.write_trailer().unwrap();
    out.0.lock().unwrap().get_ref().clone()
}

/// One layer of a test animation: its record, its pixels (packed RGBA,
/// `record.width × record.height`) and its delay in ms.
#[derive(Clone)]
struct Layer {
    record: LayerRecord,
    rgba: Vec<u8>,
    delay: i64,
}

fn layer(record: LayerRecord, fill: impl Fn(u32, u32) -> [u8; 4], delay: i64) -> Layer {
    let mut rgba = Vec::new();
    for y in 0..record.height {
        for x in 0..record.width {
            rgba.extend_from_slice(&fill(x, y));
        }
    }
    Layer {
        record,
        rgba,
        delay,
    }
}

fn layer_frame(l: &Layer, pts: i64) -> CoreFrame {
    CoreFrame::Video(
        VideoFrame {
            pts: Some(pts),
            planes: vec![VideoPlane {
                stride: l.record.width as usize * 4,
                data: l.rgba.clone(),
            }],
        }
        .with_blob(l.record.to_blob()),
    )
}

/// Encode `frames` with the registered encoder `codec` on a `w × h`
/// stream, stamping delays as the gateway does.
fn encode_frames(
    ctx: &RuntimeContext,
    codec: &str,
    (w, h): (u32, u32),
    format: PixelFormat,
    frames: &[(CoreFrame, i64)],
    options: &[(&str, &str)],
) -> (StreamInfo, Vec<Packet>) {
    let mut params = CodecParameters::video(CodecId::new(codec));
    params.width = Some(w);
    params.height = Some(h);
    params.pixel_format = Some(format);
    for (k, v) in options {
        params.options.insert(*k, *v);
    }
    let mut enc = ctx.codecs.first_encoder(&params).expect("first_encoder");
    let mut packets = Vec::new();
    let mut pts = 0i64;
    for (frame, delay) in frames {
        enc.send_frame(frame).expect("send_frame");
        let mut pkt = enc.receive_packet().expect("receive_packet");
        pkt.time_base = TIME_BASE;
        pkt.pts = Some(pts);
        pkt.dts = Some(pts);
        pkt.duration = Some(*delay);
        pts += delay;
        packets.push(pkt);
    }
    let stream = StreamInfo {
        index: 0,
        time_base: TIME_BASE,
        duration: None,
        start_time: Some(0),
        params: enc.output_params().clone(),
    };
    (stream, packets)
}

fn encode_layers(
    ctx: &RuntimeContext,
    codec: &str,
    canvas: (u32, u32),
    layers: &[Layer],
    options: &[(&str, &str)],
) -> (StreamInfo, Vec<Packet>) {
    let mut pts = 0;
    let frames: Vec<(CoreFrame, i64)> = layers
        .iter()
        .map(|l| {
            let f = (layer_frame(l, pts), l.delay);
            pts += l.delay;
            f
        })
        .collect();
    encode_frames(ctx, codec, canvas, PixelFormat::Rgba, &frames, options)
}

/// Play `layers` on a `w × h` canvas cleared to `background` and return
/// every displayed canvas. Pixels of the test layers are opaque or fully
/// transparent, so "over" needs no arithmetic.
fn play(layers: &[Layer], (w, h): (u32, u32), background: [u8; 4]) -> Vec<Vec<u8>> {
    let mut canvas = background.repeat((w * h) as usize);
    let mut shown = Vec::new();
    for l in layers {
        let before = canvas.clone();
        let r = &l.record;
        let each = |f: &mut dyn FnMut(usize, Option<&[u8]>)| {
            for ly in 0..r.height as i64 {
                for lx in 0..r.width as i64 {
                    let (cx, cy) = (i64::from(r.x) + lx, i64::from(r.y) + ly);
                    if cx < 0 || cy < 0 || cx >= i64::from(w) || cy >= i64::from(h) {
                        continue;
                    }
                    let at = (cy as usize * w as usize + cx as usize) * 4;
                    let src = (ly as usize * r.width as usize + lx as usize) * 4;
                    f(at, Some(&l.rgba[src..src + 4]));
                }
            }
        };
        each(&mut |at, px| {
            let px = px.unwrap();
            assert!(px[3] == 0 || px[3] == 255, "test pixels are 0 / 255 alpha");
            if r.blend == LayerBlend::Source || px[3] == 255 {
                canvas[at..at + 4].copy_from_slice(px);
            }
        });
        shown.push(canvas.clone());
        match r.dispose {
            LayerDispose::Background => {
                each(&mut |at, _| canvas[at..at + 4].copy_from_slice(&background))
            }
            LayerDispose::Previous => {
                each(&mut |at, _| canvas[at..at + 4].copy_from_slice(&before[at..at + 4]))
            }
            _ => {}
        }
    }
    shown
}

fn record_of(frame: &VideoFrame) -> LayerRecord {
    LayerRecord::of_frame(frame)
        .expect("record parses")
        .expect("frame carries a record")
}

fn tool(name: &str) -> Option<PathBuf> {
    std::env::var_os("PATH").and_then(|paths| {
        std::env::split_paths(&paths)
            .map(|dir| dir.join(name))
            .find(|candidate| candidate.is_file())
    })
}

fn scratch(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "oxideav-webp-layer-carriage-{tag}-{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).expect("temp dir");
    dir
}

/// The frame rows of the container tool's `-info` listing, as
/// `(width, height, x, y, duration, dispose, blend)`, plus the whole
/// text.
type InfoRow = (u32, u32, u32, u32, u32, String, String);

fn container_tool_info(tool: &PathBuf, file: &[u8], tag: &str) -> (Vec<InfoRow>, String) {
    let dir = scratch(tag);
    let path = dir.join("file.webp");
    std::fs::write(&path, file).expect("write");
    let output = Command::new(tool)
        .arg("-info")
        .arg(&path)
        .output()
        .expect("run the container tool");
    let _ = std::fs::remove_dir_all(&dir);
    assert!(
        output.status.success(),
        "container tool refused the file: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let text = String::from_utf8_lossy(&output.stdout).into_owned();
    // No.: width height alpha x_offset y_offset duration dispose blend …
    let rows = text
        .lines()
        .filter_map(|line| {
            let f: Vec<&str> = line.split_whitespace().collect();
            f.first()?.strip_suffix(':')?.parse::<u32>().ok()?;
            let n = |i: usize| f.get(i)?.parse::<u32>().ok();
            Some((
                n(1)?,
                n(2)?,
                n(4)?,
                n(5)?,
                n(6)?,
                (*f.get(7)?).to_owned(),
                (*f.get(8)?).to_owned(),
            ))
        })
        .collect();
    (rows, text)
}

// ---- the record ------------------------------------------------------------

#[test]
fn both_encoders_declare_the_record_and_the_decoders_the_option() {
    let ctx = ctx();
    let kind = LayerRecord::blob_kind();
    assert_eq!(kind.as_str(), "image-layer");
    assert_eq!(LAYER_BLOB_KIND, "image-layer");
    for codec in [CODEC_ID_VP8L, CODEC_ID_VP8] {
        let id = CodecId::new(codec);
        let declared = ctx
            .codecs
            .implementations(&id)
            .iter()
            .any(|i| i.caps.embeds_blob(&kind));
        assert!(declared, "{codec} lists the image-layer kind");
    }
    for codec in ["webp", CODEC_ID_VP8L, CODEC_ID_VP8] {
        let schema = ctx
            .codecs
            .decoder_options_schema(&CodecId::new(codec))
            .unwrap_or_else(|| panic!("{codec} declares decoder options"));
        assert!(schema.iter().any(|f| f.name == "layers"));
    }
}

// ---- reading ---------------------------------------------------------------

/// A file whose frames use every `ANMF` field.
fn stored_layers() -> (Vec<Layer>, (u32, u32)) {
    let canvas = (24, 16);
    let layers = vec![
        layer(
            LayerRecord::new(0, 0, 24, 16)
                .with_blend(LayerBlend::Source)
                .with_dispose(LayerDispose::None),
            |x, y| [x as u8 * 10, y as u8 * 15, 200, 255],
            100,
        ),
        layer(
            LayerRecord::new(2, 4, 8, 6)
                .with_blend(LayerBlend::Over)
                .with_dispose(LayerDispose::Background),
            |x, y| {
                if (x + y) % 2 == 0 {
                    [255, 0, 0, 255]
                } else {
                    [0, 0, 0, 0]
                }
            },
            40,
        ),
        layer(
            LayerRecord::new(10, 2, 5, 7)
                .with_blend(LayerBlend::Source)
                .with_dispose(LayerDispose::None),
            |x, _| {
                if x < 2 {
                    [0, 0, 0, 0]
                } else {
                    [0, 255, 0, 255]
                }
            },
            70,
        ),
        layer(
            LayerRecord::new(18, 10, 6, 6)
                .with_blend(LayerBlend::Over)
                .with_dispose(LayerDispose::None),
            |_, y| [0, 0, 250 - y as u8, 255],
            250,
        ),
    ];
    (layers, canvas)
}

/// The Layer 1 animation writer's file for `layers` (flags verbatim).
fn layer1_file(layers: &[Layer], canvas: (u32, u32), loop_count: u16, bg: [u8; 4]) -> Vec<u8> {
    let mut frames: Vec<AnimFrame> = layers
        .iter()
        .map(|l| {
            AnimFrame::new(
                l.record.width,
                l.record.height,
                l.rgba.clone(),
                l.delay as u32,
            )
            .with_position(l.record.x as u32, l.record.y as u32)
            .with_blend(match l.record.blend {
                LayerBlend::Source => BlendingMethod::Overwrite,
                _ => BlendingMethod::AlphaBlend,
            })
            .with_dispose(match l.record.dispose {
                LayerDispose::Background => DisposalMethod::Background,
                _ => DisposalMethod::None,
            })
            .with_mode(AnimFrameMode::Lossless)
        })
        .collect();
    // The first frame fixes the canvas.
    assert_eq!(
        (frames[0].width, frames[0].height),
        canvas,
        "first layer is the canvas"
    );
    frames[0].mode = AnimFrameMode::Lossless;
    encode_animation_frames(
        &frames,
        &Metadata::default(),
        &EncodeOptions::default()
            .with_loop_count(loop_count)
            .with_background_rgba(bg),
    )
    .expect("layer 1 animation")
}

#[test]
fn layers_option_hands_out_the_stored_rectangles_with_their_records() {
    let ctx = ctx();
    let (layers, canvas) = stored_layers();
    let file = layer1_file(&layers, canvas, 3, [0, 0, 0, 0]);

    let (stream, metadata, packets, frames) = pump(&ctx, &file, true);
    assert_eq!(
        (stream.params.width, stream.params.height),
        (Some(canvas.0), Some(canvas.1)),
        "the stream is the canvas"
    );
    assert_eq!(stream.params.pixel_format, Some(PixelFormat::Rgba));
    assert!(metadata.contains(&("loop_count".into(), "3".into())));
    assert!(metadata.contains(&("background_color".into(), "#00000000".into())));
    assert_eq!(frames.len(), layers.len());
    for (i, (frame, l)) in frames.iter().zip(&layers).enumerate() {
        assert_eq!(record_of(frame), l.record, "frame {i} record");
        assert_eq!(frame.image_planes().len(), 1);
        assert_eq!(frame.planes[0].stride, l.record.width as usize * 4);
        assert_eq!(frame.planes[0].data, l.rgba, "frame {i} pixels");
        assert_eq!(packets[i].duration, Some(l.delay));
        assert_eq!(frame.pts, packets[i].pts);
    }
    // The exact bytes of frame 1's blob: version 1, disposal background
    // (2), blending over (0), canvas words 0, offset (2, 4), size 8×6.
    let blob = frames[1]
        .blob(&LayerRecord::blob_kind())
        .expect("image-layer blob");
    #[rustfmt::skip]
    assert_eq!(blob.data, [
        1, 2, 0, 0,
        0, 0, 0, 0,
        0, 0, 0, 0,
        2, 0, 0, 0,
        4, 0, 0, 0,
        8, 0, 0, 0,
        6, 0, 0, 0,
    ]);

    // Without the option nothing changes: composited canvases, no record.
    let (_, _, _, composited) = pump(&ctx, &file, false);
    let reference = decode_all(&file).unwrap();
    let played = play(&layers, canvas, [0, 0, 0, 0]);
    assert_eq!(composited.len(), layers.len());
    for (i, frame) in composited.iter().enumerate() {
        assert!(LayerRecord::of_frame(frame).unwrap().is_none());
        assert_eq!(frame.planes[0].data, reference[i].image.as_bytes().unwrap());
        // …and the records play to the same canvases.
        assert_eq!(frame.planes[0].data, played[i], "frame {i} replay");
    }
}

#[test]
fn layers_option_on_a_fixture_and_on_stills() {
    let ctx = ctx();
    let (stream, _, _, frames) = pump(&ctx, ANIM_ALPHA, true);
    assert_eq!(frames.len(), 3);
    for frame in &frames {
        let rec = record_of(frame);
        assert_eq!((rec.canvas_width, rec.canvas_height), (0, 0));
        assert_eq!((rec.x, rec.y, rec.width, rec.height), (0, 0, 64, 64));
        assert_eq!(rec.dispose, LayerDispose::None);
        assert_eq!(rec.blend, LayerBlend::Source);
    }
    assert_eq!(stream.params.width, Some(64));

    // A still is its own canvas: no record, the same frame as without.
    let still = encode_rgba8(3, 2, &[7u8; 24], &EncodeOptions::default()).unwrap();
    let (_, _, _, with) = pump(&ctx, &still, true);
    let (_, _, _, without) = pump(&ctx, &still, false);
    assert_eq!(with.len(), 1);
    assert!(LayerRecord::of_frame(&with[0]).unwrap().is_none());
    assert_eq!(with[0].planes[0].data, without[0].planes[0].data);
}

#[test]
fn direct_decoder_factory_takes_typed_options() {
    let ctx = ctx();
    let demux = open(&ctx, ANIM_ALPHA);
    let params = demux.streams()[0].params.clone();
    let options = oxideav_webp::WebpDecoderOptions::new().with_layers(true);
    let mut dec = oxideav_webp::make_decoder_with_options(&params, &options).unwrap();
    let mut demux = demux;
    dec.send_packet(&demux.next_packet().unwrap()).unwrap();
    let CoreFrame::Video(frame) = dec.receive_frame().unwrap() else {
        panic!("video frame")
    };
    assert!(LayerRecord::of_frame(&frame).unwrap().is_some());

    let mut bad = params.clone();
    bad.options.insert("layers", "maybe");
    assert!(oxideav_webp::make_decoder(&bad).is_err());
    // Keys the decoder never read stay ignored.
    let mut other = params.clone();
    other.options.insert("threads", "2");
    assert!(oxideav_webp::make_decoder(&other).is_ok());
}

// ---- writing ---------------------------------------------------------------

#[test]
fn records_round_trip_through_encoder_muxer_demuxer_decoder() {
    let ctx = ctx();
    let (layers, canvas) = stored_layers();
    let (stream, packets) = encode_layers(
        &ctx,
        CODEC_ID_VP8L,
        canvas,
        &layers,
        &[("loop_count", "7"), ("background_color", "#10203040")],
    );
    assert!(packets[0].flags.keyframe);
    assert!(!packets[1].flags.keyframe);
    let file = mux_with(&stream, &packets, |_| {});

    let (_, metadata, out_packets, frames) = pump(&ctx, &file, true);
    assert!(metadata.contains(&("loop_count".into(), "7".into())));
    assert!(metadata.contains(&("background_color".into(), "#10203040".into())));
    assert_eq!(frames.len(), layers.len());
    for (i, (frame, l)) in frames.iter().zip(&layers).enumerate() {
        assert_eq!(record_of(frame), l.record, "frame {i} record");
        assert_eq!(frame.planes[0].data, l.rgba, "frame {i} pixels");
        assert_eq!(out_packets[i].duration, Some(l.delay), "frame {i} delay");
    }
    // The registry file and the Layer 1 writer's play the same.
    let layer1 = layer1_file(&layers, canvas, 7, [0x10, 0x20, 0x30, 0x40]);
    let (ours, theirs) = (decode_all(&file).unwrap(), decode_all(&layer1).unwrap());
    assert_eq!(ours.len(), theirs.len());
    for (a, b) in ours.iter().zip(&theirs) {
        assert_eq!(a.image.as_bytes(), b.image.as_bytes());
        assert_eq!(a.delay, b.delay);
    }

    if let Some(tool) = tool("webpmux") {
        let (rows, text) = container_tool_info(&tool, &file, "roundtrip");
        let want: Vec<InfoRow> = layers
            .iter()
            .map(|l| {
                (
                    l.record.width,
                    l.record.height,
                    l.record.x as u32,
                    l.record.y as u32,
                    l.delay as u32,
                    match l.record.dispose {
                        LayerDispose::Background => "background".to_owned(),
                        _ => "none".to_owned(),
                    },
                    match l.record.blend {
                        LayerBlend::Source => "no".to_owned(),
                        _ => "yes".to_owned(),
                    },
                )
            })
            .collect();
        assert_eq!(rows, want, "container tool listing:\n{text}");
        assert!(text.contains("Canvas size: 24 x 16"), "{text}");
        assert!(text.contains("Loop Count : 7"), "{text}");
        // The tool prints the colour as 0xAARRGGBB.
        assert!(text.contains("0x40102030"), "{text}");
    } else {
        eprintln!("skip: no black-box WebP container tool on PATH");
    }
}

/// Layers an `ANMF` cannot store as they are.
fn awkward_layers() -> (Vec<Layer>, (u32, u32)) {
    let canvas = (20, 14);
    let opaque = |r: u8, g: u8, b: u8| move |_: u32, _: u32| [r, g, b, 255];
    let layers = vec![
        layer(
            LayerRecord::new(0, 0, 20, 14).with_blend(LayerBlend::Source),
            |x, y| [x as u8 * 12, y as u8 * 18, 90, 255],
            50,
        ),
        // Odd offset, blended, checkerboard of transparent pixels.
        layer(
            LayerRecord::new(3, 5, 6, 4).with_dispose(LayerDispose::None),
            |x, y| {
                if (x + y) % 2 == 0 {
                    [255, 255, 0, 255]
                } else {
                    [0, 0, 0, 0]
                }
            },
            60,
        ),
        // Shown, then the canvas goes back to what it was.
        layer(
            LayerRecord::new(8, 2, 6, 6)
                .with_dispose(LayerDispose::Previous)
                .with_blend(LayerBlend::Source),
            opaque(255, 0, 255),
            70,
        ),
        // Even and plain: also repaints the rectangle above.
        layer(
            LayerRecord::new(0, 10, 4, 4).with_dispose(LayerDispose::None),
            opaque(0, 255, 255),
            80,
        ),
        // Odd offset, disposed to the background, with a hole.
        layer(
            LayerRecord::new(13, 7, 5, 5)
                .with_dispose(LayerDispose::Background)
                .with_blend(LayerBlend::Source),
            |x, y| {
                if x == 2 && y == 2 {
                    [0, 0, 0, 0]
                } else {
                    [10, 20, 30, 255]
                }
            },
            90,
        ),
        // Partly outside the canvas (left and bottom), odd, "previous".
        layer(
            LayerRecord::new(-3, 9, 7, 9).with_dispose(LayerDispose::Previous),
            opaque(200, 100, 0),
            100,
        ),
        // Wholly outside: nothing shows, the delay stays.
        layer(LayerRecord::new(40, 40, 3, 3), opaque(1, 2, 3), 110),
        // Unspecified disposal, even offset.
        layer(LayerRecord::new(6, 0, 2, 2), opaque(255, 255, 255), 120),
    ];
    (layers, canvas)
}

/// Some FFmpeg builds only decode still WebP images. Check a known
/// animation before choosing a reader. Never retry a reader failure on
/// the actual output with a different tool.
fn read_animation(input: &std::path::Path) -> Option<Vec<u8>> {
    let probe = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/animated-3-frames-rgb.webp");
    for name in ["ffmpeg", "magick"] {
        let Some(path) = tool(name) else { continue };
        let decode = |file: &std::path::Path| {
            let mut cmd = Command::new(&path);
            if name == "ffmpeg" {
                cmd.args(["-v", "error", "-i"]).arg(file).args([
                    "-fps_mode",
                    "passthrough",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "rgba",
                    "-",
                ]);
            } else {
                // Keep alpha active from the first (opaque) canvas so a
                // later no-blend rectangle can replace pixels with clear.
                cmd.arg(file)
                    .args(["-alpha", "on", "-coalesce", "-depth", "8", "RGBA:-"]);
            }
            cmd.output().expect("run the animation decoder")
        };
        let known = decode(&probe);
        if !known.status.success() || known.stdout.len() != 3 * 64 * 64 * 4 {
            continue;
        }
        let output = decode(input);
        assert!(
            output.status.success(),
            "{name} refused the animation: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        return Some(output.stdout);
    }
    None
}

#[test]
fn what_an_anmf_cannot_store_plays_the_same() {
    let ctx = ctx();
    let (layers, canvas) = awkward_layers();
    let (stream, packets) = encode_layers(&ctx, CODEC_ID_VP8L, canvas, &layers, &[]);
    let file = mux_with(&stream, &packets, |_| {});
    let want = play(&layers, canvas, [0, 0, 0, 0]);

    let got = decode_all(&file).unwrap();
    assert_eq!(got.len(), layers.len());
    for (i, frame) in got.iter().enumerate() {
        assert_eq!(
            frame.image.as_bytes().unwrap(),
            &want[i][..],
            "canvas {i} as our decoder plays it"
        );
        assert_eq!(
            frame.delay.map(|d| d.as_millis() as i64),
            Some(layers[i].delay)
        );
    }

    // Every stored frame is one the format allows: even offsets, inside
    // the canvas.
    let (_, _, _, stored) = pump(&ctx, &file, true);
    for frame in &stored {
        let r = record_of(frame);
        assert!(
            r.x >= 0 && r.y >= 0 && r.x % 2 == 0 && r.y % 2 == 0,
            "{r:?}"
        );
        assert!(r.x as u32 + r.width <= canvas.0 && r.y as u32 + r.height <= canvas.1);
        assert_ne!(r.dispose, LayerDispose::Previous);
    }
    // The plain even layers went through untouched.
    assert_eq!(
        record_of(&stored[0]),
        layers[0].record.with_dispose(LayerDispose::None)
    );
    assert_eq!(stored[0].planes[0].data, layers[0].rgba);
    assert_eq!(
        record_of(&stored[7]),
        layers[7].record.with_dispose(LayerDispose::None)
    );

    // A black-box decoder plays the file to the same canvases.
    let dir = scratch("awkward");
    let input = dir.join("in.webp");
    std::fs::write(&input, &file).unwrap();
    let decoded = read_animation(&input);
    let _ = std::fs::remove_dir_all(&dir);
    let Some(raw) = decoded else {
        eprintln!("skip: no external decoder with animated WebP support on PATH");
        return;
    };
    let frame_len = (canvas.0 * canvas.1 * 4) as usize;
    assert_eq!(raw.len(), frame_len * layers.len(), "black-box frame count");
    for (i, canvas_px) in raw.chunks(frame_len).enumerate() {
        // Colour under a fully transparent pixel is not compared.
        for (at, (a, b)) in canvas_px.chunks(4).zip(want[i].chunks(4)).enumerate() {
            assert!(
                a == b || (a[3] == 0 && b[3] == 0),
                "black-box canvas {i} pixel {at}: {a:?} vs {b:?}"
            );
        }
    }
}

#[test]
fn frames_without_a_record_are_coded_as_before() {
    let ctx = ctx();
    let (w, h) = (6u32, 4u32);
    let rgba: Vec<u8> = (0..w * h * 4).map(|i| (i * 7) as u8 | 0x80).collect();
    let frame = |pts| {
        CoreFrame::Video(VideoFrame {
            pts: Some(pts),
            planes: vec![VideoPlane {
                stride: (w * 4) as usize,
                data: rgba.clone(),
            }],
        })
    };
    // No record: the packet is the still `encode_rgba8` writes.
    let (stream, packets) = encode_frames(
        &ctx,
        CODEC_ID_VP8L,
        (w, h),
        PixelFormat::Rgba,
        &[(frame(0), 10), (frame(10), 10)],
        &[],
    );
    let still = encode_rgba8(w, h, &rgba, &EncodeOptions::default()).unwrap();
    assert_eq!(packets[0].data, still);
    assert_eq!(packets[1].data, still);
    assert!(packets[1].flags.keyframe);
    let plain = mux_with(&stream, &packets, |_| {});

    // Other blobs on the frame do not make it a layer.
    let CoreFrame::Video(v) = frame(0) else {
        unreachable!()
    };
    let tagged = CoreFrame::Video(v.with_blob(MetadataBlob::new(
        oxideav_core::BlobKind::XMP,
        b"<x:xmpmeta/>".to_vec(),
    )));
    let (_, packets) = encode_frames(
        &ctx,
        CODEC_ID_VP8L,
        (w, h),
        PixelFormat::Rgba,
        &[(tagged, 10)],
        &[],
    );
    assert_eq!(packets[0].data, still);

    // Once a stream is layered, a frame without a record is the whole
    // canvas, blending off — the same pictures either way.
    let first = Layer {
        record: LayerRecord::new(0, 0, w, h).with_blend(LayerBlend::Source),
        rgba: rgba.clone(),
        delay: 10,
    };
    let (stream, packets) = encode_frames(
        &ctx,
        CODEC_ID_VP8L,
        (w, h),
        PixelFormat::Rgba,
        &[(layer_frame(&first, 0), 10), (frame(10), 10)],
        &[],
    );
    let mixed = mux_with(&stream, &packets, |_| {});
    let (a, b) = (decode_all(&plain).unwrap(), decode_all(&mixed).unwrap());
    assert_eq!(a.len(), 2);
    for (x, y) in a.iter().zip(&b) {
        assert_eq!(x.image.as_bytes(), y.image.as_bytes());
    }
}

#[test]
fn lossy_encoder_places_layers_from_rgba_and_from_yuv() {
    let ctx = ctx();
    let canvas = (32u32, 32u32);
    // Rgba input: an even layer and an odd one.
    let layers = vec![
        layer(
            LayerRecord::new(0, 0, 32, 32).with_blend(LayerBlend::Source),
            |x, y| [x as u8 * 8, y as u8 * 8, 128, 255],
            40,
        ),
        layer(
            LayerRecord::new(8, 12, 10, 6).with_dispose(LayerDispose::Background),
            |_, _| [250, 20, 20, 255],
            40,
        ),
        layer(
            LayerRecord::new(5, 3, 9, 9).with_blend(LayerBlend::Source),
            |_, _| [20, 250, 20, 255],
            40,
        ),
    ];
    let (stream, packets) =
        encode_layers(&ctx, CODEC_ID_VP8, canvas, &layers, &[("quality", "90")]);
    let file = mux_with(&stream, &packets, |_| {});
    let (_, _, _, stored) = pump(&ctx, &file, true);
    assert_eq!(stored.len(), 3);
    assert_eq!(
        record_of(&stored[0]),
        layers[0].record.with_dispose(LayerDispose::None)
    );
    assert_eq!(record_of(&stored[1]), layers[1].record);
    // The odd layer: its even-aligned cover, from the canvas.
    let r = record_of(&stored[2]);
    assert_eq!((r.x, r.y, r.width, r.height), (4, 2, 10, 10));
    assert_eq!(r.blend, LayerBlend::Source);
    // Lossy pixels: close to what the layers play to.
    let want = play(&layers, canvas, [0, 0, 0, 0]);
    let got = decode_all(&file).unwrap();
    for (i, frame) in got.iter().enumerate() {
        let px = frame.image.as_bytes().unwrap();
        let worst = px
            .iter()
            .zip(&want[i])
            .map(|(a, b)| a.abs_diff(*b))
            .max()
            .unwrap();
        let mean = px
            .iter()
            .zip(&want[i])
            .map(|(a, b)| u64::from(a.abs_diff(*b)))
            .sum::<u64>() as f64
            / px.len() as f64;
        assert!(
            mean < 6.0,
            "lossy canvas {i}: mean error {mean}, worst {worst}"
        );
    }

    // Yuv420P input: a 12×8 layer at (6, 10) on a 32×32 stream.
    let (lw, lh) = (12usize, 8usize);
    let yuv = |w: usize, h: usize, luma: u8| VideoFrame {
        pts: Some(0),
        planes: vec![
            VideoPlane {
                stride: w,
                data: vec![luma; w * h],
            },
            VideoPlane {
                stride: w.div_ceil(2),
                data: vec![128; w.div_ceil(2) * h.div_ceil(2)],
            },
            VideoPlane {
                stride: w.div_ceil(2),
                data: vec![128; w.div_ceil(2) * h.div_ceil(2)],
            },
        ],
    };
    let base = yuv(32, 32, 60).with_blob(
        LayerRecord::new(0, 0, 32, 32)
            .with_blend(LayerBlend::Source)
            .to_blob(),
    );
    let patch = yuv(lw, lh, 200).with_blob(
        LayerRecord::new(6, 10, lw as u32, lh as u32)
            .with_blend(LayerBlend::Source)
            .to_blob(),
    );
    let (stream, packets) = encode_frames(
        &ctx,
        CODEC_ID_VP8,
        canvas,
        PixelFormat::Yuv420P,
        &[(CoreFrame::Video(base), 30), (CoreFrame::Video(patch), 30)],
        &[],
    );
    let file = mux_with(&stream, &packets, |_| {});
    let (_, _, _, stored) = pump(&ctx, &file, true);
    let r = record_of(&stored[1]);
    assert_eq!((r.x, r.y, r.width, r.height), (6, 10, 12, 8));
    let last = &decode_all(&file).unwrap()[1];
    let px = last.image.as_bytes().unwrap();
    let at = |x: usize, y: usize| px[(y * 32 + x) * 4];
    assert!(at(10, 13) > 180, "inside the patch: {}", at(10, 13));
    assert!(at(2, 2) < 90, "outside the patch: {}", at(2, 2));
}

// ---- stream-level facts ----------------------------------------------------

#[test]
fn anim_fields_come_from_metadata_then_options_then_the_first_packet() {
    let ctx = ctx();
    let (layers, canvas) = stored_layers();
    let anim_of = |file: &[u8]| oxideav_webp::animation_params(file).unwrap().unwrap();

    // The encoder's options reach the file through its packets.
    let (stream, packets) = encode_layers(
        &ctx,
        CODEC_ID_VP8L,
        canvas,
        &layers,
        &[("loop_count", "2"), ("background_color", "#01020304")],
    );
    let mut bare = stream.clone();
    bare.params.options = oxideav_core::CodecOptions::new();
    let file = mux_with(&bare, &packets, |_| {});
    assert_eq!(anim_of(&file), (2, [1, 2, 3, 4]));

    // Muxer options state a field: it wins over the packet's, field by
    // field.
    let mut opt = bare.clone();
    opt.params.options.insert("loop_count", "9");
    let file = mux_with(&opt, &packets, |_| {});
    assert_eq!(anim_of(&file), (9, [1, 2, 3, 4]));

    // `set_metadata` comes first; unknown keys are dropped.
    let file = mux_with(&opt, &packets, |m| {
        assert!(m.carries_metadata_key("loop_count"));
        assert!(m.carries_metadata_key("background_color"));
        assert!(!m.carries_metadata_key("title"));
        m.set_metadata(&[
            ("background_color".into(), "#ffff00008080ffff".into()),
            ("title".into(), "ignored".into()),
        ])
        .unwrap();
    });
    assert_eq!(anim_of(&file), (9, [255, 0, 128, 255]));
    let file = mux_with(&opt, &packets, |m| {
        m.set_metadata(&[("loop_count".into(), "1".into())])
            .unwrap();
    });
    assert_eq!(anim_of(&file), (1, [1, 2, 3, 4]));
    // The demuxer reports what was written: plays, `#RRGGBBAA`.
    let (_, metadata, _, _) = pump(&ctx, &file, false);
    assert!(metadata.contains(&("loop_count".into(), "1".into())));
    assert!(metadata.contains(&("background_color".into(), "#01020304".into())));

    // One layered packet alone: a stated field is still written.
    let file = mux_with(&bare, &packets[..1], |m| {
        m.set_metadata(&[("loop_count".into(), "4".into())])
            .unwrap();
    });
    assert_eq!(anim_of(&file), (4, [1, 2, 3, 4]));
    assert_eq!(mux_with(&bare, &packets[..1], |_| {}), packets[0].data);

    // Values that do not parse are refused.
    let out = SharedBuf::default();
    let sink: Box<dyn oxideav_core::WriteSeek> = Box::new(out);
    let mut m = container_registry::open_muxer(sink, std::slice::from_ref(&bare)).unwrap();
    assert!(
        m.set_metadata(&[("loop_count".into(), "70000".into())])
            .is_err()
    );
    assert!(
        m.set_metadata(&[("background_color".into(), "blue".into())])
            .is_err()
    );
    assert!(m.set_metadata(&[]).is_ok());
}

// ---- hostile inputs --------------------------------------------------------

#[test]
fn hostile_records_and_frames_fail_cleanly() {
    let ctx = ctx();
    let mut params = CodecParameters::video(CodecId::new(CODEC_ID_VP8L));
    params.width = Some(8);
    params.height = Some(8);
    params.pixel_format = Some(PixelFormat::Rgba);
    let frame_with = |blob: Vec<u8>, pixels: usize| {
        CoreFrame::Video(
            VideoFrame {
                pts: Some(0),
                planes: vec![VideoPlane {
                    stride: 16,
                    data: vec![9u8; pixels * 4],
                }],
            }
            .with_blob(MetadataBlob::new(LayerRecord::blob_kind(), blob)),
        )
    };
    let good = LayerRecord::new(0, 0, 4, 4).to_bytes();
    for codec in [CODEC_ID_VP8L, CODEC_ID_VP8] {
        params.codec_id = CodecId::new(codec);
        let fresh = || ctx.codecs.first_encoder(&params).unwrap();
        // A record that does not parse.
        assert!(
            fresh()
                .send_frame(&frame_with(good[..20].to_vec(), 16))
                .is_err()
        );
        let mut bad = good;
        bad[0] = 9;
        assert!(fresh().send_frame(&frame_with(bad.to_vec(), 16)).is_err());
        // A record for another canvas.
        let other = LayerRecord::new(0, 0, 4, 4).with_canvas(9, 9).to_bytes();
        assert!(fresh().send_frame(&frame_with(other.to_vec(), 16)).is_err());
        // Planes smaller than the record says.
        let big = LayerRecord::new(0, 0, 4, 8).to_bytes();
        assert!(fresh().send_frame(&frame_with(big.to_vec(), 16)).is_err());
        // A huge layer far outside: nothing to allocate, one pixel out.
        let far = LayerRecord::new(i32::MAX, i32::MIN, u32::MAX, u32::MAX).to_bytes();
        let mut enc = fresh();
        enc.send_frame(&frame_with(far.to_vec(), 16)).unwrap();
        assert!(enc.receive_packet().is_ok());
        // The good one works.
        let mut enc = fresh();
        enc.send_frame(&frame_with(good.to_vec(), 16)).unwrap();
        assert!(enc.receive_packet().is_ok());
    }
    // Options that do not parse.
    params.codec_id = CodecId::new(CODEC_ID_VP8L);
    let mut bad = params.clone();
    bad.options.insert("loop_count", "many");
    assert!(ctx.codecs.first_encoder(&bad).is_err());
    let mut bad = params.clone();
    bad.options.insert("background_color", "#12");
    assert!(ctx.codecs.first_encoder(&bad).is_err());
    let mut empty = params.clone();
    empty.options.insert("loop_count", "");
    assert!(ctx.codecs.first_encoder(&empty).is_ok());
}

#[test]
fn hostile_packets_fail_cleanly_in_layer_mode() {
    let ctx = ctx();
    let (layers, canvas) = stored_layers();
    let file = layer1_file(&layers, canvas, 0, [0; 4]);
    let mut demux = open(&ctx, &file);
    let mut params = demux.streams()[0].params.clone();
    params.options.insert("layers", "true");
    let first = demux.next_packet().unwrap();
    let second = demux.next_packet().unwrap();

    // Truncations and bit flips of a packet: an error or a frame, never
    // a panic.
    for cut in [0, 11, 12, 20, 30, 47, 60, first.data.len() - 1] {
        let mut dec = ctx.codecs.first_decoder(&params).unwrap();
        let mut pkt = first.clone();
        pkt.data.truncate(cut);
        let _ = dec.send_packet(&pkt).and_then(|_| dec.receive_frame());
    }
    for at in (12..second.data.len()).step_by(3) {
        let mut dec = ctx.codecs.first_decoder(&params).unwrap();
        let mut pkt = second.clone();
        pkt.data[at] ^= 0xA5;
        let _ = dec.send_packet(&pkt).and_then(|_| dec.receive_frame());
    }
    // A frame placed outside the canvas is refused, as when compositing:
    // the ANMF `Frame X` field of the second packet pushed to the right.
    let anmf = second
        .data
        .windows(4)
        .position(|w| w == b"ANMF")
        .expect("ANMF chunk");
    let mut pkt = second.clone();
    pkt.data[anmf + 8] = 200;
    let mut dec = ctx.codecs.first_decoder(&params).unwrap();
    assert!(dec.send_packet(&pkt).is_err());
    // A packet for another canvas after the first.
    let other = layer1_file(
        &[layer(
            LayerRecord::new(0, 0, 4, 4).with_blend(LayerBlend::Source),
            |_, _| [1, 1, 1, 255],
            10,
        )],
        (4, 4),
        0,
        [0; 4],
    );
    let mut other_demux = open(&ctx, &other);
    let foreign = other_demux.next_packet().unwrap();
    let mut dec = ctx.codecs.first_decoder(&params).unwrap();
    dec.send_packet(&first).unwrap();
    assert!(dec.send_packet(&foreign).is_err());
    // After a reset the decoder takes a new canvas.
    dec.reset().unwrap();
    assert!(dec.send_packet(&foreign).is_ok());
}

// ---- a black-box tool's file ----------------------------------------------

#[test]
fn a_container_tools_animation_gives_the_expected_records() {
    let Some(tool) = tool("webpmux") else {
        eprintln!("skip: no black-box WebP container tool on PATH");
        return;
    };
    let dir = scratch("tool-file");
    let still = |name: &str, w: u32, h: u32, px: [u8; 4]| {
        let path = dir.join(name);
        let rgba = px.repeat((w * h) as usize);
        std::fs::write(
            &path,
            encode_rgba8(w, h, &rgba, &EncodeOptions::default()).unwrap(),
        )
        .unwrap();
        path
    };
    let a = still("a.webp", 16, 12, [200, 10, 10, 255]);
    let b = still("b.webp", 6, 4, [10, 200, 10, 255]);
    let c = still("c.webp", 4, 6, [10, 10, 200, 128]);
    let out = dir.join("anim.webp");
    // -frame FILE +duration+x+y+dispose(0 none, 1 background)±b(blend)
    let status = Command::new(&tool)
        .arg("-frame")
        .arg(&a)
        .arg("+100+0+0+0-b")
        .arg("-frame")
        .arg(&b)
        .arg("+50+2+4+1+b")
        .arg("-frame")
        .arg(&c)
        .arg("+70+10+6+0-b")
        .args(["-loop", "5", "-bgcolor", "64,16,32,48", "-o"])
        .arg(&out)
        .status()
        .expect("run the container tool");
    let file = std::fs::read(&out).unwrap_or_default();
    let _ = std::fs::remove_dir_all(&dir);
    assert!(status.success(), "container tool failed to assemble");

    let ctx = ctx();
    let (stream, metadata, packets, frames) = pump(&ctx, &file, true);
    assert_eq!(
        (stream.params.width, stream.params.height),
        (Some(16), Some(12))
    );
    // The tool's -bgcolor is A,R,G,B.
    assert!(
        metadata.contains(&("loop_count".into(), "5".into())),
        "{metadata:?}"
    );
    assert!(
        metadata.contains(&("background_color".into(), "#10203040".into())),
        "{metadata:?}"
    );
    let want = [
        (
            LayerRecord::new(0, 0, 16, 12)
                .with_dispose(LayerDispose::None)
                .with_blend(LayerBlend::Source),
            100,
        ),
        (
            LayerRecord::new(2, 4, 6, 4)
                .with_dispose(LayerDispose::Background)
                .with_blend(LayerBlend::Over),
            50,
        ),
        (
            LayerRecord::new(10, 6, 4, 6)
                .with_dispose(LayerDispose::None)
                .with_blend(LayerBlend::Source),
            70,
        ),
    ];
    assert_eq!(frames.len(), want.len());
    for (i, (frame, (record, delay))) in frames.iter().zip(&want).enumerate() {
        assert_eq!(record_of(frame), *record, "frame {i}");
        assert_eq!(packets[i].duration, Some(*delay), "frame {i} delay");
    }
    assert_eq!(&frames[2].planes[0].data[..4], [10, 10, 200, 128]);
}
