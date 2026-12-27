//! Criterion bench — the framework (registry) animation paths, with and
//! without the per-frame `image-layer` record.
//!
//! One 12-frame 128×128 timeline (a 32×32 square moving over a
//! gradient, coded as dirty rectangles) is opened through the `webp`
//! demuxer and decoded by the registered decoder; a 4-frame run of the
//! same pictures is coded by the registered `webp_vp8l` / `webp_vp8`
//! encoders and merged by the muxer.
//!
//! * `registry_anim_decode_composited` — the default: every packet
//!   comes out as the composited canvas.
//! * `registry_anim_decode_layers` — the `layers` decoder option: the
//!   file's own rectangles, each with its record.
//! * `registry_vp8l_encode_full` / `registry_vp8_encode_full` — frames
//!   without a record: one full-canvas still per frame, then the mux.
//! * `registry_vp8l_encode_layers` — the same pictures sent as 32×32
//!   rectangles with a record.
//!
//! The first, third and fourth cells are the paths that existed before
//! the record did; they are the before / after figures of
//! `BENCHMARKS.md`.
//!
//! ```text
//! cargo bench --bench layer_carriage
//! ```

use std::io::{Cursor, Seek, SeekFrom, Write};
use std::sync::{Arc, Mutex};

use criterion::{Criterion, black_box, criterion_group, criterion_main};
use oxideav_core::{
    CodecId, CodecParameters, Error as CoreError, Frame as CoreFrame, MetadataBlob, Packet,
    PixelFormat, RuntimeContext, StreamInfo, VideoFrame, VideoPlane,
};
use oxideav_webp::container_registry::{self, TIME_BASE};
use oxideav_webp::layer::{LayerBlend, LayerDispose, LayerRecord};
use oxideav_webp::{AnimFrame, AnimFrameMode, EncodeOptions, Metadata, encode_animation_frames};

const W: u32 = 128;
const H: u32 = 128;
const FRAMES: u32 = 12;
const SQUARE: u32 = 32;

fn square_origin(i: u32) -> (u32, u32) {
    ((i * 8) % (W - SQUARE), (i * 6) % (H - SQUARE))
}

fn frame_pixels(i: u32) -> Vec<u8> {
    let mut buf = Vec::with_capacity((W * H * 4) as usize);
    let (sq_x, sq_y) = square_origin(i);
    for y in 0..H {
        for x in 0..W {
            if x >= sq_x && x < sq_x + SQUARE && y >= sq_y && y < sq_y + SQUARE {
                buf.extend_from_slice(&[0xff, 0x40, (i * 20) as u8, 0xff]);
            } else {
                buf.extend_from_slice(&[x as u8, y as u8, ((x + y) / 2) as u8, 0xff]);
            }
        }
    }
    buf
}

fn square_pixels(i: u32) -> Vec<u8> {
    let mut buf = Vec::with_capacity((SQUARE * SQUARE * 4) as usize);
    for _ in 0..SQUARE * SQUARE {
        buf.extend_from_slice(&[0xff, 0x40, (i * 20) as u8, 0xff]);
    }
    buf
}

fn timeline() -> Vec<u8> {
    let frames: Vec<AnimFrame> = (0..FRAMES)
        .map(|i| {
            let mut f = AnimFrame::new(W, H, frame_pixels(i), 40);
            f.mode = AnimFrameMode::Delta;
            f
        })
        .collect();
    encode_animation_frames(&frames, &Metadata::default(), &EncodeOptions::default())
        .expect("assemble animation")
}

fn ctx() -> RuntimeContext {
    let mut ctx = RuntimeContext::new();
    oxideav_webp::register(&mut ctx);
    ctx
}

/// Demux `bytes` and decode every packet; `layers` sets the decoder
/// option. Returns the number of plane bytes handed out.
fn decode_through_registry(ctx: &RuntimeContext, bytes: &[u8], layers: bool) -> usize {
    let reader: Box<dyn oxideav_core::ReadSeek> = Box::new(Cursor::new(bytes.to_vec()));
    let mut demux = container_registry::open_demuxer(reader, &ctx.codecs).expect("open_demuxer");
    let mut params = demux.streams()[0].params.clone();
    if layers {
        params.options.insert("layers", "true");
    }
    let mut dec = ctx.codecs.first_decoder(&params).expect("first_decoder");
    let mut total = 0usize;
    loop {
        match demux.next_packet() {
            Ok(pkt) => {
                dec.send_packet(&pkt).expect("send_packet");
                loop {
                    match dec.receive_frame() {
                        Ok(CoreFrame::Video(v)) => total += v.planes[0].data.len(),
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
    total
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

/// Encode `frames` with the registered encoder `codec` and mux the
/// packets; returns the file.
fn encode_through_registry(ctx: &RuntimeContext, codec: &str, frames: &[CoreFrame]) -> Vec<u8> {
    let mut params = CodecParameters::video(CodecId::new(codec));
    params.width = Some(W);
    params.height = Some(H);
    params.pixel_format = Some(PixelFormat::Rgba);
    let mut enc = ctx.codecs.first_encoder(&params).expect("first_encoder");
    let mut packets: Vec<Packet> = Vec::new();
    for (i, f) in frames.iter().enumerate() {
        enc.send_frame(f).expect("send_frame");
        let mut pkt = enc.receive_packet().expect("receive_packet");
        pkt.time_base = TIME_BASE;
        pkt.pts = Some(i as i64 * 40);
        pkt.duration = Some(40);
        packets.push(pkt);
    }
    let stream = StreamInfo {
        index: 0,
        time_base: TIME_BASE,
        duration: None,
        start_time: Some(0),
        params: enc.output_params().clone(),
    };
    let out = SharedBuf::default();
    let sink: Box<dyn oxideav_core::WriteSeek> = Box::new(out.clone());
    let mut mux = container_registry::open_muxer(sink, std::slice::from_ref(&stream)).unwrap();
    mux.write_header().unwrap();
    for p in &packets {
        mux.write_packet(p).unwrap();
    }
    mux.write_trailer().unwrap();
    out.0.lock().unwrap().get_ref().clone()
}

fn full_frames(n: u32) -> Vec<CoreFrame> {
    (0..n)
        .map(|i| {
            CoreFrame::Video(VideoFrame {
                pts: Some(i64::from(i) * 40),
                planes: vec![VideoPlane {
                    stride: (W * 4) as usize,
                    data: frame_pixels(i),
                }],
            })
        })
        .collect()
}

/// Frame 0 whole, then the moving square as a 32×32 layer.
fn layer_frames(n: u32) -> Vec<CoreFrame> {
    (0..n)
        .map(|i| {
            let (record, stride, data) = if i == 0 {
                (
                    LayerRecord::new(0, 0, W, H).with_blend(LayerBlend::Source),
                    (W * 4) as usize,
                    frame_pixels(0),
                )
            } else {
                let (x, y) = square_origin(i);
                (
                    LayerRecord::new(x as i32, y as i32, SQUARE, SQUARE)
                        .with_dispose(LayerDispose::None),
                    (SQUARE * 4) as usize,
                    square_pixels(i),
                )
            };
            let vf = VideoFrame {
                pts: Some(i64::from(i) * 40),
                planes: vec![VideoPlane { stride, data }],
            }
            .with_blob(MetadataBlob::new(
                LayerRecord::blob_kind(),
                record.to_bytes().to_vec(),
            ));
            CoreFrame::Video(vf)
        })
        .collect()
}

fn bench_layer_carriage(c: &mut Criterion) {
    let ctx = ctx();
    let file = timeline();
    assert_eq!(
        decode_through_registry(&ctx, &file, false),
        (FRAMES * W * H * 4) as usize
    );
    assert!(decode_through_registry(&ctx, &file, true) < (FRAMES * W * H * 4) as usize);

    c.bench_function("registry_anim_decode_composited", |b| {
        b.iter(|| black_box(decode_through_registry(&ctx, black_box(&file), false)))
    });
    c.bench_function("registry_anim_decode_layers", |b| {
        b.iter(|| black_box(decode_through_registry(&ctx, black_box(&file), true)))
    });

    let full = full_frames(4);
    let layers = layer_frames(4);
    assert!(
        encode_through_registry(&ctx, "webp_vp8l", &layers).len()
            < encode_through_registry(&ctx, "webp_vp8l", &full).len()
    );
    c.bench_function("registry_vp8l_encode_full", |b| {
        b.iter(|| black_box(encode_through_registry(&ctx, "webp_vp8l", black_box(&full))))
    });
    c.bench_function("registry_vp8_encode_full", |b| {
        b.iter(|| black_box(encode_through_registry(&ctx, "webp_vp8", black_box(&full))))
    });
    c.bench_function("registry_vp8l_encode_layers", |b| {
        b.iter(|| {
            black_box(encode_through_registry(
                &ctx,
                "webp_vp8l",
                black_box(&layers),
            ))
        })
    });
}

criterion_group!(benches, bench_layer_carriage);
criterion_main!(benches);
