//! Pins of the lossy (`VP8 `) encode path's output bytes.
//!
//! The VP8 bitstream comes from the `oxideav-vp8` encoder; this crate
//! wraps it in the RIFF container, with a `VP8X` header, an `ALPH` plane
//! and metadata chunks when the image needs them. A change to that
//! wrapping meant to leave the output alone must leave every pin as it
//! is.

mod common;

/// The pins are taken at the default method: the cost-model mode search
/// with the token probabilities fitted in the one search and the loop
/// filter chosen on a sample of the picture (`oxideav-vp8` 0.2.10), and
/// the default lossless level for the `ALPH` plane. `PIN_PRINT=1` prints the current values
/// instead of checking them.
const PIN_METHOD: u8 = 4;

use common::{fnv1a64, photo_rgba};
use oxideav_webp::{EncodeOptions, decode_all, encode, encode_rgba8};

/// `(fixture, length, FNV-1a 64)` of the first frame of every committed
/// fixture, encoded at quality 80 with its metadata at [`PIN_METHOD`].
const FIXTURE_PINS: &[(&str, usize, u64)] = &[
    ("animated-3-frames-rgb.webp", 592, 0x5e986046512e2cfc),
    ("animated-with-alpha.webp", 592, 0x5e986046512e2cfc),
    ("extended-with-exif.webp", 1152, 0xe7d71d2be19acd71),
    ("extended-with-icc-profile.webp", 1410, 0x59643c0c0abbb6ec),
    ("extended-with-xmp.webp", 1424, 0xe14b37cd9b2b0ec0),
    ("lossless-128x128-natural.webp", 388, 0x563e61f28c619aff),
    ("lossless-1x1.webp", 56, 0x9d3c8c28834d156e),
    ("lossless-32x32-rgb.webp", 136, 0xdb845e65f2611353),
    ("lossless-32x32-rgba.webp", 194, 0x290dc324f25ac184),
    ("lossless-color-cache-stress.webp", 2258, 0xb6003120e314358f),
    (
        "lossless-color-indexing-paletted.webp",
        370,
        0x8ec9dd41066a8174,
    ),
    ("lossless-cross-color-active.webp", 208, 0x906a3081ad0a6352),
    ("lossy-1x1.webp", 58, 0xced774ed0310402c),
    ("lossy-near-lossless-q40.webp", 1136, 0xeb120924a1d52e7d),
    ("lossy-with-alpha-128x128.webp", 2922, 0x3771a31eb5bbdd1b),
];

fn assert_pin(what: &str, out: &[u8], len: usize, hash: u64) {
    if std::env::var_os("PIN_PRINT").is_some() {
        eprintln!(
            "PIN {what} {} {:#018x} (was {len} {hash:#018x})",
            out.len(),
            fnv1a64(out)
        );
        return;
    }
    assert_eq!(
        (out.len(), fnv1a64(out)),
        (len, hash),
        "{what}: lossy output changed"
    );
}

#[test]
fn every_fixture_encodes_to_its_pinned_lossy_bytes() {
    let opts = EncodeOptions::default()
        .with_quality(80.0)
        .with_method(PIN_METHOD);
    for &(name, len, hash) in FIXTURE_PINS {
        let path = format!("{}/tests/data/{name}", env!("CARGO_MANIFEST_DIR"));
        let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("read {path}: {e}"));
        let frames = decode_all(&bytes).expect("fixture decodes");
        let out = encode(&frames[0].image, &opts).expect("lossy encode");
        assert_pin(name, &out, len, hash);
    }
}

#[test]
fn photos_encode_to_their_pinned_lossy_bytes() {
    let opts = EncodeOptions::default()
        .with_quality(80.0)
        .with_method(PIN_METHOD);
    for (side, len, hash) in [
        (64u32, 332usize, 0xd7b0bcb2b93018b0u64),
        (96, 544, 0x14f3639707d959be),
    ] {
        let out = encode_rgba8(side, side, &photo_rgba(side, side), &opts).expect("lossy encode");
        assert_pin(&format!("photo {side}"), &out, len, hash);
    }
}

/// The `webp_vp8` framework encoder wraps every packet in the container
/// too.
#[cfg(feature = "registry")]
#[test]
fn the_framework_encoder_packet_keeps_its_pinned_bytes() {
    use oxideav_core::{CodecId, CodecParameters, Frame, PixelFormat, VideoFrame, VideoPlane};

    let (w, h) = (48usize, 40usize);
    let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
    let y: Vec<u8> = (0..w * h)
        .map(|i| ((i % w) * 5 + (i / w) * 3) as u8)
        .collect();
    let u: Vec<u8> = (0..cw * ch).map(|i| (100 + (i % cw) * 2) as u8).collect();
    let v: Vec<u8> = (0..cw * ch).map(|i| (150 - (i / cw) * 2) as u8).collect();
    let mut params = CodecParameters::video(CodecId::new(oxideav_webp::CODEC_ID_VP8));
    params.width = Some(w as u32);
    params.height = Some(h as u32);
    params.pixel_format = Some(PixelFormat::Yuv420P);
    let mut enc = oxideav_webp::encoder_vp8::make_encoder_with_quality(&params, 80.0)
        .expect("vp8 framework encoder");
    let frame = Frame::Video(VideoFrame {
        pts: Some(0),
        planes: vec![
            VideoPlane { stride: w, data: y },
            VideoPlane {
                stride: cw,
                data: u,
            },
            VideoPlane {
                stride: cw,
                data: v,
            },
        ],
    });
    enc.send_frame(&frame).expect("send");
    let packet = enc.receive_packet().expect("packet");
    assert_pin("framework packet", &packet.data, 302, 0x09fe52e02fc0611f);
}
