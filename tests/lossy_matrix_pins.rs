//! The lossy option matrix, pinned: two picture sizes x five qualities x
//! every `EncodeOptions::method` for an opaque picture, and the smaller
//! size x two qualities x every method for one with an alpha plane —
//! each cell by the length and FNV-1a 64 of the file and the FNV-1a 64
//! of the planes this crate's decoder reconstructs from it.
//!
//! Provenance of the pins: with `LOSSY_MATRIX_DIR=<dir>` the test also
//! writes every file as `<dir>/<cell>.webp` and the decoded planes (Y,
//! Cb, Cr and, with alpha, A; tightly packed) as `<dir>/<cell>.planes`.
//! On the development machine each of those 84 files was decoded by two
//! black-box decoders,
//!
//! ```text
//! dwebp -quiet <cell>.webp -yuv -o <cell>.d
//! ffmpeg -v error -i <cell>.webp -pix_fmt yuv420p -f rawvideo <cell>.f   # yuva420p with alpha
//! ```
//!
//! and both outputs were byte-identical to `<cell>.planes` for all 84.
//! So a cell that still matches its pin is a file those decoders read to
//! exactly these samples. `PIN_PRINT=1` prints the table instead of
//! checking it.

mod common;

use common::{fnv1a64, photo_rgba};
use oxideav_webp::{EncodeOptions, PixelFormat, decode, encode_rgba8};

const SIZES: [(u32, u32); 2] = [(61, 47), (128, 80)];
const QUALITIES: [f32; 5] = [0.0, 50.0, 80.0, 95.0, 100.0];
/// Qualities of the cells with an alpha plane (the first of [`SIZES`]
/// only: the plane's lossless search does not depend on the quality).
const ALPHA_QUALITIES: [f32; 2] = [50.0, 95.0];

/// The photo-like picture with a soft-edged disc of opacity: transparent
/// corners, an opaque centre, every level in between (integer arithmetic
/// only).
fn with_alpha_disc(mut rgba: Vec<u8>, width: u32, height: u32) -> Vec<u8> {
    let (cx, cy) = (i64::from(width) / 2, i64::from(height) / 2);
    let radius = i64::from(width.min(height)) * 2 / 5;
    for (i, px) in rgba.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        let (x, y) = (
            (i as u32 % width) as i64 - cx,
            (i as u32 / width) as i64 - cy,
        );
        let inside = radius * radius - (x * x + y * y);
        px[3] = (inside * 2).clamp(0, 255) as u8;
    }
    rgba
}

/// The decoded planes of a lossy file, tightly packed: Y, Cb, Cr, then A
/// when the file has an alpha plane.
fn decoded_planes(file: &[u8], width: u32, height: u32, alpha: bool) -> Vec<u8> {
    let image = decode(file).expect("decode");
    assert_eq!((image.width, image.height), (width, height));
    let want = if alpha {
        PixelFormat::Yuva420P
    } else {
        PixelFormat::Yuv420P
    };
    assert_eq!(image.format, want, "native layout");
    let (w, h) = (width as usize, height as usize);
    let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
    let mut out = Vec::new();
    for (plane, (row_bytes, rows)) in image
        .planes
        .iter()
        .zip([(w, h), (cw, ch), (cw, ch), (w, h)])
    {
        for row in 0..rows {
            out.extend_from_slice(&plane.data[row * plane.stride..row * plane.stride + row_bytes]);
        }
    }
    out
}

/// `(file length, file FNV-1a 64, decoded planes FNV-1a 64)` per cell, in
/// the order of the loops of [`every_cell_matches_its_pin`].
#[rustfmt::skip]
const PINS: &[(usize, u64, u64)] = &[
    (96, 0xc8cd7ff2287572d6, 0x42dd407d93330818), // 61x47-q0-m0
    (90, 0xf7031036b16bb113, 0xaa50e1958963fd9b), // 61x47-q0-m1
    (90, 0xf7031036b16bb113, 0xaa50e1958963fd9b), // 61x47-q0-m2
    (90, 0x6dda593a46670659, 0xd7132f408f5fe826), // 61x47-q0-m3
    (90, 0x6dda593a46670659, 0xd7132f408f5fe826), // 61x47-q0-m4
    (88, 0x843de3bcdd7b84a8, 0x647f167028440e8d), // 61x47-q0-m5
    (88, 0x843de3bcdd7b84a8, 0x647f167028440e8d), // 61x47-q0-m6
    (150, 0xce4b7b480523e4e6, 0xf9c475da9eecd70b), // 61x47-q50-m0
    (144, 0x12fdf22f8c461926, 0x20f1839f722076a3), // 61x47-q50-m1
    (144, 0xafca742e8f7ac7d2, 0x8262893c31656476), // 61x47-q50-m2
    (144, 0x49fb9fe4e8077c68, 0x190f2f1e263daf78), // 61x47-q50-m3
    (144, 0x49fb9fe4e8077c68, 0x190f2f1e263daf78), // 61x47-q50-m4
    (138, 0x058250ce4932524a, 0x639658ecf561fac2), // 61x47-q50-m5
    (138, 0x47e287b644f7bf35, 0x5c4c7c404de2a526), // 61x47-q50-m6
    (298, 0xdfdb68b8b0808442, 0xbece7026b1018761), // 61x47-q80-m0
    (286, 0x3566523f300ed5e8, 0xd592263e542394c4), // 61x47-q80-m1
    (288, 0x49a168effe8ab1ac, 0x0da97cc2d78a4164), // 61x47-q80-m2
    (288, 0x87f8ba55ddd0be63, 0x0845025bb1c0aef1), // 61x47-q80-m3
    (288, 0x87f8ba55ddd0be63, 0x0845025bb1c0aef1), // 61x47-q80-m4
    (284, 0x06817df6ac09c786, 0x01fb664b0339cc3d), // 61x47-q80-m5
    (284, 0x46efae2c3d540ba7, 0xbf2cb74755e0801e), // 61x47-q80-m6
    (1122, 0x577e153beeda3864, 0x3aded486d08158c0), // 61x47-q95-m0
    (988, 0x8493114cdc4a9a35, 0x737350e1e431c0b1), // 61x47-q95-m1
    (980, 0x40925093646977eb, 0x5e4ab600076f66ee), // 61x47-q95-m2
    (980, 0x40925093646977eb, 0x5e4ab600076f66ee), // 61x47-q95-m3
    (980, 0x40925093646977eb, 0x5e4ab600076f66ee), // 61x47-q95-m4
    (950, 0x4bc535fd2352db53, 0x6904cebf91135292), // 61x47-q95-m5
    (950, 0x4bc535fd2352db53, 0x6904cebf91135292), // 61x47-q95-m6
    (1950, 0x6bc96b851f619ebf, 0x48a675dc5bb02409), // 61x47-q100-m0
    (1802, 0x452e2de3d99e8f40, 0x6c70b8a9e216481f), // 61x47-q100-m1
    (1808, 0xa23b2eac9b16d7c5, 0x34583771911297e8), // 61x47-q100-m2
    (1808, 0xa23b2eac9b16d7c5, 0x34583771911297e8), // 61x47-q100-m3
    (1808, 0xa23b2eac9b16d7c5, 0x34583771911297e8), // 61x47-q100-m4
    (1786, 0xa8a2fbe9443fd3d2, 0x767d373759fb5023), // 61x47-q100-m5
    (1750, 0x2170b9842e6f6dad, 0x82dafae9a448314e), // 61x47-q100-m6
    (544, 0x15cf6ea5b2cfd4dd, 0x215b17539aceac16), // 61x47-alpha-q50-m0
    (518, 0x1fbda9283c9b37d6, 0xf26e109c577003ce), // 61x47-alpha-q50-m1
    (518, 0x589a89d4482c1ce2, 0xcf7afef79d26229d), // 61x47-alpha-q50-m2
    (480, 0x839ab168a0813c32, 0x550d7ca489dceee7), // 61x47-alpha-q50-m3
    (474, 0xa0f3d069355b0ab2, 0x550d7ca489dceee7), // 61x47-alpha-q50-m4
    (468, 0x89d93ab96e47fce8, 0x26f0670b58cffb39), // 61x47-alpha-q50-m5
    (468, 0x59bc03b124a8df03, 0x9c08093cf97c610d), // 61x47-alpha-q50-m6
    (1516, 0x6c3d23823620ae36, 0xb2b01741a43fa92f), // 61x47-alpha-q95-m0
    (1362, 0xb5ec68119c075f90, 0x08566e9bb0c8e5b4), // 61x47-alpha-q95-m1
    (1354, 0xb5ceb73b45760346, 0x40ab88865814ed55), // 61x47-alpha-q95-m2
    (1316, 0xbba41f2d1dc1f654, 0x40ab88865814ed55), // 61x47-alpha-q95-m3
    (1310, 0x4b4e2a0f1c00bb3c, 0x40ab88865814ed55), // 61x47-alpha-q95-m4
    (1280, 0x3c072e0f2740a5eb, 0x3a4cd39ef0a35dc9), // 61x47-alpha-q95-m5
    (1280, 0x3c072e0f2740a5eb, 0x3a4cd39ef0a35dc9), // 61x47-alpha-q95-m6
    (150, 0x520568c8bcf2b27e, 0x22d9aef46d223b75), // 128x80-q0-m0
    (132, 0x19fa547db6dc15a1, 0x5ce7b5c39b9238a5), // 128x80-q0-m1
    (132, 0x19fa547db6dc15a1, 0x5ce7b5c39b9238a5), // 128x80-q0-m2
    (132, 0xc9c684a116e57b53, 0x18f2ff37b0b5a8c2), // 128x80-q0-m3
    (132, 0xc9c684a116e57b53, 0x18f2ff37b0b5a8c2), // 128x80-q0-m4
    (128, 0x88f174f85a348517, 0xa483eb53a4daf896), // 128x80-q0-m5
    (128, 0x88f174f85a348517, 0xa483eb53a4daf896), // 128x80-q0-m6
    (234, 0x6fc71ad277ae01e3, 0x98543a9857eb3f75), // 128x80-q50-m0
    (218, 0x99ed9eb8978d6d61, 0x49b1593ff880b135), // 128x80-q50-m1
    (216, 0xee0b225fe959efc6, 0x06948f49e3c97ec1), // 128x80-q50-m2
    (216, 0x13222998a2deef78, 0x984d90a36f908a37), // 128x80-q50-m3
    (216, 0x13222998a2deef78, 0x984d90a36f908a37), // 128x80-q50-m4
    (222, 0x2bd75b3b151827f1, 0x259cae301018a260), // 128x80-q50-m5
    (222, 0x2bd75b3b151827f1, 0x259cae301018a260), // 128x80-q50-m6
    (644, 0x19aaaa1d684e4186, 0xb71af388f98cb3dc), // 128x80-q80-m0
    (602, 0xd4e06ccd13f6ed4b, 0x8f167726b0da883a), // 128x80-q80-m1
    (584, 0x4bd925b6192da9cf, 0x23063b913bf47b88), // 128x80-q80-m2
    (584, 0x1e3f19704f46384d, 0xc599100e002a47b0), // 128x80-q80-m3
    (584, 0x1e3f19704f46384d, 0xc599100e002a47b0), // 128x80-q80-m4
    (558, 0x098a502c51025a81, 0xc481ce883c2dcaf3), // 128x80-q80-m5
    (552, 0x90b065f65de44776, 0x494bbba41897a0b1), // 128x80-q80-m6
    (3322, 0x5bdf74ca05c04bf2, 0x385512bf3d56c62e), // 128x80-q95-m0
    (2770, 0xb20df75952078400, 0xc20231550b81854d), // 128x80-q95-m1
    (2786, 0x02db02af53d93741, 0x38542f6747edf31b), // 128x80-q95-m2
    (2786, 0x5f6a5045418148c1, 0x2c2a4620eb079df0), // 128x80-q95-m3
    (2786, 0x5f6a5045418148c1, 0x2c2a4620eb079df0), // 128x80-q95-m4
    (2694, 0xf1a5a76769dc4d04, 0x4ee3578aa421c7fd), // 128x80-q95-m5
    (2660, 0x3a788b23aee558fe, 0x9e741b42fcce565b), // 128x80-q95-m6
    (5786, 0x37be02c5805c0c7a, 0xeedee4976ff3e4d7), // 128x80-q100-m0
    (5276, 0x156b7c20d5642da6, 0x028744bceb144943), // 128x80-q100-m1
    (5268, 0x07e66f6d596e8e3b, 0x15ea887727e73c72), // 128x80-q100-m2
    (5268, 0x07e66f6d596e8e3b, 0x15ea887727e73c72), // 128x80-q100-m3
    (5268, 0x07e66f6d596e8e3b, 0x15ea887727e73c72), // 128x80-q100-m4
    (5292, 0x9e0044ae8e7a067f, 0xb6ba264f79026727), // 128x80-q100-m5
    (5250, 0x5ba7f8e53fd4fcc7, 0xee5aae74b7fa4b12), // 128x80-q100-m6
];

#[test]
fn every_cell_matches_its_pin() {
    let print = std::env::var_os("PIN_PRINT").is_some();
    let dir = std::env::var_os("LOSSY_MATRIX_DIR").map(std::path::PathBuf::from);
    if let Some(dir) = &dir {
        std::fs::create_dir_all(dir).expect("create LOSSY_MATRIX_DIR");
    }
    let mut cell = 0;
    for (width, height) in SIZES {
        for alpha in [false, true] {
            if alpha && (width, height) != SIZES[0] {
                continue;
            }
            let opaque = photo_rgba(width, height);
            let pixels = if alpha {
                with_alpha_disc(opaque, width, height)
            } else {
                opaque
            };
            let qualities = if alpha {
                &ALPHA_QUALITIES[..]
            } else {
                &QUALITIES[..]
            };
            for &quality in qualities {
                for method in 0..=6u8 {
                    let name = format!(
                        "{width}x{height}{}-q{quality}-m{method}",
                        if alpha { "-alpha" } else { "" }
                    );
                    let opts = EncodeOptions::default()
                        .with_quality(quality)
                        .with_method(method);
                    let file = encode_rgba8(width, height, &pixels, &opts).expect("encode");
                    let threaded = encode_rgba8(width, height, &pixels, &opts.with_threads(3))
                        .expect("encode");
                    assert!(file == threaded, "{name}: thread budget changed the file");
                    let planes = decoded_planes(&file, width, height, alpha);
                    if alpha {
                        let source: Vec<u8> =
                            pixels.as_chunks::<4>().0.iter().map(|p| p[3]).collect();
                        let decoded = &planes[planes.len() - source.len()..];
                        assert!(decoded == source, "{name}: alpha plane is not exact");
                    }
                    if let Some(dir) = &dir {
                        std::fs::write(dir.join(format!("{name}.webp")), &file).expect("write");
                        std::fs::write(dir.join(format!("{name}.planes")), &planes).expect("write");
                    }
                    let got = (file.len(), fnv1a64(&file), fnv1a64(&planes));
                    if print {
                        eprintln!(
                            "PIN     ({}, {:#018x}, {:#018x}), // {name}",
                            got.0, got.1, got.2
                        );
                    } else {
                        assert_eq!(PINS.get(cell), Some(&got), "{name} (cell {cell})");
                    }
                    cell += 1;
                }
            }
        }
    }
    if !print {
        assert_eq!(cell, PINS.len(), "pinned cells");
    }
}
