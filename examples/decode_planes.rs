//! Decode a `.webp` still and write its native sample planes, for
//! comparing this decoder with other tools sample for sample.
//!
//! ```text
//! cargo run --release --example decode_planes -- \
//!     in.webp out.yuv [out.alpha [out.rgba]] [--runs N] [--threads T]
//! ```
//!
//! A lossy file writes its 4:2:0 planes tightly packed, Y then Cb then
//! Cr (`W * H + 2 * ceil(W / 2) * ceil(H / 2)` bytes) — no colour
//! conversion or chroma upsampling is involved, so two conforming
//! decoders must write identical files. A lossless file writes packed
//! RGB. The alpha plane (`W * H` bytes, `0xff` where the file has none)
//! goes to the third argument when given, and the picture converted to
//! packed RGBA (`to_rgba8`) to the fourth. `--threads T` is
//! `DecodeOptions::with_threads` (default 1). With `--runs N` the decode is
//! repeated and the smallest wall-clock times printed: the decode to
//! native planes and, when the fourth argument is given, their conversion
//! to packed RGBA.

use std::time::Instant;

use oxideav_webp::{DecodeOptions, PixelFormat, decode_with};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let number = |name: &str| -> Option<usize> {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1))
            .and_then(|s| s.parse().ok())
    };
    let runs = number("--runs").unwrap_or(1);
    let options = DecodeOptions::default().with_threads(number("--threads").unwrap_or(1));
    let paths: Vec<&String> = args.iter().take_while(|a| !a.starts_with("--")).collect();
    let [input, output, rest @ ..] = paths.as_slice() else {
        eprintln!(
            "usage: decode_planes in.webp out.yuv [out.alpha [out.rgba]] [--runs N] [--threads T]"
        );
        std::process::exit(2);
    };
    let convert = rest.len() >= 2;
    let file = std::fs::read(input).expect("read input");
    let (mut best, mut best_rgba) = (f64::MAX, f64::MAX);
    let mut image = None;
    for _ in 0..runs.max(1) {
        let start = Instant::now();
        let decoded = decode_with(&file, &options).expect("decode");
        best = best.min(start.elapsed().as_secs_f64() * 1e3);
        if convert {
            let start = Instant::now();
            let rgba = decoded.to_rgba8();
            best_rgba = best_rgba.min(start.elapsed().as_secs_f64() * 1e3);
            drop(rgba);
        }
        image = Some(decoded);
    }
    let image = image.expect("at least one run");
    let (w, h) = (image.width as usize, image.height as usize);
    let tight = |plane: usize, row_bytes: usize, rows: usize, out: &mut Vec<u8>| {
        let p = &image.planes[plane];
        for row in 0..rows {
            out.extend_from_slice(&p.data[row * p.stride..row * p.stride + row_bytes]);
        }
    };
    let mut colour = Vec::new();
    let mut alpha = vec![0xff; w * h];
    match image.format {
        PixelFormat::Yuv420P | PixelFormat::Yuva420P => {
            let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
            tight(0, w, h, &mut colour);
            tight(1, cw, ch, &mut colour);
            tight(2, cw, ch, &mut colour);
            if image.format == PixelFormat::Yuva420P {
                alpha.clear();
                tight(3, w, h, &mut alpha);
            }
        }
        _ => {
            let rgba = image.to_rgba8();
            for (px, a) in rgba.as_chunks::<4>().0.iter().zip(alpha.iter_mut()) {
                colour.extend_from_slice(&px[..3]);
                *a = px[3];
            }
        }
    }
    std::fs::write(output, &colour).expect("write planes");
    if let Some(alpha_path) = rest.first() {
        std::fs::write(alpha_path, &alpha).expect("write alpha");
    }
    if let Some(rgba_path) = rest.get(1) {
        std::fs::write(rgba_path, image.to_rgba8()).expect("write rgba");
    }
    print!(
        "{w}x{h} {:?} {} bytes: planes in {best:.2} ms",
        image.format,
        file.len()
    );
    if convert {
        print!(", to RGBA in {best_rgba:.2} ms");
    }
    println!(" (smallest of {runs})");
}
