//! Decode a `.webp` still and write its native sample planes, for
//! comparing this decoder with other tools sample for sample.
//!
//! ```text
//! cargo run --release --example decode_planes -- \
//!     in.webp out.yuv [out.alpha [out.rgba]] [--runs N]
//! ```
//!
//! A lossy file writes its 4:2:0 planes tightly packed, Y then Cb then
//! Cr (`W * H + 2 * ceil(W / 2) * ceil(H / 2)` bytes) — no colour
//! conversion or chroma upsampling is involved, so two conforming
//! decoders must write identical files. A lossless file writes packed
//! RGB. The alpha plane (`W * H` bytes, `0xff` where the file has none)
//! goes to the third argument when given, and the picture converted to
//! packed RGBA (`to_rgba8`) to the fourth. With `--runs N` the decode is
//! repeated and the smallest wall-clock time printed.

use std::time::Instant;

use oxideav_webp::{PixelFormat, decode};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let runs: usize = args
        .iter()
        .position(|a| a == "--runs")
        .and_then(|i| args.get(i + 1))
        .and_then(|s| s.parse().ok())
        .unwrap_or(1);
    let paths: Vec<&String> = args.iter().take_while(|a| !a.starts_with("--")).collect();
    let [input, output, rest @ ..] = paths.as_slice() else {
        eprintln!("usage: decode_planes in.webp out.yuv [out.alpha [out.rgba]] [--runs N]");
        std::process::exit(2);
    };
    let file = std::fs::read(input).expect("read input");
    let mut best = f64::MAX;
    let mut image = None;
    for _ in 0..runs.max(1) {
        let start = Instant::now();
        let decoded = decode(&file).expect("decode");
        best = best.min(start.elapsed().as_secs_f64() * 1e3);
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
    println!(
        "{w}x{h} {:?} {} bytes decoded in {best:.2} ms (smallest of {runs})",
        image.format,
        file.len()
    );
}
