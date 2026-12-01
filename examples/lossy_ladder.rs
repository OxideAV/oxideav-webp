//! Lossy quality / speed ladder: for one picture, a row per quality,
//! effort and thread budget with the encode time, the file size and
//! the distortion of the decoded file against the source.
//!
//! ```text
//! cargo run --release --example lossy_ladder -- --size 800x533
//! cargo run --release --example lossy_ladder -- \
//!     --input photo.rgb --size 4000x3000 --quality 80 --effort 0,3,6 \
//!     --threads 1,8 --runs 5 --out /tmp/ladder
//! ```
//!
//! * `--size WxH` — picture size (default `800x533`).
//! * `--input FILE` — raw packed 8-bit RGB (`W * H * 3` bytes); without
//!   it the picture is a deterministic photo-like synthetic one.
//! * `--alpha` — add a soft-edged alpha plane and encode RGBA.
//! * `--quality LIST` (default `50,80,95`), `--effort LIST` (default
//!   `0,1,2,3,4,5,6`), `--threads LIST` (default `1`).
//! * `--runs N` — timed encodes per row (default 5); the smallest time
//!   is printed, the steadier figure on a machine doing other work.
//! * `--out DIR` — keep every file as `DIR/q<Q>_e<E>.webp`, plus the
//!   source as `DIR/source.ppm` (or `source.pam` with `--alpha`) for
//!   other tools.
//! * `--measure FILE.webp` — instead of encoding, decode that file
//!   (written by any encoder from the same source) and print its size,
//!   PSNR and SSIM.
//!
//! PSNR is over the R, G and B samples of the decoded file
//! (`decode_rgba8`) against the source. SSIM is the mean structural
//! similarity of the two pictures' luma (0.299 R + 0.587 G + 0.114 B)
//! over 8 x 8 windows every 4 samples, with the usual stabilisers
//! (0.01 * 255)^2 and (0.03 * 255)^2. The file is the same for every
//! thread budget; the example stops if it is not.

use std::time::Instant;

use oxideav_webp::{EncodeOptions, decode_rgba8, encode_rgb8, encode_rgba8};

/// Deterministic photo-like RGB picture: seven octaves of smooth lattice
/// noise per channel (correlated between channels, like a photograph's
/// luma), three shaded disks with soft edges, and a little per-sample
/// noise. No exact repeats, strong spatial correlation, a few edges.
fn photo_rgb(width: u32, height: u32) -> Vec<u8> {
    fn lattice(ix: u32, iy: u32, seed: u32) -> f32 {
        let mut h = ix
            .wrapping_mul(0x9E37_79B1)
            .wrapping_add(iy.wrapping_mul(0x85EB_CA77))
            .wrapping_add(seed.wrapping_mul(0xC2B2_AE3D));
        h ^= h >> 15;
        h = h.wrapping_mul(0x2C1B_3C6D);
        h ^= h >> 12;
        h = h.wrapping_mul(0x297A_2D39);
        h ^= h >> 15;
        (h & 0xFFFF) as f32 / 65535.0
    }
    fn smooth(x: f32, y: f32, seed: u32) -> f32 {
        let (x0, y0) = (x.floor(), y.floor());
        let (fx, fy) = (x - x0, y - y0);
        let (sx, sy) = (fx * fx * (3.0 - 2.0 * fx), fy * fy * (3.0 - 2.0 * fy));
        let (ix, iy) = (x0 as u32, y0 as u32);
        let a = lattice(ix, iy, seed);
        let b = lattice(ix + 1, iy, seed);
        let c = lattice(ix, iy + 1, seed);
        let d = lattice(ix + 1, iy + 1, seed);
        let top = a + (b - a) * sx;
        let bottom = c + (d - c) * sx;
        top + (bottom - top) * sy
    }
    fn octaves(x: f32, y: f32, seed: u32) -> f32 {
        let mut sum = 0.0;
        let mut amplitude = 0.5;
        let mut total = 0.0;
        let mut frequency = 1.0;
        for octave in 0..7 {
            sum += amplitude * smooth(x * frequency, y * frequency, seed + octave);
            total += amplitude;
            amplitude *= 0.9;
            frequency *= 2.0;
        }
        sum / total
    }
    let (w, h) = (width as f32, height as f32);
    let scale = 14.0 / 800.0;
    let disks = [
        (0.30 * w, 0.35 * h, 0.18 * h, [230.0, 190.0, 120.0]),
        (0.68 * w, 0.55 * h, 0.25 * h, [70.0, 110.0, 190.0]),
        (0.50 * w, 0.85 * h, 0.12 * h, [200.0, 60.0, 80.0]),
    ];
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut out = Vec::with_capacity(width as usize * height as usize * 3);
    for py in 0..height {
        for px in 0..width {
            let (x, y) = (px as f32, py as f32);
            let luma = octaves(x * scale, y * scale, 11);
            let mut rgb = [
                40.0 + 170.0 * (0.7 * luma + 0.3 * octaves(x * scale, y * scale, 23)),
                50.0 + 160.0 * (0.8 * luma + 0.2 * octaves(x * scale, y * scale, 37)),
                60.0 + 150.0 * (0.6 * luma + 0.4 * octaves(x * scale, y * scale, 53)),
            ];
            for (cx, cy, radius, colour) in disks {
                let distance = ((x - cx).powi(2) + (y - cy).powi(2)).sqrt();
                let cover = ((radius - distance) / 2.0).clamp(0.0, 1.0);
                if cover > 0.0 {
                    let shade = 0.55 + 0.45 * ((cx - x + cy - y) / (2.0 * radius)).clamp(-1.0, 1.0);
                    for (channel, base) in rgb.iter_mut().zip(colour) {
                        *channel += cover * (base * shade - *channel);
                    }
                }
            }
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            for (i, channel) in rgb.iter().enumerate() {
                let noise = ((state >> (8 * i)) & 0x7) as f32 - 3.5;
                out.push((channel + noise).clamp(0.0, 255.0) as u8);
            }
        }
    }
    out
}

/// `rgb` with an alpha channel: an opaque disc with a soft edge on a
/// transparent ground, a quarter of it at half opacity.
fn with_soft_alpha(rgb: &[u8], width: u32, height: u32) -> Vec<u8> {
    let (cx, cy) = (width as f32 / 2.0, height as f32 / 2.0);
    let radius = width.min(height) as f32 * 0.42;
    rgb.as_chunks::<3>()
        .0
        .iter()
        .enumerate()
        .flat_map(|(i, px)| {
            let (x, y) = ((i as u32 % width) as f32, (i as u32 / width) as f32);
            let distance = ((x - cx).powi(2) + (y - cy).powi(2)).sqrt();
            let mut alpha = ((radius - distance) * 12.0).clamp(0.0, 255.0);
            if x > cx && y > cy {
                alpha *= 0.5;
            }
            [px[0], px[1], px[2], alpha as u8]
        })
        .collect()
}

/// PSNR in dB over the colour samples of two packed pictures with
/// `step` bytes per pixel (alpha, when present, is left out).
fn psnr_rgb(a: &[u8], a_step: usize, b: &[u8], b_step: usize) -> f64 {
    let mut sum = 0u64;
    let mut count = 0u64;
    for (p, q) in a.chunks_exact(a_step).zip(b.chunks_exact(b_step)) {
        for c in 0..3 {
            let d = i64::from(p[c]) - i64::from(q[c]);
            sum += (d * d) as u64;
            count += 1;
        }
    }
    if sum == 0 {
        return f64::INFINITY;
    }
    10.0 * (255.0 * 255.0 * count as f64 / sum as f64).log10()
}

/// The luma plane of a packed picture with `step` bytes per pixel.
fn luma(pixels: &[u8], step: usize) -> Vec<f32> {
    pixels
        .chunks_exact(step)
        .map(|p| 0.299 * f32::from(p[0]) + 0.587 * f32::from(p[1]) + 0.114 * f32::from(p[2]))
        .collect()
}

/// Mean structural similarity of two `width x height` planes over 8 x 8
/// windows every 4 samples.
fn ssim(a: &[f32], b: &[f32], width: usize, height: usize) -> f64 {
    const WINDOW: usize = 8;
    const STEP: usize = 4;
    let (c1, c2) = ((0.01f64 * 255.0).powi(2), (0.03f64 * 255.0).powi(2));
    let (mut total, mut windows) = (0.0, 0u64);
    for y in (0..height.saturating_sub(WINDOW - 1)).step_by(STEP) {
        for x in (0..width.saturating_sub(WINDOW - 1)).step_by(STEP) {
            let (mut sa, mut sb, mut saa, mut sbb, mut sab) =
                (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
            for row in y..y + WINDOW {
                let at = row * width + x;
                for (p, q) in a[at..at + WINDOW].iter().zip(&b[at..at + WINDOW]) {
                    let (p, q) = (f64::from(*p), f64::from(*q));
                    sa += p;
                    sb += q;
                    saa += p * p;
                    sbb += q * q;
                    sab += p * q;
                }
            }
            let n = (WINDOW * WINDOW) as f64;
            let (ma, mb) = (sa / n, sb / n);
            let (va, vb, cov) = (saa / n - ma * ma, sbb / n - mb * mb, sab / n - ma * mb);
            total += ((2.0 * ma * mb + c1) * (2.0 * cov + c2))
                / ((ma * ma + mb * mb + c1) * (va + vb + c2));
            windows += 1;
        }
    }
    if windows == 0 {
        1.0
    } else {
        total / windows as f64
    }
}

fn list<T: std::str::FromStr>(text: &str) -> Vec<T> {
    text.split(',')
        .filter_map(|s| s.trim().parse().ok())
        .collect()
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let value = |name: &str| -> Option<&str> {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1))
            .map(String::as_str)
    };
    let (width, height): (u32, u32) = value("--size")
        .and_then(|s| {
            let (w, h) = s.split_once('x')?;
            Some((w.parse().ok()?, h.parse().ok()?))
        })
        .unwrap_or((800, 533));
    let alpha = args.iter().any(|a| a == "--alpha");
    let qualities: Vec<f32> = list(value("--quality").unwrap_or("50,80,95"));
    let efforts: Vec<u8> = list(value("--effort").unwrap_or("0,1,2,3,4,5,6"));
    let threads: Vec<usize> = list(value("--threads").unwrap_or("1"));
    let runs: usize = value("--runs").and_then(|s| s.parse().ok()).unwrap_or(5);
    let out_dir = value("--out");

    let rgb = match value("--input") {
        Some(path) => {
            let data = std::fs::read(path).expect("read --input");
            assert_eq!(
                data.len(),
                width as usize * height as usize * 3,
                "--input must hold width * height * 3 bytes of packed RGB"
            );
            data
        }
        None => photo_rgb(width, height),
    };
    let (pixels, step) = if alpha {
        (with_soft_alpha(&rgb, width, height), 4)
    } else {
        (rgb, 3)
    };
    let source_luma = luma(&pixels, step);
    if let Some(dir) = out_dir {
        std::fs::create_dir_all(dir).expect("create --out");
        let (name, header) = if alpha {
            (
                "source.pam",
                format!(
                    "P7\nWIDTH {width}\nHEIGHT {height}\nDEPTH 4\nMAXVAL 255\nTUPLTYPE RGB_ALPHA\nENDHDR\n"
                ),
            )
        } else {
            ("source.ppm", format!("P6\n{width} {height}\n255\n"))
        };
        let mut file = header.into_bytes();
        file.extend_from_slice(&pixels);
        std::fs::write(format!("{dir}/{name}"), file).expect("write source");
    }

    if let Some(path) = value("--measure") {
        let file = std::fs::read(path).expect("read --measure");
        let decoded = decode_rgba8(&file).expect("decode");
        assert_eq!((decoded.width, decoded.height), (width, height));
        println!(
            "{path}: {} bytes, PSNR {:.2} dB, SSIM {:.4}",
            file.len(),
            psnr_rgb(&pixels, step, &decoded.data, 4),
            ssim(
                &source_luma,
                &luma(&decoded.data, 4),
                width as usize,
                height as usize
            )
        );
        return;
    }

    let mut head = vec!["quality".to_string(), "effort".to_string()];
    head.extend(
        threads
            .iter()
            .map(|t| format!("{t} thread{} ms", if *t == 1 { "" } else { "s" })),
    );
    head.extend(["bytes", "PSNR dB", "SSIM"].map(str::to_string));
    println!(
        "\n{width}x{height}{}, smallest of {runs} runs\n",
        if alpha { " with alpha" } else { "" }
    );
    println!("| {} |", head.join(" | "));
    println!("|{}|", vec!["---:"; head.len()].join("|"));
    for &quality in &qualities {
        for &effort in &efforts {
            let mut fields = vec![format!("{quality}"), effort.to_string()];
            let mut file: Option<Vec<u8>> = None;
            for &budget in &threads {
                let opts = EncodeOptions::default()
                    .with_quality(quality)
                    .with_effort(effort)
                    .with_threads(budget);
                let mut best = f64::MAX;
                for _ in 0..runs.max(1) {
                    let start = Instant::now();
                    let out = if alpha {
                        encode_rgba8(width, height, &pixels, &opts)
                    } else {
                        encode_rgb8(width, height, &pixels, &opts)
                    }
                    .expect("encode");
                    best = best.min(start.elapsed().as_secs_f64() * 1e3);
                    match &file {
                        Some(first) => assert!(*first == out, "thread budget changed the file"),
                        None => file = Some(out),
                    }
                }
                fields.push(if best >= 100.0 {
                    format!("{best:.0}")
                } else if best >= 10.0 {
                    format!("{best:.1}")
                } else {
                    format!("{best:.2}")
                });
            }
            let file = file.expect("at least one thread budget");
            let decoded = decode_rgba8(&file).expect("decode");
            assert_eq!((decoded.width, decoded.height), (width, height));
            fields.push(file.len().to_string());
            fields.push(format!("{:.2}", psnr_rgb(&pixels, step, &decoded.data, 4)));
            fields.push(format!(
                "{:.4}",
                ssim(
                    &source_luma,
                    &luma(&decoded.data, 4),
                    width as usize,
                    height as usize
                )
            ));
            println!("| {} |", fields.join(" | "));
            if let Some(dir) = out_dir {
                std::fs::write(format!("{dir}/q{quality}_e{effort}.webp"), &file)
                    .expect("write file");
            }
        }
    }
}
