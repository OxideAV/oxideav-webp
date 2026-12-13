# oxideav-webp engineering notes

[Back to usage and installation](README.md)

[Performance](#performance) · [Lossy ladder](#lossy-ladder) · [Benchmarks](#benchmarks) · [Fuzzing](#fuzzing)

## Performance

Times in milliseconds for one call through the public entry points, on
a generated photo-like picture (smooth multi-octave noise, three shaded
discs, light sensor noise) at 800 x 533 and 2400 x 1600. "Before" is
0.3.2 plus the commits up to the API-hygiene pass; "after" is this
tree. Both were built in release mode and run on the same 18-core Apple
M-series machine; every cell is timed once per pass over the whole
matrix and the figure shown is the **minimum** over the passes (before:
20 passes for the lossy, alpha and decode tables, 9 for the lossless
and animation tables; after: 5; cells that take two seconds or more:
2). The machine was shared with other builds while "before" was
measured, which is why the minimum and not the median is shown:
single-thread timings of the same cell varied up to threefold between
passes. `cargo bench --bench still_matrix` prints the "after" tables on
your machine.

The "after" columns of the lossy, lossy-with-alpha, decode and lossy
animation rows were measured again after the lossy encoder moved to
`oxideav-vp8` 0.2.10 (new default and ladder): minimum of 7 passes on
the same machine at a load average above 20, so they sit somewhat above
what a quiet machine gives. The lossless rows are the earlier
measurement.

The `threads` columns are `EncodeOptions::with_threads(1 / 4 / 8)`;
the bytes are the same in every column of a row.

**Lossy encode**, `encode_rgb8`, quality 80. Before, `method` `0..=4`
were one encode — the exhaustive mode search, no loop filter — and
nothing but an alpha plane used a second thread. The levels are now the
ladder of [Options](README.md#options); every level's bytes differ from
"before". Quality as well as size changed, so read these rows with
[Lossy ladder](#lossy-ladder), which has PSNR and SSIM for each.

| size | effort | before: 1 / 4 / 8 threads ms | bytes | after: 1 / 4 / 8 threads ms | bytes |
|---|---|---:|---:|---:|---:|
| 800x533 | 0 | 46.8 / 46.6 / 47.2 | 28 872 | 12.0 / 4.32 / 3.50 | 30 514 |
| 800x533 | 1 | 46.7 / 46.7 / 46.7 | 28 872 | 21.4 / 6.84 / 5.08 | 28 460 |
| 800x533 | 2 | 46.8 / 46.2 / 46.5 | 28 872 | 24.2 / 7.61 / 5.58 | 28 104 |
| 800x533 | 4 | 46.5 / 46.7 / 46.7 | 28 872 | 28.7 / 8.48 / 7.20 | 28 104 |
| 800x533 | 5 | 93.2 / 93.6 / 93.0 | 27 262 | 50.5 / 14.3 / 10.5 | 27 498 |
| 800x533 | 6 | 151 / 152 / 152 | 27 262 | 146 / 40.8 / 27.7 | 27 284 |
| 2400x1600 | 0 | 400 / 407 / 410 | 237 368 | 102 / 34.2 / 23.8 | 249 590 |
| 2400x1600 | 1 | 405 / 400 / 396 | 237 368 | 167 / 50.4 / 33.3 | 232 206 |
| 2400x1600 | 2 | 407 / 402 / 418 | 237 368 | 190 / 56.4 / 36.7 | 230 196 |
| 2400x1600 | 4 | 413 / 406 / 396 | 237 368 | 209 / 56.3 / 36.3 | 230 196 |
| 2400x1600 | 5 | 801 / 807 / 803 | 222 538 | 388 / 102 / 65.5 | 224 242 |
| 2400x1600 | 6 | 1283 / 1273 / 1274 | 222 538 | 1234 / 339 / 205 | 222 296 |

**Lossy encode with an alpha plane**, `encode_rgba8`, quality 80 (a
soft-edged disc, a quarter of it at half opacity). `4, alpha 2` is the
default picture effort with `with_alpha_effort(2)`.

| size | effort | before: 1 / 4 / 8 threads ms | bytes | after: 1 / 4 / 8 threads ms | bytes |
|---|---|---:|---:|---:|---:|
| 800x533 | 0 | 65.4 / 46.7 / 46.3 | 39 112 | 16.0 / 6.87 / 4.41 | 39 472 |
| 800x533 | 2 | 100 / 55.4 / 55.7 | 37 750 | 35.9 / 13.1 / 7.71 | 36 442 |
| 800x533 | 4, alpha 2 | — | — | 40.3 / 14.8 / 8.64 | 36 442 |
| 800x533 | 4 | 213 / 168 / 167 | 36 486 | 85.9 / 46.0 / 38.1 | 35 718 |
| 2400x1600 | 0 | 547 / 394 / 401 | 269 132 | 133 / 56.7 / 34.9 | 275 368 |
| 2400x1600 | 2 | 835 / 453 / 451 | 264 790 | 296 / 101 / 58.2 | 253 912 |
| 2400x1600 | 4, alpha 2 | — | — | 314 / 105 / 57.9 | 253 912 |
| 2400x1600 | 4 | 1719 / 1349 / 1352 | 261 070 | 653 / 351 / 291 | 253 898 |

**Lossless encode**, `encode_rgb8`. Same bytes as before at every
level.

| size | effort | before: 1 / 4 / 8 threads ms | bytes | after: 1 / 4 / 8 threads ms | bytes |
|---|---|---:|---:|---:|---:|
| 800x533 | 0 | 47.9 / 38.7 / 38.3 | 714 474 | 39.7 / 26.8 / 25.7 | 714 474 |
| 800x533 | 2 | 115 / 72.5 / 55.7 | 680 274 | 107 / 64.2 / 45.1 | 680 274 |
| 800x533 | 4 | 217 / 90.9 / 74.9 | 680 274 | 212 / 84.7 / 67.6 | 680 274 |
| 800x533 | 6 | 7940 / 2648 / 1729 | 669 092 | 7957 / 2666 / 1691 | 669 092 |
| 2400x1600 | 0 | 514 / 402 / 431 | 6 415 350 | 381 / 241 / 234 | 6 415 350 |
| 2400x1600 | 2 | 1258 / 800 / 535 | 6 031 110 | 1006 / 621 / 436 | 6 031 110 |
| 2400x1600 | 4 | 2229 / 942 / 748 | 5 994 720 | 2008 / 838 / 621 | 5 994 720 |
| 2400x1600 | 6 | 3162 / 1491 / 1296 | 5 994 720 | 2950 / 1302 / 1073 | 5 994 720 |

**Decode**, `decode_rgba8`, one thread. Each build decodes the file it
wrote. The lossless file is the same in both columns; the lossy files
are not — "after" files carry a loop filter (default effort; the alpha
row is effort `2`'s quick `ALPH` coder next to an unfiltered frame),
"before" files never did, and a filtered frame costs the decoder about
40 % more.

| size | file | before ms | after ms |
|---|---|---:|---:|
| 800x533 | lossy, quality 80 (28 872 → 28 104 bytes) | 3.02 | 3.55 |
| 800x533 | lossy with alpha, quality 80 (38 710 → 36 442 bytes) | 4.76 | 3.85 |
| 800x533 | lossless, 680 274 bytes | 8.45 | 5.18 |
| 2400x1600 | lossy, quality 80 (237 368 → 230 196 bytes) | 24.7 | 29.9 |
| 2400x1600 | lossy with alpha, quality 80 (274 750 → 253 912 bytes) | 39.4 | 32.7 |
| 2400x1600 | lossless, 6 031 110 bytes | 75.7 | 46.8 |

The same file through both builds, one thread, takes the same time
(4000 x 3000 default-effort file to native planes: 84.5 ms and 84.5 ms;
smallest of 30 interleaved runs, 300 at 800 x 533). `DecodeOptions::with_threads` now
reaches the `VP8 ` frame as well as the alpha plane
(`examples/decode_planes`, `decode_with` to native planes, same runs,
same loaded machine):

| file | 1 thread ms | 2 | 4 | 8 |
|---|---:|---:|---:|---:|
| 800x533 lossy, default effort, 28 104 bytes | 3.22 | 2.25 | 2.03 | 2.55 |
| 800x533 lossy with alpha, 35 718 bytes | 4.78 | 3.09 | 2.11 | 2.17 |
| 4000x3000 lossy, default effort, 682 272 bytes | 84.5 | 58.1 | 51.9 | 51.0 |
| 4000x3000 lossy, effort 2 (no loop filter), 682 272 bytes | 60.8 | 44.7 | 44.4 | 44.1 |
| 4000x3000 lossy with alpha, 737 066 bytes | 129 | 85.5 | 53.7 | 49.3 |
| 4000x3000 photograph, default effort, 68 912 bytes | 44.8 | 26.5 | 17.2 | 15.8 |

Before, the first, third, fourth and last rows took their one-thread
time at every budget, and the alpha rows their two-thread time from two
threads up (the plane on one thread, the frame on the other). Converting
the 4000 x 3000 planes to packed RGBA adds 5.3 ms (7.6 ms with alpha).

**Animation encode**, `encode_animation`, eight frames of the same
picture with a square moving across it. Lossy animations are new: after
the first frame only the square's rectangle is coded.

| size | frames | before: 1 / 4 / 8 threads ms | bytes | after: 1 / 4 / 8 threads ms | bytes |
|---|---|---:|---:|---:|---:|
| 800x533 | lossless, effort 2 | 946 / 612 / 470 | 861 144 | 856 / 243 / 140 | 861 144 |
| 800x533 | lossy, quality 80, effort 4 | — | — | 45.4 / 14.8 / 10.5 | 35 990 |
| 800x533 | lossy, quality 80, effort 1 | — | — | 30.8 / 11.5 / 8.62 | 36 316 |
| 2400x1600 | lossless, effort 2 | 9042 / 6015 / 4663 | 7 626 936 | 9127 / 2826 / 1808 | 7 626 936 |
| 2400x1600 | lossy, quality 80, effort 4 | — | — | 318 / 103 / 72.2 | 279 082 |
| 2400x1600 | lossy, quality 80, effort 1 | — | — | 244 / 88.9 / 65.5 | 281 456 |

### Lossy ladder

What each lossy effort level costs and returns, before and after the
move to `oxideav-vp8` 0.2.10 (new default, new ladder — see
[Options](README.md#options)). "Before" is the tree as it stood just before that
move, built against `oxideav-vp8` 0.2.9; "after" is this tree. Printed by

```text
cargo run --release --example lossy_ladder -- --size 800x533 --threads 1,8 --runs 9
cargo run --release --example lossy_ladder -- --size 800x533 --threads 1,8 --runs 9 --input photo.rgb
```

on two pictures: the generated photo-like picture of the tables above
(busy: sensor noise on every sample), and a photograph (a 6016 x 6016
landscape scaled and cropped to each size, far smoother than the
generated picture: a third of its bytes at 800 x 533 and the same
quality setting, a tenth at 4000 x 3000 — not redistributable, so `--input` takes any raw RGB file in its
place). Times are the smallest of 9 encodes (3 at 4000 x 3000)
through `encode_rgb8`, in milliseconds on 1 and 8 threads; the machine
(18 cores) was running other builds at a load average of 17 to 27, so
every figure is an upper bound and the 8-thread ones are the noisier;
the instruction counts further down do not depend on the load. PSNR is over the R, G and B samples of
the file decoded by this crate against the source; SSIM is the mean
structural similarity of the luma over 8 x 8 windows every 4 samples.
Efforts `3` and `4` are one encode and share a row (the smaller of
their two timings). The bytes of a row are the same on every thread
budget.

**800 x 533, synthetic picture.**

| quality | effort | before: 1 / 8 threads ms | bytes | PSNR dB | SSIM | after: 1 / 8 threads ms | bytes | PSNR dB | SSIM |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 50 | 0 | 7.21 / 1.50 | 7 934 | 32.21 | 0.7997 | 7.09 / 2.31 | 7 388 | 32.21 | 0.7997 |
| 50 | 1 | 13.3 / 2.89 | 7 132 | 32.10 | 0.7976 | 11.8 / 3.39 | 6 720 | 32.13 | 0.7975 |
| 50 | 2 | 23.6 / 4.51 | 7 106 | 32.13 | 0.7978 | 17.5 / 4.22 | 6 618 | 32.16 | 0.7978 |
| 50 | 3, 4 | 29.7 / 5.63 | 6 916 | 32.04 | 0.7955 | 20.6 / 5.89 | 6 618 | 32.79 | 0.8132 |
| 50 | 5 | 60.8 / 11.8 | 6 380 | 32.09 | 0.7956 | 35.7 / 8.68 | 6 354 | 32.73 | 0.8112 |
| 50 | 6 | 121 / 66.5 | 6 380 | 32.71 | 0.8106 | 114 / 23.8 | 6 318 | 32.70 | 0.8104 |
| 80 | 0 | 12.3 / 2.70 | 33 770 | 34.88 | 0.9049 | 12.3 / 3.44 | 30 514 | 34.88 | 0.9049 |
| 80 | 1 | 22.7 / 4.51 | 30 792 | 35.00 | 0.9046 | 21.9 / 5.15 | 28 460 | 34.98 | 0.9048 |
| 80 | 2 | 27.5 / 5.46 | 30 372 | 35.04 | 0.9047 | 24.6 / 5.64 | 28 104 | 35.01 | 0.9051 |
| 80 | 3, 4 | 48.2 / 8.32 | 28 872 | 34.99 | 0.9023 | 29.7 / 7.40 | 28 104 | 35.49 | 0.9064 |
| 80 | 5 | 100 / 18.7 | 27 262 | 34.99 | 0.9035 | 53.3 / 11.4 | 27 498 | 35.47 | 0.9056 |
| 80 | 6 | 160 / 99.6 | 27 262 | 35.51 | 0.9069 | 153 / 30.5 | 27 284 | 35.51 | 0.9078 |
| 95 | 0 | 20.6 / 6.24 | 145 908 | 37.45 | 0.9731 | 23.4 / 8.14 | 119 178 | 37.45 | 0.9731 |
| 95 | 1 | 36.8 / 7.55 | 124 376 | 37.87 | 0.9753 | 40.8 / 10.6 | 103 098 | 37.86 | 0.9751 |
| 95 | 2 | 43.0 / 8.25 | 124 906 | 37.90 | 0.9760 | 46.8 / 11.9 | 103 026 | 37.88 | 0.9755 |
| 95 | 3, 4 | 107 / 17.3 | 117 560 | 37.95 | 0.9755 | 52.3 / 11.8 | 103 026 | 37.99 | 0.9755 |
| 95 | 5 | 216 / 38.8 | 100 702 | 37.93 | 0.9753 | 102 / 20.3 | 99 960 | 38.02 | 0.9752 |
| 95 | 6 | 268 / 104 | 100 702 | 38.03 | 0.9752 | 254 / 45.7 | 99 736 | 38.02 | 0.9752 |

**800 x 533, photograph.**

| quality | effort | before: 1 / 8 threads ms | bytes | PSNR dB | SSIM | after: 1 / 8 threads ms | bytes | PSNR dB | SSIM |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 50 | 0 | 5.55 / 1.41 | 4 938 | 35.50 | 0.9652 | 4.97 / 1.93 | 4 562 | 35.50 | 0.9652 |
| 50 | 1 | 10.9 / 2.40 | 4 416 | 35.31 | 0.9667 | 8.82 / 2.59 | 4 256 | 35.41 | 0.9668 |
| 50 | 2 | 21.7 / 4.51 | 4 280 | 35.37 | 0.9695 | 12.4 / 3.25 | 4 124 | 35.51 | 0.9707 |
| 50 | 3, 4 | 23.3 / 4.42 | 4 320 | 35.20 | 0.9692 | 16.3 / 5.47 | 4 124 | 36.74 | 0.9814 |
| 50 | 5 | 48.0 / 9.47 | 4 116 | 35.36 | 0.9699 | 27.6 / 7.35 | 4 102 | 36.53 | 0.9813 |
| 50 | 6 | 99.8 / 61.9 | 4 116 | 36.59 | 0.9811 | 99.3 / 21.7 | 4 102 | 36.56 | 0.9814 |
| 80 | 0 | 6.40 / 1.55 | 10 420 | 39.61 | 0.9859 | 6.62 / 2.14 | 9 420 | 39.61 | 0.9859 |
| 80 | 1 | 13.1 / 2.73 | 9 620 | 39.72 | 0.9861 | 11.3 / 3.16 | 8 774 | 39.76 | 0.9865 |
| 80 | 2 | 23.4 / 4.57 | 9 518 | 39.76 | 0.9869 | 15.1 / 3.80 | 8 608 | 39.76 | 0.9869 |
| 80 | 3, 4 | 28.8 / 5.32 | 9 534 | 39.74 | 0.9864 | 19.3 / 5.86 | 8 608 | 40.85 | 0.9910 |
| 80 | 5 | 59.1 / 11.2 | 8 660 | 39.71 | 0.9866 | 32.6 / 8.53 | 8 700 | 40.82 | 0.9911 |
| 80 | 6 | 123 / 74.9 | 8 660 | 40.85 | 0.9910 | 112 / 23.7 | 8 674 | 40.85 | 0.9911 |
| 95 | 0 | 10.2 / 2.24 | 27 100 | 42.10 | 0.9931 | 10.8 / 3.24 | 23 536 | 42.10 | 0.9931 |
| 95 | 1 | 19.3 / 3.77 | 22 374 | 42.45 | 0.9944 | 18.2 / 4.50 | 19 630 | 42.46 | 0.9943 |
| 95 | 2 | 28.2 / 5.12 | 22 386 | 42.46 | 0.9945 | 21.6 / 5.09 | 19 736 | 42.46 | 0.9943 |
| 95 | 3, 4 | 38.2 / 6.94 | 21 644 | 42.48 | 0.9942 | 25.8 / 6.84 | 19 736 | 42.77 | 0.9948 |
| 95 | 5 | 80.6 / 15.4 | 19 060 | 42.49 | 0.9942 | 41.6 / 10.1 | 19 172 | 42.78 | 0.9947 |
| 95 | 6 | 136 / 74.8 | 19 060 | 42.79 | 0.9948 | 131 / 28.1 | 19 162 | 42.79 | 0.9947 |

**4000 x 3000, synthetic picture, quality 80.**

| quality | effort | before: 1 / 8 threads ms | bytes | PSNR dB | SSIM | after: 1 / 8 threads ms | bytes | PSNR dB | SSIM |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 80 | 0 | 370 / 68.8 | 832 298 | 35.25 | 0.9063 | 386 / 86.7 | 738 642 | 35.25 | 0.9063 |
| 80 | 1 | 706 / 121 | 757 120 | 35.35 | 0.9059 | 636 / 112 | 688 296 | 35.34 | 0.9063 |
| 80 | 2 | 857 / 238 | 745 878 | 35.39 | 0.9062 | 714 / 132 | 682 272 | 35.37 | 0.9065 |
| 80 | 3, 4 | 1272 / 196 | 705 310 | 35.34 | 0.9039 | 791 / 158 | 682 272 | 35.80 | 0.9071 |
| 80 | 5 | 2595 / 607 | 660 698 | 35.35 | 0.9049 | 1501 / 256 | 662 916 | 35.78 | 0.9063 |
| 80 | 6 | 4216 / 2317 | 660 698 | 35.81 | 0.9076 | 5704 / 1434 | 659 530 | 35.82 | 0.9086 |

**4000 x 3000, photograph, quality 80.**

| quality | effort | before: 1 / 8 threads ms | bytes | PSNR dB | SSIM | after: 1 / 8 threads ms | bytes | PSNR dB | SSIM |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 80 | 0 | 151 / 25.2 | 79 796 | 43.65 | 0.9881 | 147 / 25.8 | 71 462 | 43.65 | 0.9881 |
| 80 | 1 | 273 / 47.9 | 73 596 | 43.79 | 0.9885 | 202 / 41.5 | 69 798 | 43.76 | 0.9884 |
| 80 | 2 | 612 / 152 | 72 798 | 43.78 | 0.9886 | 326 / 63.3 | 68 912 | 43.76 | 0.9885 |
| 80 | 3, 4 | 504 / 81.9 | 70 868 | 43.68 | 0.9887 | 380 / 79.6 | 68 912 | 44.11 | 0.9888 |
| 80 | 5 | 1034 / 178 | 70 868 | 43.68 | 0.9887 | 642 / 113 | 68 134 | 44.00 | 0.9889 |
| 80 | 6 | 2523 / 1718 | 70 868 | 44.03 | 0.9890 | 2815 / 453 | 67 922 | 44.00 | 0.9890 |

**256 x 170, synthetic picture, quality 80.**

| quality | effort | before: 1 / 8 threads ms | bytes | PSNR dB | SSIM | after: 1 / 8 threads ms | bytes | PSNR dB | SSIM |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 80 | 0 | 1.28 / 0.45 | 4 134 | 34.30 | 0.9079 | 1.19 / 0.92 | 3 856 | 34.30 | 0.9079 |
| 80 | 1 | 2.48 / 0.74 | 3 780 | 34.41 | 0.9071 | 2.50 / 1.37 | 3 630 | 34.40 | 0.9078 |
| 80 | 2 | 3.01 / 0.97 | 3 778 | 34.44 | 0.9077 | 2.82 / 1.43 | 3 566 | 34.41 | 0.9076 |
| 80 | 3, 4 | 5.46 / 1.49 | 3 596 | 34.40 | 0.9048 | 4.17 / 2.05 | 3 566 | 34.96 | 0.9105 |
| 80 | 5 | 10.8 / 3.16 | 3 478 | 34.41 | 0.9058 | 6.76 / 3.17 | 3 478 | 34.95 | 0.9093 |
| 80 | 6 | 17.0 / 9.30 | 3 478 | 35.00 | 0.9114 | 16.7 / 6.33 | 3 478 | 35.00 | 0.9114 |

**256 x 170, photograph, quality 80.**

| quality | effort | before: 1 / 8 threads ms | bytes | PSNR dB | SSIM | after: 1 / 8 threads ms | bytes | PSNR dB | SSIM |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 80 | 0 | 0.92 / 0.37 | 2 732 | 35.41 | 0.9773 | 0.94 / 0.90 | 2 566 | 35.41 | 0.9773 |
| 80 | 1 | 1.98 / 0.64 | 2 632 | 35.50 | 0.9771 | 2.04 / 1.22 | 2 488 | 35.49 | 0.9777 |
| 80 | 2 | 2.75 / 0.83 | 2 620 | 35.50 | 0.9781 | 2.23 / 1.38 | 2 482 | 35.48 | 0.9778 |
| 80 | 3, 4 | 4.31 / 1.30 | 2 692 | 35.43 | 0.9751 | 3.80 / 1.99 | 2 482 | 36.35 | 0.9835 |
| 80 | 5 | 8.98 / 2.72 | 2 540 | 35.44 | 0.9746 | 6.10 / 2.71 | 2 534 | 36.35 | 0.9837 |
| 80 | 6 | 15.9 / 9.20 | 2 540 | 36.38 | 0.9841 | 15.0 / 5.71 | 2 534 | 36.38 | 0.9838 |

Instructions retired by one default-effort (`4`) call at quality 80
(`/usr/bin/time -l`, the difference between a process making `n + 1`
calls and one making one; independent of the machine's load), in
millions, before → after, with efforts `0`, `2` and `6` for scale:

| picture | size | effort 0 | effort 2 | effort 4 (default) | effort 6 |
|---|---|---:|---:|---:|---:|
| synthetic | 800x533 | 182 → 164 | 538 → 396 | 940 → 520 | 3 393 → 3 242 |
| synthetic | 4000x3000 | 4 725 → 4 224 | 14 545 → 9 613 | 23 879 → 11 113 | 88 212 → 84 189 |
| photograph | 800x533 | 110 → 100 | 486 → 299 | 604 → 415 | 2 676 → 2 572 |
| photograph | 4000x3000 | 2 107 → 1 867 | 12 765 → 6 935 | 11 474 → 8 334 | 57 574 → 62 812 |

Reading the tables:

* **The default** takes 27-53 % fewer instructions than it did (the
  cost-model mode search in place of the exhaustive one), for a file
  1 to 12 % smaller whose decoded picture is 0.04 to 1.5 dB closer to
  the source: the token probabilities are
  fitted to the picture, and the frame now carries a loop filter chosen
  by reconstruction error. The filter is also what a decoder pays for:
  a default-effort file decodes about 40 % slower than the same
  coefficients without it (4000 x 3000: 84 ms against 60 ms, one
  thread).
* **Effort `2`** is the default's search without the loop-filter
  choice: the old default's PSNR to within 0.07 dB (0.3 dB above it on
  the photograph at quality 50), the new default's bytes, and 40-58 %
  fewer instructions than the old default — half its time at
  800 x 533.
* **Efforts `0` and `1`** kept their search (about 10 % fewer
  instructions at `0`) and lost 4-18 % of their bytes to the fitted
  probabilities.
* **Efforts `5` and `6`** cost about 1.7-2x and 5-7x the default for a
  file between 1 % larger and 5 % smaller, at a PSNR within 0.2 dB of
  the default's — below it as often as above. `6` is never larger than
  `5`. At 4000 x 3000 on one thread effort `6` measured
  slower than before on the photograph (62.8 against 57.6 x 10⁹
  instructions) and faster on the synthetic picture (84.2 against
  88.2).
* **Threads.** The key-frame encoder's worker threads now sleep when
  they have no row to work on, where they used to spin. Large pictures
  gain (4000 x 3000 default, 8 threads: 196 to 158 ms; effort `6`:
  2317 to 1434 ms); a 256 x 170 picture on 8 threads is slower than it
  was (default: 1.5 to 2.1 ms, against 4.2 ms on one thread), and at
  efforts `0` and `1` so is an 800 x 533 one, by up to 0.7 ms.

**Against a black-box encoder.** `cwebp -q <Q> -m <M> -v` (version
1.6.0, its own "Time to encode picture" figure, smallest of 7 runs, 3
at 4000 x 3000, one thread), with `Q` bisected until the PSNR of its
file — measured exactly as above, through this crate's decoder — meets
that of this crate's default-effort file. A measurement of where the
two stand, taken in the same session on the same loaded machine; the
rows of this crate were re-timed alongside, so their milliseconds
differ a little from the tables above.

**800 x 533, synthetic picture, quality 80.**

| encoder | level | ms | bytes | PSNR dB | SSIM |
|---|---:|---:|---:|---:|---:|
| this crate, `quality 80` | effort 0 | 13.2 | 30 514 | 34.88 | 0.9049 |
| this crate, `quality 80` | effort 2 | 27.8 | 28 104 | 35.01 | 0.9051 |
| this crate, `quality 80` | effort 4 | 34.9 | 28 104 | 35.49 | 0.9064 |
| this crate, `quality 80` | effort 5 | 61.0 | 27 498 | 35.47 | 0.9056 |
| this crate, `quality 80` | effort 6 | 182 | 27 284 | 35.51 | 0.9078 |
| black box, `-q 79.6` | `-m 0` | 5 | 38 298 | 35.52 | 0.9173 |
| black box, `-q 79.6` | `-m 1` | 7 | 37 692 | 35.52 | 0.9173 |
| black box, `-q 79.4` | `-m 2` | 10 | 38 214 | 35.50 | 0.9164 |
| black box, `-q 77.8` | `-m 3` | 23 | 30 840 | 35.62 | 0.9108 |
| black box, `-q 77.0` | `-m 4` | 23 | 27 988 | 35.51 | 0.9056 |
| black box, `-q 78.4` | `-m 5` | 25 | 29 094 | 35.49 | 0.9072 |
| black box, `-q 78.4` | `-m 6` | 42 | 27 492 | 35.56 | 0.9058 |

**800 x 533, photograph, quality 80.**

| encoder | level | ms | bytes | PSNR dB | SSIM |
|---|---:|---:|---:|---:|---:|
| this crate, `quality 80` | effort 0 | 6.03 | 9 420 | 39.61 | 0.9859 |
| this crate, `quality 80` | effort 2 | 15.3 | 8 608 | 39.76 | 0.9869 |
| this crate, `quality 80` | effort 4 | 20.0 | 8 608 | 40.85 | 0.9910 |
| this crate, `quality 80` | effort 5 | 32.0 | 8 700 | 40.82 | 0.9911 |
| this crate, `quality 80` | effort 6 | 111 | 8 674 | 40.85 | 0.9911 |
| black box, `-q 81.7` | `-m 0` | 3 | 15 376 | 40.87 | 0.9891 |
| black box, `-q 81.2` | `-m 1` | 4 | 13 856 | 40.91 | 0.9890 |
| black box, `-q 81.0` | `-m 2` | 7 | 10 664 | 40.86 | 0.9899 |
| black box, `-q 78.0` | `-m 3` | 14 | 9 108 | 40.86 | 0.9906 |
| black box, `-q 78.0` | `-m 4` | 14 | 9 122 | 40.87 | 0.9907 |
| black box, `-q 79.2` | `-m 5` | 15 | 9 400 | 40.89 | 0.9906 |
| black box, `-q 78.7` | `-m 6` | 17 | 9 080 | 40.88 | 0.9906 |

**4000 x 3000, synthetic picture, quality 80.**

| encoder | level | ms | bytes | PSNR dB | SSIM |
|---|---:|---:|---:|---:|---:|
| this crate, `quality 80` | effort 0 | 349 | 738 642 | 35.25 | 0.9063 |
| this crate, `quality 80` | effort 2 | 663 | 682 272 | 35.37 | 0.9065 |
| this crate, `quality 80` | effort 4 | 722 | 682 272 | 35.80 | 0.9071 |
| this crate, `quality 80` | effort 5 | 1374 | 662 916 | 35.78 | 0.9063 |
| this crate, `quality 80` | effort 6 | 4501 | 659 530 | 35.82 | 0.9086 |
| black box, `-q 79.1` | `-m 0` | 128 | 915 962 | 35.84 | 0.9173 |
| black box, `-q 79.1` | `-m 1` | 161 | 900 736 | 35.85 | 0.9173 |
| black box, `-q 80.2` | `-m 2` | 255 | 901 642 | 35.80 | 0.9149 |
| black box, `-q 78.1` | `-m 3` | 565 | 716 316 | 35.80 | 0.9073 |
| black box, `-q 78.0` | `-m 4` | 567 | 710 714 | 35.80 | 0.9075 |
| black box, `-q 78.8` | `-m 5` | 634 | 698 674 | 35.80 | 0.9074 |
| black box, `-q 78.8` | `-m 6` | 975 | 669 434 | 35.80 | 0.9066 |

**4000 x 3000, photograph, quality 80.**

| encoder | level | ms | bytes | PSNR dB | SSIM |
|---|---:|---:|---:|---:|---:|
| this crate, `quality 80` | effort 0 | 137 | 71 462 | 43.65 | 0.9881 |
| this crate, `quality 80` | effort 2 | 325 | 68 912 | 43.76 | 0.9885 |
| this crate, `quality 80` | effort 4 | 376 | 68 912 | 44.11 | 0.9888 |
| this crate, `quality 80` | effort 5 | 555 | 68 134 | 44.00 | 0.9889 |
| this crate, `quality 80` | effort 6 | 2796 | 67 922 | 44.00 | 0.9890 |
| black box, `-q 64.8` | `-m 0` | 73 | 90 538 | 44.11 | 0.9882 |
| black box, `-q 60.8` | `-m 1` | 108 | 74 948 | 44.13 | 0.9881 |
| black box, `-q 59.9` | `-m 2` | 162 | 65 964 | 44.14 | 0.9883 |
| black box, `-q 51.7` | `-m 3` | 390 | 53 556 | 44.11 | 0.9884 |
| black box, `-q 52.4` | `-m 4` | 397 | 54 698 | 44.11 | 0.9884 |
| black box, `-q 57.9` | `-m 5` | 445 | 63 492 | 44.18 | 0.9884 |
| black box, `-q 54.2` | `-m 6` | 485 | 54 738 | 44.11 | 0.9884 |

At matched PSNR this crate's default-effort file is between 6 %
smaller and 26 % larger than the black box's `-m 4` file (the largest
gap on the smooth 12 MP photograph; quality 50 and 95 at 800 x 533:
[`BENCHMARKS.md`](./BENCHMARKS.md)), and the encode takes 0.95 to 1.8
times as long on one thread. The black box's fastest level (`-m 0`)
takes 3-11 ms at 800 x 533 where this crate's effort `0` takes
5-24 ms; at the default-effort file's PSNR its file is 3-79 % larger
than that file. Matched on SSIM instead of PSNR (800 x 533, quality
80), `-m 4` writes 29 190 and 9 510 bytes on the two pictures against
this crate's 28 104 and 8 608.

**Interoperability of the matrix.** 424 files — both pictures at
61 x 47, 256 x 170, 800 x 533 and 4000 x 3000, opaque and with an
alpha plane, qualities 0 / 50 / 80 / 95 / 100 (50 / 80 / 95 from
800 x 533 up), every effort (`0`, `2`, `4` for 4000 x 3000 with alpha),
each written on 1 and on 8 threads to the same bytes — were decoded by
four black-box tools and compared with this crate's decoder
(`examples/decode_planes`):

| tool | compared | pass | fail |
|---|---|---:|---:|
| `dwebp -yuv` | Y, Cb, Cr (and A) planes, byte for byte | 424 | 0 |
| `ffmpeg -pix_fmt yuv420p` / `yuva420p` `-f rawvideo` | Y, Cb, Cr (and A) planes, byte for byte | 424 | 0 |
| `dwebp -nofancy -pam` | RGBA within 1 per sample of `to_rgba8` | 424 | 0 |
| `sips -s format png` | decodes; alpha exact; opaque pixels at least 30 dB from `to_rgba8` (the tool interpolates chroma: 35.1 dB at worst, 47.3 dB median) | 424 | 0 |
| `magick` | as `sips` | 424 | 0 |

(The RGBA and PNG comparisons sample every n-th value on the pictures
above 2 million samples; the plane comparisons are whole files.)
`tests/lossy_matrix_pins.rs` pins 84 cells of the same matrix at two
small sizes — file bytes and decoded planes by hash — each of which the
first two tools decoded to exactly the pinned planes.

### Search waste removed (same bytes)

The tables above were measured on a quiet machine; the rows below
replace their "after" figures for the lossy encode with an alpha plane
at efforts `4` and `5` and for the lossless encode, as they stood
before the lossy ladder changed (the lossy rows' bytes and their
`VP8 ` share of the time are those of that tree; what the search saved
on the `ALPH` plane is unchanged). "Before" is the tree those tables
called "after" at the time. Both builds wrote the same bytes in every
row. The machine was running other builds this time (load
average 13 to 40 on 18 cores), so the figure to compare is the
instructions retired by one call (`/usr/bin/time -l`, the difference
between a process making `n + 1` calls and one making one; it does not
depend on the load). The milliseconds are the smallest wall-clock time
over interleaved runs of the two builds — on that day 20-30 % above a
quiet machine's, and left out where they varied more between runs than
the two builds differ. One thread.

| encode | size | effort | before: 10⁹ instructions | ms | after: 10⁹ instructions | ms | bytes |
|---|---|---|---:|---:|---:|---:|---:|
| lossy + alpha, quality 80 | 800x533 | 4 | 4.75 | 213 | 2.55 | 117 | 36 486 |
| lossy + alpha, quality 80 | 800x533 | 5 | 8.13 | 371 | 3.87 | 199 | 34 932 |
| lossy + alpha, quality 80 | 2400x1600 | 4 | 38.6 | 1750 | 21.0 | 992 | 261 070 |
| lossy + alpha, quality 80 | 4000x3000 | 4 | 102 | 4378 | 48.8 | 2109 | 760 104 |
| lossless | 800x533 | 0 | 0.80 | 55.7 | 0.68 | 50.3 | 714 474 |
| lossless | 800x533 | 2 | 2.19 | 153 | 2.08 | 146 | 680 274 |
| lossless | 800x533 | 3 | 3.87 | 265 | 3.13 | 213 | 680 274 |
| lossless | 800x533 | 4 | 4.51 | 287 | 3.77 | 210 | 680 274 |
| lossless | 800x533 | 5 | 6.43 | 332 | 5.09 | 255 | 680 274 |
| lossless | 2400x1600 | 0 | 7.03 | 446 | 5.99 | 380 | 6 415 350 |
| lossless | 2400x1600 | 2 | 19.5 | — | 18.5 | — | 6 031 110 |
| lossless | 2400x1600 | 3 | 34.3 | — | 27.8 | — | 5 994 720 |
| lossless | 2400x1600 | 4 | 39.9 | — | 33.5 | — | 5 994 720 |
| lossless | 2400x1600 | 5 | 56.8 | — | 45.1 | — | 5 994 720 |

What changed: an `ALPH` plane (any image whose red and blue are zero
everywhere) is no longer screened through the subtract-green and
color-transform candidates — seven candidates instead of thirteen at
the default effort; the two entropy-driven predictor candidates of a
pair share one table of per-block, per-mode residual entropies, summed
over the occupied histogram bins only; the elected candidate's
screening parse is kept for the cost-priced re-plan instead of being
run again; and the bit writer takes a whole prefix code (or field) per
call instead of one bit.

### Where a lossy encode spends its time

Sampled (`sample`, 1 ms interval, 6 s of back-to-back `encode_rgb8`
calls at quality 80, one thread; shares do not depend on the machine's
load):

| size | effort | `oxideav-vp8` key-frame encoder | this crate (RGB to 4:2:0) |
|---|---|---:|---:|
| 800x533 | 0 | 98.7 % | 1.3 % |
| 800x533 | 4 (default) | 99.5 % | 0.5 % |
| 4000x3000 | 0 | 98.3 % | 1.7 % |
| 4000x3000 | 4 (default) | 99.4 % | 0.6 % |

Container writing, the opaque-alpha scan and buffer handling do not
reach the 0.1 % a sample resolves: the planes are converted once into
the three buffers the VP8 encoder reads, and its output is copied once
into the file. Inside the VP8 encoder at the default effort the
cost-model block pricing is about 40 % of the time, the loop-filter
choice 15 %, the forward transform 8 %, the trellis 6 %; at effort `0`
the mode analysis and block pricing are about 40 %, and 5 % is memory
copies inside the mode analysis. The effort levels of this crate are
that encoder's controls, passed through; time is roughly proportional
to the pixel count at every level.

Decoding a 4000 x 3000 default-effort file to RGBA on one thread
(90 ms on the loaded machine, by timers): 94 % in the VP8 decoder, 6 %
in this crate's Y′CbCr to RGBA rows. Lossless, 154 ms on a quiet machine:
reading the prefix-coded symbols is 69 % and the inverse predictor
21 %.

## Benchmarks

The crate ships a Criterion suite under `benches/` covering the
end-to-end decode / encode / roundtrip paths plus the decoder inverse
transforms (predictor, color, color-indexing, subtract-green), the
encoder forward passes (LZ77 matcher, CTE chooser, meta-prefix
clustering, distance-code lookup), and the entropy / prefix-code chain
(length-then-code build, canonical codes, per-symbol reader). Each
scenario synthesises its fixtures in-process. Numbers, profile
findings, and the optimization log live in
[`BENCHMARKS.md`](./BENCHMARKS.md). Run:

```text
CARGO_TARGET_DIR=/tmp/oxideav-webp-bench-target \
  cargo bench --manifest-path crates/oxideav-webp/Cargo.toml \
    --bench <name> -- --quick
```

## Fuzzing

Forty-one [`cargo-fuzz`](https://rust-fuzz.github.io/book/cargo-fuzz.html)
targets live under [`fuzz/fuzz_targets/`](./fuzz/fuzz_targets). They
fall into three groups:

* **Framework path** — `demux`: the bytes as a file into the container
  demuxer, every packet through the registered decoder (whole-file or
  per-frame animation mode, under a 1 Mpx `DecoderLimits` budget), then
  the packets back through the muxer.
* **Public entry points** — `decode` (the contract `decode` /
  `decode_rgba8` / `decode_all`), `extract_metadata` (`probe` / `info` /
  `read_metadata`), `contract_encode` (lossless-exact + lossy VP8/`ALPH`
  round trips through `encode_rgb8` / `encode_rgba8`),
  `decode_lossless_image`, `decode_alpha_plane`, and the differential
  `roundtrip_lossless` / `roundtrip_animated` / `roundtrip_anim_modes`
  / `roundtrip_metadata` oracles that assert the encode→decode contract
  pixel-for-pixel, plus two `ALPH` inverse-filter value oracles:
  `roundtrip_alpha_filter` (forward-filter → method-0 `ALPH` → decode)
  and `roundtrip_alpha_filter_lossless` (forward-filter → residual packed
  into a §3 headerless VP8L green channel → method-1 `ALPH` → decode),
  pinning the §2.7.1.2 reconstructed *values* across all four `F` methods
  and the interior / left-most-column / top-most-row / `(0,0)`-corner
  border cases — the second target additionally exercising the VP8L
  decode → green-extract chain that the method-1 path runs.
* **Standalone parsers** — one target per chunk/header parser
  (`parse_container`, `parse_vp8x`, `parse_vp8_chunk`, `parse_anmf`,
  `parse_anim`, `parse_alph`, `parse_transform_list`,
  `parse_meta_prefix`) cross-checking every decoded field against the
  bytes the parser observed and every error branch against its refusal
  trigger, plus `extract_routing`, which drives the public
  chunk-routing façade (`extract_lossless_chunk` / `extract_lossy_chunk`
  / `read_vp8l_transform_list`) over one buffer and cross-checks it
  against the layers it stitches together (refusal propagation,
  presence routing, §3.4/§9.1 wire-byte re-derivations, and a
  routed-vs-manual §4 read differential).
* **Inner decode primitives** — `decode_argb`, `decode_lossless`,
  `decode_entropy_image`, `decode_entropy_coded_image`, `prefix_code`,
  `prefix_code_group`, `read_symbol_lut_diff`, `distance_code`,
  `color_cache`, `backward_reference`, `meta_prefix_index`, the
  inverse-transform passes, and `decode_alph`.
* **Structure-aware hostility harnesses** — `compose_animation` assembles
  *raw* attacker-controlled RIFF/WEBP/VP8X/ANIM/ANMF containers whose
  §2.7.1.1 `ANMF` header fields (offsets, `Frame W/H`, dispose/blend info
  byte, duration) are free to contradict the valid inner bitstream (per
  frame either a valid `VP8L` stream or a fuzz-mutated §2.5 `VP8 ` key
  frame — the only harness reaching the compositor's lossy sub-chunk leg),
  driving the §2.7.2 compositor's defensive branches — out-of-canvas rect
  rejection + offset overflow, canvas over/under-cover, zero-frame `ANIM`,
  missing `VP8X`, every dispose×blend combination at adversarial placements,
  and a raw-bytes `ALPH` overlay — and asserts the §2.7.1.1 flat-canvas
  carrier invariant, the §2.7.1.1 field carry (durations, loop count,
  background colour) and decode determinism on every survivor.
* **Effort and thread oracles** — `encode_effort_threads` (lossless) and
  `lossy_effort_threads` (lossy, with and without alpha) encode a
  fuzz-controlled image at a fuzz-chosen effort once on one thread and
  once on a fuzz-chosen budget: the two files must be identical, the
  lossless one must decode to the input and the lossy one to the input's
  size with its alpha plane exact.
* **Parameterised encoder oracle** — `encode_params_roundtrip` makes the
  encoder *parameters* fuzz input (caller-fixed §3.4 `alpha_is_used`,
  forced subtract-green, forced §5.2.3 `cache_code_bits ∈ [1, 11]`,
  width-threaded vs width-less literal entries) and asserts the exact
  lossless round trip at every parameter point, not just at the public
  façade's chooser winner.

The `decode` / `decode_still_paths` still-image targets run the §2.5
`VP8 ` lossy legs too (unskipped in round 408 after the sibling
`oxideav-vp8` decoder fixed its §14.4 inverse-DCT overflow on master),
so hostile lossy bitstreams reach the sibling decoder through this
crate's public entry points, seeded from the committed lossy fixtures.

Sustained ASan campaigns are crash-free; several targets surfaced (and
the crate fixed) real defenses — eager-allocation OOM bounds on
adversarial canvas / image dimensions, a `BitReader::bits_remaining`
underflow, a distance-code add-overflow, and (round 408, surfaced by
`encode_params_roundtrip` within minutes of its first run) two
degenerate §3.7.2 prefix-code table shapes the encoder emitted as
Kraft-incomplete, undecodable streams on all-cache-reference token
streams.

Round 432 added a *declared-pixel-load* budget shared by the whole-file
decode harnesses (`fuzz/src/lib.rs`): a spec-legal §5.2.2
backward-reference stream can expand a ~40-byte chunk into ~10^8
decoded pixels (a minimised 38-byte example — now a committed seed —
decodes in ~16 s at ~2.4 GiB peak RSS under ASan), so `decode`,
`decode_still_paths`, `decode_lossless_image`, and `decode_alpha_plane`
skip iterations whose containers *declare* more pixels (across VP8L /
VP8 / VP8X-canvas-×-frames / per-`ANMF` sub-bitstream headers) than a
fuzz iteration can afford; the library itself intentionally accepts
those files (only per-side dimensions are capped). The scheduled Fuzz
workflow also weights its daily per-target slices by measured exec/s —
the encoder-in-loop oracles run four slices each where the
10^4..10^6 exec/s parsers run one (see `.github/workflows/fuzz.yml` for
the measured numbers).

Run any target with (nightly + `cargo-fuzz`):

```text
cargo +nightly fuzz run <target> --manifest-path crates/oxideav-webp/fuzz/Cargo.toml
```
