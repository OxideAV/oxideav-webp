//! The per-frame layer record of an animation as it travels through the
//! framework, and what an `ANMF` chunk can store of it.
//!
//! A frame that is a layer of its stream's canvas — a rectangle of it,
//! drawn at an offset, blended or not, disposed of or not — carries a
//! metadata blob of kind [`LAYER_BLOB_KIND`] (`image-layer`). The
//! record is defined by the image gateway (`oxideav-image`,
//! `LayerRecord` in its `src/layer.rs`, described under *Layers* /
//! *Through the registry* in its `ENGINEERING.md`); this module reads
//! and writes the same 28 bytes without depending on that crate:
//!
//! | bytes | field |
//! |---|---|
//! | 0 | version, `1` |
//! | 1 | disposal: `0` unspecified, `1` none, `2` background, `3` previous |
//! | 2 | blending: `0` over, `1` source |
//! | 3 | reserved, `0` |
//! | 4..8, 8..12 | canvas width, height (`u32` LE; `0` = the stream's) |
//! | 12..16, 16..20 | offset x, y (`i32` LE) |
//! | 20..24, 24..28 | picture width, height (`u32` LE) |
//!
//! # Reading (`layers` decoder option)
//!
//! With the `layers` option (see [`crate::registry::WebpDecoderOptions`])
//! the decoder of an animation stream hands out every `ANMF` frame as
//! its own `Rgba` rectangle with the record attached, instead of the
//! composited canvas:
//!
//! | `ANMF` (RFC 9649 §2.7.1.1) | record |
//! |---|---|
//! | `Frame X`, `Frame Y` (stored halved) | offset `2 × Frame X`, `2 × Frame Y` |
//! | the frame bitstream's width, height | picture width, height |
//! | blending method `0` (alpha-blend) / `1` (do not blend) | over / source |
//! | disposal method `0` (none) / `1` (background) | none / background |
//! | — | canvas words `0`: the canvas is the stream's `width × height` |
//!
//! # Writing (frames that carry the record)
//!
//! Both registered encoders list the kind in their
//! `CodecCapabilities::embedded_blob_kinds`. A frame with the record is
//! coded at the record's own size and comes out as a one-frame animated
//! file — `VP8X` (the stream's canvas), `ANIM`, one `ANMF` — which the
//! muxer merges with the others at the chunk level. What an `ANMF`
//! cannot store is written as the frame that plays the same:
//!
//! * **Odd offsets.** `Frame X` / `Frame Y` are stored divided by two.
//!   A layer at an odd column or row is written as the smallest
//!   even-aligned rectangle that covers it, holding the canvas as it
//!   stands once the layer is drawn, with blending off.
//! * **Disposal "previous".** There is no such method. The frame is
//!   written with disposal "none", and the frame after it also repaints
//!   that rectangle (it is written as the union of the two rectangles,
//!   from the canvas, with blending off).
//! * **Disposal "unspecified"** is "none".
//! * **A layer partly outside the canvas** is cut to the canvas; one
//!   wholly outside becomes a single transparent blended pixel, so the
//!   frame keeps its place and its delay.
//!
//! For these the encoder plays the layers on a canvas of its own (one
//! `Rgba` canvas per stream, updated per layer; background =
//! the `background_color` encoder option, transparent black by
//! default). Layers an `ANMF` stores directly — even offsets, inside
//! the canvas, disposal none or background — are coded from the
//! frame's own planes, untouched. Frames without the record are full
//! canvases, as before; once a stream has carried a record, a frame
//! without one is the layer `canvas+0+0`, blending off. A record that
//! needs the canvas after frames that carried none (whose pixels the
//! encoder did not keep) is refused, unless a whole-canvas layer with
//! blending off came in between.

use oxideav_core::{BlobKind, MetadataBlob, VideoFrame};

use crate::anmf::{BlendingMethod, DisposalMethod};
use crate::{WebpError, api};

/// The metadata-blob kind of the layer record.
pub const LAYER_BLOB_KIND: &str = "image-layer";

/// What happens to a layer's rectangle once its delay has elapsed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum LayerDispose {
    /// Not stated (wire `0`); written as [`None`](Self::None).
    #[default]
    Unspecified,
    /// Leave the layer in place (wire `1`; `ANMF` disposal method `0`).
    None,
    /// Fill the rectangle with the background colour (wire `2`; `ANMF`
    /// disposal method `1`).
    Background,
    /// Put back what the rectangle held before the layer (wire `3`; no
    /// `ANMF` equivalent — see the module docs).
    Previous,
}

/// How a layer is combined with the canvas under it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum LayerBlend {
    /// Alpha-blend over the canvas (wire `0`; `ANMF` blending method
    /// `0`).
    #[default]
    Over,
    /// Replace the rectangle, alpha included (wire `1`; `ANMF` blending
    /// method `1`).
    Source,
}

/// The layer record (see the module docs for the wire form and the
/// mapping to `ANMF`).
///
/// `#[non_exhaustive]`: build it with [`new`](Self::new) and the
/// `with_*` builders, read the fields directly.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct LayerRecord {
    /// Canvas width; `0` = the stream's width.
    pub canvas_width: u32,
    /// Canvas height; `0` = the stream's height.
    pub canvas_height: u32,
    /// Column of the layer's left edge on the canvas.
    pub x: i32,
    /// Row of the layer's top edge on the canvas.
    pub y: i32,
    /// The layer's own width in pixels (what the frame's planes hold).
    pub width: u32,
    /// The layer's own height in pixels.
    pub height: u32,
    /// Disposal after the delay.
    pub dispose: LayerDispose,
    /// Blending with the canvas.
    pub blend: LayerBlend,
}

impl LayerRecord {
    /// Length of the wire form.
    pub const WIRE_LEN: usize = 28;

    /// A `width × height` layer at `(x, y)` on the stream's canvas,
    /// disposal unspecified, blended over.
    pub fn new(x: i32, y: i32, width: u32, height: u32) -> Self {
        Self {
            canvas_width: 0,
            canvas_height: 0,
            x,
            y,
            width,
            height,
            dispose: LayerDispose::Unspecified,
            blend: LayerBlend::Over,
        }
    }

    /// The same record naming its canvas (`0 × 0` = the stream's).
    pub fn with_canvas(mut self, width: u32, height: u32) -> Self {
        self.canvas_width = width;
        self.canvas_height = height;
        self
    }

    /// The same record with another disposal.
    pub fn with_dispose(mut self, dispose: LayerDispose) -> Self {
        self.dispose = dispose;
        self
    }

    /// The same record with another blending.
    pub fn with_blend(mut self, blend: LayerBlend) -> Self {
        self.blend = blend;
        self
    }

    /// The blob kind, as a `BlobKind`.
    pub fn blob_kind() -> BlobKind {
        BlobKind::from_static(LAYER_BLOB_KIND)
    }

    /// The wire form.
    pub fn to_bytes(&self) -> [u8; Self::WIRE_LEN] {
        let mut out = [0u8; Self::WIRE_LEN];
        out[0] = 1;
        out[1] = match self.dispose {
            LayerDispose::Unspecified => 0,
            LayerDispose::None => 1,
            LayerDispose::Background => 2,
            LayerDispose::Previous => 3,
        };
        out[2] = u8::from(self.blend == LayerBlend::Source);
        out[4..8].copy_from_slice(&self.canvas_width.to_le_bytes());
        out[8..12].copy_from_slice(&self.canvas_height.to_le_bytes());
        out[12..16].copy_from_slice(&self.x.to_le_bytes());
        out[16..20].copy_from_slice(&self.y.to_le_bytes());
        out[20..24].copy_from_slice(&self.width.to_le_bytes());
        out[24..28].copy_from_slice(&self.height.to_le_bytes());
        out
    }

    /// Read the wire form. `None` for another length or version, an
    /// unknown disposal or blending code, a non-zero reserved byte or a
    /// layer with a zero side.
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        let bytes: &[u8; Self::WIRE_LEN] = bytes.try_into().ok()?;
        if bytes[0] != 1 || bytes[3] != 0 {
            return None;
        }
        let dispose = match bytes[1] {
            0 => LayerDispose::Unspecified,
            1 => LayerDispose::None,
            2 => LayerDispose::Background,
            3 => LayerDispose::Previous,
            _ => return None,
        };
        let blend = match bytes[2] {
            0 => LayerBlend::Over,
            1 => LayerBlend::Source,
            _ => return None,
        };
        let word = |i: usize| [bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]];
        let (width, height) = (u32::from_le_bytes(word(20)), u32::from_le_bytes(word(24)));
        if width == 0 || height == 0 {
            return None;
        }
        Some(Self {
            canvas_width: u32::from_le_bytes(word(4)),
            canvas_height: u32::from_le_bytes(word(8)),
            x: i32::from_le_bytes(word(12)),
            y: i32::from_le_bytes(word(16)),
            width,
            height,
            dispose,
            blend,
        })
    }

    /// The record as a metadata blob of kind [`LAYER_BLOB_KIND`].
    pub fn to_blob(&self) -> MetadataBlob {
        MetadataBlob::new(Self::blob_kind(), self.to_bytes().to_vec())
    }

    /// The record `frame` carries: `Ok(None)` when it has none, an
    /// error when it has one that does not parse. A frame without any
    /// metadata blob costs a scan of its plane list and no allocation.
    pub fn of_frame(frame: &VideoFrame) -> Result<Option<Self>, WebpError> {
        // The blob list is decoded only when some side-channel record
        // of the frame names the kind.
        let needle = LAYER_BLOB_KIND.as_bytes();
        let side = &frame.planes[frame.image_plane_count()..];
        if !side
            .iter()
            .any(|p| p.data.windows(needle.len()).any(|w| w == needle))
        {
            return Ok(None);
        }
        match frame.blob(&Self::blob_kind()) {
            None => Ok(None),
            Some(blob) => Self::from_bytes(&blob.data).map(Some).ok_or_else(|| {
                WebpError::invalid(format!(
                    "frame carries an `{LAYER_BLOB_KIND}` record that does not parse ({} bytes)",
                    blob.data.len()
                ))
            }),
        }
    }

    /// The record of an `ANMF` frame: its doubled offsets, the size of
    /// its bitstream, its `B` and `D` bits; canvas words `0`.
    pub(crate) fn of_anmf(
        x: u32,
        y: u32,
        width: u32,
        height: u32,
        blend: BlendingMethod,
        dispose: DisposalMethod,
    ) -> Self {
        Self {
            canvas_width: 0,
            canvas_height: 0,
            // Offsets are 2 × a 24-bit field: always inside `i32`.
            x: x as i32,
            y: y as i32,
            width,
            height,
            dispose: match dispose {
                DisposalMethod::None => LayerDispose::None,
                DisposalMethod::Background => LayerDispose::Background,
            },
            blend: match blend {
                BlendingMethod::AlphaBlend => LayerBlend::Over,
                BlendingMethod::Overwrite => LayerBlend::Source,
            },
        }
    }
}

/// A rectangle on the canvas (inside it, non-empty).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Rect {
    x: u32,
    y: u32,
    w: u32,
    h: u32,
}

impl Rect {
    fn union(self, other: Rect) -> Rect {
        let x = self.x.min(other.x);
        let y = self.y.min(other.y);
        let right = (self.x + self.w).max(other.x + other.w);
        let bottom = (self.y + self.h).max(other.y + other.h);
        Rect {
            x,
            y,
            w: right - x,
            h: bottom - y,
        }
    }

    /// The smallest rectangle with an even origin that covers `self`.
    fn even_origin(self) -> Rect {
        let (x, y) = (self.x & !1, self.y & !1);
        Rect {
            x,
            y,
            w: self.w + (self.x - x),
            h: self.h + (self.y - y),
        }
    }
}

/// How one layer is written (see [`LayerWriter::plan`]).
pub(crate) struct LayerPlan {
    /// `ANMF` position (even) and flags.
    pub(crate) x: u32,
    pub(crate) y: u32,
    pub(crate) blend: BlendingMethod,
    pub(crate) dispose: DisposalMethod,
    /// `None`: code the frame's own planes at the record's size.
    /// `Some((width, height, rgba))`: code these packed `Rgba` rows.
    pub(crate) pixels: Option<(u32, u32, Vec<u8>)>,
    /// The frame replaces the whole canvas: a reader can start here.
    pub(crate) keyframe: bool,
}

/// The layer state of one encoder: the canvas the layers play on and
/// the rectangle a reader of the file would not yet hold correctly.
/// Created when the first record arrives; a stream that never carries
/// one never builds it.
pub(crate) struct LayerWriter {
    canvas_w: u32,
    canvas_h: u32,
    background: [u8; 4],
    loop_count: u16,
    /// The canvas as it is shown (packed `Rgba`), when `known`.
    canvas: Vec<u8>,
    /// `canvas` is what the frames written so far display.
    known: bool,
    /// Where a reader's canvas differs from `canvas` (a disposal the
    /// file did not carry); the next frame repaints it.
    stale: Option<Rect>,
}

impl std::fmt::Debug for LayerWriter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LayerWriter")
            .field("canvas", &(self.canvas_w, self.canvas_h))
            .field("known", &self.known)
            .field("stale", &self.stale)
            .finish()
    }
}

impl LayerWriter {
    /// The state for a `canvas_w × canvas_h` stream. `from_start` says
    /// no frame was written before: the canvas is then the background;
    /// otherwise it is unknown until a layer replaces all of it.
    pub(crate) fn new(
        canvas_w: u32,
        canvas_h: u32,
        background: [u8; 4],
        loop_count: u16,
        from_start: bool,
    ) -> Self {
        let mut writer = Self {
            canvas_w,
            canvas_h,
            background,
            loop_count,
            canvas: Vec::new(),
            known: false,
            stale: None,
        };
        if from_start {
            writer.clear_canvas();
            writer.known = true;
        }
        writer
    }

    fn clear_canvas(&mut self) {
        let pixels = self.canvas_w as usize * self.canvas_h as usize;
        self.canvas.clear();
        self.canvas.reserve_exact(pixels * 4);
        for _ in 0..pixels {
            self.canvas.extend_from_slice(&self.background);
        }
    }

    /// The record of a frame that carries none on a layered stream: the
    /// whole canvas, blending off.
    pub(crate) fn full_canvas_record(&self) -> LayerRecord {
        LayerRecord::new(0, 0, self.canvas_w, self.canvas_h).with_blend(LayerBlend::Source)
    }

    /// Decide how the layer `rec` is written and play it on the canvas.
    /// `rgba` yields the layer's pixels as packed `Rgba`
    /// (`rec.width × rec.height`, no row padding); it is called only
    /// while the canvas is tracked.
    pub(crate) fn plan(
        &mut self,
        rec: &LayerRecord,
        rgba: impl FnOnce() -> Result<Vec<u8>, WebpError>,
    ) -> Result<LayerPlan, WebpError> {
        let (cw, ch) = (self.canvas_w, self.canvas_h);
        if (rec.canvas_width, rec.canvas_height) != (0, 0)
            && (rec.canvas_width, rec.canvas_height) != (cw, ch)
        {
            return Err(WebpError::invalid(format!(
                "layer record names a {}x{} canvas on a {cw}x{ch} stream",
                rec.canvas_width, rec.canvas_height
            )));
        }
        if rec.width == 0 || rec.height == 0 {
            return Err(WebpError::invalid("layer record with a zero side"));
        }
        // The part of the layer inside the canvas, and where it starts
        // inside the layer.
        let (x0, y0) = (i64::from(rec.x), i64::from(rec.y));
        let (x1, y1) = (x0 + i64::from(rec.width), y0 + i64::from(rec.height));
        let (vx0, vy0) = (x0.max(0), y0.max(0));
        let (vx1, vy1) = (x1.min(i64::from(cw)), y1.min(i64::from(ch)));
        let visible = (vx0 < vx1 && vy0 < vy1).then(|| Rect {
            x: vx0 as u32,
            y: vy0 as u32,
            w: (vx1 - vx0) as u32,
            h: (vy1 - vy0) as u32,
        });
        let inside = x0 >= 0 && y0 >= 0 && x1 <= i64::from(cw) && y1 <= i64::from(ch);
        let covers = inside && (rec.width, rec.height) == (cw, ch);
        let replaces_canvas = covers && rec.blend == LayerBlend::Source;
        if !self.known && replaces_canvas {
            self.clear_canvas();
            self.known = true;
            self.stale = None;
        }
        let direct = inside && rec.x % 2 == 0 && rec.y % 2 == 0 && self.stale.is_none();
        let blend = match rec.blend {
            LayerBlend::Over => BlendingMethod::AlphaBlend,
            LayerBlend::Source => BlendingMethod::Overwrite,
        };

        if !self.known {
            if !direct || rec.dispose == LayerDispose::Previous {
                return Err(WebpError::unsupported(
                    "a layer with an odd offset, outside the canvas or disposed to \"previous\" \
                     needs the canvas, and earlier frames of this stream carried no layer record",
                ));
            }
            return Ok(LayerPlan {
                x: rec.x as u32,
                y: rec.y as u32,
                blend,
                dispose: match rec.dispose {
                    LayerDispose::Background => DisposalMethod::Background,
                    _ => DisposalMethod::None,
                },
                pixels: None,
                keyframe: false,
            });
        }

        // Play the layer on the canvas.
        let saved = match (rec.dispose, visible) {
            (LayerDispose::Previous, Some(r)) => Some(self.extract(r)),
            _ => None,
        };
        if let Some(r) = visible {
            let px = rgba()?;
            let need = (rec.width as usize)
                .checked_mul(rec.height as usize)
                .and_then(|n| n.checked_mul(4))
                .ok_or_else(|| WebpError::invalid("layer geometry overflows"))?;
            if px.len() < need {
                return Err(WebpError::invalid(format!(
                    "layer pixels: {} bytes, a {}x{} layer needs {need}",
                    px.len(),
                    rec.width,
                    rec.height
                )));
            }
            let cut;
            let src: &[u8] = if inside {
                &px[..need]
            } else {
                // Rows and columns of the layer that fall on the canvas.
                let (skip_x, skip_y) = ((vx0 - x0) as usize, (vy0 - y0) as usize);
                let lw = rec.width as usize * 4;
                let mut out = Vec::with_capacity(r.w as usize * r.h as usize * 4);
                for row in 0..r.h as usize {
                    let at = (skip_y + row) * lw + skip_x * 4;
                    out.extend_from_slice(&px[at..at + r.w as usize * 4]);
                }
                cut = out;
                &cut
            };
            match rec.blend {
                LayerBlend::Source => {
                    api::blit_rect_overwrite(&mut self.canvas, cw, r.x, r.y, r.w, r.h, src)
                }
                LayerBlend::Over => {
                    api::blit_rect_alpha_blend(&mut self.canvas, cw, r.x, r.y, r.w, r.h, src)
                }
            }
        }

        let plan = if direct {
            LayerPlan {
                x: rec.x as u32,
                y: rec.y as u32,
                blend,
                dispose: match rec.dispose {
                    LayerDispose::Background => DisposalMethod::Background,
                    _ => DisposalMethod::None,
                },
                pixels: None,
                keyframe: replaces_canvas,
            }
        } else {
            let region = match (visible, self.stale) {
                (Some(a), Some(b)) => Some(a.union(b)),
                (a, b) => a.or(b),
            };
            match region.map(Rect::even_origin) {
                Some(r) => LayerPlan {
                    x: r.x,
                    y: r.y,
                    blend: BlendingMethod::Overwrite,
                    dispose: DisposalMethod::None,
                    pixels: Some((r.w, r.h, self.extract(r))),
                    keyframe: (r.w, r.h) == (cw, ch),
                },
                // Nothing of the layer shows: one transparent pixel,
                // blended, keeps the frame and its delay.
                None => LayerPlan {
                    x: 0,
                    y: 0,
                    blend: BlendingMethod::AlphaBlend,
                    dispose: DisposalMethod::None,
                    pixels: Some((1, 1, vec![0, 0, 0, 0])),
                    keyframe: false,
                },
            }
        };

        // Dispose on the canvas; where the file does not do the same,
        // the next frame repaints.
        self.stale = None;
        if let Some(r) = visible {
            match rec.dispose {
                LayerDispose::Background => {
                    api::fill_canvas_rect(
                        &mut self.canvas,
                        cw,
                        r.x,
                        r.y,
                        r.w,
                        r.h,
                        self.background,
                    );
                    if !direct {
                        self.stale = Some(r);
                    }
                }
                LayerDispose::Previous => {
                    if let Some(saved) = &saved {
                        api::blit_rect_overwrite(&mut self.canvas, cw, r.x, r.y, r.w, r.h, saved);
                    }
                    self.stale = Some(r);
                }
                LayerDispose::Unspecified | LayerDispose::None => {}
            }
        }
        Ok(plan)
    }

    /// The canvas pixels of `r`, packed `Rgba`.
    fn extract(&self, r: Rect) -> Vec<u8> {
        let stride = self.canvas_w as usize * 4;
        let mut out = Vec::with_capacity(r.w as usize * r.h as usize * 4);
        for row in 0..r.h as usize {
            let at = (r.y as usize + row) * stride + r.x as usize * 4;
            out.extend_from_slice(&self.canvas[at..at + r.w as usize * 4]);
        }
        out
    }

    /// Wrap `still` — a complete still `.webp` holding the layer's
    /// coded pixels — as a one-frame animated file on the stream's
    /// canvas: `VP8X`, (`ICCP`), `ANIM`, the `ANMF` of `plan`, (`EXIF`,
    /// `XMP `). The muxer merges such packets chunk by chunk.
    pub(crate) fn wrap(&self, still: &[u8], plan: &LayerPlan) -> Result<Vec<u8>, WebpError> {
        use crate::build::{Vp8xFlags, build_chunk, build_vp8x_chunk};
        use crate::container::fourcc;

        let c = crate::container::parse(still)?;
        let header = crate::info(still)?;
        let frame_data = still_frame_data(still, &c)
            .ok_or_else(|| WebpError::invalid("coded layer has no VP8L / VP8 bitstream chunk"))?;
        let payload = crate::anim_encode::build_anmf_header_then_data(
            plan.x,
            plan.y,
            header.width,
            header.height,
            0,
            plan.blend,
            plan.dispose,
            &frame_data,
        );
        let raw = |tag| {
            c.first_chunk_with_fourcc(tag)
                .map(|ch| raw_chunk(still, ch))
        };
        let (iccp, exif, xmp) = (raw(fourcc::ICCP), raw(fourcc::EXIF), raw(fourcc::XMP));
        let flags = Vp8xFlags {
            has_iccp: iccp.is_some(),
            has_alpha: header.has_alpha || self.background[3] != 255,
            has_exif: exif.is_some(),
            has_xmp: xmp.is_some(),
            has_animation: true,
        };
        let mut body = build_chunk(
            fourcc::VP8X,
            &build_vp8x_chunk(self.canvas_w, self.canvas_h, flags)?,
        )?;
        if let Some(ch) = iccp {
            body.extend_from_slice(ch);
        }
        body.extend_from_slice(&build_chunk(
            fourcc::ANIM,
            &crate::anim_encode::build_anim_payload(self.loop_count, self.background),
        )?);
        body.extend_from_slice(&build_chunk(fourcc::ANMF, &payload)?);
        for ch in [exif, xmp].into_iter().flatten() {
            body.extend_from_slice(ch);
        }
        api::frame_riff(body)
    }
}

/// The whole on-disk chunk (`FourCC` + `Size` + payload + pad byte).
pub(crate) fn raw_chunk<'a>(buf: &'a [u8], c: &crate::container::WebpChunk) -> &'a [u8] {
    let start = c.payload_start - 8;
    let end = (c.payload_end + (c.size as usize & 1)).min(buf.len());
    &buf[start..end]
}

/// The `ANMF` frame data of a still file: its `ALPH` chunk (if any)
/// then its `VP8L` or `VP8 ` chunk, as they are on disk.
pub(crate) fn still_frame_data(
    bytes: &[u8],
    c: &crate::container::WebpContainer,
) -> Option<Vec<u8>> {
    use crate::container::fourcc;
    let bitstream = c
        .first_chunk_with_fourcc(fourcc::VP8L)
        .or_else(|| c.first_chunk_with_fourcc(fourcc::VP8))?;
    let mut frame_data = Vec::new();
    if let Some(alph) = c.first_chunk_with_fourcc(fourcc::ALPH) {
        frame_data.extend_from_slice(raw_chunk(bytes, alph));
    }
    frame_data.extend_from_slice(raw_chunk(bytes, bitstream));
    Some(frame_data)
}

/// Read a `background_color` value — `#rrggbb`, `#rrggbbaa` or
/// `#rrrrggggbbbbaaaa`, either case, the `#` optional — as 8-bit
/// straight RGBA (16-bit channels rounded to the nearest 8-bit value).
pub(crate) fn parse_background(value: &str) -> Option<[u8; 4]> {
    let hex = value.trim();
    let hex = hex.strip_prefix('#').unwrap_or(hex);
    if !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    match hex.len() {
        6 | 8 => {
            let mut out = [255u8; 4];
            for (i, o) in out.iter_mut().enumerate().take(hex.len() / 2) {
                *o = u8::from_str_radix(&hex[i * 2..i * 2 + 2], 16).ok()?;
            }
            Some(out)
        }
        16 => {
            let mut out = [0u8; 4];
            for (i, o) in out.iter_mut().enumerate() {
                let v = u32::from_str_radix(&hex[i * 4..i * 4 + 4], 16).ok()?;
                *o = ((v + 128) / 257).min(255) as u8;
            }
            Some(out)
        }
        _ => None,
    }
}

/// Read a `loop_count` value: the number of plays, `0` = forever — the
/// `ANIM` `Loop Count` field as it is.
pub(crate) fn parse_loop_count(value: &str) -> Option<u16> {
    value.trim().parse::<u16>().ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The exact bytes of the gateway's record for a 5×3 layer at
    /// (−2, 7) on a 40×30 canvas, disposal background, blending source.
    #[test]
    fn record_wire_form_is_the_documented_28_bytes() {
        let rec = LayerRecord::new(-2, 7, 5, 3)
            .with_canvas(40, 30)
            .with_dispose(LayerDispose::Background)
            .with_blend(LayerBlend::Source);
        #[rustfmt::skip]
        let want: [u8; 28] = [
            1, 2, 1, 0,
            40, 0, 0, 0,
            30, 0, 0, 0,
            0xFE, 0xFF, 0xFF, 0xFF,
            7, 0, 0, 0,
            5, 0, 0, 0,
            3, 0, 0, 0,
        ];
        assert_eq!(rec.to_bytes(), want);
        assert_eq!(LayerRecord::from_bytes(&want), Some(rec));
        assert_eq!(LayerRecord::blob_kind().as_str(), "image-layer");

        // The stream-canvas form the gateway writes: canvas words 0.
        let rec = LayerRecord::new(4, 6, 1, 2).with_dispose(LayerDispose::Previous);
        #[rustfmt::skip]
        let want: [u8; 28] = [
            1, 3, 0, 0,
            0, 0, 0, 0,
            0, 0, 0, 0,
            4, 0, 0, 0,
            6, 0, 0, 0,
            1, 0, 0, 0,
            2, 0, 0, 0,
        ];
        assert_eq!(rec.to_bytes(), want);
        assert_eq!(LayerRecord::from_bytes(&want), Some(rec));
    }

    #[test]
    fn hostile_records_do_not_parse() {
        let good = LayerRecord::new(0, 0, 1, 1).to_bytes();
        assert!(LayerRecord::from_bytes(&good).is_some());
        assert!(LayerRecord::from_bytes(&good[..27]).is_none());
        assert!(LayerRecord::from_bytes(&[good.as_slice(), &[0]].concat()).is_none());
        assert!(LayerRecord::from_bytes(&[]).is_none());
        for (at, value) in [(0, 0u8), (0, 2), (1, 4), (2, 2), (3, 1)] {
            let mut bad = good;
            bad[at] = value;
            assert!(LayerRecord::from_bytes(&bad).is_none(), "byte {at}={value}");
        }
        for at in [20, 24] {
            let mut bad = good;
            bad[at] = 0;
            assert!(LayerRecord::from_bytes(&bad).is_none(), "zero side at {at}");
        }
    }

    #[test]
    fn background_and_loop_values() {
        assert_eq!(parse_background("#102030"), Some([0x10, 0x20, 0x30, 0xFF]));
        assert_eq!(
            parse_background("#10203040"),
            Some([0x10, 0x20, 0x30, 0x40])
        );
        assert_eq!(parse_background("AbCdEf01"), Some([0xAB, 0xCD, 0xEF, 0x01]));
        assert_eq!(
            parse_background("#ffff00008080fffe"),
            Some([0xFF, 0x00, 0x80, 0xFF])
        );
        for bad in ["", "#", "#12345", "#1234567", "#gg0000", "red", "#+1+2+3"] {
            assert_eq!(parse_background(bad), None, "{bad:?}");
        }
        assert_eq!(parse_loop_count("0"), Some(0));
        assert_eq!(parse_loop_count(" 65535 "), Some(65535));
        assert_eq!(parse_loop_count("65536"), None);
        assert_eq!(parse_loop_count("-1"), None);
    }

    fn solid(w: u32, h: u32, px: [u8; 4]) -> Vec<u8> {
        px.repeat((w * h) as usize)
    }

    #[test]
    fn direct_layers_are_not_repainted() {
        let mut w = LayerWriter::new(8, 8, [0; 4], 0, true);
        let rec = LayerRecord::new(2, 4, 3, 2).with_dispose(LayerDispose::Background);
        let plan = w.plan(&rec, || Ok(solid(3, 2, [9, 9, 9, 255]))).unwrap();
        assert!(plan.pixels.is_none());
        assert_eq!((plan.x, plan.y), (2, 4));
        assert_eq!(plan.blend, BlendingMethod::AlphaBlend);
        assert_eq!(plan.dispose, DisposalMethod::Background);
        assert!(w.stale.is_none());
        // Disposed: the canvas is the background again.
        assert!(w.canvas.iter().all(|&b| b == 0));
    }

    #[test]
    fn odd_offset_is_written_from_the_canvas_at_an_even_origin() {
        let mut w = LayerWriter::new(8, 8, [0; 4], 0, true);
        let rec = LayerRecord::new(3, 5, 2, 1).with_blend(LayerBlend::Source);
        let plan = w.plan(&rec, || Ok(solid(2, 1, [1, 2, 3, 255]))).unwrap();
        let (pw, ph, px) = plan.pixels.expect("repainted");
        assert_eq!((plan.x, plan.y, pw, ph), (2, 4, 3, 2));
        assert_eq!(plan.blend, BlendingMethod::Overwrite);
        assert_eq!(plan.dispose, DisposalMethod::None);
        #[rustfmt::skip]
        assert_eq!(px, [
            0, 0, 0, 0,  0, 0, 0, 0,    0, 0, 0, 0,
            0, 0, 0, 0,  1, 2, 3, 255,  1, 2, 3, 255,
        ]);
    }

    #[test]
    fn previous_disposal_is_repainted_by_the_next_frame() {
        let mut w = LayerWriter::new(4, 4, [0; 4], 0, true);
        let base = LayerRecord::new(0, 0, 4, 4).with_blend(LayerBlend::Source);
        let plan = w.plan(&base, || Ok(solid(4, 4, [5, 5, 5, 255]))).unwrap();
        assert!(plan.pixels.is_none() && plan.keyframe);
        let flash = LayerRecord::new(2, 2, 2, 2).with_dispose(LayerDispose::Previous);
        let plan = w.plan(&flash, || Ok(solid(2, 2, [7, 7, 7, 255]))).unwrap();
        assert!(plan.pixels.is_none());
        assert_eq!(plan.dispose, DisposalMethod::None);
        assert_eq!(
            w.stale,
            Some(Rect {
                x: 2,
                y: 2,
                w: 2,
                h: 2
            })
        );
        // The next layer (elsewhere) also restores the flashed square.
        let dot = LayerRecord::new(0, 0, 1, 1);
        let plan = w.plan(&dot, || Ok(solid(1, 1, [8, 8, 8, 255]))).unwrap();
        let (pw, ph, px) = plan.pixels.expect("repainted");
        assert_eq!((plan.x, plan.y, pw, ph), (0, 0, 4, 4));
        assert_eq!(&px[..4], [8, 8, 8, 255]);
        assert!(px[4..].chunks(4).all(|p| p == [5, 5, 5, 255]));
        assert!(w.stale.is_none());
    }

    #[test]
    fn layers_outside_the_canvas_are_cut_or_become_one_pixel() {
        let mut w = LayerWriter::new(4, 4, [0; 4], 0, true);
        let rec = LayerRecord::new(-1, 2, 3, 3).with_blend(LayerBlend::Source);
        let mut px = Vec::new();
        for i in 0..9u8 {
            px.extend_from_slice(&[i, i, i, 255]);
        }
        let plan = w.plan(&rec, || Ok(px)).unwrap();
        let (pw, ph, got) = plan.pixels.expect("cut");
        assert_eq!((plan.x, plan.y, pw, ph), (0, 2, 2, 2));
        #[rustfmt::skip]
        assert_eq!(got, [1, 1, 1, 255, 2, 2, 2, 255, 4, 4, 4, 255, 5, 5, 5, 255]);

        let gone = LayerRecord::new(10, 10, 2, 2);
        let plan = w.plan(&gone, || panic!("not read")).unwrap();
        assert_eq!(plan.pixels, Some((1, 1, vec![0, 0, 0, 0])));
        assert_eq!(plan.blend, BlendingMethod::AlphaBlend);
    }

    #[test]
    fn a_stream_that_started_without_records_refuses_what_needs_the_canvas() {
        let mut w = LayerWriter::new(4, 4, [0; 4], 0, false);
        let even = LayerRecord::new(2, 0, 2, 2);
        assert!(
            w.plan(&even, || panic!("not read"))
                .unwrap()
                .pixels
                .is_none()
        );
        let odd = LayerRecord::new(1, 0, 2, 2);
        assert!(matches!(
            w.plan(&odd, || panic!("not read")),
            Err(WebpError::Unsupported(_))
        ));
        let previous = LayerRecord::new(0, 0, 2, 2).with_dispose(LayerDispose::Previous);
        assert!(w.plan(&previous, || panic!("not read")).is_err());
        // A whole-canvas replacement makes the canvas known again.
        let full = w.full_canvas_record();
        w.plan(&full, || Ok(solid(4, 4, [3, 3, 3, 255]))).unwrap();
        let plan = w.plan(&odd, || Ok(solid(2, 2, [4, 4, 4, 255]))).unwrap();
        assert!(plan.pixels.is_some());
    }

    #[test]
    fn a_record_for_another_canvas_is_refused() {
        let mut w = LayerWriter::new(4, 4, [0; 4], 0, true);
        let rec = LayerRecord::new(0, 0, 2, 2).with_canvas(8, 8);
        assert!(w.plan(&rec, || panic!("not read")).is_err());
        let rec = LayerRecord::new(0, 0, 2, 2).with_canvas(4, 4);
        assert!(w.plan(&rec, || Ok(solid(2, 2, [1, 1, 1, 1]))).is_ok());
    }
}
