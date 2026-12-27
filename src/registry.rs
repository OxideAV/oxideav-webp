//! `oxideav-core` integration — the framework [`Decoder`] / [`Encoder`]
//! adapters, the [`WebpImage`] ⇄ [`VideoFrame`] conversions, and the
//! [`register`] entry points.
//!
//! Gated behind the default-on `registry` Cargo feature. Everything here
//! is a thin adapter over the standalone contract functions
//! ([`crate::decode_with`], [`crate::encode`]): one implementation, two
//! entry styles.
//!
//! * The `"webp"` decoder emits each still in its **native** layout —
//!   [`PixelFormat::Rgba`] for lossless, [`PixelFormat::Yuv420P`] /
//!   [`PixelFormat::Yuva420P`] (limited-range BT.601, carried as the
//!   frame's colour signal) for lossy — exactly what [`crate::decode`]
//!   returns. An animated file decodes to its first composited frame.
//! * The `"webp_vp8l"` encoder accepts `Rgba` / `Rgb24` frames and writes
//!   a lossless `.webp`; the `"webp_vp8"` encoder (see
//!   [`crate::encoder_vp8`]) writes the lossy path.

use std::collections::VecDeque;

use oxideav_core::{
    CodecCapabilities, CodecId, CodecInfo, CodecParameters, CodecRegistry, CodecTag, ColorSignal,
    ContainerRegistry, Decoder, Encoder, Error as CoreError, Frame, MediaType, Packet, PixelFormat,
    RuntimeContext, TimeBase, VideoFrame, VideoPlane,
};

use crate::{
    CODEC_ID_VP8L, ColorInfo, ColorRange, DecodeOptions, EncodeOptions, Metadata, Plane, WebpError,
    WebpImage, WebpMetadataOwned, WebpPixelFormat,
};

/// Stable on-wire identifier this crate registers under in the codec
/// registry: `"webp"`.
#[doc(hidden)]
pub const CODEC_ID_STR: &str = "webp";

/// Bridge the crate error to the framework-wide `oxideav_core::Error`.
impl From<WebpError> for CoreError {
    fn from(e: WebpError) -> Self {
        match e {
            WebpError::Unsupported(m) => CoreError::Unsupported(format!("oxideav-webp: {m}")),
            WebpError::Eof => CoreError::Eof,
            WebpError::NeedMore => CoreError::NeedMore,
            WebpError::Io(io) => CoreError::Io(io),
            other => CoreError::InvalidData(other.to_string()),
        }
    }
}

// ───────────────────────── pixel-format mapping ──────────────────────────

impl From<WebpPixelFormat> for PixelFormat {
    fn from(f: WebpPixelFormat) -> Self {
        match f {
            WebpPixelFormat::Rgb24 => PixelFormat::Rgb24,
            WebpPixelFormat::Rgba => PixelFormat::Rgba,
            WebpPixelFormat::Yuv420P => PixelFormat::Yuv420P,
            WebpPixelFormat::Yuva420P => PixelFormat::Yuva420P,
        }
    }
}

impl TryFrom<PixelFormat> for WebpPixelFormat {
    type Error = WebpError;

    fn try_from(f: PixelFormat) -> Result<Self, WebpError> {
        match f {
            PixelFormat::Rgb24 => Ok(WebpPixelFormat::Rgb24),
            PixelFormat::Rgba => Ok(WebpPixelFormat::Rgba),
            PixelFormat::Yuv420P => Ok(WebpPixelFormat::Yuv420P),
            PixelFormat::Yuva420P => Ok(WebpPixelFormat::Yuva420P),
            other => Err(WebpError::unsupported(format!(
                "pixel format {other:?} has no WebP layout (want Rgba, Rgb24, Yuv420P or Yuva420P)"
            ))),
        }
    }
}

impl From<ColorInfo> for ColorSignal {
    fn from(c: ColorInfo) -> Self {
        let sig = ColorSignal::from_code_points(c.primaries, c.transfer, c.matrix, false);
        let range = match c.range {
            ColorRange::Limited => oxideav_core::ColorRange::Limited,
            ColorRange::Full => oxideav_core::ColorRange::Full,
            _ => oxideav_core::ColorRange::Unspecified,
        };
        sig.with_range(range)
    }
}

impl From<ColorSignal> for ColorInfo {
    fn from(s: ColorSignal) -> Self {
        let range = match s.range {
            oxideav_core::ColorRange::Limited => ColorRange::Limited,
            oxideav_core::ColorRange::Full => ColorRange::Full,
            _ => ColorRange::Unspecified,
        };
        ColorInfo::new(
            range,
            s.primaries.code_point(),
            s.transfer.code_point(),
            s.matrix.code_point(),
        )
    }
}

// ───────────────────────── frame conversion ──────────────────────────────

/// A [`WebpImage`] becomes a [`VideoFrame`] with one [`VideoPlane`] per
/// image plane (strides as reported) and the colour description attached
/// as the frame's colour signal. Width / height / pixel format travel on
/// [`CodecParameters`], not the frame.
impl From<WebpImage> for VideoFrame {
    fn from(img: WebpImage) -> Self {
        let color: ColorSignal = img.color.into();
        let frame = VideoFrame {
            pts: None,
            planes: img
                .planes
                .into_iter()
                .map(|p| VideoPlane {
                    stride: p.stride,
                    data: p.data,
                })
                .collect(),
        };
        frame.with_color_signal(color)
    }
}

impl WebpImage {
    /// Rebuild a [`WebpImage`] from a framework frame plus the stream
    /// parameters that carry the geometry the frame does not: `width`,
    /// `height` and `pixel_format` are read from `params` (all three
    /// required). Side-channel planes (palette, colour signal, …) are
    /// skipped; a colour signal on the frame overrides the layout default.
    pub fn from_video_frame(
        frame: &VideoFrame,
        params: &CodecParameters,
    ) -> Result<Self, WebpError> {
        let width = params
            .width
            .ok_or_else(|| WebpError::invalid("codec parameters carry no width"))?;
        let height = params
            .height
            .ok_or_else(|| WebpError::invalid("codec parameters carry no height"))?;
        let format = params
            .pixel_format
            .ok_or_else(|| WebpError::invalid("codec parameters carry no pixel format"))?;
        Self::from_video_frame_parts(frame, width, height, format)
    }

    /// [`from_video_frame`](Self::from_video_frame) with the geometry
    /// given directly — the form the registry encoder uses.
    #[doc(hidden)]
    pub fn from_video_frame_parts(
        frame: &VideoFrame,
        width: u32,
        height: u32,
        format: PixelFormat,
    ) -> Result<Self, WebpError> {
        let format = WebpPixelFormat::try_from(format)?;
        let planes: Vec<Plane> = frame
            .image_planes()
            .iter()
            .map(|p| Plane::new(p.stride, p.data.clone()))
            .collect();
        let mut img = WebpImage::new(width, height, format, planes)?;
        if let Some(sig) = frame.color_signal()
            && !sig.is_unspecified()
        {
            img.color = sig.into();
        }
        Ok(img)
    }
}

impl TryFrom<(&VideoFrame, &CodecParameters)> for WebpImage {
    type Error = WebpError;

    fn try_from((frame, params): (&VideoFrame, &CodecParameters)) -> Result<Self, WebpError> {
        Self::from_video_frame(frame, params)
    }
}

/// Decode a still `.webp` straight to a [`VideoFrame`] in its native
/// layout; the returned [`CodecParameters`] carry the geometry.
#[doc(hidden)]
pub fn decode_webp_to_frame(
    bytes: &[u8],
    pts: Option<i64>,
) -> oxideav_core::Result<(VideoFrame, CodecParameters)> {
    let img = crate::decode_with(bytes, &DecodeOptions::default())?;
    let mut params = CodecParameters::video(CodecId::new(CODEC_ID_STR));
    params.width = Some(img.width);
    params.height = Some(img.height);
    params.pixel_format = Some(img.format.into());
    let mut frame: VideoFrame = img.into();
    frame.pts = pts;
    Ok((frame, params))
}

// ───────────────────────── Decoder + factory ─────────────────────────────

/// Typed options of the registered decoders — the struct behind the
/// `CodecParameters::options` bag [`make_decoder`] reads, and the
/// argument of [`make_decoder_with_options`].
///
/// | key | kind | default | meaning |
/// |---|---|---|---|
/// | `layers` | bool | `false` | an animation stream's frames come out as the file stores them — each `ANMF` rectangle as its own `Rgba` picture with an `image-layer` record (offset, own size, disposal, blending; see [`crate::layer`]) — instead of composited canvases |
///
/// The option changes nothing for a still, nor for a decoder fed whole
/// files (no [`crate::container_registry`] `extradata` record).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct WebpDecoderOptions {
    /// Hand out an animation's own rectangles with their layer record.
    pub layers: bool,
}

impl WebpDecoderOptions {
    /// The defaults (see the table on the type).
    pub fn new() -> Self {
        Self::default()
    }

    /// Set `layers`.
    pub fn with_layers(mut self, layers: bool) -> Self {
        self.layers = layers;
        self
    }

    /// The options a `CodecParameters::options` bag states. Keys other
    /// than the ones in the table are left alone (the decoder never
    /// refused them); a value that is not a boolean is an error.
    pub fn from_params(params: &CodecParameters) -> oxideav_core::Result<Self> {
        let mut out = Self::default();
        if let Some(raw) = params.options.get("layers") {
            out.layers = match raw {
                "true" | "1" | "yes" | "on" => true,
                "false" | "0" | "no" | "off" => false,
                other => {
                    return Err(CoreError::invalid(format!(
                        "webp decoder: option 'layers' expects bool, got {other:?}"
                    )));
                }
            };
        }
        Ok(out)
    }
}

impl oxideav_core::CodecOptionsStruct for WebpDecoderOptions {
    const SCHEMA: &'static [oxideav_core::OptionField] = &[oxideav_core::OptionField {
        name: "layers",
        kind: oxideav_core::OptionKind::Bool,
        default: oxideav_core::OptionValue::Bool(false),
        help: "animation frames as stored: each rectangle with its image-layer record, not composited",
    }];

    fn apply(&mut self, key: &str, value: &oxideav_core::OptionValue) -> oxideav_core::Result<()> {
        match key {
            "layers" => self.layers = value.as_bool()?,
            other => {
                return Err(CoreError::invalid(format!(
                    "webp decoder: unknown option '{other}'"
                )));
            }
        }
        Ok(())
    }
}

/// Factory for the `Decoder` trait impl — installed in the codec registry
/// under all three ids. `params.extradata` selects the packetisation
/// (see [`WebpDecoder::from_params`]), `params.limits` tighten the
/// decode limits and `params.options` carry the [`WebpDecoderOptions`].
pub fn make_decoder(params: &CodecParameters) -> oxideav_core::Result<Box<dyn Decoder>> {
    let options = WebpDecoderOptions::from_params(params)?;
    make_decoder_with_options(params, &options)
}

/// Build the decoder from typed [`WebpDecoderOptions`] — the direct
/// twin of the registered factory (the options bag of `params` is not
/// read).
pub fn make_decoder_with_options(
    params: &CodecParameters,
    options: &WebpDecoderOptions,
) -> oxideav_core::Result<Box<dyn Decoder>> {
    Ok(Box::new(
        WebpDecoder::from_params(params).with_layers(options.layers),
    ))
}

/// WebP [`Decoder`] trait impl: one complete `RIFF/WEBP` file per packet.
///
/// * Whole-file packets (the default): one native-layout
///   [`Frame::Video`] per `receive_frame`, exactly what [`crate::decode`]
///   returns — an animated file decodes to its first composited frame.
/// * Per-frame animation packets (the [`crate::container_registry`]
///   demuxer's layout, announced in `extradata`): every packet is a
///   one-frame animated file whose `ANMF` is composited onto a canvas
///   that persists across packets, so the sequence of frames equals
///   [`crate::decode_all`] of the original file (`Rgba`, sRGB). With
///   [`WebpDecoderOptions::layers`] the frames are not composited: each
///   is the `ANMF` rectangle's own pixels with its layer record (see
///   [`crate::layer`]).
///
/// The decoder refreshes `width` / `height` / `pixel_format` on its
/// [`CodecParameters`] after every decode — see [`Self::params`].
/// Drained, `receive_frame` returns `NeedMore` until [`Decoder::flush`],
/// then `Eof`.
#[derive(Debug)]
pub struct WebpDecoder {
    params: CodecParameters,
    opts: DecodeOptions,
    pending: Option<Packet>,
    queued: VecDeque<Frame>,
    anim: Option<AnimState>,
    /// Hand out an animation's rectangles, not composited canvases.
    layers: bool,
    eof: bool,
}

/// Per-frame animation state (see [`WebpDecoder`]).
struct AnimState {
    compositor: Option<crate::api::AnimCompositor>,
    /// Layer mode: the stream's canvas, from the first packet.
    layer_canvas: Option<(u32, u32)>,
}

impl std::fmt::Debug for AnimState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AnimState")
            .field("canvas", &self.compositor.is_some())
            .finish()
    }
}

impl WebpDecoder {
    /// Build a whole-file decoder whose output [`CodecParameters`] start
    /// from `params`; `pixel_format` is refined after the first frame.
    pub fn new(params: CodecParameters) -> Self {
        Self::with_options(params, DecodeOptions::default())
    }

    /// [`Self::new`] with explicit decode limits.
    pub fn with_options(params: CodecParameters, opts: DecodeOptions) -> Self {
        let mut p = params;
        p.media_type = MediaType::Video;
        if !crate::container_registry::is_webp_codec(&p.codec_id) {
            p.codec_id = CodecId::new(CODEC_ID_STR);
        }
        if p.pixel_format.is_none() {
            p.pixel_format = Some(PixelFormat::Rgba);
        }
        Self {
            params: p,
            opts,
            pending: None,
            queued: VecDeque::new(),
            anim: None,
            layers: false,
            eof: false,
        }
    }

    /// Set [`WebpDecoderOptions::layers`]: an animation stream's frames
    /// come out as the file's own rectangles, each with its layer
    /// record, instead of composited canvases.
    pub fn with_layers(mut self, layers: bool) -> Self {
        self.layers = layers;
        self
    }

    /// A decoder for the stream `params` describe: the
    /// [`crate::container_registry`] `extradata` record selects
    /// whole-file or per-frame animation packets, and `params.limits`
    /// (`max_pixels_per_frame`, `max_alloc_bytes_per_frame`) tighten the
    /// [`DecodeOptions`] limits (never loosen them). The options bag is
    /// not read here: see [`make_decoder`] / [`Self::with_layers`].
    pub fn from_params(params: &CodecParameters) -> Self {
        let limits = &params.limits;
        let mut opts = DecodeOptions::default();
        opts.max_pixels = Some(opts.max_pixels.map_or(limits.max_pixels_per_frame, |m| {
            m.min(limits.max_pixels_per_frame)
        }));
        opts.max_bytes = Some(
            opts.max_bytes
                .map_or(limits.max_alloc_bytes_per_frame, |m| {
                    m.min(limits.max_alloc_bytes_per_frame)
                }),
        );
        let mut dec = Self::with_options(params.clone(), opts);
        if crate::container_registry::is_animation_stream(params) {
            dec.anim = Some(AnimState {
                compositor: None,
                layer_canvas: None,
            });
        }
        dec
    }

    /// The decoder's [`CodecParameters`]; authoritative after the first
    /// successful `receive_frame`.
    pub fn params(&self) -> &CodecParameters {
        &self.params
    }

    /// Animation-packets path: composite this packet's `ANMF` frame(s)
    /// onto the persistent canvas and queue the results.
    fn decode_animation_packet(&mut self, packet: &Packet) -> oxideav_core::Result<()> {
        let bytes = &packet.data;
        let c = crate::container::parse(bytes).map_err(WebpError::from)?;
        let (hdr, anim) = crate::api::animation_headers(bytes, &c, &self.opts)?;
        let Some(state) = self.anim.as_mut() else {
            unreachable!("decode_animation_packet is only called in animation mode");
        };
        if self.layers {
            return Self::decode_layer_packet(
                state,
                &mut self.params,
                &mut self.queued,
                &self.opts,
                packet,
                &c,
                &hdr,
            );
        }
        if state.compositor.is_none() {
            state.compositor = Some(crate::api::AnimCompositor::new(&hdr, &anim, &self.opts)?);
        }
        let comp = state
            .compositor
            .as_mut()
            .expect("compositor was just created");
        if (comp.canvas_width(), comp.canvas_height()) != (hdr.canvas_width, hdr.canvas_height) {
            return Err(CoreError::invalid(format!(
                "oxideav-webp decoder: packet canvas {}x{} differs from the stream's {}x{}",
                hdr.canvas_width,
                hdr.canvas_height,
                comp.canvas_width(),
                comp.canvas_height()
            )));
        }
        let color: ColorSignal = ColorInfo::srgb().into();
        for anmf in c.chunks_with_fourcc(crate::container::fourcc::ANMF) {
            let (canvas, _ms) = comp.step(anmf.payload(bytes), &self.opts)?;
            self.params.width = Some(hdr.canvas_width);
            self.params.height = Some(hdr.canvas_height);
            self.params.pixel_format = Some(PixelFormat::Rgba);
            let vf = VideoFrame {
                pts: packet.pts,
                planes: vec![VideoPlane {
                    stride: hdr.canvas_width as usize * 4,
                    data: canvas,
                }],
            }
            .with_color_signal(color);
            self.queued.push_back(Frame::Video(vf));
        }
        Ok(())
    }

    /// Layer mode of the animation-packets path: queue this packet's
    /// `ANMF` frame(s) as their own `Rgba` rectangles, each with its
    /// layer record. No canvas is kept; the canvas checks are the ones
    /// the compositor applies.
    fn decode_layer_packet(
        state: &mut AnimState,
        params: &mut CodecParameters,
        queued: &mut VecDeque<Frame>,
        opts: &DecodeOptions,
        packet: &Packet,
        c: &crate::container::WebpContainer,
        hdr: &crate::vp8x::Vp8xHeader,
    ) -> oxideav_core::Result<()> {
        let canvas = (hdr.canvas_width, hdr.canvas_height);
        match state.layer_canvas {
            None => {
                if canvas.0 > crate::MAX_DIMENSION || canvas.1 > crate::MAX_DIMENSION {
                    return Err(CoreError::invalid(format!(
                        "oxideav-webp decoder: animation canvas {}x{} exceeds the {} frame ceiling",
                        canvas.0,
                        canvas.1,
                        crate::MAX_DIMENSION
                    )));
                }
                opts.check_dimensions(canvas.0, canvas.1)?;
                state.layer_canvas = Some(canvas);
            }
            Some(first) if first != canvas => {
                return Err(CoreError::invalid(format!(
                    "oxideav-webp decoder: packet canvas {}x{} differs from the stream's {}x{}",
                    canvas.0, canvas.1, first.0, first.1
                )));
            }
            Some(_) => {}
        }
        let color: ColorSignal = ColorInfo::srgb().into();
        let bytes = &packet.data;
        for anmf in c.chunks_with_fourcc(crate::container::fourcc::ANMF) {
            let (header, width, height, rgba) =
                crate::api::decode_anmf(anmf.payload(bytes), canvas.0, canvas.1, opts)?;
            params.width = Some(canvas.0);
            params.height = Some(canvas.1);
            params.pixel_format = Some(PixelFormat::Rgba);
            let record = crate::layer::LayerRecord::of_anmf(
                header.x,
                header.y,
                width,
                height,
                header.blend,
                header.dispose,
            );
            let vf = VideoFrame {
                pts: packet.pts,
                planes: vec![VideoPlane {
                    stride: width as usize * 4,
                    data: rgba,
                }],
            }
            .with_color_signal(color)
            .with_blob(record.to_blob());
            queued.push_back(Frame::Video(vf));
        }
        Ok(())
    }
}

impl Decoder for WebpDecoder {
    fn codec_id(&self) -> &CodecId {
        &self.params.codec_id
    }

    /// The announced thread budget becomes [`DecodeOptions::threads`]:
    /// with two or more, a lossy picture's alpha plane is decoded next
    /// to its `VP8 ` frame. The frames do not depend on it.
    fn set_execution_context(&mut self, ctx: &oxideav_core::ExecutionContext) {
        self.opts = self.opts.with_threads(ctx.threads.max(1));
    }

    fn send_packet(&mut self, packet: &Packet) -> oxideav_core::Result<()> {
        if self.anim.is_some() {
            return self.decode_animation_packet(packet);
        }
        if self.pending.is_some() {
            return Err(CoreError::other(
                "oxideav-webp decoder: receive_frame must be called before sending another packet",
            ));
        }
        self.pending = Some(packet.clone());
        Ok(())
    }

    fn receive_frame(&mut self) -> oxideav_core::Result<Frame> {
        if let Some(f) = self.queued.pop_front() {
            return Ok(f);
        }
        let Some(pkt) = self.pending.take() else {
            return if self.eof {
                Err(CoreError::Eof)
            } else {
                Err(CoreError::NeedMore)
            };
        };
        let img = crate::decode_with(&pkt.data, &self.opts)?;
        self.params.width = Some(img.width);
        self.params.height = Some(img.height);
        self.params.pixel_format = Some(img.format.into());
        let mut vf: VideoFrame = img.into();
        vf.pts = pkt.pts;
        Ok(Frame::Video(vf))
    }

    fn flush(&mut self) -> oxideav_core::Result<()> {
        self.eof = true;
        Ok(())
    }

    fn reset(&mut self) -> oxideav_core::Result<()> {
        self.pending = None;
        self.queued.clear();
        self.eof = false;
        if let Some(state) = self.anim.as_mut() {
            state.compositor = None;
            state.layer_canvas = None;
        }
        Ok(())
    }
}

// ───────────────────────── Encoder + factory ─────────────────────────────

/// Typed options of the registered `webp_vp8l` (lossless) encoder — the
/// struct behind the `CodecParameters::options` bag
/// [`make_encoder_from_param_options`] parses, and the argument of
/// [`make_encoder_with_options`].
///
/// | key | kind | default | meaning |
/// |---|---|---|---|
/// | `effort` | u32 | `4` | search effort `0` (fastest) ..= `6` (exhaustive, smallest); every level is exactly lossless — see [`EncodeOptions::with_method`] |
/// | `threads` | u32 | `0` | thread budget; `0` follows the `ExecutionContext` (serial when none is announced) |
/// | `loop_count` | string | unset | number of plays `0..=65535`, `0` = forever; the muxer reads the same key from the same parameters, the encoder writes it in the `ANIM` chunk of the frames that carry a layer record (see [`crate::layer`]) |
/// | `background_color` | string | unset | `#rrggbbaa` / `#rrggbb`; as `loop_count`, and the colour a layer disposed to the background leaves |
///
/// The output bytes never depend on `threads`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct WebpVp8lEncoderOptions {
    /// Search effort, `0..=6`.
    pub effort: u8,
    /// Thread budget; `0` follows the announced `ExecutionContext`.
    pub threads: usize,
    /// Plays of the animation, `0` = forever; `None` = not stated.
    pub loop_count: Option<u16>,
    /// Background colour, straight RGBA; `None` = not stated.
    pub background_rgba: Option<[u8; 4]>,
}

impl Default for WebpVp8lEncoderOptions {
    fn default() -> Self {
        Self {
            effort: crate::vp8l_encode::DEFAULT_LOSSLESS_METHOD,
            threads: 0,
            loop_count: None,
            background_rgba: None,
        }
    }
}

impl WebpVp8lEncoderOptions {
    /// The defaults (see the table on the type).
    pub fn new() -> Self {
        Self::default()
    }

    /// Set `effort` (values above `6` are treated as `6`).
    pub fn with_effort(mut self, effort: u8) -> Self {
        self.effort = effort.min(crate::vp8l_encode::MAX_LOSSLESS_METHOD);
        self
    }

    /// Set `threads`.
    pub fn with_threads(mut self, threads: usize) -> Self {
        self.threads = threads;
        self
    }

    /// Set `loop_count` (plays, `0` = forever).
    pub fn with_loop_count(mut self, loop_count: Option<u16>) -> Self {
        self.loop_count = loop_count;
        self
    }

    /// Set `background_color` (straight RGBA).
    pub fn with_background_rgba(mut self, rgba: Option<[u8; 4]>) -> Self {
        self.background_rgba = rgba;
        self
    }
}

/// The `loop_count` / `background_color` keys both encoders and the
/// muxer read from one options bag: an empty value is "not stated".
pub(crate) fn apply_animation_option(
    who: &str,
    key: &str,
    value: &oxideav_core::OptionValue,
    loop_count: &mut Option<u16>,
    background_rgba: &mut Option<[u8; 4]>,
) -> oxideav_core::Result<()> {
    let raw = value.as_str()?;
    if raw.trim().is_empty() {
        return Ok(());
    }
    if key == "loop_count" {
        *loop_count = Some(crate::layer::parse_loop_count(raw).ok_or_else(|| {
            CoreError::invalid(format!(
                "{who}: option `loop_count` got {raw:?}; expected 0..=65535"
            ))
        })?);
    } else {
        *background_rgba = Some(crate::layer::parse_background(raw).ok_or_else(|| {
            CoreError::invalid(format!(
                "{who}: option `background_color` got {raw:?}; expected #RRGGBBAA"
            ))
        })?);
    }
    Ok(())
}

impl oxideav_core::CodecOptionsStruct for WebpVp8lEncoderOptions {
    const SCHEMA: &'static [oxideav_core::OptionField] = &[
        oxideav_core::OptionField {
            name: "effort",
            kind: oxideav_core::OptionKind::U32,
            default: oxideav_core::OptionValue::U32(
                crate::vp8l_encode::DEFAULT_LOSSLESS_METHOD as u32,
            ),
            help: "search effort: 0 fastest .. 6 exhaustive (always lossless)",
        },
        oxideav_core::OptionField {
            name: "threads",
            kind: oxideav_core::OptionKind::U32,
            default: oxideav_core::OptionValue::U32(0),
            help: "thread budget (0 = follow the execution context)",
        },
        oxideav_core::OptionField {
            name: "loop_count",
            kind: oxideav_core::OptionKind::String,
            default: oxideav_core::OptionValue::String(String::new()),
            help: "plays of the animation (0 = forever): read by the webp muxer from the same stream parameters, and written by the encoder with frames that carry a layer record",
        },
        oxideav_core::OptionField {
            name: "background_color",
            kind: oxideav_core::OptionKind::String,
            default: oxideav_core::OptionValue::String(String::new()),
            help: "#rrggbbaa background: read by the webp muxer from the same stream parameters, and used by the encoder for frames that carry a layer record",
        },
    ];

    fn apply(&mut self, key: &str, value: &oxideav_core::OptionValue) -> oxideav_core::Result<()> {
        match key {
            "effort" => {
                let v = value.as_u32()?;
                let max = u32::from(crate::vp8l_encode::MAX_LOSSLESS_METHOD);
                if v > max {
                    return Err(CoreError::invalid(format!(
                        "webp_vp8l encoder: option 'effort' out of range (0..={max}), got {v}"
                    )));
                }
                self.effort = v as u8;
            }
            "threads" => self.threads = value.as_u32()? as usize,
            // The muxer's keys ride in the same options bag.
            "loop_count" | "background_color" => apply_animation_option(
                "webp_vp8l encoder",
                key,
                value,
                &mut self.loop_count,
                &mut self.background_rgba,
            )?,
            other => {
                return Err(CoreError::invalid(format!(
                    "webp_vp8l encoder: unknown option '{other}'"
                )));
            }
        }
        Ok(())
    }
}

/// Factory for the VP8L `Encoder` trait impl at the default options.
/// Accepts `Rgba` / `Rgb24` input and always emits a lossless `.webp`;
/// the framework path embeds no metadata (see
/// [`make_encoder_with_metadata`]).
pub fn make_encoder(params: &CodecParameters) -> oxideav_core::Result<Box<dyn Encoder>> {
    make_encoder_with_options(params, &WebpVp8lEncoderOptions::default())
}

/// The registry's `webp_vp8l` encoder factory — installed under
/// [`CODEC_ID_VP8L`]: parse `params.options` (strictly — an unknown key
/// or a malformed value is an error) into [`WebpVp8lEncoderOptions`] and
/// build the encoder from it. An empty bag gives the same encoder as
/// [`make_encoder`].
pub fn make_encoder_from_param_options(
    params: &CodecParameters,
) -> oxideav_core::Result<Box<dyn Encoder>> {
    let options = oxideav_core::parse_options::<WebpVp8lEncoderOptions>(&params.options)?;
    make_encoder_with_options(params, &options)
}

/// Build the `webp_vp8l` encoder from typed [`WebpVp8lEncoderOptions`] —
/// the direct twin of the registered factory.
pub fn make_encoder_with_options(
    params: &CodecParameters,
    options: &WebpVp8lEncoderOptions,
) -> oxideav_core::Result<Box<dyn Encoder>> {
    build_vp8l_encoder(params, WebpMetadataOwned::default(), options)
}

/// Direct factory: a VP8L encoder embedding `metadata` (ICC / Exif / XMP)
/// into every encoded `.webp`.
#[doc(hidden)]
pub fn make_encoder_with_metadata(
    params: &CodecParameters,
    metadata: WebpMetadataOwned,
) -> oxideav_core::Result<Box<dyn Encoder>> {
    build_vp8l_encoder(params, metadata, &WebpVp8lEncoderOptions::default())
}

fn build_vp8l_encoder(
    params: &CodecParameters,
    metadata: WebpMetadataOwned,
    options: &WebpVp8lEncoderOptions,
) -> oxideav_core::Result<Box<dyn Encoder>> {
    let width = params
        .width
        .ok_or_else(|| CoreError::invalid("webp_vp8l encoder: missing width"))?;
    let height = params
        .height
        .ok_or_else(|| CoreError::invalid("webp_vp8l encoder: missing height"))?;
    let pix = params.pixel_format.unwrap_or(PixelFormat::Rgba);
    if !matches!(pix, PixelFormat::Rgba | PixelFormat::Rgb24) {
        return Err(CoreError::invalid(format!(
            "webp_vp8l encoder: unsupported input pixel format {pix:?} (want Rgba or Rgb24)"
        )));
    }

    let mut output_params = params.clone();
    output_params.media_type = MediaType::Video;
    output_params.codec_id = CodecId::new(CODEC_ID_VP8L);
    output_params.width = Some(width);
    output_params.height = Some(height);
    output_params.pixel_format = Some(pix);

    Ok(Box::new(WebpVp8lEncoder {
        output_params,
        width,
        height,
        pix,
        metadata: metadata.into(),
        pending_out: VecDeque::new(),
        eof: false,
        effort: options.effort,
        option_threads: options.threads,
        context_threads: 1,
        loop_count: options.loop_count.unwrap_or(0),
        background_rgba: options.background_rgba.unwrap_or([0; 4]),
        frames_sent: 0,
        layers: None,
    }))
}

/// WebP VP8L (lossless) [`Encoder`] trait impl: one frame in → one
/// `.webp` packet out, auto-promoting to the `VP8X` layout when the frame
/// carries alpha or the encoder holds metadata. A frame that carries an
/// `image-layer` record is coded at the record's size and comes out as a
/// one-frame animated file placed on the stream's canvas (see
/// [`crate::layer`]).
#[derive(Debug)]
#[doc(hidden)]
pub struct WebpVp8lEncoder {
    output_params: CodecParameters,
    width: u32,
    height: u32,
    pix: PixelFormat,
    metadata: Metadata,
    pending_out: VecDeque<Packet>,
    eof: bool,
    /// Search effort ([`WebpVp8lEncoderOptions::effort`]).
    effort: u8,
    /// Explicit thread budget from the options (`0` = none given).
    option_threads: usize,
    /// Worker budget from [`Encoder::set_execution_context`]; serial
    /// until the framework grants more.
    context_threads: usize,
    /// `ANIM` fields of layered packets (from the options).
    loop_count: u16,
    background_rgba: [u8; 4],
    /// Frames accepted so far.
    frames_sent: u64,
    /// Layer state, from the first frame that carries a record.
    layers: Option<crate::layer::LayerWriter>,
}

impl WebpVp8lEncoder {
    /// Code one layer: the frame's own plane at the record's size when
    /// an `ANMF` stores it directly, else the canvas rectangle that
    /// plays the same.
    fn encode_layer(
        &mut self,
        record: &crate::layer::LayerRecord,
        plane: &VideoPlane,
        bpp: usize,
        opts: &EncodeOptions,
    ) -> oxideav_core::Result<(Vec<u8>, bool)> {
        let from_start = self.frames_sent == 0;
        let (canvas_w, canvas_h) = (self.width, self.height);
        let (background, loop_count) = (self.background_rgba, self.loop_count);
        let writer = self.layers.get_or_insert_with(|| {
            crate::layer::LayerWriter::new(canvas_w, canvas_h, background, loop_count, from_start)
        });
        let plan = writer.plan(record, || {
            packed_rows_to_rgba(record.width, record.height, &plane.data, plane.stride, bpp)
        })?;
        let still = match &plan.pixels {
            None => crate::api::encode_packed(
                record.width,
                record.height,
                &plane.data,
                plane.stride,
                bpp,
                &self.metadata,
                opts,
            )?,
            Some((w, h, rgba)) => {
                crate::api::encode_packed(*w, *h, rgba, *w as usize * 4, 4, &self.metadata, opts)?
            }
        };
        Ok((writer.wrap(&still, &plan)?, plan.keyframe || from_start))
    }
}

/// Packed RGB (`bpp` 3) or RGBA (`bpp` 4) rows, `stride` bytes apart, as
/// packed `Rgba` without row padding (alpha `255` for RGB).
pub(crate) fn packed_rows_to_rgba(
    width: u32,
    height: u32,
    data: &[u8],
    stride: usize,
    bpp: usize,
) -> Result<Vec<u8>, WebpError> {
    let (w, h) = (width as usize, height as usize);
    let row_bytes = w * bpp;
    let need = stride
        .checked_mul(h.saturating_sub(1))
        .and_then(|v| v.checked_add(row_bytes))
        .ok_or_else(|| WebpError::invalid("plane geometry overflows"))?;
    if stride < row_bytes || data.len() < need {
        return Err(WebpError::invalid(format!(
            "plane 0: {} bytes at stride {stride}, a {width}x{height} layer needs {need}",
            data.len()
        )));
    }
    let mut out = Vec::with_capacity(w * h * 4);
    for row in 0..h {
        let src = &data[row * stride..row * stride + row_bytes];
        if bpp == 4 {
            out.extend_from_slice(src);
        } else {
            for px in src.as_chunks::<3>().0 {
                out.extend_from_slice(&[px[0], px[1], px[2], 255]);
            }
        }
    }
    Ok(out)
}

impl Encoder for WebpVp8lEncoder {
    fn codec_id(&self) -> &CodecId {
        &self.output_params.codec_id
    }

    fn output_params(&self) -> &CodecParameters {
        &self.output_params
    }

    fn send_frame(&mut self, frame: &Frame) -> oxideav_core::Result<()> {
        let Frame::Video(v) = frame else {
            return Err(CoreError::invalid("webp_vp8l encoder: video frames only"));
        };
        let threads = match self.option_threads {
            0 => self.context_threads,
            n => n,
        };
        let opts = EncodeOptions::default()
            .with_method(self.effort)
            .with_threads(threads);
        // The frame's plane is read in place.
        let bpp = if self.pix == PixelFormat::Rgb24 { 3 } else { 4 };
        let [plane] = v.image_planes() else {
            return Err(CoreError::invalid(format!(
                "webp_vp8l encoder: a {:?} frame has one plane, not {}",
                self.pix,
                v.image_planes().len()
            )));
        };
        // A frame with a layer record — or any frame once the stream
        // is layered — is a rectangle of the canvas; else it is the
        // canvas, coded as a still.
        let record = match crate::layer::LayerRecord::of_frame(v)? {
            Some(record) => Some(record),
            None => self.layers.as_ref().map(|w| w.full_canvas_record()),
        };
        let (bytes, keyframe) = match record {
            Some(record) => self.encode_layer(&record, plane, bpp, &opts)?,
            None => (
                crate::api::encode_packed(
                    self.width,
                    self.height,
                    &plane.data,
                    plane.stride,
                    bpp,
                    &self.metadata,
                    &opts,
                )?,
                true,
            ),
        };
        self.frames_sent += 1;
        let mut pkt = Packet::new(0, TimeBase::new(1, 1000), bytes);
        pkt.pts = v.pts;
        pkt.dts = v.pts;
        pkt.flags.keyframe = keyframe;
        self.pending_out.push_back(pkt);
        Ok(())
    }

    fn set_execution_context(&mut self, ctx: &oxideav_core::ExecutionContext) {
        self.context_threads = ctx.threads.max(1);
    }

    fn receive_packet(&mut self) -> oxideav_core::Result<Packet> {
        if let Some(p) = self.pending_out.pop_front() {
            return Ok(p);
        }
        if self.eof {
            Err(CoreError::Eof)
        } else {
            Err(CoreError::NeedMore)
        }
    }

    fn flush(&mut self) -> oxideav_core::Result<()> {
        self.eof = true;
        Ok(())
    }
}

/// One-shot lossless encode of a [`VideoFrame`] (`Rgba` / `Rgb24`) to a
/// `.webp` with `metadata` embedded.
#[doc(hidden)]
pub fn encode_vp8l_frame(
    frame: &VideoFrame,
    width: u32,
    height: u32,
    pix: PixelFormat,
    metadata: &crate::WebpMetadata<'_>,
) -> oxideav_core::Result<Vec<u8>> {
    let img =
        WebpImage::from_video_frame_parts(frame, width, height, pix)?.with_metadata(Metadata {
            icc: metadata.icc.map(<[u8]>::to_vec),
            exif: metadata.exif.map(<[u8]>::to_vec),
            xmp: metadata.xmp.map(<[u8]>::to_vec),
            gamma: None,
        });
    Ok(crate::encode(
        &img,
        &EncodeOptions::default().with_threads(1),
    )?)
}

// ───────────────────────── Registration ──────────────────────────────────

/// Register the WebP codecs into a [`CodecRegistry`]: the `"webp"`
/// decoder (claiming the `WEBP` FourCC), the `"webp_vp8l"` lossless
/// encoder + decoder, and the `"webp_vp8"` lossy encoder + decoder.
pub fn register_codecs(reg: &mut CodecRegistry) {
    let caps = CodecCapabilities::video("webp_sw")
        .with_intra_only(true)
        .with_lossless(true)
        .with_max_size(crate::MAX_DIMENSION, crate::MAX_DIMENSION)
        .with_pixel_formats(vec![
            PixelFormat::Rgba,
            PixelFormat::Yuv420P,
            PixelFormat::Yuva420P,
        ]);
    reg.register(
        CodecInfo::new(CodecId::new(CODEC_ID_STR))
            .capabilities(caps)
            .decoder(make_decoder)
            .decoder_options::<WebpDecoderOptions>()
            .tag(CodecTag::fourcc(b"WEBP")),
    );

    let vp8l_caps = CodecCapabilities::video("webp_vp8l_sw")
        .with_intra_only(true)
        .with_lossless(true)
        .with_max_size(crate::MAX_DIMENSION, crate::MAX_DIMENSION)
        .with_pixel_formats(vec![PixelFormat::Rgba, PixelFormat::Rgb24])
        .with_embedded_blob_kind(crate::layer::LayerRecord::blob_kind());
    reg.register(
        CodecInfo::new(CodecId::new(CODEC_ID_VP8L))
            .capabilities(vp8l_caps)
            .decoder(make_decoder)
            .decoder_options::<WebpDecoderOptions>()
            .encoder(make_encoder_from_param_options)
            .encoder_options::<WebpVp8lEncoderOptions>(),
    );

    let vp8_caps = CodecCapabilities::video("webp_vp8_sw")
        .with_intra_only(true)
        .with_max_size(crate::MAX_DIMENSION - 1, crate::MAX_DIMENSION - 1)
        .with_pixel_formats(crate::encoder_vp8::INPUT_FORMATS.to_vec())
        .with_embedded_blob_kind(crate::layer::LayerRecord::blob_kind());
    reg.register(
        CodecInfo::new(CodecId::new(crate::CODEC_ID_VP8))
            .capabilities(vp8_caps)
            .decoder(make_decoder)
            .decoder_options::<WebpDecoderOptions>()
            .encoder(crate::encoder_vp8::make_encoder_from_param_options)
            .encoder_options::<crate::encoder_vp8::WebpVp8EncoderOptions>(),
    );
}

/// Register the WebP container — demuxer, muxer, content probe and the
/// `.webp` extension — so the framework can open and write WebP files
/// through the registry (see [`crate::container_registry`]).
pub fn register_containers(reg: &mut ContainerRegistry) {
    crate::container_registry::register(reg);
}

/// Unified registration: codecs + container hooks.
pub fn register(ctx: &mut RuntimeContext) {
    register_codecs(&mut ctx.codecs);
    register_containers(&mut ctx.containers);
}

#[cfg(test)]
mod tests {
    use super::*;
    use oxideav_core::TimeBase;

    const LOSSLESS_1X1: &[u8] = include_bytes!("../tests/data/lossless-1x1.webp");
    const LOSSY_1X1: &[u8] = include_bytes!("../tests/data/lossy-1x1.webp");
    const LOSSY_ALPHA: &[u8] = include_bytes!("../tests/data/lossy-with-alpha-128x128.webp");

    #[test]
    fn register_via_runtime_context_installs_decoder_factory() {
        let mut ctx = RuntimeContext::new();
        register(&mut ctx);
        let id = CodecId::new(CODEC_ID_STR);
        assert!(ctx.codecs.has_decoder(&id));
        assert!(!ctx.codecs.has_encoder(&id));
        assert!(ctx.codecs.has_encoder(&CodecId::new(CODEC_ID_VP8L)));
        assert!(ctx.codecs.has_encoder(&CodecId::new(crate::CODEC_ID_VP8)));
        assert_eq!(ctx.containers.container_for_extension("webp"), Some("webp"));
        assert_eq!(ctx.containers.container_for_extension("WEBP"), Some("webp"));
    }

    #[test]
    fn register_via_runtime_context_resolves_webp_fourcc_tag() {
        use oxideav_core::ProbeContext;
        let mut ctx = RuntimeContext::new();
        register(&mut ctx);
        let tag = CodecTag::fourcc(b"WEBP");
        let id = ctx
            .codecs
            .resolve_tag_ref(&ProbeContext::new(&tag))
            .expect("WEBP fourcc resolves to a registered codec");
        assert_eq!(id.as_str(), CODEC_ID_STR);
    }

    #[test]
    fn fleet_signature_register_codecs_takes_a_codec_registry() {
        let mut ctx = RuntimeContext::new();
        crate::register_codecs(&mut ctx.codecs);
        assert!(ctx.codecs.has_decoder(&CodecId::new(CODEC_ID_STR)));
        crate::register_containers(&mut ctx.containers);
        assert_eq!(ctx.containers.container_for_extension("webp"), Some("webp"));
    }

    #[test]
    fn end_to_end_lossless_decode_via_runtime_context() {
        let mut ctx = RuntimeContext::new();
        register(&mut ctx);
        let params = CodecParameters::video(CodecId::new(CODEC_ID_STR));
        let mut dec = ctx
            .codecs
            .first_decoder(&params)
            .expect("webp decoder factory");

        let pkt = Packet::new(0, TimeBase::new(1, 1000), LOSSLESS_1X1.to_vec());
        dec.send_packet(&pkt).expect("send_packet accepts file");
        let frame = dec.receive_frame().expect("receive_frame yields a frame");
        let Frame::Video(v) = frame else {
            panic!("expected Frame::Video")
        };
        assert_eq!(
            v.image_planes().len(),
            1,
            "RGBA is a single interleaved plane"
        );
        assert_eq!(v.planes[0].stride, 4);
        assert_eq!(v.planes[0].data, [0xB4, 0x3C, 0x5A, 0xFF]);
        assert_eq!(v.color_signal(), Some(ColorSignal::srgb()));
        assert!(matches!(dec.receive_frame(), Err(CoreError::NeedMore)));
    }

    #[test]
    fn vp8_lossy_packet_decodes_to_native_yuv420p() {
        let mut dec = WebpDecoder::new(CodecParameters::video(CodecId::new(CODEC_ID_STR)));
        let pkt = Packet::new(0, TimeBase::new(1, 1000), LOSSY_1X1.to_vec());
        dec.send_packet(&pkt).unwrap();
        let Frame::Video(v) = dec.receive_frame().expect("VP8 lossy decodes") else {
            panic!("expected Frame::Video")
        };
        assert_eq!(dec.params().pixel_format, Some(PixelFormat::Yuv420P));
        assert_eq!(v.image_planes().len(), 3);
        assert_eq!(v.planes[0].data, [101]);
        let sig = v.color_signal().expect("colour signal attached");
        assert_eq!(sig.range, oxideav_core::ColorRange::Limited);
        assert_eq!(sig.matrix.code_point(), 6);

        let mut dec = WebpDecoder::new(CodecParameters::video(CodecId::new(CODEC_ID_STR)));
        dec.send_packet(&Packet::new(
            0,
            TimeBase::new(1, 1000),
            LOSSY_ALPHA.to_vec(),
        ))
        .unwrap();
        let Frame::Video(v) = dec.receive_frame().unwrap() else {
            panic!()
        };
        assert_eq!(dec.params().pixel_format, Some(PixelFormat::Yuva420P));
        assert_eq!(v.image_planes().len(), 4);
    }

    #[test]
    fn decoder_params_carry_dims_and_pixel_format_after_first_frame() {
        let mut dec = WebpDecoder::new(CodecParameters::video(CodecId::new(CODEC_ID_STR)));
        assert_eq!(dec.params().pixel_format, Some(PixelFormat::Rgba));
        assert_eq!(dec.params().width, None);
        let pkt = Packet::new(0, TimeBase::new(1, 1000), LOSSLESS_1X1.to_vec());
        dec.send_packet(&pkt).unwrap();
        let _ = dec.receive_frame().expect("decodes");
        assert_eq!(dec.params().width, Some(1));
        assert_eq!(dec.params().height, Some(1));
        assert_eq!(dec.params().pixel_format, Some(PixelFormat::Rgba));
        assert_eq!(dec.params().codec_id.as_str(), CODEC_ID_STR);
        assert_eq!(dec.params().media_type, MediaType::Video);
    }

    #[test]
    fn double_send_packet_without_receive_is_rejected() {
        let mut dec = WebpDecoder::new(CodecParameters::video(CodecId::new(CODEC_ID_STR)));
        let pkt = Packet::new(0, TimeBase::new(1, 1000), LOSSLESS_1X1.to_vec());
        dec.send_packet(&pkt).unwrap();
        let err = dec.send_packet(&pkt).expect_err("second send must fail");
        assert!(err.to_string().contains("receive_frame"));
    }

    #[test]
    fn flush_then_receive_with_no_pending_returns_eof() {
        let mut dec = WebpDecoder::new(CodecParameters::video(CodecId::new(CODEC_ID_STR)));
        dec.flush().unwrap();
        assert!(matches!(dec.receive_frame(), Err(CoreError::Eof)));
    }

    #[test]
    fn decode_limits_surface_as_invalid_data() {
        let opts = DecodeOptions::default().with_max_width(Some(16));
        let mut dec =
            WebpDecoder::with_options(CodecParameters::video(CodecId::new(CODEC_ID_STR)), opts);
        dec.send_packet(&Packet::new(
            0,
            TimeBase::new(1, 1000),
            LOSSY_ALPHA.to_vec(),
        ))
        .unwrap();
        assert!(matches!(
            dec.receive_frame(),
            Err(CoreError::InvalidData(_))
        ));
    }

    #[test]
    fn decode_webp_to_frame_returns_native_video_frame() {
        let (frame, params) = decode_webp_to_frame(LOSSLESS_1X1, Some(123)).expect("decodes");
        assert_eq!(frame.pts, Some(123));
        assert_eq!(frame.planes[0].data, [0xB4, 0x3C, 0x5A, 0xFF]);
        assert_eq!(params.pixel_format, Some(PixelFormat::Rgba));
        assert_eq!((params.width, params.height), (Some(1), Some(1)));
    }

    #[test]
    fn error_conversion_maps_variants() {
        let u: CoreError = WebpError::unsupported("x").into();
        assert!(matches!(u, CoreError::Unsupported(_)));
        let i: CoreError = WebpError::invalid("x").into();
        assert!(matches!(i, CoreError::InvalidData(_)));
        let l: CoreError = WebpError::limit("x").into();
        assert!(matches!(l, CoreError::InvalidData(_)));
        assert!(matches!(CoreError::from(WebpError::Eof), CoreError::Eof));
    }

    #[test]
    fn image_video_frame_round_trip_keeps_planes_and_colour() {
        let img = crate::decode(LOSSY_ALPHA).unwrap();
        let fmt: PixelFormat = img.format.into();
        assert_eq!(fmt, PixelFormat::Yuva420P);
        let vf: VideoFrame = img.clone().into();
        assert_eq!(vf.image_planes().len(), 4);
        let mut params = CodecParameters::video(CodecId::new(CODEC_ID_STR));
        params.width = Some(img.width);
        params.height = Some(img.height);
        params.pixel_format = Some(fmt);
        let back = WebpImage::from_video_frame(&vf, &params).unwrap();
        assert_eq!(back.planes, img.planes);
        assert_eq!(back.color, img.color);
        let via_try: WebpImage = (&vf, &params).try_into().unwrap();
        assert_eq!(via_try, back);
        assert!(WebpImage::from_video_frame_parts(&vf, 1, 1, PixelFormat::Gray8).is_err());
        let mut bad = params.clone();
        bad.pixel_format = None;
        assert!(WebpImage::from_video_frame(&vf, &bad).is_err());
        bad.pixel_format = Some(PixelFormat::Gray8);
        assert!(WebpImage::from_video_frame(&vf, &bad).is_err());
    }

    // ───────────────────── VP8L encoder ─────────────────────

    fn rgba_frame(width: u32, height: u32, fill: impl Fn(u32, u32) -> [u8; 4]) -> Frame {
        let mut data = Vec::with_capacity((width * height * 4) as usize);
        for y in 0..height {
            for x in 0..width {
                data.extend_from_slice(&fill(x, y));
            }
        }
        Frame::Video(VideoFrame {
            pts: Some(0),
            planes: vec![VideoPlane {
                stride: (width * 4) as usize,
                data,
            }],
        })
    }

    fn vp8l_params(width: u32, height: u32, pix: PixelFormat) -> CodecParameters {
        let mut p = CodecParameters::video(CodecId::new(CODEC_ID_VP8L));
        p.width = Some(width);
        p.height = Some(height);
        p.pixel_format = Some(pix);
        p
    }

    #[test]
    fn vp8l_encoder_round_trips_rgba_through_registry() {
        let (w, h) = (4u32, 3u32);
        let frame = rgba_frame(w, h, |x, y| {
            [(x * 40) as u8, (y * 60) as u8, ((x + y) * 25) as u8, 0xff]
        });
        let mut ctx = RuntimeContext::new();
        register(&mut ctx);
        let mut enc = ctx
            .codecs
            .first_encoder(&vp8l_params(w, h, PixelFormat::Rgba))
            .expect("webp_vp8l encoder factory");
        enc.send_frame(&frame).expect("send_frame");
        let pkt = enc.receive_packet().expect("one packet out");

        let img = crate::decode_rgba8(&pkt.data).expect("decode our own webp");
        assert_eq!((img.width, img.height), (w, h));
        let Frame::Video(v) = &frame else {
            unreachable!()
        };
        assert_eq!(img.data, v.planes[0].data);
    }

    #[test]
    fn vp8l_encoder_streams_rgb24_as_opaque() {
        let (w, h) = (3u32, 2u32);
        let mut data = Vec::new();
        for y in 0..h {
            for x in 0..w {
                data.extend_from_slice(&[(x * 50) as u8, (y * 70) as u8, 0x33]);
            }
        }
        let frame = Frame::Video(VideoFrame {
            pts: Some(0),
            planes: vec![VideoPlane {
                stride: (w * 3) as usize,
                data: data.clone(),
            }],
        });
        let mut enc =
            make_encoder(&vp8l_params(w, h, PixelFormat::Rgb24)).expect("make_encoder rgb24");
        enc.send_frame(&frame).unwrap();
        let pkt = enc.receive_packet().unwrap();
        let c = crate::parse_container(&pkt.data).unwrap();
        assert!(
            c.first_chunk_with_fourcc(crate::container::fourcc::VP8X)
                .is_none()
        );
        assert_eq!(crate::decode_rgb8(&pkt.data).unwrap().data, data);
    }

    #[test]
    fn vp8l_encoder_with_metadata_promotes_to_vp8x() {
        let (w, h) = (2u32, 2u32);
        let frame = rgba_frame(w, h, |x, _| [(x * 100) as u8, 0x10, 0x20, 0x80]);
        let meta = WebpMetadataOwned {
            icc: Some(b"icc-profile".to_vec()),
            exif: Some(b"Exif\x00\x00II".to_vec()),
            xmp: None,
        };
        let mut enc = make_encoder_with_metadata(&vp8l_params(w, h, PixelFormat::Rgba), meta)
            .expect("make_encoder_with_metadata");
        enc.send_frame(&frame).unwrap();
        let pkt = enc.receive_packet().unwrap();

        let img = crate::decode(&pkt.data).unwrap();
        assert_eq!(img.metadata.icc.as_deref(), Some(&b"icc-profile"[..]));
        assert_eq!(img.metadata.exif.as_deref(), Some(&b"Exif\x00\x00II"[..]));
        assert_eq!(img.metadata.xmp, None);
        let Frame::Video(v) = &frame else {
            unreachable!()
        };
        assert_eq!(img.as_bytes().unwrap(), &v.planes[0].data[..]);
    }

    #[test]
    fn vp8l_encoder_receive_before_send_is_need_more() {
        let mut enc = make_encoder(&vp8l_params(1, 1, PixelFormat::Rgba)).unwrap();
        assert!(matches!(enc.receive_packet(), Err(CoreError::NeedMore)));
        enc.flush().unwrap();
        assert!(matches!(enc.receive_packet(), Err(CoreError::Eof)));
    }
}
