//! Pure-Rust Process-1 AVIF-to-PNG image transcoding.
//!
//! Sandboxed `MonelWebCore` auxiliary processes cannot reach macOS
//! `com.apple.coremedia.videodecoder` XPC services inside `heel` Seatbelt
//! (causing `ImageIO` to decode AVIF images to all-zero transparent pixels),
//! and older Linux distros ship buggy system `libavif` libraries. Decoding AVIF
//! in Process 1 via `avif-parse` + `waterkit-codec`'s pure-Rust `rav1d` AV1
//! decoder and re-encoding as fast PNG keeps the sandbox strictly sealed and
//! delivers identical, reliable AVIF rendering on macOS, Linux, and Windows.

use std::io::Cursor;
use std::time::Duration;

use monel_gpu_process::streaming::convert_decoded_frame_to_bgra;
use url::Url;
use waterkit_codec::{
    CodecType, DecodePacket, DecodedFrame, DecodedPixelLayout, Decoder, DecoderConfig,
};
use waterkit_video::VideoColorInfo;

/// Maximum encoded AVIF response body size accepted for Process-1 transcoding (16 MiB).
pub const MAX_AVIF_TRANSCODE_BYTES: usize = 16 * 1024 * 1024;

/// Maximum decoded image dimension accepted for AVIF transcoding.
const MAX_AVIF_DIMENSION: u32 = 8192;

/// Returns `true` if a response should be buffered and checked for AVIF transcoding.
pub fn should_attempt_avif_transcode(status: u16, mime_type: &str, url: &Url) -> bool {
    if status != 200 {
        return false;
    }
    if mime_type.eq_ignore_ascii_case("image/avif") {
        return true;
    }
    std::path::Path::new(url.path())
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("avif"))
        && (mime_type.starts_with("image/") || mime_type == "application/octet-stream")
}

/// Checks whether `bytes` begins with an ISO BMFF `ftyp` box declaring an AVIF brand.
pub fn looks_like_avif(bytes: &[u8]) -> bool {
    if bytes.len() < 16 {
        return false;
    }
    let box_size = u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
    if box_size < 16 || box_size > bytes.len() || &bytes[4..8] != b"ftyp" {
        return false;
    }
    let major = &bytes[8..12];
    if major == b"avif" || major == b"avis" {
        return true;
    }
    bytes[16..box_size]
        .as_chunks::<4>()
        .0
        .iter()
        .any(|brand| brand == b"avif" || brand == b"avis")
}

/// Decodes an AVIF image in pure safe Rust and encodes it as a fast RGBA8 PNG.
///
/// # Errors
///
/// Returns a concise ASCII diagnostic if parsing, AV1 decoding, or PNG encoding fails.
pub fn transcode_avif_to_png(avif_bytes: &[u8]) -> Result<Vec<u8>, String> {
    if avif_bytes.is_empty() || avif_bytes.len() > MAX_AVIF_TRANSCODE_BYTES {
        return Err("AVIF payload empty or exceeds transcode limit".to_owned());
    }
    if !looks_like_avif(avif_bytes) {
        return Err("payload does not start with an AVIF ftyp header".to_owned());
    }

    let mut cursor = Cursor::new(avif_bytes);
    let avif =
        avif_parse::read_avif(&mut cursor).map_err(|err| format!("avif-parse failed: {err:?}"))?;

    let (hint_w, hint_h) = avif.primary_item_metadata().map_or((64, 64), |meta| {
        (meta.max_frame_width.get(), meta.max_frame_height.get())
    });
    if hint_w == 0 || hint_h == 0 || hint_w > MAX_AVIF_DIMENSION || hint_h > MAX_AVIF_DIMENSION {
        return Err(format!("AVIF dimensions out of bounds: {hint_w}x{hint_h}"));
    }

    let primary_frame = decode_single_av1_frame(&avif.primary_item, hint_w, hint_h)?;
    let width = primary_frame.width();
    let height = primary_frame.height();
    if width == 0 || height == 0 || width > MAX_AVIF_DIMENSION || height > MAX_AVIF_DIMENSION {
        return Err(format!(
            "decoded AVIF dimensions out of bounds: {width}x{height}"
        ));
    }

    let bgra = convert_decoded_frame_to_bgra(&primary_frame, VideoColorInfo::default());
    let pixel_count = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| "AVIF pixel count overflow".to_owned())?;
    if bgra.bgra.len() < pixel_count.saturating_mul(4) {
        return Err("converted BGRA frame shorter than expected dimensions".to_owned());
    }

    let mut rgba = vec![0_u8; pixel_count * 4];
    for (src, dst) in bgra
        .bgra
        .as_chunks::<4>()
        .0
        .iter()
        .take(pixel_count)
        .zip(rgba.as_chunks_mut::<4>().0.iter_mut())
    {
        dst[0] = src[2];
        dst[1] = src[1];
        dst[2] = src[0];
        dst[3] = 255;
    }

    if let Some(alpha_item) = avif.alpha_item.as_deref()
        && let Ok(alpha_frame) = decode_single_av1_frame(alpha_item, width, height)
        && alpha_frame.width() == width
        && alpha_frame.height() == height
    {
        apply_alpha_plane(&alpha_frame, &mut rgba, avif.premultiplied_alpha);
    }

    encode_rgba_png(&rgba, width, height)
}

fn decode_single_av1_frame(
    obu_bytes: &[u8],
    hint_width: u32,
    hint_height: u32,
) -> Result<DecodedFrame, String> {
    let config = DecoderConfig::new(CodecType::Av1, hint_width.max(16), hint_height.max(16));
    let mut decoder =
        Decoder::open(config).map_err(|err| format!("AV1 decoder open failed: {err}"))?;

    if let Some(item) = decoder
        .decode(DecodePacket::new(obu_bytes, Duration::ZERO))
        .next()
    {
        return item.map_err(|err| format!("AV1 decode failed: {err}"));
    }
    if let Some(item) = decoder.drain().next() {
        return item.map_err(|err| format!("AV1 drain failed: {err}"));
    }
    Err("AV1 decoder produced no output frame".to_owned())
}

fn apply_alpha_plane(alpha_frame: &DecodedFrame, rgba: &mut [u8], premultiplied: bool) {
    let width = alpha_frame.width();
    let height = alpha_frame.height();
    let layout = alpha_frame.pixel_layout();
    let packed_len = layout.packed_len(width, height);
    let mut buf = vec![0_u8; packed_len];
    let _ = alpha_frame.copy_to_buffer(&mut buf);

    let pixel_count = (width as usize).saturating_mul(height as usize);
    for (idx, px) in rgba
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .take(pixel_count)
        .enumerate()
    {
        let a = match layout {
            DecodedPixelLayout::Nv12 => buf.get(idx).copied().unwrap_or(255),
            DecodedPixelLayout::P010 => {
                let off = idx.saturating_mul(2);
                if off + 1 < buf.len() {
                    let v16 = u16::from_le_bytes([buf[off], buf[off + 1]]);
                    (v16 >> 8) as u8
                } else {
                    255
                }
            }
        };
        px[3] = a;
        if premultiplied && a > 0 && a < 255 {
            let a_u16 = u16::from(a);
            px[0] = ((u16::from(px[0]) * 255) / a_u16).min(255) as u8;
            px[1] = ((u16::from(px[1]) * 255) / a_u16).min(255) as u8;
            px[2] = ((u16::from(px[2]) * 255) / a_u16).min(255) as u8;
        }
    }
}

fn encode_rgba_png(rgba: &[u8], width: u32, height: u32) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(rgba.len() / 2);
    {
        let mut encoder = png::Encoder::new(&mut out, width, height);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        encoder.set_compression(png::Compression::Fast);
        encoder.set_filter(png::Filter::NoFilter);
        let mut writer = encoder
            .write_header()
            .map_err(|err| format!("PNG header write failed: {err}"))?;
        writer
            .write_image_data(rgba)
            .map_err(|err| format!("PNG pixel write failed: {err}"))?;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn looks_like_avif_validates_ftyp_brands() {
        let mut header = vec![0_u8; 20];
        header[0..4].copy_from_slice(&20_u32.to_be_bytes());
        header[4..8].copy_from_slice(b"ftyp");
        header[8..12].copy_from_slice(b"avif");
        assert!(looks_like_avif(&header));

        header[8..12].copy_from_slice(b"mif1");
        header[16..20].copy_from_slice(b"avif");
        assert!(looks_like_avif(&header));

        header[16..20].copy_from_slice(b"heic");
        assert!(!looks_like_avif(&header));
        assert!(!looks_like_avif(b"\x89PNG\r\n\x1a\n"));
    }

    #[test]
    fn should_attempt_avif_transcode_matches_mime_and_extension() {
        let avif_url = Url::parse("https://i2.hdslb.com/bfs/archive/foo.jpg@672w_378h_1c.avif")
            .expect("valid url");
        let png_url = Url::parse("https://example.com/a.png").expect("valid url");
        assert!(should_attempt_avif_transcode(200, "image/avif", &png_url));
        assert!(should_attempt_avif_transcode(
            200,
            "application/octet-stream",
            &avif_url
        ));
        assert!(!should_attempt_avif_transcode(404, "image/avif", &avif_url));
        assert!(!should_attempt_avif_transcode(200, "image/png", &png_url));
    }
}
