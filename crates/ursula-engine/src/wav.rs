//! Zero-dependency WAV reader & writer (`pcm16`, `pcm24`, `f32`) for 48 kHz studio audio.

use std::fs::{self, File};
use std::io::Write;
use std::path::Path;

/// Supported WAV sample encoding formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WavFormat {
    Pcm16,
    Pcm24,
    Float32,
}

impl WavFormat {
    /// Parse a CLI format identifier (`pcm16`, `pcm24`, `f32`, and common aliases).
    pub fn from_str_name(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "pcm16" | "s16" | "16" | "pcm_s16le" => Ok(Self::Pcm16),
            "pcm24" | "s24" | "24" | "pcm_s24le" => Ok(Self::Pcm24),
            "f32" | "float32" | "ieee_f32" | "32" | "pcm_f32le" => Ok(Self::Float32),
            other => Err(format!(
                "unsupported WAV format {:?} (expected pcm16, pcm24, or f32)",
                other
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Pcm16 => "pcm16",
            Self::Pcm24 => "pcm24",
            Self::Float32 => "f32",
        }
    }

    pub fn bits_per_sample(self) -> u16 {
        match self {
            Self::Pcm16 => 16,
            Self::Pcm24 => 24,
            Self::Float32 => 32,
        }
    }

    pub fn bytes_per_sample(self) -> usize {
        (self.bits_per_sample() / 8) as usize
    }

    pub fn audio_format_tag(self) -> u16 {
        match self {
            Self::Pcm16 | Self::Pcm24 => 1,
            Self::Float32 => 3,
        }
    }
}

/// Decoded interleaved floating-point WAV audio.
#[derive(Debug, Clone, PartialEq)]
pub struct WavData {
    pub sample_rate: u32,
    pub channels: u16,
    pub format: WavFormat,
    /// Interleaved samples (`num_frames * channels`).
    pub samples: Vec<f32>,
}

impl WavData {
    pub fn num_frames(&self) -> usize {
        if self.channels == 0 {
            0
        } else {
            self.samples.len() / (self.channels as usize)
        }
    }

    pub fn duration_sec(&self) -> f64 {
        if self.sample_rate == 0 {
            0.0
        } else {
            self.num_frames() as f64 / self.sample_rate as f64
        }
    }

    /// Downmix interleaved audio to mono by averaging all channels.
    pub fn to_mono(&self) -> Vec<f32> {
        let ch = self.channels as usize;
        if ch <= 1 {
            return self.samples.clone();
        }
        let frames = self.samples.len() / ch;
        let inv_ch = 1.0 / (ch as f32);
        let mut mono = Vec::with_capacity(frames);
        for frame in self.samples.chunks_exact(ch) {
            let mut sum = 0.0f32;
            for &s in frame {
                sum += s;
            }
            mono.push(sum * inv_ch);
        }
        mono
    }
}

#[inline]
fn f32_to_i16(s: f32) -> i16 {
    let clamped = if s.is_finite() {
        s.clamp(-1.0, 1.0)
    } else {
        0.0
    };
    (clamped * 32767.0).round().clamp(-32768.0, 32767.0) as i16
}

#[inline]
fn f32_to_i24_le(s: f32) -> [u8; 3] {
    let clamped = if s.is_finite() {
        s.clamp(-1.0, 1.0)
    } else {
        0.0
    };
    let v = (clamped * 8_388_607.0)
        .round()
        .clamp(-8_388_608.0, 8_388_607.0) as i32;
    let b = v.to_le_bytes();
    [b[0], b[1], b[2]]
}

#[inline]
fn i24_le_to_f32(b: [u8; 3]) -> f32 {
    let raw = ((b[2] as i8 as i32) << 16) | ((b[1] as i32) << 8) | (b[0] as i32);
    raw as f32 / 8_388_608.0
}

#[inline]
fn read_u16_le(bytes: &[u8], off: usize) -> Option<u16> {
    let s = bytes.get(off..off.checked_add(2)?)?;
    Some(u16::from_le_bytes([s[0], s[1]]))
}

#[inline]
fn read_u32_le(bytes: &[u8], off: usize) -> Option<u32> {
    let s = bytes.get(off..off.checked_add(4)?)?;
    Some(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

/// Peak-safe loudness normalization in place (sanitizes non-finite samples to `0.0`).
/// Scales `samples` so peak reaches `target_dbfs` (clamped to `<= 0.0` dBFS) when peak > `1e-6`.
/// Returns the applied linear gain (`1.0` when skipped).
pub fn normalize_peak_safe(samples: &mut [f32], target_dbfs: f32) -> f32 {
    let mut peak = 0.0f32;
    for s in samples.iter_mut() {
        if !s.is_finite() {
            *s = 0.0;
        } else {
            let a = s.abs();
            if a > peak {
                peak = a;
            }
        }
    }
    if peak <= 1e-6 || !target_dbfs.is_finite() {
        return 1.0;
    }
    let clamped_db = target_dbfs.clamp(-60.0, 0.0);
    let target_lin = 10.0f32.powf(clamped_db / 20.0).min(1.0);
    let gain = target_lin / peak;
    for s in samples.iter_mut() {
        *s *= gain;
    }
    gain
}

/// Linked stereo peak-safe normalization in place, preserving L/R balance.
/// Returns the applied linear gain (`1.0` when skipped).
pub fn normalize_peak_safe_stereo(left: &mut [f32], right: &mut [f32], target_dbfs: f32) -> f32 {
    let mut peak = 0.0f32;
    for s in left.iter_mut().chain(right.iter_mut()) {
        if !s.is_finite() {
            *s = 0.0;
        } else {
            let a = s.abs();
            if a > peak {
                peak = a;
            }
        }
    }
    if peak <= 1e-6 || !target_dbfs.is_finite() {
        return 1.0;
    }
    let clamped_db = target_dbfs.clamp(-60.0, 0.0);
    let target_lin = 10.0f32.powf(clamped_db / 20.0).min(1.0);
    let gain = target_lin / peak;
    for s in left.iter_mut().chain(right.iter_mut()) {
        *s *= gain;
    }
    gain
}

/// Write a 16-bit PCM mono WAV file.
pub fn write_wav_mono<P: AsRef<Path>>(
    path: P,
    samples: &[f32],
    sample_rate: u32,
) -> Result<(), String> {
    write_wav_format(path, samples, 1, sample_rate, WavFormat::Pcm16)
}

/// Write a 16-bit PCM stereo WAV file from equal-length left and right channels.
pub fn write_wav_stereo<P: AsRef<Path>>(
    path: P,
    left: &[f32],
    right: &[f32],
    sample_rate: u32,
) -> Result<(), String> {
    write_wav_stereo_format(path, left, right, sample_rate, WavFormat::Pcm16)
}

/// Write a mono WAV file with the requested encoding (`pcm16`, `pcm24`, or `f32`).
pub fn write_wav_mono_format<P: AsRef<Path>>(
    path: P,
    samples: &[f32],
    sample_rate: u32,
    format: WavFormat,
) -> Result<(), String> {
    write_wav_format(path, samples, 1, sample_rate, format)
}

/// Write a stereo WAV file with the requested encoding (`pcm16`, `pcm24`, or `f32`).
pub fn write_wav_stereo_format<P: AsRef<Path>>(
    path: P,
    left: &[f32],
    right: &[f32],
    sample_rate: u32,
    format: WavFormat,
) -> Result<(), String> {
    let n = left.len().max(right.len());
    let mut interleaved = Vec::with_capacity(n.saturating_mul(2));
    for i in 0..n {
        interleaved.push(left.get(i).copied().unwrap_or(0.0));
        interleaved.push(right.get(i).copied().unwrap_or(0.0));
    }
    write_wav_format(path, &interleaved, 2, sample_rate, format)
}

/// Write an interleaved WAV file with the requested encoding (`pcm16`, `pcm24`, or `f32`).
pub fn write_wav_format<P: AsRef<Path>>(
    path: P,
    interleaved: &[f32],
    channels: u16,
    sample_rate: u32,
    format: WavFormat,
) -> Result<(), String> {
    if channels == 0 {
        return Err("cannot write WAV with 0 channels".to_string());
    }
    if sample_rate == 0 {
        return Err("cannot write WAV with sample_rate == 0".to_string());
    }
    if interleaved.len() % (channels as usize) != 0 {
        return Err(format!(
            "interleaved sample count {} is not divisible by channel count {}",
            interleaved.len(),
            channels
        ));
    }

    let p = path.as_ref();
    if let Some(parent) = p.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create output dir {:?}: {}", parent, e))?;
        }
    }

    let bits_per_sample = format.bits_per_sample();
    let bytes_per_sample = format.bytes_per_sample();
    let block_align = channels
        .checked_mul(bits_per_sample / 8)
        .ok_or_else(|| "WAV block_align overflow".to_string())?;
    let byte_rate = sample_rate
        .checked_mul(block_align as u32)
        .ok_or_else(|| "WAV byte_rate overflow".to_string())?;
    let data_bytes_usize = interleaved
        .len()
        .checked_mul(bytes_per_sample)
        .ok_or_else(|| "WAV data size overflow".to_string())?;
    let data_bytes = u32::try_from(data_bytes_usize)
        .map_err(|_| "WAV data chunk exceeds 4 GiB RIFF limit".to_string())?;
    let num_frames = u32::try_from(interleaved.len() / (channels as usize))
        .map_err(|_| "WAV frame count exceeds u32 limit".to_string())?;

    let include_fact = matches!(format, WavFormat::Float32);
    let pad_byte = (data_bytes & 1) as usize;
    let header_overhead = if include_fact { 48u32 } else { 36u32 };
    let riff_size = header_overhead
        .checked_add(data_bytes)
        .and_then(|v| v.checked_add(pad_byte as u32))
        .ok_or_else(|| "WAV RIFF size exceeds 4 GiB limit".to_string())?;

    let total_cap = (8usize)
        .saturating_add(riff_size as usize);
    let mut buf = Vec::with_capacity(total_cap);
    buf.extend_from_slice(b"RIFF");
    buf.extend_from_slice(&riff_size.to_le_bytes());
    buf.extend_from_slice(b"WAVE");
    buf.extend_from_slice(b"fmt ");
    buf.extend_from_slice(&16u32.to_le_bytes());
    buf.extend_from_slice(&format.audio_format_tag().to_le_bytes());
    buf.extend_from_slice(&channels.to_le_bytes());
    buf.extend_from_slice(&sample_rate.to_le_bytes());
    buf.extend_from_slice(&byte_rate.to_le_bytes());
    buf.extend_from_slice(&block_align.to_le_bytes());
    buf.extend_from_slice(&bits_per_sample.to_le_bytes());

    if include_fact {
        buf.extend_from_slice(b"fact");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&num_frames.to_le_bytes());
    }

    buf.extend_from_slice(b"data");
    buf.extend_from_slice(&data_bytes.to_le_bytes());

    match format {
        WavFormat::Pcm16 => {
            for &s in interleaved {
                buf.extend_from_slice(&f32_to_i16(s).to_le_bytes());
            }
        }
        WavFormat::Pcm24 => {
            for &s in interleaved {
                buf.extend_from_slice(&f32_to_i24_le(s));
            }
        }
        WavFormat::Float32 => {
            for &s in interleaved {
                let v = if s.is_finite() { s } else { 0.0 };
                buf.extend_from_slice(&v.to_le_bytes());
            }
        }
    }
    if pad_byte == 1 {
        buf.push(0);
    }

    let mut file =
        File::create(p).map_err(|e| format!("failed to create WAV file {:?}: {}", p, e))?;
    file.write_all(&buf)
        .map_err(|e| format!("failed to write WAV file {:?}: {}", p, e))?;
    Ok(())
}

// KSDATAFORMAT_SUBTYPE_PCM: {00000001-0000-0010-8000-00AA00389B71}
const SUBTYPE_PCM: [u8; 16] = [
    0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
];
// KSDATAFORMAT_SUBTYPE_IEEE_FLOAT: {00000003-0000-0010-8000-00AA00389B71}
const SUBTYPE_IEEE_FLOAT: [u8; 16] = [
    0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
];

struct FmtChunk {
    format: WavFormat,
    channels: u16,
    sample_rate: u32,
    block_align: u16,
}

fn parse_fmt_chunk(chunk: &[u8]) -> Result<FmtChunk, String> {
    if chunk.len() < 16 {
        return Err(format!("truncated WAV fmt chunk ({} bytes < 16)", chunk.len()));
    }
    let audio_format = read_u16_le(chunk, 0).ok_or_else(|| "missing audio_format".to_string())?;
    let channels = read_u16_le(chunk, 2).ok_or_else(|| "missing channels".to_string())?;
    let sample_rate = read_u32_le(chunk, 4).ok_or_else(|| "missing sample_rate".to_string())?;
    let block_align = read_u16_le(chunk, 12).ok_or_else(|| "missing block_align".to_string())?;
    let bits_per_sample =
        read_u16_le(chunk, 14).ok_or_else(|| "missing bits_per_sample".to_string())?;

    if channels == 0 {
        return Err("invalid WAV: channels == 0".to_string());
    }
    if sample_rate == 0 {
        return Err("invalid WAV: sample_rate == 0".to_string());
    }

    let format = match audio_format {
        1 => match bits_per_sample {
            16 => WavFormat::Pcm16,
            24 => WavFormat::Pcm24,
            other => {
                return Err(format!(
                    "unsupported PCM bits_per_sample {} (supported: 16, 24)",
                    other
                ));
            }
        },
        3 => match bits_per_sample {
            32 => WavFormat::Float32,
            other => {
                return Err(format!(
                    "unsupported IEEE float bits_per_sample {} (supported: 32)",
                    other
                ));
            }
        },
        0xFFFE => {
            if chunk.len() < 40 {
                return Err(format!(
                    "truncated WAVE_FORMAT_EXTENSIBLE fmt chunk ({} bytes < 40)",
                    chunk.len()
                ));
            }
            let cb_size = read_u16_le(chunk, 16).ok_or_else(|| "missing cbSize".to_string())?;
            if cb_size < 22 {
                return Err(format!(
                    "invalid WAVE_FORMAT_EXTENSIBLE cbSize {} (< 22)",
                    cb_size
                ));
            }
            let valid_bits = read_u16_le(chunk, 18)
                .ok_or_else(|| "missing wValidBitsPerSample".to_string())?;
            let subformat = chunk
                .get(24..40)
                .ok_or_else(|| "missing extensible SubFormat GUID".to_string())?;
            if subformat == SUBTYPE_PCM {
                match (bits_per_sample, valid_bits) {
                    (16, 0 | 16) => WavFormat::Pcm16,
                    (24, 0 | 24) => WavFormat::Pcm24,
                    _ => {
                        return Err(format!(
                            "unsupported extensible PCM bit depth {}/{}",
                            bits_per_sample, valid_bits
                        ));
                    }
                }
            } else if subformat == SUBTYPE_IEEE_FLOAT {
                match (bits_per_sample, valid_bits) {
                    (32, 0 | 32) => WavFormat::Float32,
                    _ => {
                        return Err(format!(
                            "unsupported extensible float bit depth {}/{}",
                            bits_per_sample, valid_bits
                        ));
                    }
                }
            } else {
                return Err("unsupported WAVE_FORMAT_EXTENSIBLE SubFormat GUID".to_string());
            }
        }
        other => {
            return Err(format!(
                "unsupported WAV audio format {} (supported: PCM=1, IEEE float=3, extensible=0xFFFE)",
                other
            ));
        }
    };

    let expected_align = channels
        .checked_mul(format.bits_per_sample() / 8)
        .ok_or_else(|| "WAV block_align overflow".to_string())?;
    if block_align != expected_align {
        return Err(format!(
            "invalid WAV block_align {} (expected {})",
            block_align, expected_align
        ));
    }

    Ok(FmtChunk {
        format,
        channels,
        sample_rate,
        block_align,
    })
}

/// Parse an untrusted RIFF/WAVE byte slice into interleaved `f32` samples.
/// Handles `pcm16`, `pcm24`, `f32`, and `WAVE_FORMAT_EXTENSIBLE`, skipping unknown chunks.
pub fn parse_wav(bytes: &[u8]) -> Result<WavData, String> {
    if bytes.len() < 12 {
        return Err(format!(
            "truncated WAV file: {} bytes (< 12-byte RIFF header)",
            bytes.len()
        ));
    }
    if &bytes[0..4] != b"RIFF" {
        return Err("invalid WAV header: missing RIFF magic".to_string());
    }
    if &bytes[8..12] != b"WAVE" {
        return Err("invalid WAV header: missing WAVE form type".to_string());
    }
    let riff_size = read_u32_le(bytes, 4).ok_or_else(|| "missing RIFF size".to_string())?;
    if riff_size < 4 {
        return Err(format!("invalid WAV RIFF size {} (< 4)", riff_size));
    }
    let riff_end = 8usize
        .checked_add(riff_size as usize)
        .ok_or_else(|| "WAV RIFF size overflow".to_string())?;
    if riff_end > bytes.len() {
        return Err(format!(
            "truncated WAV file: RIFF declares {} bytes, file has {}",
            riff_end,
            bytes.len()
        ));
    }

    let mut pos = 12usize;
    let mut fmt: Option<FmtChunk> = None;
    let mut data_slice: Option<&[u8]> = None;

    while pos < riff_end {
        let header_end = pos
            .checked_add(8)
            .ok_or_else(|| "WAV chunk header offset overflow".to_string())?;
        if header_end > riff_end {
            return Err(format!(
                "truncated WAV chunk header at offset {} (limit {})",
                pos, riff_end
            ));
        }
        let chunk_id = &bytes[pos..pos + 4];
        let chunk_size =
            read_u32_le(bytes, pos + 4).ok_or_else(|| "missing chunk size".to_string())? as usize;
        let payload_end = header_end
            .checked_add(chunk_size)
            .ok_or_else(|| "WAV chunk payload size overflow".to_string())?;
        if payload_end > riff_end {
            return Err(format!(
                "truncated WAV chunk {:?} at offset {} (needs {} bytes, limit {})",
                String::from_utf8_lossy(chunk_id),
                pos,
                chunk_size,
                riff_end - header_end
            ));
        }
        let payload = &bytes[header_end..payload_end];

        match chunk_id {
            b"fmt " => {
                if fmt.is_some() {
                    return Err("invalid WAV: duplicate fmt chunk".to_string());
                }
                fmt = Some(parse_fmt_chunk(payload)?);
            }
            b"data" => {
                if data_slice.is_some() {
                    return Err("invalid WAV: duplicate data chunk".to_string());
                }
                data_slice = Some(payload);
            }
            _ => {
                // Skip unknown metadata chunks (LIST, JUNK, fact, INFO, bext, PEAK, etc.).
            }
        }

        let pad = chunk_size & 1;
        let next = payload_end
            .checked_add(pad)
            .ok_or_else(|| "WAV chunk padding offset overflow".to_string())?;
        pos = if next > riff_end && payload_end == riff_end {
            riff_end
        } else if next > riff_end {
            return Err("truncated WAV chunk alignment pad byte".to_string());
        } else {
            next
        };
    }

    let fmt = fmt.ok_or_else(|| "invalid WAV: missing fmt chunk".to_string())?;
    let data = data_slice.ok_or_else(|| "invalid WAV: missing data chunk".to_string())?;
    let align = fmt.block_align as usize;
    if align == 0 || data.len() % align != 0 {
        return Err(format!(
            "truncated WAV data chunk: {} bytes is not a multiple of block_align {}",
            data.len(),
            align
        ));
    }

    let bps = fmt.format.bytes_per_sample();
    let total_samples = data.len() / bps;
    let mut samples = Vec::new();
    samples
        .try_reserve_exact(total_samples)
        .map_err(|e| format!("failed to allocate WAV sample buffer: {}", e))?;

    match fmt.format {
        WavFormat::Pcm16 => {
            for chunk in data.chunks_exact(2) {
                let raw = i16::from_le_bytes([chunk[0], chunk[1]]);
                samples.push(raw as f32 / 32768.0);
            }
        }
        WavFormat::Pcm24 => {
            for chunk in data.chunks_exact(3) {
                samples.push(i24_le_to_f32([chunk[0], chunk[1], chunk[2]]));
            }
        }
        WavFormat::Float32 => {
            for chunk in data.chunks_exact(4) {
                samples.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
        }
    }

    Ok(WavData {
        sample_rate: fmt.sample_rate,
        channels: fmt.channels,
        format: fmt.format,
        samples,
    })
}

/// Read a WAV file (`pcm16`, `pcm24`, or `f32`) preserving all interleaved channels.
pub fn read_wav_all<P: AsRef<Path>>(path: P) -> Result<WavData, String> {
    let p = path.as_ref();
    let bytes = fs::read(p).map_err(|e| format!("failed to read WAV file {:?}: {}", p, e))?;
    parse_wav(&bytes)
}

/// Read a WAV file (`pcm16`, `pcm24`, or `f32`) and downmix cleanly to mono.
pub fn read_wav_mono<P: AsRef<Path>>(path: P) -> Result<(u32, Vec<f32>), String> {
    let wav = read_wav_all(path)?;
    let sr = wav.sample_rate;
    let mono = wav.to_mono();
    Ok((sr, mono))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn tmp_path(label: &str) -> std::path::PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        std::env::temp_dir().join(format!(
            "ursula_wav_test_{}_{}_{}.wav",
            label,
            std::process::id(),
            nanos
        ))
    }

    fn build_chunk(id: &[u8; 4], payload: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(8 + payload.len() + (payload.len() & 1));
        out.extend_from_slice(id);
        out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        out.extend_from_slice(payload);
        if payload.len() & 1 == 1 {
            out.push(0);
        }
        out
    }

    fn build_riff(chunks: &[Vec<u8>]) -> Vec<u8> {
        let body_len: usize = 4 + chunks.iter().map(|c| c.len()).sum::<usize>();
        let mut out = Vec::with_capacity(8 + body_len);
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(body_len as u32).to_le_bytes());
        out.extend_from_slice(b"WAVE");
        for c in chunks {
            out.extend_from_slice(c);
        }
        out
    }

    #[test]
    fn test_format_names() {
        assert_eq!(WavFormat::from_str_name("pcm16"), Ok(WavFormat::Pcm16));
        assert_eq!(WavFormat::from_str_name("PCM_S24LE"), Ok(WavFormat::Pcm24));
        assert_eq!(WavFormat::from_str_name("f32"), Ok(WavFormat::Float32));
        assert_eq!(WavFormat::from_str_name("ieee_f32"), Ok(WavFormat::Float32));
        assert!(WavFormat::from_str_name("flac").is_err());
    }

    #[test]
    fn test_roundtrip_pcm16_pcm24_f32_mono_and_stereo() {
        let sr = 48_000u32;
        let mono_in = vec![0.0f32, 0.25, -0.5, 0.89, -0.95, 1.0, -1.0, f32::NAN, f32::INFINITY];
        let left_in = vec![0.1f32, -0.4, 0.7, -0.8];
        let right_in = vec![0.3f32, 0.2, -0.6]; // intentionally shorter to test zero-padding

        for (fmt, tol) in [
            (WavFormat::Pcm16, 1.0 / 32767.0 + 1e-6),
            (WavFormat::Pcm24, 1.0 / 8_388_607.0 + 1e-6),
            (WavFormat::Float32, 0.0),
        ] {
            let p_mono = tmp_path(&format!("mono_{}", fmt.as_str()));
            if fmt == WavFormat::Pcm16 {
                write_wav_mono(&p_mono, &mono_in, sr).unwrap();
            } else {
                write_wav_mono_format(&p_mono, &mono_in, sr, fmt).unwrap();
            }
            let (read_sr, read_mono) = read_wav_mono(&p_mono).unwrap();
            let raw = read_wav_all(&p_mono).unwrap();
            let _ = fs::remove_file(&p_mono);

            assert_eq!(read_sr, sr);
            assert_eq!(raw.channels, 1);
            assert_eq!(raw.format, fmt);
            assert_eq!(read_mono.len(), mono_in.len());
            for (i, (&exp, &got)) in mono_in.iter().zip(read_mono.iter()).enumerate() {
                let target = if exp.is_finite() { exp } else { 0.0 };
                assert!(
                    (got - target).abs() <= tol,
                    "fmt {:?} idx {}: exp={} got={} diff={}",
                    fmt,
                    i,
                    target,
                    got,
                    (got - target).abs()
                );
            }

            let p_st = tmp_path(&format!("stereo_{}", fmt.as_str()));
            if fmt == WavFormat::Pcm16 {
                write_wav_stereo(&p_st, &left_in, &right_in, sr).unwrap();
            } else {
                write_wav_stereo_format(&p_st, &left_in, &right_in, sr, fmt).unwrap();
            }
            let wav_st = read_wav_all(&p_st).unwrap();
            let _ = fs::remove_file(&p_st);
            assert_eq!(wav_st.channels, 2);
            assert_eq!(wav_st.num_frames(), 4);
            let down = wav_st.to_mono();
            assert_eq!(down.len(), 4);
            assert!((down[3] - (-0.4)).abs() <= tol);
        }

        // Verify Float32 preserves >1.0 headroom without clamping.
        let p_hot = tmp_path("hot_f32");
        let hot = vec![0.5f32, 1.45, -1.75];
        write_wav_mono_format(&p_hot, &hot, sr, WavFormat::Float32).unwrap();
        let (_, got_hot) = read_wav_mono(&p_hot).unwrap();
        let _ = fs::remove_file(&p_hot);
        assert_eq!(got_hot, hot);
    }

    #[test]
    fn test_pcm16_legacy_header_layout() {
        let p = tmp_path("legacy_hdr");
        write_wav_mono(&p, &[0.0, 0.5, -0.5], 48_000).unwrap();
        let bytes = fs::read(&p).unwrap();
        let _ = fs::remove_file(&p);
        assert_eq!(bytes.len(), 44 + 6);
        assert_eq!(&bytes[0..4], b"RIFF");
        assert_eq!(u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]), 42);
        assert_eq!(&bytes[8..16], b"WAVEfmt ");
        assert_eq!(u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]), 16);
        assert_eq!(u16::from_le_bytes([bytes[20], bytes[21]]), 1);
        assert_eq!(&bytes[36..40], b"data");
        assert_eq!(u32::from_le_bytes([bytes[40], bytes[41], bytes[42], bytes[43]]), 6);
    }

    #[test]
    fn test_normalize_peak_safe_mono_and_stereo() {
        let mut quiet = vec![0.1f32, -0.25, f32::NAN, 0.05];
        let g = normalize_peak_safe(&mut quiet, -1.0);
        let peak = quiet.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let exp_peak = 10.0f32.powf(-1.0 / 20.0);
        assert!((peak - exp_peak).abs() < 1e-5);
        assert!((g - exp_peak / 0.25).abs() < 1e-5);
        assert_eq!(quiet[2], 0.0);

        let mut silence = vec![0.0f32; 8];
        assert_eq!(normalize_peak_safe(&mut silence, -1.0), 1.0);

        let mut l = vec![0.5f32, -1.0];
        let mut r = vec![0.25f32, -0.5];
        let gs = normalize_peak_safe_stereo(&mut l, &mut r, -6.0);
        assert!((gs - 10.0f32.powf(-6.0 / 20.0)).abs() < 1e-5);
        assert!((l[0] / r[0] - 2.0).abs() < 1e-5);
    }

    #[test]
    fn test_parse_unknown_chunks_data_before_fmt_and_extensible() {
        let mut fmt_payload = Vec::new();
        fmt_payload.extend_from_slice(&1u16.to_le_bytes()); // PCM
        fmt_payload.extend_from_slice(&1u16.to_le_bytes()); // mono
        fmt_payload.extend_from_slice(&48_000u32.to_le_bytes());
        fmt_payload.extend_from_slice(&(48_000u32 * 3).to_le_bytes());
        fmt_payload.extend_from_slice(&3u16.to_le_bytes()); // block align
        fmt_payload.extend_from_slice(&24u16.to_le_bytes());

        let mut data_payload = Vec::new();
        data_payload.extend_from_slice(&f32_to_i24_le(0.5));
        data_payload.extend_from_slice(&f32_to_i24_le(-0.25));
        data_payload.extend_from_slice(&f32_to_i24_le(0.0));

        // Put JUNK (odd length), data BEFORE fmt, LIST, and fact
        let wav_bytes = build_riff(&[
            build_chunk(b"JUNK", b"odd"),
            build_chunk(b"data", &data_payload),
            build_chunk(b"LIST", b"INFOICRD"),
            build_chunk(b"fact", &3u32.to_le_bytes()),
            build_chunk(b"fmt ", &fmt_payload),
        ]);
        let parsed = parse_wav(&wav_bytes).unwrap();
        assert_eq!(parsed.sample_rate, 48_000);
        assert_eq!(parsed.format, WavFormat::Pcm24);
        assert_eq!(parsed.samples.len(), 3);
        assert!((parsed.samples[0] - 0.5).abs() < 1e-6);
        assert!((parsed.samples[1] + 0.25).abs() < 1e-6);

        // WAVE_FORMAT_EXTENSIBLE with IEEE float32
        let mut ext = Vec::new();
        ext.extend_from_slice(&0xFFFEu16.to_le_bytes());
        ext.extend_from_slice(&1u16.to_le_bytes());
        ext.extend_from_slice(&48_000u32.to_le_bytes());
        ext.extend_from_slice(&(48_000u32 * 4).to_le_bytes());
        ext.extend_from_slice(&4u16.to_le_bytes());
        ext.extend_from_slice(&32u16.to_le_bytes());
        ext.extend_from_slice(&22u16.to_le_bytes()); // cbSize
        ext.extend_from_slice(&32u16.to_le_bytes()); // valid bits
        ext.extend_from_slice(&0u32.to_le_bytes()); // channel mask
        ext.extend_from_slice(&SUBTYPE_IEEE_FLOAT);
        let fdata = 0.75f32.to_le_bytes();
        let ext_wav = build_riff(&[build_chunk(b"fmt ", &ext), build_chunk(b"data", &fdata)]);
        let parsed_ext = parse_wav(&ext_wav).unwrap();
        assert_eq!(parsed_ext.format, WavFormat::Float32);
        assert_eq!(parsed_ext.samples, vec![0.75]);
    }

    #[test]
    fn test_malformed_and_truncated_wav_rejected() {
        assert!(parse_wav(b"").is_err());
        assert!(parse_wav(b"RIFF").is_err());
        assert!(parse_wav(b"NOPE\x04\x00\x00\x00WAVE").is_err());
        assert!(parse_wav(b"RIFF\x04\x00\x00\x00AVI ").is_err());
        // RIFF declares more bytes than file contains
        assert!(parse_wav(b"RIFF\x40\x00\x00\x00WAVE").is_err());
        // Missing fmt / data
        assert!(parse_wav(&build_riff(&[])).is_err());
        assert!(parse_wav(&build_riff(&[build_chunk(b"data", &[0, 0])])).is_err());

        // Truncated fmt chunk
        assert!(parse_wav(&build_riff(&[build_chunk(b"fmt ", &[1, 0, 1, 0])])).is_err());

        // Valid fmt header helper
        let make_fmt = |tag: u16, ch: u16, sr: u32, align: u16, bps: u16| -> Vec<u8> {
            let mut f = Vec::new();
            f.extend_from_slice(&tag.to_le_bytes());
            f.extend_from_slice(&ch.to_le_bytes());
            f.extend_from_slice(&sr.to_le_bytes());
            f.extend_from_slice(&(sr.wrapping_mul(align as u32)).to_le_bytes());
            f.extend_from_slice(&align.to_le_bytes());
            f.extend_from_slice(&bps.to_le_bytes());
            build_chunk(b"fmt ", &f)
        };

        let ok_fmt = make_fmt(1, 1, 48_000, 2, 16);
        assert!(parse_wav(&build_riff(&[ok_fmt.clone()])).is_err()); // missing data
        assert!(parse_wav(&build_riff(&[ok_fmt.clone(), ok_fmt.clone()])).is_err()); // duplicate fmt
        // Misaligned data (3 bytes for 16-bit mono)
        assert!(parse_wav(&build_riff(&[ok_fmt.clone(), build_chunk(b"data", &[1, 2, 3])])).is_err());
        // Truncated data payload (header says 100 bytes, only 4 present)
        let mut bad = build_riff(&[ok_fmt, build_chunk(b"data", &[0, 0, 0, 0])]);
        let d_off = bad.len() - 8;
        bad[d_off..d_off + 4].copy_from_slice(&100u32.to_le_bytes());
        assert!(parse_wav(&bad).is_err());

        // Zero channels, zero sample rate, bad bit depth, bad format, bad block_align
        assert!(parse_wav(&build_riff(&[make_fmt(1, 0, 48_000, 0, 16), build_chunk(b"data", &[])])).is_err());
        assert!(parse_wav(&build_riff(&[make_fmt(1, 1, 0, 2, 16), build_chunk(b"data", &[])])).is_err());
        assert!(parse_wav(&build_riff(&[make_fmt(1, 1, 48_000, 1, 8), build_chunk(b"data", &[])])).is_err());
        assert!(parse_wav(&build_riff(&[make_fmt(7, 1, 48_000, 2, 16), build_chunk(b"data", &[])])).is_err());
        assert!(parse_wav(&build_riff(&[make_fmt(1, 1, 48_000, 4, 16), build_chunk(b"data", &[])])).is_err());
    }
}
