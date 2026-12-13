//! Zero-dependency 16-bit PCM WAV writer (mono & stereo) for 48 kHz studio output.

use std::fs::{self, File};
use std::io::Write;
use std::path::Path;

#[inline]
fn f32_to_i16(s: f32) -> i16 {
    let clamped = if s.is_finite() {
        s.clamp(-1.0, 1.0)
    } else {
        0.0
    };
    (clamped * 32767.0).round().clamp(-32768.0, 32767.0) as i16
}

/// Write a 16-bit PCM mono WAV file.
pub fn write_wav_mono<P: AsRef<Path>>(
    path: P,
    samples: &[f32],
    sample_rate: u32,
) -> Result<(), String> {
    write_wav_interleaved(path, samples, 1, sample_rate)
}

/// Write a 16-bit PCM stereo WAV file from equal-length left and right channels.
pub fn write_wav_stereo<P: AsRef<Path>>(
    path: P,
    left: &[f32],
    right: &[f32],
    sample_rate: u32,
) -> Result<(), String> {
    let n = left.len().max(right.len());
    let mut interleaved = Vec::with_capacity(n * 2);
    for i in 0..n {
        interleaved.push(left.get(i).copied().unwrap_or(0.0));
        interleaved.push(right.get(i).copied().unwrap_or(0.0));
    }
    write_wav_interleaved(path, &interleaved, 2, sample_rate)
}

fn write_wav_interleaved<P: AsRef<Path>>(
    path: P,
    interleaved: &[f32],
    channels: u16,
    sample_rate: u32,
) -> Result<(), String> {
    let p = path.as_ref();
    if let Some(parent) = p.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create output dir {:?}: {}", parent, e))?;
        }
    }

    let bits_per_sample: u16 = 16;
    let block_align: u16 = channels * (bits_per_sample / 8);
    let byte_rate: u32 = sample_rate * (block_align as u32);
    let data_bytes: u32 = (interleaved.len() * 2) as u32;
    let riff_size: u32 = 36 + data_bytes;

    let mut buf = Vec::with_capacity(44 + data_bytes as usize);
    buf.extend_from_slice(b"RIFF");
    buf.extend_from_slice(&riff_size.to_le_bytes());
    buf.extend_from_slice(b"WAVE");
    buf.extend_from_slice(b"fmt ");
    buf.extend_from_slice(&16u32.to_le_bytes()); // PCM fmt chunk size
    buf.extend_from_slice(&1u16.to_le_bytes()); // PCM audio format = 1
    buf.extend_from_slice(&channels.to_le_bytes());
    buf.extend_from_slice(&sample_rate.to_le_bytes());
    buf.extend_from_slice(&byte_rate.to_le_bytes());
    buf.extend_from_slice(&block_align.to_le_bytes());
    buf.extend_from_slice(&bits_per_sample.to_le_bytes());
    buf.extend_from_slice(b"data");
    buf.extend_from_slice(&data_bytes.to_le_bytes());

    for &s in interleaved {
        buf.extend_from_slice(&f32_to_i16(s).to_le_bytes());
    }

    let mut file =
        File::create(p).map_err(|e| format!("failed to create WAV file {:?}: {}", p, e))?;
    file.write_all(&buf)
        .map_err(|e| format!("failed to write WAV file {:?}: {}", p, e))?;
    Ok(())
}
