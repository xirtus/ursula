//! Sample-locked live streaming speech chunk & phoneme-span emitter (`xirtus/ursula#5` live upgrade).
//!
//! Strictly `std`-only (zero external crates, zero `crate::` dependencies) so it compiles
//! cleanly inside `ursula-engine` and standalone with:
//!
//! ```text
//! rustc --edition 2021 -O -D warnings --test crates/ursula-engine/src/stream_speak.rs -o /tmp/test_stream_speak
//! ```
//!
//! Key guarantees:
//! - Default 48 kHz / 240-sample hop (5 ms/frame) / 4-frame chunk = **960 samples (20.0 ms)**.
//! - **Zero-sample drift:** `sum(chunk.pcm.len()) == pcm.len()`, monotonic `seq`, `is_last` true
//!   strictly on the final chunk.
//! - **Boundary-accurate phoneme clipping:** spans crossing a chunk edge appear in every
//!   overlapping chunk with exact clipped `[start_sample, end_sample]` and `start_s`/`end_s`.
//! - **Bit-for-bit CSV compatibility:** [`sounds_csv_from_spans`] emits `sound,start_s,end_s\n`
//!   with `{:.3}` precision matching `speak.rs::format_sounds_csv`.
//! - **Real-time callback bridge:** [`StreamingRingBuffer`] provides a zero-allocation,
//!   SPSC-friendly circular `f32` ring with exact overrun/underrun accounting.

use std::time::Instant;

/// Default Ursula speech sample rate (Hz).
pub const DEFAULT_SAMPLE_RATE: u32 = 48_000;
/// Default Ursula vocoder/flow hop length in samples (`240 / 48_000 = 0.005 s` exact).
pub const DEFAULT_HOP_LENGTH: usize = 240;
/// Default streaming chunk size in frames (`4 * 240 = 960` samples = `20.0 ms`).
pub const DEFAULT_CHUNK_FRAMES: usize = 4;

/// A sample-locked phoneme span in exact lowercase ARPAbet.
#[derive(Clone, Debug, PartialEq)]
pub struct SoundSpan {
    /// Canonical lowercase ARPAbet symbol (e.g. `"sil"`, `"hh"`, `"eh"`, `"br"`).
    pub sound: String,
    /// Inclusive start sample index at `sample_rate` (48 kHz default).
    pub start_sample: usize,
    /// Exclusive end sample index at `sample_rate` (48 kHz default).
    pub end_sample: usize,
    /// Start timestamp in seconds (`start_sample / sample_rate`).
    pub start_s: f64,
    /// End timestamp in seconds (`end_sample / sample_rate`).
    pub end_s: f64,
}

impl SoundSpan {
    /// Construct a [`SoundSpan`] from sample bounds and sample rate.
    #[inline]
    pub fn from_samples(sound: String, start_sample: usize, end_sample: usize, sample_rate: u32) -> Self {
        let inv_sr = 1.0 / (sample_rate as f64);
        Self {
            sound,
            start_sample,
            end_sample,
            start_s: (start_sample as f64) * inv_sr,
            end_s: (end_sample as f64) * inv_sr,
        }
    }

    /// Span duration in samples.
    #[inline]
    pub fn sample_len(&self) -> usize {
        self.end_sample.saturating_sub(self.start_sample)
    }

    /// Span duration in seconds.
    #[inline]
    pub fn duration_s(&self) -> f64 {
        self.end_s - self.start_s
    }
}

/// One streamed audio chunk paired with its exact clipped phoneme spans.
#[derive(Clone, Debug, PartialEq)]
pub struct SpeechChunk {
    /// Zero-based monotonically increasing chunk sequence number.
    pub seq: usize,
    /// `true` strictly for the final chunk of the utterance.
    pub is_last: bool,
    /// Inclusive utterance-relative start sample index.
    pub start_sample: usize,
    /// Exclusive utterance-relative end sample index (`start_sample + pcm.len()`).
    pub end_sample: usize,
    /// Mono `f32` PCM samples for this chunk.
    pub pcm: Vec<f32>,
    /// Strictly sorted, contiguous phoneme spans clipped to `[start_sample, end_sample]`.
    pub spans: Vec<SoundSpan>,
}

/// Summary telemetry returned by [`StreamChunker::emit_chunks`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StreamStats {
    /// Total PCM samples emitted across all chunks (always equals input `pcm.len()`).
    pub total_samples: usize,
    /// Total chunks emitted.
    pub total_chunks: usize,
    /// Nominal samples per full chunk (`chunk_frames * hop_length`).
    pub chunk_samples: usize,
    /// Samples in the final chunk (`<= chunk_samples`).
    pub tail_samples: usize,
    /// Trailing samples covered by synthesized `"sil"` padding when `frame_spans` ended before `pcm.len()`.
    pub tail_padded_samples: usize,
    /// Total clipped [`SoundSpan`] records emitted across all chunks (includes boundary repeats).
    pub total_span_emissions: usize,
    /// Wall-clock nanoseconds spent inside `emit_chunks` (including caller callback execution).
    pub elapsed_ns: u64,
}

impl StreamStats {
    /// Mean emit duration per chunk in nanoseconds (`0.0` if no chunks were emitted).
    #[inline]
    pub fn avg_emit_ns_per_chunk(&self) -> f64 {
        if self.total_chunks == 0 {
            0.0
        } else {
            (self.elapsed_ns as f64) / (self.total_chunks as f64)
        }
    }

    /// Mean emit duration per chunk in microseconds (`0.0` if no chunks were emitted).
    #[inline]
    pub fn avg_emit_us_per_chunk(&self) -> f64 {
        self.avg_emit_ns_per_chunk() * 1e-3
    }
}

/// Normalize a phoneme symbol to exact lowercase ARPAbet (trimmed, trailing stress digits stripped).
fn normalize_arpabet(sym: &str) -> Result<String, String> {
    let cleaned = sym.trim().trim_end_matches(|c: char| c.is_ascii_digit());
    if cleaned.is_empty() {
        return Err(format!("empty phoneme label in frame_spans: {sym:?}"));
    }
    Ok(cleaned.to_ascii_lowercase())
}

/// Convert frame-aligned `(sound, start_frame, end_frame)` tuples to sample-locked
/// [`SoundSpan`]s using exact `xirtus/ursula#5` frame-to-sample semantics:
///
/// `start_sample = start_frame * hop_length`, `end_sample = end_frame * hop_length`,
/// `start_s = start_sample / sample_rate`, `end_s = end_sample / sample_rate`.
///
/// Validates:
/// - `sample_rate > 0` and `hop_length > 0`
/// - non-empty lowercase-normalizable ARPAbet labels
/// - `end_frame > start_frame`
/// - starts at frame `0` and has zero interior gaps or overlaps (`prev_end == start_frame`)
pub fn build_sound_spans_from_frames(
    frame_spans: &[(String, usize, usize)],
    sample_rate: u32,
    hop_length: usize,
) -> Result<Vec<SoundSpan>, String> {
    if sample_rate == 0 {
        return Err("sample_rate must be > 0".to_string());
    }
    if hop_length == 0 {
        return Err("hop_length must be > 0".to_string());
    }
    if frame_spans.is_empty() {
        return Ok(Vec::new());
    }

    let mut out = Vec::with_capacity(frame_spans.len());
    let mut expected_start = 0usize;
    let inv_sr = 1.0 / (sample_rate as f64);

    for (idx, (raw_sound, start_frame, end_frame)) in frame_spans.iter().enumerate() {
        let sound = normalize_arpabet(raw_sound)?;
        if *start_frame != expected_start {
            return Err(format!(
                "non-contiguous frame_spans at index {idx} ({sound}): expected start_frame {expected_start}, got {start_frame}"
            ));
        }
        if *end_frame <= *start_frame {
            return Err(format!(
                "invalid frame span at index {idx} ({sound}): end_frame {end_frame} <= start_frame {start_frame}"
            ));
        }
        let start_sample = start_frame
            .checked_mul(hop_length)
            .ok_or_else(|| format!("start_sample overflow at index {idx}"))?;
        let end_sample = end_frame
            .checked_mul(hop_length)
            .ok_or_else(|| format!("end_sample overflow at index {idx}"))?;

        out.push(SoundSpan {
            sound,
            start_sample,
            end_sample,
            start_s: (start_sample as f64) * inv_sr,
            end_s: (end_sample as f64) * inv_sr,
        });
        expected_start = *end_frame;
    }

    Ok(out)
}

/// Format exact zero-gap `xirtus/ursula#5` phoneme timing CSV:
/// header `sound,start_s,end_s\n`, rows `{lowercase_arpabet},{start:.3},{end:.3}\n`.
pub fn sounds_csv_from_spans(spans: &[SoundSpan]) -> String {
    let mut out = String::with_capacity(18 + spans.len() * 20);
    out.push_str("sound,start_s,end_s\n");
    for span in spans {
        out.push_str(&format!(
            "{},{:.3},{:.3}\n",
            span.sound, span.start_s, span.end_s
        ));
    }
    out
}

/// Sample-locked streaming chunker converting PCM + frame-aligned phoneme spans into
/// fixed-cadence [`SpeechChunk`] packets (default: 4 frames × 240 hop = 960 samples = 20.0 ms).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StreamChunker {
    pub sample_rate: u32,
    pub hop_length: usize,
    pub chunk_frames: usize,
}

impl Default for StreamChunker {
    fn default() -> Self {
        Self {
            sample_rate: DEFAULT_SAMPLE_RATE,
            hop_length: DEFAULT_HOP_LENGTH,
            chunk_frames: DEFAULT_CHUNK_FRAMES,
        }
    }
}

impl StreamChunker {
    /// Create a validated [`StreamChunker`].
    pub fn new(sample_rate: u32, hop_length: usize, chunk_frames: usize) -> Result<Self, String> {
        if sample_rate == 0 {
            return Err("sample_rate must be > 0".to_string());
        }
        if hop_length == 0 {
            return Err("hop_length must be > 0".to_string());
        }
        if chunk_frames == 0 {
            return Err("chunk_frames must be > 0".to_string());
        }
        let _ = chunk_frames
            .checked_mul(hop_length)
            .ok_or_else(|| "chunk_frames * hop_length overflow".to_string())?;
        Ok(Self {
            sample_rate,
            hop_length,
            chunk_frames,
        })
    }

    /// Samples per nominal chunk (`chunk_frames * hop_length`).
    #[inline]
    pub fn chunk_samples(&self) -> usize {
        self.chunk_frames * self.hop_length
    }

    /// Nominal chunk duration in milliseconds (`20.0` at defaults).
    #[inline]
    pub fn chunk_duration_ms(&self) -> f64 {
        (self.chunk_samples() as f64) * 1000.0 / (self.sample_rate as f64)
    }

    /// Emit sample-locked [`SpeechChunk`]s covering `pcm` completely with zero sample drift.
    ///
    /// - Uses `chunk_frames` passed here (allowing runtime cadence overrides while keeping
    ///   `self.sample_rate` and `self.hop_length`).
    /// - Clips `frame_spans` to `[0, pcm.len()]`; if `frame_spans` ends slightly before
    ///   `pcm.len()` (e.g. an odd sub-hop tail), extends trailing `"sil"` to `pcm.len()` and
    ///   records the count in [`StreamStats::tail_padded_samples`].
    /// - Strictly asserts zero sample drift (`sum(chunk.pcm.len()) == pcm.len()`), monotonic
    ///   `seq`, `is_last` true only on the final chunk, and sorted contiguous `spans` covering
    ///   every chunk's `[start_sample, end_sample]`.
    pub fn emit_chunks<F>(
        &self,
        pcm: &[f32],
        frame_spans: &[(String, usize, usize)],
        chunk_frames: usize,
        mut on_chunk: F,
    ) -> Result<StreamStats, String>
    where
        F: FnMut(SpeechChunk),
    {
        let t0 = Instant::now();
        if self.sample_rate == 0 {
            return Err("sample_rate must be > 0".to_string());
        }
        if self.hop_length == 0 {
            return Err("hop_length must be > 0".to_string());
        }
        if chunk_frames == 0 {
            return Err("chunk_frames must be > 0".to_string());
        }
        let chunk_samples = chunk_frames
            .checked_mul(self.hop_length)
            .ok_or_else(|| "chunk_frames * hop_length overflow".to_string())?;

        let mut spans = build_sound_spans_from_frames(frame_spans, self.sample_rate, self.hop_length)?;

        if pcm.is_empty() {
            return Ok(StreamStats {
                total_samples: 0,
                total_chunks: 0,
                chunk_samples,
                tail_samples: 0,
                tail_padded_samples: 0,
                total_span_emissions: 0,
                elapsed_ns: t0.elapsed().as_nanos() as u64,
            });
        }

        if spans.is_empty() {
            return Err("frame_spans must be non-empty when pcm is non-empty".to_string());
        }

        let total_samples = pcm.len();
        let inv_sr = 1.0 / (self.sample_rate as f64);

        // Clip spans cleanly to [0, total_samples].
        spans.retain(|s| s.start_sample < total_samples);
        if let Some(last) = spans.last_mut() {
            if last.end_sample > total_samples {
                last.end_sample = total_samples;
                last.end_s = (total_samples as f64) * inv_sr;
            }
        }

        // Cover any odd trailing samples after the final frame boundary with "sil".
        let mut tail_padded_samples = 0usize;
        let covered_end = spans.last().map(|s| s.end_sample).unwrap_or(0);
        if covered_end < total_samples {
            tail_padded_samples = total_samples - covered_end;
            if let Some(last) = spans.last_mut() {
                if last.sound == "sil" {
                    last.end_sample = total_samples;
                    last.end_s = (total_samples as f64) * inv_sr;
                } else {
                    spans.push(SoundSpan::from_samples(
                        "sil".to_string(),
                        covered_end,
                        total_samples,
                        self.sample_rate,
                    ));
                }
            }
        }

        let total_chunks = total_samples.div_ceil(chunk_samples);
        let mut cursor = 0usize;
        let mut emitted_samples = 0usize;
        let mut total_span_emissions = 0usize;
        let mut tail_samples = 0usize;

        for seq in 0..total_chunks {
            let start_sample = seq * chunk_samples;
            let end_sample = (start_sample + chunk_samples).min(total_samples);
            let is_last = seq + 1 == total_chunks;
            let chunk_pcm = pcm[start_sample..end_sample].to_vec();

            // Two-pointer sweep: O(total_chunks + spans.len()) total.
            while cursor < spans.len() && spans[cursor].end_sample <= start_sample {
                cursor += 1;
            }

            let mut chunk_spans = Vec::with_capacity(4);
            let mut idx = cursor;
            while idx < spans.len() && spans[idx].start_sample < end_sample {
                let s = &spans[idx];
                let clipped_start = s.start_sample.max(start_sample);
                let clipped_end = s.end_sample.min(end_sample);
                let start_s = if clipped_start == s.start_sample {
                    s.start_s
                } else {
                    (clipped_start as f64) * inv_sr
                };
                let end_s = if clipped_end == s.end_sample {
                    s.end_s
                } else {
                    (clipped_end as f64) * inv_sr
                };
                chunk_spans.push(SoundSpan {
                    sound: s.sound.clone(),
                    start_sample: clipped_start,
                    end_sample: clipped_end,
                    start_s,
                    end_s,
                });
                idx += 1;
            }

            // Strict zero-drift & span-contiguity invariants.
            assert_eq!(start_sample, emitted_samples, "chunk start drift at seq {seq}");
            assert_eq!(
                end_sample - start_sample,
                chunk_pcm.len(),
                "chunk length mismatch at seq {seq}"
            );
            assert!(!chunk_spans.is_empty(), "empty spans in non-empty chunk {seq}");
            assert_eq!(
                chunk_spans[0].start_sample, start_sample,
                "first span does not align with chunk start at seq {seq}"
            );
            assert_eq!(
                chunk_spans[chunk_spans.len() - 1].end_sample, end_sample,
                "last span does not align with chunk end at seq {seq}"
            );
            for pair in chunk_spans.windows(2) {
                assert_eq!(
                    pair[0].end_sample, pair[1].start_sample,
                    "span discontinuity inside chunk {seq}"
                );
            }

            emitted_samples += chunk_pcm.len();
            total_span_emissions += chunk_spans.len();
            if is_last {
                tail_samples = chunk_pcm.len();
            }

            on_chunk(SpeechChunk {
                seq,
                is_last,
                start_sample,
                end_sample,
                pcm: chunk_pcm,
                spans: chunk_spans,
            });
        }

        assert_eq!(
            emitted_samples, total_samples,
            "zero-sample drift violated: emitted {emitted_samples} != input {total_samples}"
        );

        Ok(StreamStats {
            total_samples: emitted_samples,
            total_chunks,
            chunk_samples,
            tail_samples,
            tail_padded_samples,
            total_span_emissions,
            elapsed_ns: t0.elapsed().as_nanos() as u64,
        })
    }
}

/// Lock-free-friendly, single-threaded SPSC-ready circular `f32` sample ring buffer
/// for real-time audio callbacks (Foreplay / SexOS / CoreAudio).
///
/// Uses monotonic `write_pos` / `read_pos` counters so wrapping logic mirrors a lock-free
/// SPSC ring cleanly with zero heap allocation on push or pop.
#[derive(Clone, Debug)]
pub struct StreamingRingBuffer {
    buf: Vec<f32>,
    capacity: usize,
    write_pos: usize,
    read_pos: usize,
    underrun_count: u64,
    underrun_samples: u64,
    overrun_count: u64,
    dropped_samples: u64,
}

impl StreamingRingBuffer {
    /// Allocate a fixed-capacity ring buffer (`capacity` must be `> 0`).
    pub fn new(capacity: usize) -> Result<Self, String> {
        if capacity == 0 {
            return Err("ring buffer capacity must be > 0".to_string());
        }
        Ok(Self {
            buf: vec![0.0; capacity],
            capacity,
            write_pos: 0,
            read_pos: 0,
            underrun_count: 0,
            underrun_samples: 0,
            overrun_count: 0,
            dropped_samples: 0,
        })
    }

    /// Convenience constructor sized for `duration_ms` at `sample_rate`.
    pub fn with_capacity_ms(sample_rate: u32, duration_ms: usize) -> Result<Self, String> {
        if sample_rate == 0 || duration_ms == 0 {
            return Err("sample_rate and duration_ms must be > 0".to_string());
        }
        let samples = ((sample_rate as usize) * duration_ms).div_ceil(1000);
        Self::new(samples)
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.write_pos.wrapping_sub(self.read_pos)
    }

    #[inline]
    pub fn available_read(&self) -> usize {
        self.len()
    }

    #[inline]
    pub fn available_write(&self) -> usize {
        self.capacity - self.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub fn is_full(&self) -> bool {
        self.len() == self.capacity
    }

    #[inline]
    pub fn underrun_count(&self) -> u64 {
        self.underrun_count
    }

    #[inline]
    pub fn underrun_samples(&self) -> u64 {
        self.underrun_samples
    }

    #[inline]
    pub fn overrun_count(&self) -> u64 {
        self.overrun_count
    }

    #[inline]
    pub fn dropped_samples(&self) -> u64 {
        self.dropped_samples
    }

    /// Discard all buffered samples without altering diagnostic counters.
    pub fn clear(&mut self) {
        self.write_pos = 0;
        self.read_pos = 0;
    }

    /// Reset underrun/overrun diagnostic counters to zero.
    pub fn reset_stats(&mut self) {
        self.underrun_count = 0;
        self.underrun_samples = 0;
        self.overrun_count = 0;
        self.dropped_samples = 0;
    }

    /// Push as many samples as fit into the ring buffer, returning the count written.
    /// Any excess samples increment `overrun_count` and `dropped_samples`.
    pub fn push_samples(&mut self, samples: &[f32]) -> usize {
        let free = self.available_write();
        let to_write = samples.len().min(free);
        if to_write < samples.len() {
            self.overrun_count += 1;
            self.dropped_samples += (samples.len() - to_write) as u64;
        }
        if to_write == 0 {
            return 0;
        }

        let start = self.write_pos % self.capacity;
        let first = to_write.min(self.capacity - start);
        self.buf[start..start + first].copy_from_slice(&samples[..first]);
        let second = to_write - first;
        if second > 0 {
            self.buf[..second].copy_from_slice(&samples[first..to_write]);
        }
        self.write_pos = self.write_pos.wrapping_add(to_write);
        to_write
    }

    /// Push a [`SpeechChunk`]'s PCM samples into the ring buffer.
    #[inline]
    pub fn push_chunk(&mut self, chunk: &SpeechChunk) -> usize {
        self.push_samples(&chunk.pcm)
    }

    /// Pop up to `out.len()` samples into `out`, returning the number of real samples read.
    /// If fewer than `out.len()` samples are available, zero-fills the remainder and records
    /// an underrun (`underrun_count += 1`, `underrun_samples += missing`).
    pub fn pop_samples(&mut self, out: &mut [f32]) -> usize {
        if out.is_empty() {
            return 0;
        }
        let avail = self.available_read();
        let to_read = out.len().min(avail);
        if to_read > 0 {
            let start = self.read_pos % self.capacity;
            let first = to_read.min(self.capacity - start);
            out[..first].copy_from_slice(&self.buf[start..start + first]);
            let second = to_read - first;
            if second > 0 {
                out[first..to_read].copy_from_slice(&self.buf[..second]);
            }
            self.read_pos = self.read_pos.wrapping_add(to_read);
        }
        if to_read < out.len() {
            out[to_read..].fill(0.0);
            self.underrun_count += 1;
            self.underrun_samples += (out.len() - to_read) as u64;
        }
        to_read
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_ramp_pcm(len: usize) -> Vec<f32> {
        (0..len).map(|i| i as f32 * 0.001).collect()
    }

    fn sample_frame_spans() -> Vec<(String, usize, usize)> {
        vec![
            ("sil".to_string(), 0, 2),
            ("HH".to_string(), 2, 6),   // crosses chunk 0/1 boundary (frame 4 = sample 960)
            ("EH1".to_string(), 6, 11), // crosses chunk 1/2 (frame 8) and ends inside chunk 2
            ("l".to_string(), 11, 14),
            ("ow".to_string(), 14, 19), // crosses chunk 3/4 (frame 16)
            ("br".to_string(), 19, 21),
            ("sil".to_string(), 21, 24),
        ]
    }

    #[test]
    fn test_20ms_chunking_defaults_and_zero_drift() {
        let chunker = StreamChunker::default();
        assert_eq!(chunker.sample_rate, 48_000);
        assert_eq!(chunker.hop_length, 240);
        assert_eq!(chunker.chunk_frames, 4);
        assert_eq!(chunker.chunk_samples(), 960);
        assert!((chunker.chunk_duration_ms() - 20.0).abs() < 1e-12);

        let frame_spans = sample_frame_spans();
        let total_frames = 24;
        let pcm = make_ramp_pcm(total_frames * 240); // 5760 samples = 6 exact 20 ms chunks
        let mut chunks = Vec::new();

        let stats = chunker
            .emit_chunks(&pcm, &frame_spans, 4, |c| chunks.push(c))
            .unwrap();

        assert_eq!(stats.total_samples, pcm.len());
        assert_eq!(stats.total_chunks, 6);
        assert_eq!(stats.chunk_samples, 960);
        assert_eq!(stats.tail_samples, 960);
        assert_eq!(stats.tail_padded_samples, 0);

        let mut reconstructed = Vec::with_capacity(pcm.len());
        for (i, c) in chunks.iter().enumerate() {
            assert_eq!(c.seq, i);
            assert_eq!(c.is_last, i == 5);
            assert_eq!(c.pcm.len(), 960);
            assert_eq!(c.start_sample, i * 960);
            assert_eq!(c.end_sample, (i + 1) * 960);
            reconstructed.extend_from_slice(&c.pcm);
        }
        assert_eq!(reconstructed, pcm);
    }

    #[test]
    fn test_zero_sample_drift_across_odd_tail_lengths() {
        let chunker = StreamChunker::default();
        let base_spans = vec![
            ("sil".to_string(), 0, 3),
            ("aa".to_string(), 3, 9),
            ("sil".to_string(), 9, 12),
        ];
        // Test exact, sub-hop, mid-frame, and multi-frame odd tails.
        let lengths = [
            1, 7, 239, 240, 241, 959, 960, 961, 1000, 2879, 2880, 2881, 3113,
        ];
        for &len in &lengths {
            let pcm = make_ramp_pcm(len);
            let mut emitted_pcm = Vec::with_capacity(len);
            let mut last_flags = Vec::new();
            let mut seqs = Vec::new();

            let stats = chunker
                .emit_chunks(&pcm, &base_spans, 4, |c| {
                    assert_eq!(c.spans.first().unwrap().start_sample, c.start_sample);
                    assert_eq!(c.spans.last().unwrap().end_sample, c.end_sample);
                    for pair in c.spans.windows(2) {
                        assert_eq!(pair[0].end_sample, pair[1].start_sample);
                    }
                    seqs.push(c.seq);
                    last_flags.push(c.is_last);
                    emitted_pcm.extend_from_slice(&c.pcm);
                })
                .unwrap();

            assert_eq!(emitted_pcm, pcm, "PCM mismatch for len={len}");
            assert_eq!(stats.total_samples, len);
            let expected_chunks = len.div_ceil(960);
            assert_eq!(stats.total_chunks, expected_chunks);
            assert_eq!(seqs, (0..expected_chunks).collect::<Vec<_>>());
            for (i, &flag) in last_flags.iter().enumerate() {
                assert_eq!(flag, i + 1 == expected_chunks);
            }
            if len > 12 * 240 {
                assert_eq!(stats.tail_padded_samples, len - 12 * 240);
            } else {
                assert_eq!(stats.tail_padded_samples, 0);
            }
        }

        // Empty PCM emits zero chunks cleanly.
        let mut called = 0usize;
        let stats = chunker.emit_chunks(&[], &[], 4, |_| called += 1).unwrap();
        assert_eq!(called, 0);
        assert_eq!(stats.total_chunks, 0);
        assert_eq!(stats.total_samples, 0);
    }

    #[test]
    fn test_boundary_crossing_phoneme_span_clipping() {
        let chunker = StreamChunker::default();
        let frame_spans = sample_frame_spans();
        let pcm = make_ramp_pcm(24 * 240);
        let mut chunks = Vec::new();
        chunker
            .emit_chunks(&pcm, &frame_spans, 4, |c| chunks.push(c))
            .unwrap();

        // Chunk 0: [0, 960) -> sil [0, 480), hh [480, 960)
        assert_eq!(chunks[0].spans.len(), 2);
        assert_eq!(chunks[0].spans[0].sound, "sil");
        assert_eq!((chunks[0].spans[0].start_sample, chunks[0].spans[0].end_sample), (0, 480));
        assert_eq!(chunks[0].spans[1].sound, "hh");
        assert_eq!((chunks[0].spans[1].start_sample, chunks[0].spans[1].end_sample), (480, 960));
        assert!((chunks[0].spans[1].start_s - 0.010).abs() < 1e-12);
        assert!((chunks[0].spans[1].end_s - 0.020).abs() < 1e-12);

        // Chunk 1: [960, 1920) -> hh [960, 1440), eh [1440, 1920) (lowercased + stress stripped)
        assert_eq!(chunks[1].spans.len(), 2);
        assert_eq!(chunks[1].spans[0].sound, "hh");
        assert_eq!((chunks[1].spans[0].start_sample, chunks[1].spans[0].end_sample), (960, 1440));
        assert_eq!(chunks[1].spans[1].sound, "eh");
        assert_eq!((chunks[1].spans[1].start_sample, chunks[1].spans[1].end_sample), (1440, 1920));

        // Chunk 2: [1920, 2880) -> eh [1920, 2640), l [2640, 2880)
        assert_eq!(chunks[2].spans.len(), 2);
        assert_eq!(chunks[2].spans[0].sound, "eh");
        assert_eq!((chunks[2].spans[0].start_sample, chunks[2].spans[0].end_sample), (1920, 2640));
        assert_eq!(chunks[2].spans[1].sound, "l");
        assert_eq!((chunks[2].spans[1].start_sample, chunks[2].spans[1].end_sample), (2640, 2880));

        // Chunk 3: [2880, 3840) -> l [2880, 3360), ow [3360, 3840)
        assert_eq!(chunks[3].spans.len(), 2);
        assert_eq!(chunks[3].spans[0].sound, "l");
        assert_eq!((chunks[3].spans[0].start_sample, chunks[3].spans[0].end_sample), (2880, 3360));
        assert_eq!(chunks[3].spans[1].sound, "ow");
        assert_eq!((chunks[3].spans[1].start_sample, chunks[3].spans[1].end_sample), (3360, 3840));
    }

    #[test]
    fn test_sounds_csv_exact_match_to_ursula_issue_5() {
        // Mirrors speak.rs::test_sounds_csv_zero_gap_format exactly.
        let frame_spans = vec![
            ("sil".to_string(), 0, 12),
            ("hh".to_string(), 12, 25),
            ("eh".to_string(), 25, 44),
            ("l".to_string(), 44, 57),
            ("ow".to_string(), 57, 80),
            ("br".to_string(), 80, 92),
            ("sil".to_string(), 92, 100),
        ];
        let spans = build_sound_spans_from_frames(&frame_spans, 48_000, 240).unwrap();
        let csv = sounds_csv_from_spans(&spans);

        // Reference string computed identically to speak.rs::format_sounds_csv (frame * 0.005).
        let mut expected = String::from("sound,start_s,end_s\n");
        for (sym, s, e) in &frame_spans {
            expected.push_str(&format!(
                "{sym},{:.3},{:.3}\n",
                (*s as f64) * 0.005,
                (*e as f64) * 0.005
            ));
        }
        assert_eq!(csv, expected);

        // Also assert exact bit-for-bit formatting across 10,000 consecutive 5 ms frames.
        for f in 0..10_000usize {
            let from_samples = format!("{:.3}", ((f * 240) as f64) / 48_000.0);
            let from_dt = format!("{:.3}", (f as f64) * 0.005);
            assert_eq!(from_samples, from_dt, "mismatch at frame {f}");
        }
    }

    #[test]
    fn test_validation_rejects_gaps_overlaps_and_bad_labels() {
        assert!(build_sound_spans_from_frames(&[("sil".into(), 1, 3)], 48_000, 240).is_err());
        assert!(build_sound_spans_from_frames(
            &[("sil".into(), 0, 2), ("aa".into(), 3, 5)],
            48_000,
            240
        )
        .is_err());
        assert!(build_sound_spans_from_frames(
            &[("sil".into(), 0, 3), ("aa".into(), 2, 5)],
            48_000,
            240
        )
        .is_err());
        assert!(build_sound_spans_from_frames(&[("sil".into(), 0, 0)], 48_000, 240).is_err());
        assert!(build_sound_spans_from_frames(&[("  ".into(), 0, 2)], 48_000, 240).is_err());
        assert!(build_sound_spans_from_frames(&[("sil".into(), 0, 2)], 0, 240).is_err());
        assert!(build_sound_spans_from_frames(&[("sil".into(), 0, 2)], 48_000, 0).is_err());

        let chunker = StreamChunker::default();
        assert!(chunker.emit_chunks(&[0.0; 10], &[], 4, |_| {}).is_err());
        assert!(chunker
            .emit_chunks(&[0.0; 10], &[("sil".into(), 0, 1)], 0, |_| {})
            .is_err());
    }

    #[test]
    fn test_ring_buffer_wraparound_overrun_and_underrun() {
        let mut ring = StreamingRingBuffer::new(1024).unwrap();
        assert!(ring.is_empty());
        assert_eq!(ring.available_write(), 1024);

        let chunker = StreamChunker::default();
        let pcm = make_ramp_pcm(960); // 20 ms
        let spans = vec![("sil".to_string(), 0, 4)];
        let mut c = None;
        chunker
            .emit_chunks(&pcm, &spans, 4, |chunk| c = Some(chunk))
            .unwrap();
        let chunk = c.unwrap();

        // Push 960 samples (leaves 64 free).
        assert_eq!(ring.push_chunk(&chunk), 960);
        assert_eq!(ring.len(), 960);
        assert_eq!(ring.available_write(), 64);

        // Pop 700 samples (leaves 260 starting at index 700).
        let mut out = vec![-1.0f32; 700];
        assert_eq!(ring.pop_samples(&mut out), 700);
        assert_eq!(out, &pcm[..700]);
        assert_eq!(ring.underrun_count(), 0);

        // Push another 960 -> only 764 fit, wraps cleanly across index 1024.
        assert_eq!(ring.push_chunk(&chunk), 764);
        assert_eq!(ring.overrun_count(), 1);
        assert_eq!(ring.dropped_samples(), 196);
        assert!(ring.is_full());

        // Drain 1024 samples: 260 tail of first chunk + 764 head of second chunk.
        let mut drained = vec![-1.0f32; 1024];
        assert_eq!(ring.pop_samples(&mut drained), 1024);
        assert_eq!(&drained[..260], &pcm[700..960]);
        assert_eq!(&drained[260..], &pcm[..764]);
        assert!(ring.is_empty());

        // Partial pop triggers underrun and zero-fills remainder.
        assert_eq!(ring.push_samples(&[1.0, 2.0, 3.0]), 3);
        let mut partial = vec![9.0f32; 8];
        assert_eq!(ring.pop_samples(&mut partial), 3);
        assert_eq!(partial, vec![1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        assert_eq!(ring.underrun_count(), 1);
        assert_eq!(ring.underrun_samples(), 5);

        // Empty pop triggers second underrun.
        assert_eq!(ring.pop_samples(&mut partial), 0);
        assert_eq!(partial, vec![0.0; 8]);
        assert_eq!(ring.underrun_count(), 2);
        assert_eq!(ring.underrun_samples(), 13);

        // Convenience constructor check.
        let ms_ring = StreamingRingBuffer::with_capacity_ms(48_000, 100).unwrap();
        assert_eq!(ms_ring.capacity(), 4_800);
    }

    #[test]
    fn test_emit_latency_under_5_us_per_chunk() {
        let chunker = StreamChunker::default();
        // 10 seconds @ 48 kHz = 2,000 frames = 500 chunks of 20 ms (960 samples).
        let n_frames = 2_000usize;
        let pcm = make_ramp_pcm(n_frames * 240);
        let palette = ["sil", "hh", "eh", "l", "ow", "t", "ay", "m", "br"];
        let mut frame_spans = Vec::new();
        let mut f = 0usize;
        let mut idx = 0usize;
        while f < n_frames {
            let dur = (3 + (idx * 5) % 9).min(n_frames - f);
            frame_spans.push((palette[idx % palette.len()].to_string(), f, f + dur));
            f += dur;
            idx += 1;
        }

        // Warm-up pass.
        let mut sink_samples = 0usize;
        let _ = chunker
            .emit_chunks(&pcm, &frame_spans, 4, |c| sink_samples += c.pcm.len())
            .unwrap();
        assert_eq!(sink_samples, pcm.len());

        // Best-of-5 timed passes to avoid scheduler jitter.
        let mut best_us = f64::INFINITY;
        for _ in 0..5 {
            let mut count = 0usize;
            let stats = chunker
                .emit_chunks(&pcm, &frame_spans, 4, |c| {
                    count += c.pcm.len() + c.spans.len();
                })
                .unwrap();
            assert!(count > pcm.len());
            best_us = best_us.min(stats.avg_emit_us_per_chunk());
        }

        println!(
            "stream_speak emit latency: {best_us:.3} us/chunk ({} chunks, 10 s @ 48 kHz / 20 ms)",
            n_frames / 4
        );
        assert!(
            best_us < 5.0,
            "expected < 5.0 us/chunk, measured {best_us:.3} us/chunk"
        );
    }
}
