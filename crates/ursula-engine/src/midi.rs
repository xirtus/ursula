//! Pure-Rust zero-dependency Standard MIDI File (SMF Format 0 & Format 1)
//! binary parser, writer, monophonic top-voice melody extractor, and
//! Ursula singing-score bridge.
//!
//! Security & reliability invariants:
//! - Zero external crates; zero `unsafe` blocks.
//! - Zero `unwrap()` / `expect()` on untrusted input; every malformed,
//!   truncated, overflow, or unsupported binary returns a clean `Err(String)`.
//! - Strict bounds checking on chunk lengths, VLQ decoding (max 4 bytes /
//!   28-bit value), channel data bytes (`0..=127`), and tempo meta events.

use std::collections::{BTreeMap, VecDeque};
use std::fs;
use std::path::Path;

use crate::flow::{align_lyrics_and_midi_lang, ScorePhoneme};
use crate::g2p::{PH_BR, PH_SIL};
use crate::json::{to_string_pretty_sorted, Value as JsonValue};

/// Default Standard MIDI File tempo (500,000 µs per quarter note = 120.0 BPM).
pub const DEFAULT_US_PER_QUARTER: u32 = 500_000;
/// Default ticks per quarter note used by [`write_midi_bytes`].
pub const DEFAULT_TICKS_PER_QUARTER: u16 = 480;
/// Maximum legal 28-bit MIDI Variable-Length Quantity value.
const MAX_VLQ_VALUE: u32 = 0x0FFF_FFFF;
/// Maximum 24-bit Set Tempo value (`0xFF 0x51 0x03`).
const MAX_US_PER_QUARTER: u32 = 0x00FF_FFFF;
/// Onset clustering tolerance (seconds) for chord / simultaneous voice grouping.
const CHORD_ONSET_TOL_SEC: f64 = 0.015;
/// Minimum inter-note gap (seconds) emitted as an explicit silence rest.
const MIN_INTER_NOTE_REST_SEC: f64 = 0.05;
/// Minimum inter-note silence duration (seconds) before inserting a natural breath (`br`).
const BREATH_GAP_THRESHOLD_SEC: f64 = 0.30;
/// Natural phrase breath duration (seconds) carved from long inter-note gaps.
const NATURAL_BREATH_SEC: f32 = 0.14;

/// A single decoded or authored MIDI note event in absolute seconds.
#[derive(Clone, Debug, PartialEq)]
pub struct MidiNote {
    pub start_sec: f64,
    pub dur_sec: f64,
    pub midi: u8,
    pub velocity: u8,
    pub channel: u8,
    pub track: usize,
}

/// Decoded Standard MIDI File summary with flattened, tempo-resolved notes.
#[derive(Clone, Debug, PartialEq)]
pub struct MidiFileSummary {
    pub format: u16,
    pub ticks_per_quarter: u16,
    pub tempo_bpm: f64,
    pub track_count: usize,
    pub notes: Vec<MidiNote>,
    pub duration_sec: f64,
}

#[derive(Clone, Copy, Debug)]
struct TempoSegment {
    start_tick: u64,
    start_sec: f64,
    us_per_quarter: u32,
}

struct TempoMap {
    ticks_per_quarter: f64,
    segments: Vec<TempoSegment>,
}

impl TempoMap {
    fn from_events(ticks_per_quarter: u16, mut events: Vec<(u64, u32)>) -> Self {
        let tpq = ticks_per_quarter as f64;
        events.sort_by_key(|&(tick, _)| tick);

        let mut segments = vec![TempoSegment {
            start_tick: 0,
            start_sec: 0.0,
            us_per_quarter: DEFAULT_US_PER_QUARTER,
        }];

        for (tick, us_per_q) in events {
            if let Some(last) = segments.last_mut() {
                if tick == last.start_tick {
                    last.us_per_quarter = us_per_q;
                } else {
                    let dt_ticks = (tick - last.start_tick) as f64;
                    let dt_sec = dt_ticks * (last.us_per_quarter as f64) / (tpq * 1_000_000.0);
                    let next_sec = last.start_sec + dt_sec;
                    segments.push(TempoSegment {
                        start_tick: tick,
                        start_sec: next_sec,
                        us_per_quarter: us_per_q,
                    });
                }
            }
        }

        Self {
            ticks_per_quarter: tpq,
            segments,
        }
    }

    #[inline]
    fn initial_tempo_bpm(&self) -> f64 {
        let us = self
            .segments
            .first()
            .map(|s| s.us_per_quarter)
            .unwrap_or(DEFAULT_US_PER_QUARTER);
        60_000_000.0 / (us as f64)
    }

    #[inline]
    fn tick_to_sec(&self, tick: u64) -> f64 {
        let idx = self
            .segments
            .partition_point(|seg| seg.start_tick <= tick)
            .saturating_sub(1);
        let seg = self.segments[idx];
        let dt_ticks = (tick.saturating_sub(seg.start_tick)) as f64;
        seg.start_sec
            + dt_ticks * (seg.us_per_quarter as f64) / (self.ticks_per_quarter * 1_000_000.0)
    }
}

#[derive(Clone, Copy, Debug)]
enum RawTrackEvent {
    NoteOn {
        tick: u64,
        channel: u8,
        midi: u8,
        velocity: u8,
    },
    NoteOff {
        tick: u64,
        channel: u8,
        midi: u8,
    },
}

struct ParsedTrack {
    track_index: usize,
    end_tick: u64,
    events: Vec<RawTrackEvent>,
}

#[inline]
fn read_u8(data: &[u8], pos: &mut usize, ctx: &str) -> Result<u8, String> {
    let b = *data
        .get(*pos)
        .ok_or_else(|| format!("truncated MIDI stream while reading {ctx} at offset {}", *pos))?;
    *pos += 1;
    Ok(b)
}

#[inline]
fn read_u16_be(data: &[u8], pos: &mut usize, ctx: &str) -> Result<u16, String> {
    let end = pos
        .checked_add(2)
        .ok_or_else(|| format!("offset overflow while reading {ctx}"))?;
    let slice = data
        .get(*pos..end)
        .ok_or_else(|| format!("truncated MIDI stream while reading {ctx} at offset {}", *pos))?;
    *pos = end;
    Ok(u16::from_be_bytes([slice[0], slice[1]]))
}

#[inline]
fn read_u32_be(data: &[u8], pos: &mut usize, ctx: &str) -> Result<u32, String> {
    let end = pos
        .checked_add(4)
        .ok_or_else(|| format!("offset overflow while reading {ctx}"))?;
    let slice = data
        .get(*pos..end)
        .ok_or_else(|| format!("truncated MIDI stream while reading {ctx} at offset {}", *pos))?;
    *pos = end;
    Ok(u32::from_be_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

/// Decode a Standard MIDI Variable-Length Quantity (1..=4 bytes, max `0x0FFF_FFFF`).
fn read_vlq(data: &[u8], pos: &mut usize, ctx: &str) -> Result<u32, String> {
    let mut value: u32 = 0;
    for byte_idx in 0..4 {
        let b = read_u8(data, pos, ctx)?;
        value = (value << 7) | u32::from(b & 0x7F);
        if (b & 0x80) == 0 {
            return Ok(value);
        }
        if byte_idx == 3 {
            return Err(format!(
                "MIDI VLQ overflow (>4 bytes) while reading {ctx} at offset {}",
                *pos
            ));
        }
    }
    Err(format!("MIDI VLQ overflow while reading {ctx}"))
}

/// Encode a 28-bit integer as a Standard MIDI Variable-Length Quantity.
fn write_vlq(out: &mut Vec<u8>, value: u32) -> Result<(), String> {
    if value > MAX_VLQ_VALUE {
        return Err(format!(
            "MIDI VLQ value {} exceeds 28-bit maximum {}",
            value, MAX_VLQ_VALUE
        ));
    }
    let mut buf = [0u8; 4];
    let mut len = 1usize;
    buf[0] = (value & 0x7F) as u8;
    let mut v = value >> 7;
    while v > 0 {
        buf[len] = ((v & 0x7F) as u8) | 0x80;
        v >>= 7;
        len += 1;
    }
    for i in (0..len).rev() {
        out.push(buf[i]);
    }
    Ok(())
}

fn parse_track_chunk(
    track_data: &[u8],
    track_index: usize,
    tempo_events: &mut Vec<(u64, u32)>,
) -> Result<ParsedTrack, String> {
    let mut pos = 0usize;
    let mut abs_tick = 0u64;
    let mut running_status: Option<u8> = None;
    let mut events = Vec::new();

    while pos < track_data.len() {
        let delta = read_vlq(track_data, &mut pos, "event delta-time")?;
        abs_tick = abs_tick
            .checked_add(u64::from(delta))
            .ok_or_else(|| format!("MIDI tick overflow in track {track_index}"))?;

        let first = read_u8(track_data, &mut pos, "event status byte")?;
        match first {
            0xFF => {
                // Meta event clears running status per SMF specification.
                running_status = None;
                let meta_type = read_u8(track_data, &mut pos, "meta event type")?;
                let meta_len = read_vlq(track_data, &mut pos, "meta event length")? as usize;
                let meta_end = pos
                    .checked_add(meta_len)
                    .ok_or_else(|| "MIDI meta event length overflow".to_string())?;
                let payload = track_data.get(pos..meta_end).ok_or_else(|| {
                    format!(
                        "truncated MIDI meta event 0x{:02X} in track {} (need {} bytes, have {})",
                        meta_type,
                        track_index,
                        meta_len,
                        track_data.len().saturating_sub(pos)
                    )
                })?;
                pos = meta_end;

                match meta_type {
                    0x51 => {
                        if payload.len() != 3 {
                            return Err(format!(
                                "invalid MIDI Set Tempo meta length {} (expected 3)",
                                payload.len()
                            ));
                        }
                        let us_per_q = (u32::from(payload[0]) << 16)
                            | (u32::from(payload[1]) << 8)
                            | u32::from(payload[2]);
                        if us_per_q == 0 {
                            return Err(
                                "invalid MIDI Set Tempo meta event: 0 µs/quarter".to_string()
                            );
                        }
                        tempo_events.push((abs_tick, us_per_q));
                    }
                    0x2F => {
                        // End of Track meta event.
                        break;
                    }
                    _ => {}
                }
            }
            0xF0 | 0xF7 => {
                // SysEx event clears running status.
                running_status = None;
                let sysex_len = read_vlq(track_data, &mut pos, "SysEx length")? as usize;
                let sysex_end = pos
                    .checked_add(sysex_len)
                    .ok_or_else(|| "MIDI SysEx length overflow".to_string())?;
                if sysex_end > track_data.len() {
                    return Err(format!(
                        "truncated MIDI SysEx event in track {} (need {} bytes, have {})",
                        track_index,
                        sysex_len,
                        track_data.len().saturating_sub(pos)
                    ));
                }
                pos = sysex_end;
            }
            0xF1..=0xF6 | 0xF8..=0xFE => {
                return Err(format!(
                    "unexpected MIDI system status byte 0x{:02X} in track {}",
                    first, track_index
                ));
            }
            _ => {
                // Channel Voice event (explicit status 0x80..=0xEF or running status 0x00..=0x7F).
                let (status, d1) = if (first & 0x80) != 0 {
                    running_status = Some(first);
                    let b1 = read_u8(track_data, &mut pos, "channel event data1")?;
                    if (b1 & 0x80) != 0 {
                        return Err(format!(
                            "invalid MIDI data1 byte 0x{:02X} (MSB set) for status 0x{:02X}",
                            b1, first
                        ));
                    }
                    (first, b1)
                } else {
                    let st = running_status.ok_or_else(|| {
                        format!(
                            "MIDI data byte 0x{:02X} without prior running status in track {}",
                            first, track_index
                        )
                    })?;
                    (st, first)
                };

                let kind = status & 0xF0;
                let channel = status & 0x0F;
                match kind {
                    0xC0 | 0xD0 => {
                        // 1-data-byte events: Program Change, Channel Pressure.
                    }
                    0x80 | 0x90 | 0xA0 | 0xB0 | 0xE0 => {
                        let d2 = read_u8(track_data, &mut pos, "channel event data2")?;
                        if (d2 & 0x80) != 0 {
                            return Err(format!(
                                "invalid MIDI data2 byte 0x{:02X} (MSB set) for status 0x{:02X}",
                                d2, status
                            ));
                        }
                        if kind == 0x90 && d2 > 0 {
                            events.push(RawTrackEvent::NoteOn {
                                tick: abs_tick,
                                channel,
                                midi: d1,
                                velocity: d2,
                            });
                        } else if kind == 0x80 || (kind == 0x90 && d2 == 0) {
                            events.push(RawTrackEvent::NoteOff {
                                tick: abs_tick,
                                channel,
                                midi: d1,
                            });
                        }
                    }
                    _ => {
                        return Err(format!("unsupported MIDI channel status 0x{:02X}", status));
                    }
                }
            }
        }
    }

    Ok(ParsedTrack {
        track_index,
        end_tick: abs_tick,
        events,
    })
}

/// Parse a Standard MIDI File (SMF Format 0, 1, or 2) from an in-memory byte slice.
pub fn parse_midi_bytes(data: &[u8]) -> Result<MidiFileSummary, String> {
    if data.len() < 14 {
        return Err(format!(
            "MIDI buffer too short: {} bytes (minimum SMF header is 14 bytes)",
            data.len()
        ));
    }
    if &data[0..4] != b"MThd" {
        return Err(format!(
            "invalid MIDI header magic {:?} (expected b\"MThd\")",
            &data[0..4]
        ));
    }

    let mut pos = 4usize;
    let header_len = read_u32_be(data, &mut pos, "MThd length")? as usize;
    if header_len < 6 {
        return Err(format!(
            "invalid MThd header length {} (must be >= 6)",
            header_len
        ));
    }
    let header_end = pos
        .checked_add(header_len)
        .ok_or_else(|| "MThd header length overflow".to_string())?;
    if header_end > data.len() {
        return Err(format!(
            "truncated MThd header: declared {} bytes, buffer has {}",
            header_end,
            data.len()
        ));
    }

    let format = read_u16_be(data, &mut pos, "SMF format")?;
    if format > 2 {
        return Err(format!(
            "unsupported SMF format {} (expected 0, 1, or 2)",
            format
        ));
    }
    let declared_tracks = read_u16_be(data, &mut pos, "SMF track count")? as usize;
    if declared_tracks == 0 {
        return Err("invalid SMF header: track count is 0".to_string());
    }
    let division = read_u16_be(data, &mut pos, "SMF time division")?;
    if (division & 0x8000) != 0 {
        return Err(format!(
            "unsupported SMPTE MIDI time division 0x{:04X} (only musical ticks-per-quarter is supported)",
            division
        ));
    }
    if division == 0 {
        return Err("invalid SMF header: ticks_per_quarter must be non-zero".to_string());
    }

    // Advance past any extended MThd header bytes (> 6).
    pos = header_end;

    let mut parsed_tracks: Vec<ParsedTrack> = Vec::with_capacity(declared_tracks);
    let mut tempo_events: Vec<(u64, u32)> = Vec::new();

    while pos < data.len() {
        let tag_end = pos
            .checked_add(4)
            .ok_or_else(|| "MIDI chunk offset overflow".to_string())?;
        let tag = data
            .get(pos..tag_end)
            .ok_or_else(|| format!("truncated MIDI chunk header at offset {pos}"))?;
        pos = tag_end;

        let chunk_len = read_u32_be(data, &mut pos, "chunk length")? as usize;
        let chunk_end = pos
            .checked_add(chunk_len)
            .ok_or_else(|| "MIDI chunk length overflow".to_string())?;
        let chunk_payload = data.get(pos..chunk_end).ok_or_else(|| {
            format!(
                "truncated MIDI chunk {:?}: declared {} bytes, have {} remaining",
                tag,
                chunk_len,
                data.len().saturating_sub(pos)
            )
        })?;
        pos = chunk_end;

        if tag == b"MTrk" {
            let track_idx = parsed_tracks.len();
            let parsed = parse_track_chunk(chunk_payload, track_idx, &mut tempo_events)?;
            parsed_tracks.push(parsed);
        }
        // Unknown non-MTrk chunks are skipped cleanly per SMF 1.0 specification.
    }

    if parsed_tracks.len() < declared_tracks {
        return Err(format!(
            "truncated MIDI file: header declares {} tracks, found only {} MTrk chunks",
            declared_tracks,
            parsed_tracks.len()
        ));
    }

    let tempo_map = TempoMap::from_events(division, tempo_events);
    let mut notes: Vec<MidiNote> = Vec::new();
    let mut max_end_tick = 0u64;

    for track in &parsed_tracks {
        if track.end_tick > max_end_tick {
            max_end_tick = track.end_tick;
        }
        let mut active: BTreeMap<(u8, u8), VecDeque<(u64, u8)>> = BTreeMap::new();

        for &ev in &track.events {
            match ev {
                RawTrackEvent::NoteOn {
                    tick,
                    channel,
                    midi,
                    velocity,
                } => {
                    active
                        .entry((channel, midi))
                        .or_default()
                        .push_back((tick, velocity));
                }
                RawTrackEvent::NoteOff {
                    tick,
                    channel,
                    midi,
                } => {
                    if let Some(queue) = active.get_mut(&(channel, midi)) {
                        if let Some((start_tick, velocity)) = queue.pop_front() {
                            let start_sec = tempo_map.tick_to_sec(start_tick);
                            let end_sec = tempo_map.tick_to_sec(tick.max(start_tick));
                            notes.push(MidiNote {
                                start_sec,
                                dur_sec: (end_sec - start_sec).max(0.0),
                                midi,
                                velocity,
                                channel,
                                track: track.track_index,
                            });
                        }
                    }
                }
            }
        }

        // Close any dangling Note On events cleanly at track end.
        for ((channel, midi), queue) in active {
            for (start_tick, velocity) in queue {
                let end_tick = track.end_tick.max(start_tick);
                let start_sec = tempo_map.tick_to_sec(start_tick);
                let end_sec = tempo_map.tick_to_sec(end_tick);
                notes.push(MidiNote {
                    start_sec,
                    dur_sec: (end_sec - start_sec).max(0.0),
                    midi,
                    velocity,
                    channel,
                    track: track.track_index,
                });
            }
        }
    }

    notes.sort_by(|a, b| {
        a.start_sec
            .total_cmp(&b.start_sec)
            .then_with(|| a.midi.cmp(&b.midi))
            .then_with(|| a.track.cmp(&b.track))
            .then_with(|| a.channel.cmp(&b.channel))
    });

    let max_note_end = notes
        .iter()
        .map(|n| n.start_sec + n.dur_sec)
        .fold(0.0f64, f64::max);
    let track_end_sec = tempo_map.tick_to_sec(max_end_tick);
    let duration_sec = max_note_end.max(track_end_sec);

    Ok(MidiFileSummary {
        format,
        ticks_per_quarter: division,
        tempo_bpm: tempo_map.initial_tempo_bpm(),
        track_count: parsed_tracks.len(),
        notes,
        duration_sec,
    })
}

/// Read and parse a Standard MIDI File from disk.
pub fn parse_midi_file(path: &Path) -> Result<MidiFileSummary, String> {
    let data = fs::read(path)
        .map_err(|e| format!("failed to read MIDI file '{}': {}", path.display(), e))?;
    parse_midi_bytes(&data)
}

#[derive(Clone, Copy, Debug)]
struct EncodedEvent {
    tick: u64,
    priority: u8,
    seq: usize,
    status: u8,
    data1: u8,
    data2: u8,
}

/// Write a slice of [`MidiNote`]s to a valid SMF Format 0 binary (`ticks_per_quarter = 480`).
pub fn write_midi_bytes(notes: &[MidiNote], tempo_bpm: f64) -> Result<Vec<u8>, String> {
    if !tempo_bpm.is_finite() || tempo_bpm <= 0.0 {
        return Err(format!(
            "invalid MIDI tempo_bpm {} (must be finite and > 0)",
            tempo_bpm
        ));
    }
    let us_per_q_f64 = (60_000_000.0 / tempo_bpm).round();
    if !us_per_q_f64.is_finite()
        || us_per_q_f64 < 1.0
        || us_per_q_f64 > f64::from(MAX_US_PER_QUARTER)
    {
        return Err(format!(
            "tempo_bpm {} out of 24-bit MIDI Set Tempo range",
            tempo_bpm
        ));
    }
    let us_per_quarter = us_per_q_f64 as u32;
    let ticks_per_sec =
        f64::from(DEFAULT_TICKS_PER_QUARTER) * 1_000_000.0 / f64::from(us_per_quarter);

    let mut events: Vec<EncodedEvent> = Vec::with_capacity(notes.len().saturating_mul(2));
    for (idx, note) in notes.iter().enumerate() {
        if !note.start_sec.is_finite() || note.start_sec < 0.0 {
            return Err(format!(
                "invalid note[{}] start_sec {} (must be finite and >= 0)",
                idx, note.start_sec
            ));
        }
        if !note.dur_sec.is_finite() || note.dur_sec < 0.0 {
            return Err(format!(
                "invalid note[{}] dur_sec {} (must be finite and >= 0)",
                idx, note.dur_sec
            ));
        }
        if note.midi > 127 {
            return Err(format!(
                "invalid note[{}] MIDI pitch {} (must be 0..=127)",
                idx, note.midi
            ));
        }
        if note.velocity > 127 {
            return Err(format!(
                "invalid note[{}] velocity {} (must be 0..=127)",
                idx, note.velocity
            ));
        }
        if note.channel > 15 {
            return Err(format!(
                "invalid note[{}] channel {} (must be 0..=15)",
                idx, note.channel
            ));
        }

        let start_tick_f = (note.start_sec * ticks_per_sec).round();
        let end_tick_f = ((note.start_sec + note.dur_sec) * ticks_per_sec).round();
        if !start_tick_f.is_finite()
            || !end_tick_f.is_finite()
            || end_tick_f > (u64::MAX as f64)
        {
            return Err(format!("note[{}] timestamp overflows MIDI tick range", idx));
        }

        let start_tick = start_tick_f as u64;
        let end_tick = (end_tick_f as u64).max(start_tick);
        // Velocity 0 in 0x90 means Note Off in SMF, so clamp Note On velocity to >= 1.
        let vel = note.velocity.max(1);

        let (on_prio, off_prio) = if end_tick > start_tick {
            (1u8, 0u8)
        } else {
            // Zero-duration note: emit Note On before its own Note Off at the same tick.
            (1u8, 2u8)
        };

        events.push(EncodedEvent {
            tick: start_tick,
            priority: on_prio,
            seq: idx,
            status: 0x90 | note.channel,
            data1: note.midi,
            data2: vel,
        });
        events.push(EncodedEvent {
            tick: end_tick,
            priority: off_prio,
            seq: idx,
            status: 0x80 | note.channel,
            data1: note.midi,
            data2: 0,
        });
    }

    events.sort_by(|a, b| {
        a.tick
            .cmp(&b.tick)
            .then_with(|| a.priority.cmp(&b.priority))
            .then_with(|| a.data1.cmp(&b.data1))
            .then_with(|| a.seq.cmp(&b.seq))
    });

    let mut track = Vec::with_capacity(16 + events.len() * 5);

    // Delta 0: Set Tempo meta event (`0xFF 0x51 0x03 tt tt tt`).
    track.push(0x00);
    track.push(0xFF);
    track.push(0x51);
    track.push(0x03);
    track.push(((us_per_quarter >> 16) & 0xFF) as u8);
    track.push(((us_per_quarter >> 8) & 0xFF) as u8);
    track.push((us_per_quarter & 0xFF) as u8);

    let mut prev_tick = 0u64;
    for ev in events {
        let delta_u64 = ev.tick.saturating_sub(prev_tick);
        let delta = u32::try_from(delta_u64).map_err(|_| {
            format!(
                "MIDI delta-time {} exceeds 28-bit VLQ capacity",
                delta_u64
            )
        })?;
        write_vlq(&mut track, delta)?;
        track.push(ev.status);
        track.push(ev.data1);
        track.push(ev.data2);
        prev_tick = ev.tick;
    }

    // Delta 0: End of Track (`0xFF 0x2F 0x00`).
    track.push(0x00);
    track.push(0xFF);
    track.push(0x2F);
    track.push(0x00);

    let track_len = u32::try_from(track.len())
        .map_err(|_| "MIDI track chunk exceeds 32-bit SMF length limit".to_string())?;

    let mut out = Vec::with_capacity(14 + 8 + track.len());
    out.extend_from_slice(b"MThd");
    out.extend_from_slice(&6u32.to_be_bytes());
    out.extend_from_slice(&0u16.to_be_bytes()); // Format 0
    out.extend_from_slice(&1u16.to_be_bytes()); // 1 track
    out.extend_from_slice(&DEFAULT_TICKS_PER_QUARTER.to_be_bytes());

    out.extend_from_slice(b"MTrk");
    out.extend_from_slice(&track_len.to_be_bytes());
    out.extend_from_slice(&track);
    Ok(out)
}

/// Extract a clean monophonic top-pitch vocal melody from potentially polyphonic MIDI notes.
///
/// - On simultaneous chords (notes starting within `15 ms`), selects the highest-pitch voice
///   with its original timing and duration intact.
/// - Drops lower harmony notes completely buried inside an active higher melody note.
/// - Cleanly trims slight legato overlaps so output notes are strictly non-overlapping and
///   ordered by `start_sec`.
pub fn extract_monophonic_melody(notes: &[MidiNote]) -> Vec<MidiNote> {
    if notes.is_empty() {
        return Vec::new();
    }

    let mut sorted: Vec<MidiNote> = notes.to_vec();
    sorted.sort_by(|a, b| {
        a.start_sec
            .total_cmp(&b.start_sec)
            .then_with(|| b.midi.cmp(&a.midi))
            .then_with(|| b.dur_sec.total_cmp(&a.dur_sec))
            .then_with(|| a.track.cmp(&b.track))
    });

    // Step 1: Collapse simultaneous chord clusters to their highest-pitch note.
    let mut onset_winners: Vec<MidiNote> = Vec::with_capacity(sorted.len());
    let mut i = 0usize;
    while i < sorted.len() {
        let cluster_start = sorted[i].start_sec;
        let mut best = sorted[i].clone();
        i += 1;
        while i < sorted.len() && (sorted[i].start_sec - cluster_start) <= CHORD_ONSET_TOL_SEC {
            let cand = &sorted[i];
            if cand.midi > best.midi
                || (cand.midi == best.midi && cand.dur_sec > best.dur_sec)
            {
                best = cand.clone();
            }
            i += 1;
        }
        onset_winners.push(best);
    }

    // Step 2: Resolve sustained overlaps (drones, buried inner harmonies, legato transitions).
    let mut melody: Vec<MidiNote> = Vec::with_capacity(onset_winners.len());
    for cand in onset_winners {
        if let Some(last) = melody.last_mut() {
            let last_end = last.start_sec + last.dur_sec;
            let cand_end = cand.start_sec + cand.dur_sec;
            if cand.start_sec < last_end {
                if cand.midi > last.midi {
                    if (cand.start_sec - last.start_sec) <= CHORD_ONSET_TOL_SEC {
                        *last = cand;
                    } else {
                        last.dur_sec = (cand.start_sec - last.start_sec).max(0.0);
                        melody.push(cand);
                    }
                } else if cand_end <= last_end + CHORD_ONSET_TOL_SEC {
                    // Lower harmony completely covered by the active higher melody note -> drop.
                    continue;
                } else {
                    // Legato downward melody continuation: trim previous note at new onset.
                    last.dur_sec = (cand.start_sec - last.start_sec).max(0.0);
                    melody.push(cand);
                }
                continue;
            }
        }
        melody.push(cand);
    }

    melody
}

/// Convert a parsed MIDI file and lyrics string into an aligned Ursula [`ScorePhoneme`] sequence.
///
/// Extracts the monophonic top-pitch melody from `summary.notes`, preserves real MIDI note
/// pitches, durations, and inter-note silences/breaths, and aligns syllables using
/// [`crate::flow::align_lyrics_and_midi_lang`] (supporting EN, SV, JA auto-detection or
/// explicit `lang` override).
pub fn score_from_midi_and_lyrics(
    summary: &MidiFileSummary,
    lyrics: &str,
    lang: Option<&str>,
) -> Result<Vec<ScorePhoneme>, String> {
    let melody = extract_monophonic_melody(&summary.notes);
    if melody.is_empty() {
        return Err("cannot build singing score: MIDI summary contains no notes".to_string());
    }

    // Use 60.0 BPM (1 beat = 1.000000 second) so every note and inter-note rest preserves
    // exact DAW timing in seconds through `align_lyrics_and_midi_lang`.
    let mut tokens: Vec<String> = Vec::with_capacity(melody.len() * 2 + 1);
    if melody[0].start_sec >= MIN_INTER_NOTE_REST_SEC {
        tokens.push(format!("0:{:.6}", melody[0].start_sec));
    }

    for (idx, note) in melody.iter().enumerate() {
        let dur_sec = note.dur_sec.max(MIN_INTER_NOTE_REST_SEC);
        tokens.push(format!("{}:{:.6}", note.midi, dur_sec));

        if let Some(next) = melody.get(idx + 1) {
            let note_end = note.start_sec + note.dur_sec;
            let gap = next.start_sec - note_end;
            if gap >= MIN_INTER_NOTE_REST_SEC {
                tokens.push(format!("0:{:.6}", gap));
            }
        }
    }

    let midi_csv = tokens.join(",");
    let raw_score = align_lyrics_and_midi_lang(lyrics, &midi_csv, 60.0, lang)?;

    // Upgrade long inter-note silences (>= 0.30s before a pitched note) into
    // `sil` + natural studio `br` while preserving exact total gap duration.
    let mut score: Vec<ScorePhoneme> = Vec::with_capacity(raw_score.len() + 4);
    for (idx, sp) in raw_score.iter().enumerate() {
        let next_is_pitched = raw_score
            .get(idx + 1)
            .map(|n| n.midi > 0.0)
            .unwrap_or(false);
        let prev_is_breath = score.last().map(|p| p.ph_id == PH_BR).unwrap_or(false);

        if sp.ph_id == PH_SIL
            && next_is_pitched
            && !prev_is_breath
            && (sp.base_dur_s as f64) >= BREATH_GAP_THRESHOLD_SEC
        {
            let sil_dur = (sp.base_dur_s - NATURAL_BREATH_SEC).max(0.04);
            let br_dur = (sp.base_dur_s - sil_dur).max(0.04);
            score.push(ScorePhoneme {
                ph_id: PH_SIL,
                midi: 0.0,
                base_dur_s: sil_dur,
                note_dur_s: sil_dur,
                stress: 0.0,
                is_phrase_end: false,
                note_index: sp.note_index,
            });
            score.push(ScorePhoneme {
                ph_id: PH_BR,
                midi: 0.0,
                base_dur_s: br_dur,
                note_dur_s: br_dur,
                stress: 0.0,
                is_phrase_end: false,
                note_index: sp.note_index,
            });
        } else {
            score.push(sp.clone());
        }
    }

    Ok(score)
}

#[inline]
fn round6(x: f64) -> f64 {
    if x.is_finite() {
        (x * 1_000_000.0).round() / 1_000_000.0
    } else {
        0.0
    }
}

/// Serialize a [`MidiFileSummary`] as deterministic sorted-key pretty JSON.
pub fn summary_to_json(summary: &MidiFileSummary) -> String {
    let notes_json: Vec<JsonValue> = summary
        .notes
        .iter()
        .map(|n| {
            JsonValue::Object(vec![
                ("channel".to_string(), JsonValue::Number(f64::from(n.channel))),
                ("dur_sec".to_string(), JsonValue::Number(round6(n.dur_sec))),
                ("midi".to_string(), JsonValue::Number(f64::from(n.midi))),
                (
                    "start_sec".to_string(),
                    JsonValue::Number(round6(n.start_sec)),
                ),
                ("track".to_string(), JsonValue::Number(n.track as f64)),
                (
                    "velocity".to_string(),
                    JsonValue::Number(f64::from(n.velocity)),
                ),
            ])
        })
        .collect();

    let root = JsonValue::Object(vec![
        (
            "duration_sec".to_string(),
            JsonValue::Number(round6(summary.duration_sec)),
        ),
        (
            "format".to_string(),
            JsonValue::Number(f64::from(summary.format)),
        ),
        (
            "note_count".to_string(),
            JsonValue::Number(summary.notes.len() as f64),
        ),
        ("notes".to_string(), JsonValue::Array(notes_json)),
        (
            "tempo_bpm".to_string(),
            JsonValue::Number(round6(summary.tempo_bpm)),
        ),
        (
            "ticks_per_quarter".to_string(),
            JsonValue::Number(f64::from(summary.ticks_per_quarter)),
        ),
        (
            "track_count".to_string(),
            JsonValue::Number(summary.track_count as f64),
        ),
    ]);

    to_string_pretty_sorted(&root)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::g2p::{id_to_phoneme, is_pause_id, is_vowel_id};
    use crate::json::parse as parse_json;

    fn build_smf(format: u16, tpq: u16, tracks: &[Vec<u8>]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"MThd");
        out.extend_from_slice(&6u32.to_be_bytes());
        out.extend_from_slice(&format.to_be_bytes());
        out.extend_from_slice(&(tracks.len() as u16).to_be_bytes());
        out.extend_from_slice(&tpq.to_be_bytes());
        for trk in tracks {
            out.extend_from_slice(b"MTrk");
            out.extend_from_slice(&(trk.len() as u32).to_be_bytes());
            out.extend_from_slice(trk);
        }
        out
    }

    fn push_tempo(trk: &mut Vec<u8>, delta: u32, us_per_quarter: u32) {
        write_vlq(trk, delta).expect("valid vlq");
        trk.extend_from_slice(&[
            0xFF,
            0x51,
            0x03,
            ((us_per_quarter >> 16) & 0xFF) as u8,
            ((us_per_quarter >> 8) & 0xFF) as u8,
            (us_per_quarter & 0xFF) as u8,
        ]);
    }

    fn push_eot(trk: &mut Vec<u8>, delta: u32) {
        write_vlq(trk, delta).expect("valid vlq");
        trk.extend_from_slice(&[0xFF, 0x2F, 0x00]);
    }

    fn non_pause_phonemes(score: &[ScorePhoneme]) -> Vec<&'static str> {
        score
            .iter()
            .filter(|sp| !is_pause_id(sp.ph_id))
            .map(|sp| id_to_phoneme(sp.ph_id))
            .collect()
    }

    #[test]
    fn test_smf_format0_roundtrip_accuracy() {
        let notes = vec![
            MidiNote {
                start_sec: 0.0,
                dur_sec: 0.50,
                midi: 60,
                velocity: 100,
                channel: 0,
                track: 0,
            },
            MidiNote {
                start_sec: 0.50,
                dur_sec: 0.25,
                midi: 62,
                velocity: 92,
                channel: 0,
                track: 0,
            },
            MidiNote {
                start_sec: 0.75,
                dur_sec: 0.75,
                midi: 64,
                velocity: 110,
                channel: 1,
                track: 0,
            },
            MidiNote {
                start_sec: 1.75,
                dur_sec: 0.50,
                midi: 67,
                velocity: 85,
                channel: 0,
                track: 0,
            },
        ];

        let bytes = write_midi_bytes(&notes, 128.0).expect("write_midi_bytes");
        let parsed = parse_midi_bytes(&bytes).expect("parse_midi_bytes");

        assert_eq!(parsed.format, 0);
        assert_eq!(parsed.ticks_per_quarter, DEFAULT_TICKS_PER_QUARTER);
        assert_eq!(parsed.track_count, 1);
        assert!((parsed.tempo_bpm - 128.0).abs() < 0.05);
        assert_eq!(parsed.notes.len(), notes.len());

        for (got, want) in parsed.notes.iter().zip(notes.iter()) {
            assert_eq!(got.midi, want.midi);
            assert_eq!(got.velocity, want.velocity);
            assert_eq!(got.channel, want.channel);
            assert!(
                (got.start_sec - want.start_sec).abs() < 0.001,
                "start_sec drift: got={} want={}",
                got.start_sec,
                want.start_sec
            );
            assert!(
                (got.dur_sec - want.dur_sec).abs() < 0.001,
                "dur_sec drift: got={} want={}",
                got.dur_sec,
                want.dur_sec
            );
        }
        assert!((parsed.duration_sec - 2.25).abs() < 0.001);

        // Verify JSON serialization round-trips through crate::json cleanly.
        let json_str = summary_to_json(&parsed);
        let v = parse_json(&json_str).expect("valid summary JSON");
        assert_eq!(v.get("format").and_then(|x| x.as_u64()), Some(0));
        assert_eq!(v.get("note_count").and_then(|x| x.as_u64()), Some(4));
        assert_eq!(v.get("ticks_per_quarter").and_then(|x| x.as_u64()), Some(480));

        // Verify parse_midi_file on disk round-trip.
        let tmp_path = std::env::temp_dir().join(format!(
            "ursula_midi_test_{}.mid",
            std::process::id()
        ));
        fs::write(&tmp_path, &bytes).expect("write temp .mid");
        let from_disk = parse_midi_file(&tmp_path).expect("parse_midi_file");
        let _ = fs::remove_file(&tmp_path);
        assert_eq!(from_disk, parsed);
    }

    #[test]
    fn test_smf_format1_multi_track_and_roundtrip() {
        let tpq = 480u16;

        // Track 0: Tempo track (120 BPM).
        let mut t0 = Vec::new();
        push_tempo(&mut t0, 0, 500_000);
        push_eot(&mut t0, 0);

        // Track 1: Melody (C5 at beat 0..1, D5 at beat 1..2).
        let mut t1 = Vec::new();
        write_vlq(&mut t1, 0).expect("vlq");
        t1.extend_from_slice(&[0x90, 72, 108]);
        write_vlq(&mut t1, 480).expect("vlq");
        t1.extend_from_slice(&[0x80, 72, 0]);
        write_vlq(&mut t1, 0).expect("vlq");
        t1.extend_from_slice(&[0x90, 74, 102]);
        write_vlq(&mut t1, 480).expect("vlq");
        t1.extend_from_slice(&[0x80, 74, 0]);
        push_eot(&mut t1, 0);

        // Track 2: Accompaniment chord on channel 2 (C4 at beat 0..2).
        let mut t2 = Vec::new();
        write_vlq(&mut t2, 0).expect("vlq");
        t2.extend_from_slice(&[0x92, 60, 75]);
        write_vlq(&mut t2, 960).expect("vlq");
        t2.extend_from_slice(&[0x82, 60, 0]);
        push_eot(&mut t2, 0);

        let smf1 = build_smf(1, tpq, &[t0, t1, t2]);
        let parsed = parse_midi_bytes(&smf1).expect("parse Format 1");
        assert_eq!(parsed.format, 1);
        assert_eq!(parsed.track_count, 3);
        assert_eq!(parsed.notes.len(), 3);
        assert!((parsed.tempo_bpm - 120.0).abs() < 1e-6);

        // Sorted by (start_sec, midi): C4 (60, trk 2) then C5 (72, trk 1) at t=0.0, then D5 at t=0.5.
        assert_eq!(parsed.notes[0].midi, 60);
        assert_eq!(parsed.notes[0].track, 2);
        assert_eq!(parsed.notes[0].channel, 2);
        assert!((parsed.notes[0].dur_sec - 1.0).abs() < 0.001);

        assert_eq!(parsed.notes[1].midi, 72);
        assert_eq!(parsed.notes[1].track, 1);
        assert!((parsed.notes[1].dur_sec - 0.5).abs() < 0.001);

        assert_eq!(parsed.notes[2].midi, 74);
        assert!((parsed.notes[2].start_sec - 0.5).abs() < 0.001);
        assert!((parsed.notes[2].dur_sec - 0.5).abs() < 0.001);

        // Round-trip through Format 0 writer preserves pitches, velocities, channels, and timings <1ms.
        let rt_bytes = write_midi_bytes(&parsed.notes, parsed.tempo_bpm).expect("rt write");
        let rt = parse_midi_bytes(&rt_bytes).expect("rt parse");
        assert_eq!(rt.notes.len(), parsed.notes.len());
        for (a, b) in rt.notes.iter().zip(parsed.notes.iter()) {
            assert_eq!(a.midi, b.midi);
            assert_eq!(a.velocity, b.velocity);
            assert_eq!(a.channel, b.channel);
            assert!((a.start_sec - b.start_sec).abs() < 0.001);
            assert!((a.dur_sec - b.dur_sec).abs() < 0.001);
        }
    }

    #[test]
    fn test_multi_tempo_120_to_60_bpm_accuracy() {
        let tpq = 480u16;

        // Track 0: 120 BPM (500,000 us/q) for ticks 0..960 (2 beats = 1.000 s),
        // then 60 BPM (1,000,000 us/q) from tick 960 onward (1 beat = 1.000 s).
        let mut t0 = Vec::new();
        push_tempo(&mut t0, 0, 500_000);
        push_tempo(&mut t0, 960, 1_000_000);
        push_eot(&mut t0, 0);

        // Track 1:
        // Note 1: ticks 0..480     -> 0.000 s .. 0.500 s (dur 0.500 s at 120 BPM)
        // Note 2: ticks 480..1440  -> 0.500 s .. 2.000 s (spans tempo change: 0.5s + 1.0s = 1.500 s)
        // Note 3: ticks 1440..1920 -> 2.000 s .. 3.000 s (dur 1.000 s at 60 BPM)
        let mut t1 = Vec::new();
        write_vlq(&mut t1, 0).expect("vlq");
        t1.extend_from_slice(&[0x90, 60, 100]);
        write_vlq(&mut t1, 480).expect("vlq");
        t1.extend_from_slice(&[0x80, 60, 0]);

        write_vlq(&mut t1, 0).expect("vlq");
        t1.extend_from_slice(&[0x90, 64, 100]);
        write_vlq(&mut t1, 960).expect("vlq");
        t1.extend_from_slice(&[0x80, 64, 0]);

        write_vlq(&mut t1, 0).expect("vlq");
        t1.extend_from_slice(&[0x90, 67, 100]);
        write_vlq(&mut t1, 480).expect("vlq");
        t1.extend_from_slice(&[0x80, 67, 0]);
        push_eot(&mut t1, 0);

        let bytes = build_smf(1, tpq, &[t0, t1]);
        let summary = parse_midi_bytes(&bytes).expect("multi-tempo parse");

        assert!((summary.tempo_bpm - 120.0).abs() < 1e-6);
        assert_eq!(summary.notes.len(), 3);

        assert!((summary.notes[0].start_sec - 0.0).abs() < 1e-6);
        assert!((summary.notes[0].dur_sec - 0.5).abs() < 1e-6);

        assert!((summary.notes[1].start_sec - 0.5).abs() < 1e-6);
        assert!((summary.notes[1].dur_sec - 1.5).abs() < 1e-6);

        assert!((summary.notes[2].start_sec - 2.0).abs() < 1e-6);
        assert!((summary.notes[2].dur_sec - 1.0).abs() < 1e-6);

        assert!((summary.duration_sec - 3.0).abs() < 1e-6);
    }

    #[test]
    fn test_running_status_vel0_noteoff_sysex_and_polyphonic_top_melody() {
        let tpq = 480u16;
        let mut trk = Vec::new();
        push_tempo(&mut trk, 0, 500_000); // 120 BPM (480 ticks = 0.5 s)

        // Include a SysEx event and a Program Change to exercise full stream parsing.
        write_vlq(&mut trk, 0).expect("vlq");
        trk.extend_from_slice(&[0xF0, 0x03, 0x7E, 0x7F, 0xF7]);
        write_vlq(&mut trk, 0).expect("vlq");
        trk.extend_from_slice(&[0xC0, 0x00]); // Program change (1 data byte)

        // Chord at tick 0 using running status `0x90`: C4 (60), E4 (64), G4 (67)
        write_vlq(&mut trk, 0).expect("vlq");
        trk.extend_from_slice(&[0x90, 60, 90]);
        write_vlq(&mut trk, 0).expect("vlq");
        trk.extend_from_slice(&[64, 95]); // running status 0x90
        write_vlq(&mut trk, 0).expect("vlq");
        trk.extend_from_slice(&[67, 105]); // running status 0x90

        // Close chord at tick 480 using running status `0x90` with velocity 0 (= Note Off).
        write_vlq(&mut trk, 480).expect("vlq");
        trk.extend_from_slice(&[60, 0]);
        write_vlq(&mut trk, 0).expect("vlq");
        trk.extend_from_slice(&[64, 0]);
        write_vlq(&mut trk, 0).expect("vlq");
        trk.extend_from_slice(&[67, 0]);

        // Second beat: held A4 (69) from tick 480..960 with buried inner harmony F4 (65) 600..840.
        write_vlq(&mut trk, 0).expect("vlq");
        trk.extend_from_slice(&[69, 110]);
        write_vlq(&mut trk, 120).expect("vlq");
        trk.extend_from_slice(&[65, 80]);
        write_vlq(&mut trk, 240).expect("vlq");
        trk.extend_from_slice(&[65, 0]);
        // Leave A4 (69) dangling until End of Track at delta 120 (total tick 960 = 1.0s)!
        push_eot(&mut trk, 120);

        let bytes = build_smf(0, tpq, &[trk]);
        let summary = parse_midi_bytes(&bytes).expect("running status parse");
        assert_eq!(summary.notes.len(), 5);

        let melody = extract_monophonic_melody(&summary.notes);
        assert_eq!(melody.len(), 2);

        // Beat 0: top note of C-E-G chord is G4 (67), exact 0.0..0.5s.
        assert_eq!(melody[0].midi, 67);
        assert_eq!(melody[0].velocity, 105);
        assert!((melody[0].start_sec - 0.0).abs() < 1e-6);
        assert!((melody[0].dur_sec - 0.5).abs() < 1e-6);

        // Beat 1: A4 (69) closed cleanly at EOT (0.5..1.0s); buried F4 (65) dropped.
        assert_eq!(melody[1].midi, 69);
        assert!((melody[1].start_sec - 0.5).abs() < 1e-6);
        assert!((melody[1].dur_sec - 0.5).abs() < 1e-6);
    }

    #[test]
    fn test_malformed_inputs_return_clean_errors_without_panics() {
        // 1. Empty / truncated header
        assert!(parse_midi_bytes(&[]).is_err());
        assert!(parse_midi_bytes(b"MThd\x00\x00\x00\x06").is_err());

        // 2. Bad magic
        assert!(parse_midi_bytes(b"RIFF\x00\x00\x00\x06\x00\x00\x00\x01\x01\xe0").is_err());

        // 3. Header length < 6
        assert!(parse_midi_bytes(b"MThd\x00\x00\x00\x04\x00\x00\x00\x01\x01\xe0").is_err());

        // 4. Unsupported SMF format 3
        assert!(parse_midi_bytes(b"MThd\x00\x00\x00\x06\x00\x03\x00\x01\x01\xe0").is_err());

        // 5. SMPTE division (MSB set, e.g. 0xE728 = -25 fps, 40 ticks/frame)
        let smpte_err = parse_midi_bytes(b"MThd\x00\x00\x00\x06\x00\x00\x00\x01\xE7\x28")
            .expect_err("SMPTE must error");
        assert!(smpte_err.to_ascii_lowercase().contains("smpte"));

        // 6. Zero ticks_per_quarter
        assert!(parse_midi_bytes(b"MThd\x00\x00\x00\x06\x00\x00\x00\x01\x00\x00").is_err());

        // 7. Declared 1 track but no MTrk chunk
        assert!(parse_midi_bytes(b"MThd\x00\x00\x00\x06\x00\x00\x00\x01\x01\xe0").is_err());

        // 8. Truncated MTrk payload
        assert!(
            parse_midi_bytes(b"MThd\x00\x00\x00\x06\x00\x00\x00\x01\x01\xe0MTrk\x00\x00\x00\x10\x00\xFF")
                .is_err()
        );

        // 9. Overflow VLQ (>4 continuation bytes)
        let bad_vlq = build_smf(0, 480, &[vec![0x81, 0x81, 0x81, 0x81, 0x00, 0xFF, 0x2F, 0x00]]);
        let vlq_err = parse_midi_bytes(&bad_vlq).expect_err("overflow VLQ must error");
        assert!(vlq_err.to_ascii_lowercase().contains("vlq"));

        // 10. Data byte without running status
        let bad_rs = build_smf(0, 480, &[vec![0x00, 0x3C, 0x64, 0x00, 0xFF, 0x2F, 0x00]]);
        assert!(parse_midi_bytes(&bad_rs).is_err());

        // 11. Invalid zero tempo meta event
        let bad_tempo = build_smf(
            0,
            480,
            &[vec![0x00, 0xFF, 0x51, 0x03, 0x00, 0x00, 0x00, 0x00, 0xFF, 0x2F, 0x00]],
        );
        assert!(parse_midi_bytes(&bad_tempo).is_err());

        // 12. Invalid writer parameters
        assert!(write_midi_bytes(&[], 0.0).is_err());
        assert!(write_midi_bytes(&[], f64::NAN).is_err());
        assert!(write_midi_bytes(
            &[MidiNote {
                start_sec: -0.1,
                dur_sec: 0.5,
                midi: 60,
                velocity: 100,
                channel: 0,
                track: 0,
            }],
            120.0
        )
        .is_err());
    }

    #[test]
    fn test_score_from_midi_and_lyrics_en_sv_ja() {
        // EN: 5 notes matching "she shines in the night", with a 0.40s rest gap after note 2.
        let en_notes = vec![
            MidiNote { start_sec: 0.0, dur_sec: 0.40, midi: 60, velocity: 100, channel: 0, track: 0 },
            MidiNote { start_sec: 0.40, dur_sec: 0.60, midi: 62, velocity: 100, channel: 0, track: 0 },
            // 0.40s gap from 1.00 to 1.40 -> triggers sil + br breath!
            MidiNote { start_sec: 1.40, dur_sec: 0.30, midi: 64, velocity: 100, channel: 0, track: 0 },
            MidiNote { start_sec: 1.70, dur_sec: 0.30, midi: 65, velocity: 100, channel: 0, track: 0 },
            MidiNote { start_sec: 2.00, dur_sec: 0.80, midi: 67, velocity: 100, channel: 0, track: 0 },
        ];
        let en_summary = parse_midi_bytes(&write_midi_bytes(&en_notes, 120.0).expect("en write"))
            .expect("en parse");
        let en_score = score_from_midi_and_lyrics(&en_summary, "she shines in the night", None)
            .expect("en score");
        let en_phs = non_pause_phonemes(&en_score);
        assert_eq!(&en_phs[..2], &["sh", "iy"]);
        assert_eq!(&en_phs[en_phs.len() - 3..], &["n", "ay", "t"]);
        // Verify MIDI pitches & inter-note breath were preserved in the score.
        let en_pitches: Vec<i32> = en_score
            .iter()
            .filter(|sp| !is_pause_id(sp.ph_id))
            .map(|sp| sp.midi.round() as i32)
            .collect();
        assert!(en_pitches.contains(&60) && en_pitches.contains(&67));
        let breath_count = en_score.iter().filter(|sp| sp.ph_id == PH_BR).count();
        assert!(
            breath_count >= 2,
            "expected phrase-initial + inter-note breath, got {}",
            breath_count
        );

        // SV: "snälla" across 2 melody notes (with an accompanying harmony chord stripped cleanly).
        let sv_notes = vec![
            MidiNote { start_sec: 0.0, dur_sec: 0.50, midi: 64, velocity: 100, channel: 0, track: 0 },
            MidiNote { start_sec: 0.0, dur_sec: 0.50, midi: 57, velocity: 80, channel: 0, track: 0 },
            MidiNote { start_sec: 0.50, dur_sec: 0.60, midi: 62, velocity: 100, channel: 0, track: 0 },
        ];
        let sv_summary = parse_midi_bytes(&write_midi_bytes(&sv_notes, 120.0).expect("sv write"))
            .expect("sv parse");
        let sv_score =
            score_from_midi_and_lyrics(&sv_summary, "snälla", None).expect("sv score");
        assert_eq!(non_pause_phonemes(&sv_score), vec!["s", "n", "eh", "l", "aa"]);
        let sv_note_pitches: Vec<i32> = sv_score
            .iter()
            .filter(|sp| !is_pause_id(sp.ph_id))
            .map(|sp| sp.midi.round() as i32)
            .collect();
        assert!(sv_note_pitches.iter().all(|&m| m == 64 || m == 62));

        // JA: "ひびけ" across 3 melody notes (60, 62, 64) with real durations.
        let ja_notes = vec![
            MidiNote { start_sec: 0.0, dur_sec: 0.35, midi: 60, velocity: 100, channel: 0, track: 0 },
            MidiNote { start_sec: 0.35, dur_sec: 0.35, midi: 62, velocity: 100, channel: 0, track: 0 },
            MidiNote { start_sec: 0.70, dur_sec: 0.70, midi: 64, velocity: 100, channel: 0, track: 0 },
        ];
        let ja_summary = parse_midi_bytes(&write_midi_bytes(&ja_notes, 120.0).expect("ja write"))
            .expect("ja parse");
        let ja_score =
            score_from_midi_and_lyrics(&ja_summary, "ひびけ", Some("ja")).expect("ja score");
        let ja_pairs: Vec<(i32, &'static str)> = ja_score
            .iter()
            .filter(|sp| !is_pause_id(sp.ph_id))
            .map(|sp| (sp.midi.round() as i32, id_to_phoneme(sp.ph_id)))
            .collect();
        assert_eq!(
            ja_pairs,
            vec![
                (60, "hh"),
                (60, "iy"),
                (62, "b"),
                (62, "iy"),
                (64, "k"),
                (64, "eh"),
            ]
        );
        // Vowels start on the MIDI beats (0.35 s and 0.70 s apart), so each note, measured from
        // its own vowel to the next one, keeps its MIDI duration.
        let vowel_at = |midi: i32| -> f32 {
            let i = ja_score
                .iter()
                .position(|sp| is_vowel_id(sp.ph_id) && sp.midi.round() as i32 == midi)
                .unwrap();
            ja_score[..i].iter().map(|sp| sp.base_dur_s).sum()
        };
        let note1_dur = vowel_at(62) - vowel_at(60);
        let note2_dur = vowel_at(64) - vowel_at(62);
        let note3_dur = ja_score
            .iter()
            .rfind(|sp| is_vowel_id(sp.ph_id))
            .map(|sp| sp.base_dur_s)
            .unwrap();
        assert!((note1_dur - 0.35).abs() < 0.01, "note1_dur={note1_dur}");
        assert!((note2_dur - 0.35).abs() < 0.01, "note2_dur={note2_dur}");
        assert!((note3_dur - 0.70).abs() < 0.01, "note3_dur={note3_dur}");
    }
}
