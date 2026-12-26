//! `URSPERF1`: the performer. It decides how a score is sung before the tone is made.
//!
//! `VOXFLOW2` was trained with an averaging loss, so on its own it sings the *mean* of all takes:
//! every held note is one steady slab. A performer section adds two networks after the
//! `VOXFLOW2` weights in the same `.bin` file:
//!
//! 1. A flow-matching ConvNet that draws one take, a pitch curve and a loudness curve per 5 ms
//!    frame, from the frozen Conformer's features (vibrato, scoops, drift, swells). Another seed
//!    gives another take.
//! 2. A second Conformer trunk ("tone") that hears that take next to the score, so the timbre
//!    follows the pitch and loudness that are really sung. A few channels of white noise give it
//!    something to make breath and grain from, which an averaging model cannot.
//!
//! It also lays the score out the way singers do: the vowel lands on the beat and the consonants
//! before it borrow their time from the note before.
//!
//! Binary layout (little endian), directly after the `VOXFLOW2` bytes:
//! `b"URSPERF1"`, `u32 channels`, `u32 n_blocks`, `u32 noise_channels`,
//! `n_blocks x u32 dilation`,
//! `f32 pitch_scale`, `f32 loudness_scale`,
//! `in: Conv1d(cond -> ch, k=1)`, `n_blocks x DilatedResBlock(ch, k=5)`, `out: Conv1d(ch -> 2, k=1)`,
//! then the tone trunk: `singer_emb`, `phoneme_emb`, `in_proj (cond_in_dim + 2 + noise_channels -> d_model)`,
//! `in_norm`, layers, `enc_norm`, `pros_head`, `base_mel_head`.

use crate::f16::{read_f16_vec, read_f32_vec, read_u32, write_f16_slice, write_f32_slice};
use crate::flow::{
    midi_to_hz, prosody_to_f0, sinusoidal_time_embedding, FlowOutput, ScorePhoneme, PROS_DIM,
    TIME_EMB_DIM,
};
use crate::flow2::{
    transpose_frame_to_channel, ConformerBlock, Flow2Params, VoxFlow2Header, VoxFlow2Model,
    FLOW2_DUR_SCALARS, FLOW2_FRAME_SCALARS, FLOW2_LN_EPS,
};
use crate::g2p::{is_pause_id, is_vowel_id, phoneme_to_id, PH_BR, PH_SIL};
use crate::nn::{silu_inplace, Conv1d, DilatedResBlock, LayerNorm, Rng};
use crate::vocos::Linear;

pub const URSPERF1_MAGIC: &[u8; 8] = b"URSPERF1";
/// Channels drawn by the performer: pitch offset (semitones / 3) and loudness.
const TAKE_DIM: usize = 2;
/// Style flags per frame: sung with vibrato, sung with a slide.
const STYLE_DIM: usize = 2;
/// Midpoint steps of the flow; more steps change nothing audible.
const TAKE_STEPS: usize = 8;
/// Spread of the starting noise. At 1.0 one long note in five breaks in pitch or swells away; the
/// singers do that on one in twenty-five.
const TAKE_SPREAD: f32 = 0.88;
/// Notes at least this long are sung with vibrato.
const VIBRATO_MIN_S: f32 = 0.9;
/// Frames of smoothing (standard deviation) of the loudness curve the tone trunk hears.
const LOUDNESS_SMOOTH: f32 = 4.0;

#[derive(Clone, Debug)]
pub struct Performer {
    pub dilations: Vec<usize>,
    /// White-noise inputs of the tone trunk.
    pub noise: usize,
    pub scale: [f32; TAKE_DIM],
    pub input: Conv1d,
    pub blocks: Vec<DilatedResBlock>,
    pub output: Conv1d,
    /// Only its embeddings, trunk and heads are used; `in_proj` takes the take and the noise as well.
    pub tone: Box<VoxFlow2Model>,
}

fn cond_dim(h: &VoxFlow2Header) -> usize {
    h.d_model + PROS_DIM + FLOW2_FRAME_SCALARS + STYLE_DIM
}

impl Performer {
    pub fn read(data: &[u8], cur: &mut usize, base: &VoxFlow2Model) -> Result<Self, String> {
        let end = *cur + URSPERF1_MAGIC.len();
        if data.get(*cur..end) != Some(&URSPERF1_MAGIC[..]) {
            return Err("invalid URSPERF1 magic".to_string());
        }
        *cur = end;
        let h = &base.header;
        let ch = read_u32(data, cur)? as usize;
        let n = read_u32(data, cur)? as usize;
        let noise = read_u32(data, cur)? as usize;
        if ch == 0 || ch > 4096 || n == 0 || n > 64 || noise > 256 {
            return Err(format!(
                "URSPERF1 header out of range: ch={} blocks={} noise={}",
                ch, n, noise
            ));
        }
        let mut dilations = Vec::with_capacity(n);
        for _ in 0..n {
            let d = read_u32(data, cur)? as usize;
            if d == 0 || d > 1024 {
                return Err(format!("URSPERF1 dilation out of range: {}", d));
            }
            dilations.push(d);
        }
        let s = read_f32_vec(data, cur, TAKE_DIM)?;
        if s.iter().any(|v| !v.is_finite() || *v <= 0.0) {
            return Err("URSPERF1 scales must be finite and > 0".to_string());
        }
        let input = Conv1d::read(data, cur, TAKE_DIM + TIME_EMB_DIM + cond_dim(h), ch, 1, 1, 0, 1)?;
        let mut blocks = Vec::with_capacity(n);
        for &d in &dilations {
            blocks.push(DilatedResBlock::read(data, cur, ch, 5, d)?);
        }
        let output = Conv1d::read(data, cur, ch, TAKE_DIM, 1, 1, 0, 1)?;

        let singer_emb = read_f16_vec(data, cur, h.n_singers * h.singer_dim)?;
        let phoneme_emb = read_f16_vec(data, cur, h.n_phonemes * h.ph_dim)?;
        let in_proj = Linear::read(data, cur, h.cond_in_dim() + TAKE_DIM + noise, h.d_model)?;
        let in_norm = LayerNorm::read(data, cur, h.d_model, FLOW2_LN_EPS)?;
        let mut layers = Vec::with_capacity(base.layers.len());
        for _ in 0..base.layers.len() {
            layers.push(ConformerBlock::read(data, cur, h.d_model, h.ff_dim, h.conv_k)?);
        }
        let enc_norm = LayerNorm::read(data, cur, h.d_model, FLOW2_LN_EPS)?;
        let pros_head = Linear::read(data, cur, h.d_model, PROS_DIM)?;
        let base_mel_head = Linear::read(data, cur, h.d_model + PROS_DIM, h.n_mels)?;
        let tone = Box::new(VoxFlow2Model {
            header: h.clone(),
            mel_mean: base.mel_mean.clone(),
            mel_std: base.mel_std.clone(),
            singer_emb,
            phoneme_emb,
            // The tone trunk has no duration net and no refiner.
            dur_in: base.dur_out.clone(),
            dur_blocks: Vec::new(),
            dur_out: base.dur_out.clone(),
            in_proj,
            in_norm,
            layers,
            enc_norm,
            pros_head,
            base_mel_head,
            ref_in: base.dur_out.clone(),
            ref_blocks: Vec::new(),
            ref_out: base.dur_out.clone(),
            performer: None,
        });
        Ok(Self {
            dilations,
            noise,
            scale: [s[0], s[1]],
            input,
            blocks,
            output,
            tone,
        })
    }

    pub fn write(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(URSPERF1_MAGIC);
        out.extend_from_slice(&(self.input.c_out as u32).to_le_bytes());
        out.extend_from_slice(&(self.dilations.len() as u32).to_le_bytes());
        out.extend_from_slice(&(self.noise as u32).to_le_bytes());
        for &d in &self.dilations {
            out.extend_from_slice(&(d as u32).to_le_bytes());
        }
        write_f32_slice(out, &self.scale);
        self.input.write(out);
        for b in &self.blocks {
            b.write(out);
        }
        self.output.write(out);
        let t = &self.tone;
        write_f16_slice(out, &t.singer_emb);
        write_f16_slice(out, &t.phoneme_emb);
        t.in_proj.write(out);
        t.in_norm.write(out);
        for l in &t.layers {
            l.write(out);
        }
        t.enc_norm.write(out);
        t.pros_head.write(out);
        t.base_mel_head.write(out);
    }

    /// Velocity of the flow at time `t`: `x [2, T]`, `cond [cond_dim, T]` -> `[2, T]`.
    fn velocity(&self, x: &[f32], t: f32, cond: &[f32], n: usize) -> Vec<f32> {
        let mut inp = Vec::with_capacity(self.input.c_in * n);
        inp.extend_from_slice(x);
        for v in sinusoidal_time_embedding(t) {
            inp.resize(inp.len() + n, v);
        }
        inp.extend_from_slice(cond);
        let (mut h, _) = self.input.forward(&inp, n);
        silu_inplace(&mut h);
        for b in &self.blocks {
            let mut y = conv5(&b.conv, &h, n);
            b.norm.forward_inplace(&mut y, n);
            silu_inplace(&mut y);
            for (a, v) in h.iter_mut().zip(&y) {
                *a += v;
            }
        }
        self.output.forward(&h, n).0
    }

    /// Draw one take `[2, T]` from starting noise `x` with midpoint steps.
    pub fn draw_take(&self, mut x: Vec<f32>, cond: &[f32], n: usize) -> Vec<f32> {
        let dt = 1.0 / TAKE_STEPS as f32;
        for k in 0..TAKE_STEPS {
            let t = k as f32 * dt;
            let v = self.velocity(&x, t, cond, n);
            let mid: Vec<f32> = x.iter().zip(&v).map(|(a, b)| a + 0.5 * dt * b).collect();
            let v = self.velocity(&mid, t + 0.5 * dt, cond, n);
            for (a, b) in x.iter_mut().zip(&v) {
                *a += dt * b;
            }
        }
        x
    }
}

/// `Conv1d::forward` for a same-length kernel of 5: all taps in one pass, channels over threads.
fn conv5(conv: &Conv1d, x: &[f32], n: usize) -> Vec<f32> {
    const MAX_THREADS: usize = 4;
    let (ci, co, d) = (conv.c_in, conv.c_out, conv.dilation);
    let wide = n + 4 * d;
    let mut px = vec![0.0f32; ci * wide];
    for (dst, src) in px.chunks_exact_mut(wide).zip(x.chunks_exact(n)) {
        dst[2 * d..2 * d + n].copy_from_slice(src);
    }
    let mut out = vec![0.0f32; co * n];
    let threads = std::thread::available_parallelism()
        .map_or(1, |v| v.get())
        .clamp(1, MAX_THREADS);
    let per = co.div_ceil(threads).max(1);
    std::thread::scope(|scope| {
        for (part, rows) in out.chunks_mut(per * n).enumerate() {
            let px = &px;
            scope.spawn(move || {
                for (r, row) in rows.chunks_exact_mut(n).enumerate() {
                    let oc = part * per + r;
                    row.fill(conv.bias[oc]);
                    for (ic, p) in px.chunks_exact(wide).enumerate() {
                        let w = &conv.weight[(oc * ci + ic) * 5..(oc * ci + ic + 1) * 5];
                        let (a, b, c) = (&p[..n], &p[d..d + n], &p[2 * d..2 * d + n]);
                        let (e, f) = (&p[3 * d..3 * d + n], &p[4 * d..4 * d + n]);
                        for t in 0..n {
                            row[t] += w[0] * a[t] + w[1] * b[t] + w[2] * c[t] + w[3] * e[t] + w[4] * f[t];
                        }
                    }
                }
            });
        }
    });
    out
}

/// Natural length of a consonant before the duration net scales it (as in training).
fn consonant_s(id: usize) -> f32 {
    const T: [(&str, f32); 24] = [
        ("s", 0.135), ("z", 0.105), ("sh", 0.135), ("zh", 0.105), ("ch", 0.120), ("jh", 0.090),
        ("f", 0.095), ("v", 0.080), ("th", 0.095), ("dh", 0.070), ("hh", 0.080), ("p", 0.075),
        ("t", 0.080), ("k", 0.075), ("b", 0.055), ("d", 0.055), ("g", 0.055), ("m", 0.085),
        ("n", 0.085), ("ng", 0.085), ("l", 0.080), ("r", 0.080), ("w", 0.075), ("y", 0.075),
    ];
    T.iter()
        .find(|(p, _)| phoneme_to_id(p) == Some(id))
        .map_or(0.080, |&(_, d)| d)
}

/// One stretch of the sung timeline.
#[derive(Clone, Debug, PartialEq)]
pub struct Segment {
    pub start_s: f32,
    pub end_s: f32,
    pub ph_id: usize,
    pub midi: f32,
    /// Index into the syllables; `None` for a breath.
    pub syllable: Option<usize>,
}

/// One vowel with the consonants that belong to it.
#[derive(Clone, Debug, Default)]
pub struct Syllable {
    onset: Vec<usize>,
    vowel: usize,
    coda: Vec<usize>,
    midi: f32,
    beat_s: f32,
    dur_s: f32,
    /// Breath group: syllables between two rests.
    group: usize,
}

/// Split a flat phoneme score into syllables on the beat, breaths and the total length.
fn syllables_of(score: &[ScorePhoneme]) -> (Vec<Syllable>, Vec<(f32, f32)>, f32) {
    let (mut syl, mut breaths): (Vec<Syllable>, Vec<(f32, f32)>) = (Vec::new(), Vec::new());
    let (mut t, mut group, mut i) = (0.0f32, 0usize, 0usize);
    while i < score.len() {
        if is_pause_id(score[i].ph_id) || score[i].midi <= 0.0 {
            if score[i].ph_id == PH_BR {
                breaths.push((t, score[i].base_dur_s));
            }
            t += score[i].base_dur_s;
            group += 1;
            i += 1;
            continue;
        }
        let j = (i..score.len())
            .find(|&k| {
                is_pause_id(score[k].ph_id)
                    || score[k].midi != score[i].midi
                    || score[k].note_index != score[i].note_index
            })
            .unwrap_or(score.len());
        let note = &score[i..j];
        let dur: f32 = note.iter().map(|p| p.base_dur_s).sum();
        let vowels: Vec<usize> = (0..note.len()).filter(|&k| is_vowel_id(note[k].ph_id)).collect();
        if vowels.is_empty() {
            // Consonants alone on a note: hold the last one like a vowel (a hum).
            let (last, rest) = note.split_last().expect("note has phonemes");
            syl.push(Syllable {
                onset: rest.iter().map(|p| p.ph_id).collect(),
                vowel: last.ph_id,
                coda: Vec::new(),
                midi: note[0].midi,
                beat_s: t,
                dur_s: dur,
                group,
            });
        }
        let each = dur / vowels.len().max(1) as f32;
        let mut from = 0usize;
        for (n, &v) in vowels.iter().enumerate() {
            // Consonants between two vowels of one note start the next syllable.
            let to = if n + 1 < vowels.len() { v + 1 } else { note.len() };
            syl.push(Syllable {
                onset: note[from..v].iter().map(|p| p.ph_id).collect(),
                vowel: note[v].ph_id,
                coda: note[v + 1..to].iter().map(|p| p.ph_id).collect(),
                midi: note[0].midi,
                beat_s: t + n as f32 * each,
                dur_s: each,
                group,
            });
            from = to;
        }
        t += dur;
        i = j;
    }
    // One syllable over several notes ("zing" on two) closes on its last note, not its first.
    for k in 1..syl.len() {
        let (head, tail) = syl.split_at_mut(k);
        let (a, b) = (&mut head[k - 1], &mut tail[0]);
        if a.group == b.group && a.vowel == b.vowel && b.onset.is_empty() && b.coda.is_empty() {
            b.coda = std::mem::take(&mut a.coda);
        }
    }
    (syl, breaths, t)
}

impl VoxFlow2Model {
    /// Lay out a score as sung: vowels on the beat, consonants before it.
    /// Returns the timeline, its syllables, the total length and the duration scales used.
    fn sung_timeline(
        &self,
        score: &[ScorePhoneme],
        singer: &[f32],
    ) -> (Vec<Segment>, Vec<Syllable>, f32, Vec<f32>) {
        let (syl, breaths, total) = syllables_of(score);
        // Phonemes in order: (id, syllable, is the held vowel).
        let mut ph: Vec<(usize, usize, bool)> = Vec::new();
        for (k, s) in syl.iter().enumerate() {
            ph.extend(s.onset.iter().map(|&p| (p, k, false)));
            ph.push((s.vowel, k, true));
            ph.extend(s.coda.iter().map(|&p| (p, k, false)));
        }
        let n = ph.len();
        let (pd, sd) = (self.header.ph_dim, self.header.singer_dim);
        let mut feats = vec![0.0f32; self.header.dur_in_dim() * n];
        let near = |i: usize, j: Option<usize>| match j.and_then(|j| ph.get(j)) {
            Some(q) if syl[q.1].group == syl[ph[i].1].group => q.0,
            _ => PH_SIL,
        };
        for (i, &(id, k, _)) in ph.iter().enumerate() {
            let (pv, nx) = (near(i, i.checked_sub(1)), near(i, Some(i + 1)));
            for (slot, p) in [pv, id, nx].into_iter().enumerate() {
                for (c, &v) in self.phoneme_slice(p).iter().enumerate() {
                    feats[(slot * pd + c) * n + i] = v;
                }
            }
            for (c, &v) in singer.iter().enumerate() {
                feats[(3 * pd + c) * n + i] = v;
            }
            let d = syl[k].dur_s;
            let cons = !is_vowel_id(id);
            let last = ph.get(i + 1).map_or(true, |q| syl[q.1].group != syl[k].group);
            let sc: [f32; FLOW2_DUR_SCALARS] = [
                d.max(0.02).ln().clamp(-4.0, 2.5),
                f32::from(stressed(id, d)),
                f32::from(cons),
                f32::from(last),
            ];
            for (c, v) in sc.into_iter().enumerate() {
                feats[(3 * pd + sd + c) * n + i] = v;
            }
        }
        let scales = self.predict_duration_scales(&feats, n);
        let cons_len = |i: usize| consonant_s(ph[i].0) * scales[i];

        // Where each syllable's first sound starts. The very first may not start before zero.
        let mut first = vec![0usize; syl.len()];
        for (i, q) in ph.iter().enumerate().rev() {
            first[q.1] = i;
        }
        let mut onset_at = Vec::with_capacity(syl.len());
        let mut squeeze = Vec::with_capacity(syl.len());
        for (k, s) in syl.iter().enumerate() {
            let want: f32 = (first[k]..first[k] + s.onset.len()).map(cons_len).sum();
            // Leave the vowel before it at least 40% of its own note.
            let floor = match k.checked_sub(1).map(|j| &syl[j]) {
                Some(p) => p.beat_s + 0.4 * p.dur_s,
                None => 0.0,
            };
            let room = (s.beat_s - floor).max(0.0);
            let have = want.min(room);
            onset_at.push(s.beat_s - have);
            squeeze.push(if want > 0.0 { have / want } else { 1.0 });
        }
        let mut segs = Vec::with_capacity(n + breaths.len());
        for (k, s) in syl.iter().enumerate() {
            let mut push = |a: f32, b: f32, id: usize| {
                segs.push(Segment {
                    start_s: a,
                    end_s: b,
                    ph_id: id,
                    midi: s.midi,
                    syllable: Some(k),
                });
            };
            let mut t = onset_at[k];
            for (x, &id) in s.onset.iter().enumerate() {
                let d = cons_len(first[k] + x) * squeeze[k];
                push(t, t + d, id);
                t += d;
            }
            let end = match syl.get(k + 1) {
                Some(q) if q.group == s.group => onset_at[k + 1],
                _ => s.beat_s + s.dur_s,
            };
            let at = first[k] + s.onset.len() + 1;
            let want: f32 = (at..at + s.coda.len()).map(cons_len).sum();
            let f = if want > 0.0 {
                (0.5 * (end - s.beat_s) / want).min(1.0)
            } else {
                1.0
            };
            let mut t = end - want * f;
            push(s.beat_s, t, s.vowel);
            for (x, &id) in s.coda.iter().enumerate() {
                let d = cons_len(at + x) * f;
                push(t, t + d, id);
                t += d;
            }
        }
        for (at, d) in breaths {
            // The breath ends just before the next sound, inside its own rest.
            let end = (0..syl.len())
                .find(|&k| syl[k].beat_s + 1e-4 >= at + d)
                .map_or(at + d, |k| onset_at[k].min(at + d));
            let len = (0.7 * (end - at)).min(0.32);
            if len > 0.06 {
                segs.push(Segment {
                    start_s: end - len - 0.04,
                    end_s: end - 0.04,
                    ph_id: PH_BR,
                    midi: 0.0,
                    syllable: None,
                });
            }
        }
        segs.sort_by(|a, b| a.start_s.total_cmp(&b.start_s));
        (segs, syl, total, scales)
    }

    /// Sing `score` with the performer: one take, then the tone that belongs to it.
    pub(crate) fn perform_score(
        &self,
        perf: &Performer,
        score: &[ScorePhoneme],
        params: &Flow2Params,
    ) -> Result<FlowOutput, String> {
        let h = &self.header;
        let singer = self.resolve_singer_embedding(params.singer_id, &params.singer_blend);
        let (segs, syl, total, dur_scales) = self.sung_timeline(score, &singer);
        let frame_s = h.hop_length as f32 / h.sample_rate as f32;
        let n = ((total / frame_s).round() as usize).max(2);

        let mut ids = vec![[PH_SIL; 3]; n];
        let mut scal = vec![0.0f32; n * FLOW2_FRAME_SCALARS];
        let mut style = vec![0.0f32; n * STYLE_DIM];
        let mut score_hz = vec![0.0f32; n];
        for row in scal.chunks_exact_mut(FLOW2_FRAME_SCALARS) {
            row[7] = params.breath.clamp(0.0, 1.0);
            row[8] = params.tension.clamp(-1.0, 1.0);
            row[10] = params.clean_studio.clamp(0.0, 1.0);
        }

        // Frame ranges of every sound, with silence in the gaps.
        let mut parts: Vec<(usize, usize, usize, Option<&Segment>)> = Vec::new();
        let mut c = 0usize;
        for s in &segs {
            let a = ((s.start_s / frame_s).round().max(0.0) as usize).clamp(c, n);
            let b = ((s.end_s / frame_s).round().max(0.0) as usize).min(n);
            if b <= a {
                continue;
            }
            if a > c {
                parts.push((c, a, PH_SIL, None));
            }
            parts.push((a, b, s.ph_id, Some(s)));
            c = b;
        }
        if c < n {
            parts.push((c, n, PH_SIL, None));
        }

        let mut bounds: Vec<(usize, f32, f32)> = Vec::new();
        for s in &segs {
            if let Some(k) = s.syllable {
                let g = syl[k].group;
                match bounds.iter_mut().find(|b| b.0 == g) {
                    Some(b) => b.2 = b.2.max(s.end_s),
                    None => bounds.push((g, s.start_s, s.end_s)),
                }
            }
        }

        for (q, &(a, b, id, seg)) in parts.iter().enumerate() {
            let prev = q.checked_sub(1).map_or(PH_SIL, |p| parts[p].2);
            let next = parts.get(q + 1).map_or(PH_SIL, |p| p.2);
            ids[a..b].fill([prev, id, next]);
            let Some(seg) = seg else { continue };
            let len = b - a;
            let log_dur = (len as f32 * frame_s + 0.01).ln().clamp(-4.0, 2.0) / 4.0;
            for t in a..b {
                let r = &mut scal[t * FLOW2_FRAME_SCALARS..(t + 1) * FLOW2_FRAME_SCALARS];
                r[1] = 1.0;
                r[2] = if len > 1 { (t - a) as f32 / (len - 1) as f32 } else { 0.0 };
                r[3] = log_dur;
            }
            let Some(k) = seg.syllable else { continue };
            let s = &syl[k];
            let same = |j: Option<usize>| {
                j.and_then(|j| syl.get(j))
                    .filter(|o| o.group == s.group)
                    .map_or(s.midi, |o| o.midi)
            };
            let hz = midi_to_hz(s.midi);
            let vowel = is_vowel_id(id);
            let dp = ((s.midi - same(k.checked_sub(1))) / 12.0).clamp(-2.0, 2.0);
            let dn = ((same(Some(k + 1)) - s.midi) / 12.0).clamp(-2.0, 2.0);
            let (_, g0, g1) = *bounds.iter().find(|x| x.0 == s.group).expect("group has bounds");
            for t in a..b {
                let r = &mut scal[t * FLOW2_FRAME_SCALARS..(t + 1) * FLOW2_FRAME_SCALARS];
                r[0] = (hz.max(20.0) / 220.0).log2().clamp(-3.0, 3.0);
                r[4] = f32::from(stressed(id, s.dur_s));
                r[5] = dp;
                r[6] = if vowel { dn } else { 0.0 };
                r[9] = ((t as f32 * frame_s - g0) / (g1 - g0).max(0.01)).clamp(0.0, 1.0);
                score_hz[t] = hz;
                style[t * STYLE_DIM] = f32::from(s.dur_s > VIBRATO_MIN_S);
            }
        }

        // 1. The frozen trunk reads the score.
        let feats = self.frame_feats(&ids, &singer, &scal, &[]);
        let (enc, pros, _) = self.encode_frame_major(&feats, n);

        // 2. Draw one take on top of the average performance.
        let d = h.d_model;
        let mut cond = vec![0.0f32; cond_dim(h) * n];
        let sources: [(&[f32], usize); 4] = [
            (&enc, d),
            (&pros, PROS_DIM),
            (&scal, FLOW2_FRAME_SCALARS),
            (&style, STYLE_DIM),
        ];
        let mut base = 0usize;
        for (src, dim) in sources {
            for (t, row) in src.chunks_exact(dim).enumerate() {
                for (c, &v) in row.iter().enumerate() {
                    cond[(base + c) * n + t] = v;
                }
            }
            base += dim;
        }
        let mut rng = Rng::new(params.seed ^ 0x5AFE_C0DE_7A4E_0001);
        let noise: Vec<f32> = (0..TAKE_DIM * n).map(|_| rng.randn() * TAKE_SPREAD).collect();
        let take = perf.draw_take(noise, &cond, n);
        let pitch: Vec<f32> = (0..n)
            .map(|t| pros[t * PROS_DIM] + take[t] / perf.scale[0])
            .collect();
        let loud: Vec<f32> = (0..n)
            .map(|t| pros[t * PROS_DIM + 1] + take[n + t] / perf.scale[1])
            .collect();
        let loud = gaussian_smooth(&loud, LOUDNESS_SMOOTH);

        // 3. The tone trunk hears the score and the take.
        let tone = &perf.tone;
        let singer = tone.resolve_singer_embedding(params.singer_id, &params.singer_blend);
        let mut heard = Vec::with_capacity(n * (TAKE_DIM + perf.noise));
        for (&p, &l) in pitch.iter().zip(&loud) {
            heard.extend([p, l]);
            heard.extend((0..perf.noise).map(|_| rng.randn()));
        }
        let feats = tone.frame_feats(&ids, &singer, &scal, &heard);
        let (_, tone_pros, mel_tm) = tone.encode_frame_major(&feats, n);
        let m = h.n_mels;
        let mut mel = transpose_frame_to_channel(&mel_tm, n, m);
        for (c, row) in mel.chunks_exact_mut(n).enumerate() {
            let (std, mean) = (tone.mel_std[c].max(1e-5), tone.mel_mean[c]);
            for v in row {
                *v = *v * std + mean;
            }
        }
        let mut prosody = pitch;
        prosody.extend_from_slice(&loud);
        prosody.extend((0..n).map(|t| tone_pros[t * PROS_DIM + 2]));
        let (f0_hz, uv) = prosody_to_f0(&prosody, &score_hz, n);
        Ok(FlowOutput {
            n_frames: n,
            mel,
            f0_hz,
            uv,
            prosody,
            dur_scales,
        })
    }

    /// Frame-major conditioning `[T, 3 * ph_dim + singer_dim + scalars + extra]`.
    fn frame_feats(&self, ids: &[[usize; 3]], singer: &[f32], scal: &[f32], extra: &[f32]) -> Vec<f32> {
        let n = ids.len();
        let x = extra.len() / n;
        let mut out = Vec::with_capacity(n * (self.header.cond_in_dim() + x));
        for (t, row) in ids.iter().enumerate() {
            for &p in row {
                out.extend_from_slice(self.phoneme_slice(p));
            }
            out.extend_from_slice(singer);
            out.extend_from_slice(&scal[t * FLOW2_FRAME_SCALARS..(t + 1) * FLOW2_FRAME_SCALARS]);
            out.extend_from_slice(&extra[t * x..(t + 1) * x]);
        }
        out
    }
}

/// Training's stress flag: a full vowel held for 0.24 s or more.
fn stressed(id: usize, note_s: f32) -> bool {
    is_vowel_id(id) && phoneme_to_id("ax") != Some(id) && note_s >= 0.24
}

/// Gaussian smoothing, mirrored at the ends (as `scipy.ndimage.gaussian_filter1d` does).
fn gaussian_smooth(x: &[f32], sigma: f32) -> Vec<f32> {
    let r = (4.0 * sigma + 0.5) as isize;
    let w: Vec<f32> = (-r..=r)
        .map(|i| (-0.5 * (i as f32 / sigma).powi(2)).exp())
        .collect();
    let sum: f32 = w.iter().sum();
    let n = x.len() as isize;
    (0..n)
        .map(|t| {
            let s: f32 = w
                .iter()
                .enumerate()
                .map(|(k, g)| {
                    let i = (t + k as isize - r).rem_euclid(2 * n);
                    g * x[(if i < n { i } else { 2 * n - 1 - i }) as usize]
                })
                .sum();
            s / sum
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flow2::parse_phonemes_score;

    fn conv(rng: &mut Rng, c_in: usize, c_out: usize, k: usize, dilation: usize) -> Conv1d {
        Conv1d {
            c_in,
            c_out,
            kernel_size: k,
            stride: 1,
            padding: (k / 2) * dilation,
            dilation,
            weight: (0..c_in * c_out * k).map(|_| rng.randn() * 0.05).collect(),
            bias: vec![0.01; c_out],
        }
    }

    fn norm(channels: usize) -> LayerNorm {
        LayerNorm {
            channels,
            eps: FLOW2_LN_EPS,
            weight: vec![1.0; channels],
            bias: vec![0.0; channels],
        }
    }

    fn linear(rng: &mut Rng, a: usize, b: usize) -> Linear {
        Linear {
            in_features: a,
            out_features: b,
            weight: (0..a * b).map(|_| rng.randn() * 0.05).collect(),
            bias: vec![0.0; b],
        }
    }

    /// A tiny random model without Conformer layers, `extra` inputs wider than the score.
    fn tiny(rng: &mut Rng, extra: usize) -> VoxFlow2Model {
        let header = VoxFlow2Header {
            n_singers: 2,
            singer_dim: 4,
            ph_dim: 4,
            d_model: 8,
            n_heads: 2,
            ff_dim: 16,
            conv_k: 3,
            n_layers: 0,
            ref_ch: 8,
            n_mels: 8,
            ..VoxFlow2Header::default()
        };
        VoxFlow2Model {
            mel_mean: vec![-4.0; 8],
            mel_std: vec![2.0; 8],
            singer_emb: vec![0.125; 2 * 4],
            phoneme_emb: (0..header.n_phonemes * 4).map(|i| (i % 7) as f32 * 0.125).collect(),
            dur_in: conv(rng, header.dur_in_dim(), 128, 3, 1),
            dur_blocks: (0..2)
                .map(|_| DilatedResBlock {
                    conv: conv(rng, 128, 128, 3, 1),
                    norm: norm(128),
                })
                .collect(),
            dur_out: conv(rng, 128, 1, 1, 1),
            in_proj: linear(rng, header.cond_in_dim() + extra, 8),
            in_norm: norm(8),
            layers: Vec::new(),
            enc_norm: norm(8),
            pros_head: linear(rng, 8, 3),
            base_mel_head: linear(rng, 8 + 3, 8),
            ref_in: conv(rng, header.ref_in_dim(), 8, 1, 1),
            ref_blocks: [1, 2, 4, 1]
                .iter()
                .map(|&d| DilatedResBlock {
                    conv: conv(rng, 8, 8, 5, d),
                    norm: norm(8),
                })
                .collect(),
            ref_out: conv(rng, 8, 8, 1, 1),
            performer: None,
            header,
        }
    }

    fn with_performer() -> VoxFlow2Model {
        let mut rng = Rng::new(5);
        let mut m = tiny(&mut rng, 0);
        let dilations = vec![1, 3];
        m.performer = Some(Box::new(Performer {
            input: conv(&mut rng, TAKE_DIM + TIME_EMB_DIM + cond_dim(&m.header), 6, 1, 1),
            blocks: dilations
                .iter()
                .map(|&d| DilatedResBlock {
                    conv: conv(&mut rng, 6, 6, 5, d),
                    norm: norm(6),
                })
                .collect(),
            dilations,
            noise: 3,
            scale: [3.5, 2.4],
            output: conv(&mut rng, 6, TAKE_DIM, 1, 1),
            tone: Box::new(tiny(&mut rng, TAKE_DIM + 3)),
        }));
        m
    }

    #[test]
    fn conv5_matches_conv1d() {
        let mut rng = Rng::new(1);
        for (n, d) in [(1, 1), (9, 4), (50, 1), (131, 16)] {
            let c = conv(&mut rng, 7, 5, 5, d);
            let x: Vec<f32> = (0..7 * n).map(|_| rng.randn()).collect();
            let (want, _) = c.forward(&x, n);
            for (a, b) in conv5(&c, &x, n).iter().zip(&want) {
                assert!((a - b).abs() < 1e-5, "n={n} d={d}: {a} vs {b}");
            }
        }
    }

    #[test]
    fn performer_survives_save_and_load() {
        let m = with_performer();
        let bytes = m.to_bytes();
        let back = VoxFlow2Model::from_bytes(&bytes).expect("load");
        assert_eq!(back.performer.as_ref().expect("performer").dilations, vec![1, 3]);
        assert_eq!(back.to_bytes(), bytes);
        assert!(VoxFlow2Model::from_bytes(&bytes[..bytes.len() - 1]).is_err());
        let mut long = bytes;
        long.push(0);
        assert!(VoxFlow2Model::from_bytes(&long).is_err());
    }

    #[test]
    fn same_seed_same_take_and_other_seed_other_take() {
        let m = with_performer();
        let score = parse_phonemes_score("s iy 64 0.6; ng ao 62 1.2; sil 0 0.3").expect("score");
        let p = |seed| Flow2Params {
            seed,
            ..Flow2Params::default()
        };
        let a = m.infer_score(&score, &p(1)).expect("a");
        let b = m.infer_score(&score, &p(1)).expect("b");
        let c = m.infer_score(&score, &p(2)).expect("c");
        assert_eq!(a.n_frames, 420);
        assert_eq!(a.mel, b.mel);
        assert_ne!(a.prosody, c.prosody);
        assert!(a.mel.iter().chain(&a.f0_hz).all(|v| v.is_finite()));
    }

    #[test]
    fn vowels_land_on_the_beat_and_consonants_before_it() {
        let m = with_performer();
        let score = parse_phonemes_score("sil 0 0.5; g r ey s 69 1.0; s w iy t 65 1.0; sil 0 0.2")
            .expect("score");
        let (segs, syl, total, _) = m.sung_timeline(&score, &[0.125; 4]);
        assert!((total - 2.7).abs() < 1e-4);
        assert_eq!(syl.len(), 2);
        let vowels: Vec<&Segment> = segs.iter().filter(|s| is_vowel_id(s.ph_id)).collect();
        assert!((vowels[0].start_s - 0.5).abs() < 1e-4);
        assert!((vowels[1].start_s - 1.5).abs() < 1e-4);
        assert!(segs[0].start_s < 0.5 && segs[0].start_s >= 0.0);
        for w in segs.windows(2) {
            assert!(w[1].start_s >= w[0].end_s - 1e-4, "{w:?}");
        }
        assert!((segs.last().expect("segments").end_s - 2.5).abs() < 1e-4);
    }

    #[test]
    fn a_score_that_starts_with_a_consonant_starts_at_zero() {
        let m = with_performer();
        let score = parse_phonemes_score("s iy 64 0.6").expect("score");
        let (segs, _, _, _) = m.sung_timeline(&score, &[0.125; 4]);
        assert!(segs.iter().all(|s| s.start_s >= 0.0 && s.end_s >= s.start_s));
    }

    #[test]
    fn a_syllable_over_two_notes_closes_on_the_last() {
        let score = parse_phonemes_score("z ih ng 69 0.3; ih 65 0.3; g r ey s 69 1").expect("score");
        let (syl, _, _) = syllables_of(&score);
        assert!(syl[0].coda.is_empty());
        assert_eq!(syl[1].coda, vec![phoneme_to_id("ng").expect("ng")]);
        assert_eq!(syl[2].coda.len(), 1);
    }

    #[test]
    fn a_hum_and_a_lone_rest_do_not_panic() {
        let m = with_performer();
        for s in ["m 60 0.5", "sil 0 0.2", "br 0 0.4; ah 60 0.05"] {
            let score = parse_phonemes_score(s).expect("score");
            m.infer_score(&score, &Flow2Params::default()).expect(s);
        }
    }
}
