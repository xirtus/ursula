//! `VOXFLOW1` Acoustic & Prosody OT-CFM Loader and Pure-Rust Inference Runtime.
//!
//! Binary format (`VOXFLOW1`) matching `neural/nsf_flow/train_flow_acoustic.py` byte-for-byte:
//! - 48-byte little-endian header `<8s10I`:
//!   `magic = b"VOXFLOW1"`,
//!   `[n_singers=8, n_phonemes=42, cond_dim=64, pros_ch=64, mel_ch=128, n_mels=80,
//!     pros_steps=4, mel_steps=6, sample_rate=48000, hop_length=240]`
//! - Sequential tensors (`f16` weights/embeddings decoded to `f32`, `f32` biases/LayerNorm/stats):
//!   1. `singer_emb [n_singers, 16]` (f16)
//!   2. `phoneme_emb [n_phonemes, 24]` (f16)
//!   3. Duration Net: `dur_c1 (92->64, k=3, pad=1)`, `dur_c2 (64->64, k=3, pad=1)`, `dur_out (64->1, k=1)`
//!   4. Condition Encoder: `cond_proj (98->cond_dim, k=1)`
//!   5. Prosody OT-CFM: `pros_in (83->pros_ch, k=1)`, 4x `DilatedResBlock(ch=64, k=5, d=[1,2,4,8])`, `pros_out (64->3, k=1)`
//!   6. Mel OT-CFM: `mel_in (163->mel_ch, k=1)`, 6x `DilatedResBlock(ch=128, k=5, d=[1,2,4,8,2,4])`, `mel_out (128->80, k=1)`
//!   7. `mel_mean [n_mels]` (f32), `mel_std [n_mels]` (f32)

use std::fs;
use std::path::Path;

use crate::finish::VoiceFinish;
use crate::f16::{read_f16_vec, read_f32_vec, read_u32, write_f16_slice, write_f32_slice};
use crate::g2p::{
    default_phoneme_duration_s, is_pause_id, is_vowel_id, lyric_to_phonemes_lang, phoneme_to_id,
    phonemes_to_ursula_ids, word_to_syllables, id_to_phoneme, PH_BR, PH_SIL,
};
use crate::nn::{silu_inplace, Conv1d, DilatedResBlock, Rng};

pub const VOXFLOW1_MAGIC: &[u8; 8] = b"VOXFLOW1";
pub const VOXFLOW1_HEADER_BYTES: usize = 48;

pub const SINGER_EMB_DIM: usize = 16;
pub const PHONEME_EMB_DIM: usize = 24;
pub const DUR_IN_DIM: usize = 92; // 3*24 + 16 + 4
pub const DUR_HIDDEN_DIM: usize = 64;
pub const COND_IN_DIM: usize = 98; // 3*24 + 16 + 10
pub const TIME_EMB_DIM: usize = 16;
pub const PROS_DIM: usize = 3;
pub const PROS_DILATIONS: [usize; 4] = [1, 2, 4, 8];
pub const MEL_DILATIONS: [usize; 6] = [1, 2, 4, 8, 2, 4];

/// Canonical 29-singer roster (`0..7` Ref Synth, `8..19` NUS-48E real human singers,
/// `20..21` GTSinger real human singers, `22..28` custom character voices).
pub const SINGERS: [&str; 29] = [
    "laura",
    "owen",
    "marcus",
    "nina",
    "theo",
    "henry",
    "ivy",
    "grace",
    "nus48e_ADIZ",
    "nus48e_JLEE",
    "nus48e_JTAN",
    "nus48e_KENN",
    "nus48e_MCUR",
    "nus48e_MPOL",
    "nus48e_MPUR",
    "nus48e_NJAT",
    "nus48e_PMAR",
    "nus48e_SAMF",
    "nus48e_VKOW",
    "nus48e_ZHIY",
    "gtsinger_EN-Alto-1",
    "gtsinger_EN-Tenor-1",
    "custom_anyone",
    "custom_silence",
    "custom_want",
    "custom_hereboy",
    "custom_mystic",
    "custom_weekend",
    "custom_snalla",
];

/// Voices saved in shells, scores and scripts under earlier names, as FNV-1a hashes of
/// the lower-case name with `-` written as `_`.
const EARLIER_NAMES: [(u64, usize); 29] = [
    (0x4930_c809_d9da_caee, 0),
    (0x00cc_22cb_d8fd_9ba7, 0),
    (0x4d69_238a_3881_854d, 1),
    (0x59f7_c83a_4ae5_6720, 1),
    (0x3f4b_a798_1381_0103, 2),
    (0x8c76_c401_3bb8_786e, 2),
    (0x2c2b_f8ec_f229_81d4, 3),
    (0x5bb7_9c4f_ba14_2405, 3),
    (0x76f0_2d93_b981_6985, 4),
    (0x0d30_fba2_c413_3e86, 4),
    (0xadf3_32f2_b87e_f472, 5),
    (0x31d9_531b_d020_1c1b, 6),
    (0x2110_da19_2550_6d9c, 6),
    (0xa4e7_c962_0891_7c44, 7),
    (0x9fee_7e98_2041_f75d, 22),
    (0xc670_8745_8b3d_8cfe, 23),
    (0x9482_2de2_7baa_e751, 24),
    (0x5b09_165d_5c5a_dc59, 25),
    (0x149e_f300_05d9_5c4e, 26),
    (0x7185_7127_71a1_9f94, 27),
    (0x3870_46c9_6685_6854, 28),
    (0x2fd9_af87_502d_27b8, 0),
    (0x1ccf_ba92_2ff4_18af, 1),
    (0xec49_83d1_a541_2716, 2),
    (0xca82_06c3_1c69_15e5, 3),
    (0x7f8c_0ebe_8ad6_8f06, 4),
    (0xc164_64a9_8153_06e2, 5),
    (0x82bb_3682_89e4_3b96, 6),
    (0xf931_3fee_2f34_0b61, 7),
];

fn earlier_name_id(norm: &str) -> Option<usize> {
    let hash = norm.bytes().fold(0xcbf2_9ce4_8422_2325_u64, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
    });
    EARLIER_NAMES
        .iter()
        .find(|&&(known, _)| known == hash)
        .map(|&(_, id)| id)
}

/// Resolve singer name (full slug, short alias, or numeric index `0..28`) to a singer ID.
pub fn resolve_singer_id(name_or_id: &str) -> Result<usize, String> {
    let s = name_or_id.trim().to_ascii_lowercase();
    if let Ok(id) = s.parse::<usize>() {
        return Ok(id);
    }
    for (idx, &canonical) in SINGERS.iter().enumerate() {
        if s == canonical.to_ascii_lowercase() {
            return Ok(idx);
        }
    }
    let norm = s.replace('-', "_");
    match norm.as_str() {
        "adiz" => Ok(8),
        "jlee" => Ok(9),
        "jtan" => Ok(10),
        "kenn" => Ok(11),
        "mcur" => Ok(12),
        "mpol" => Ok(13),
        "mpur" => Ok(14),
        "njat" => Ok(15),
        "pmar" => Ok(16),
        "samf" => Ok(17),
        "vkow" => Ok(18),
        "zhiy" => Ok(19),
        "en_alto_1" | "gtsinger_en_alto_1" | "alto" => Ok(20),
        "en_tenor_1" | "gtsinger_en_tenor_1" | "tenor" => Ok(21),
        "anyone" => Ok(22),
        "silence" => Ok(23),
        "want" => Ok(24),
        "hereboy" | "here_boy" => Ok(25),
        "mystic" | "mystic_mormon" => Ok(26),
        "weekend" => Ok(27),
        "snalla" | "skynda" => Ok(28),
        _ => earlier_name_id(&norm).ok_or_else(|| {
            format!(
                "unknown singer '{}'; expected a singer name/alias or numeric index 0..{}",
                name_or_id,
                SINGERS.len() - 1
            )
        }),
    }
}

/// 48-byte `VOXFLOW1` header metadata.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VoxFlowHeader {
    pub n_singers: usize,
    pub n_phonemes: usize,
    pub cond_dim: usize,
    pub pros_ch: usize,
    pub mel_ch: usize,
    pub n_mels: usize,
    pub pros_blocks: usize,
    pub mel_blocks: usize,
    pub sample_rate: usize,
    pub hop_length: usize,
}

impl Default for VoxFlowHeader {
    fn default() -> Self {
        Self {
            n_singers: 8,
            n_phonemes: 42,
            cond_dim: 64,
            pros_ch: 64,
            mel_ch: 128,
            n_mels: 80,
            pros_blocks: 4,
            mel_blocks: 6,
            sample_rate: 48_000,
            hop_length: 240,
        }
    }
}

/// A single phoneme event in a musical score before frame expansion.
#[derive(Clone, Debug)]
pub struct ScorePhoneme {
    pub ph_id: usize,
    pub midi: f32,
    pub base_dur_s: f32,
    pub note_dur_s: f32,
    pub stress: f32,
    pub is_phrase_end: bool,
    pub note_index: usize,
}

/// Sung length of a consonant before its vowel, in seconds.
///
/// `s sh t d m n l w y dh g` are measured on eight reference singers (time from the start of the
/// consonant to the beat); the rest follow the nearest measured sound.
fn onset_duration_s(ph_id: usize) -> f32 {
    match id_to_phoneme(ph_id) {
        "s" | "sh" => 0.155,
        "ch" | "f" | "th" => 0.13,
        "t" | "k" | "p" => 0.11,
        "z" | "zh" | "jh" => 0.10,
        "m" | "n" | "ng" | "hh" => 0.08,
        "l" | "r" | "v" | "b" | "g" => 0.07,
        "w" | "y" | "dh" => 0.06,
        "d" => 0.05,
        _ => 0.08,
    }
}

/// Put every vowel on its beat, the way singers do: the consonants that open a note are sung just
/// before it, in time taken from the end of the previous note or rest.
///
/// The total length of the score never changes. A consonant that opens the score has nothing to
/// borrow from and stays inside its note.
pub fn sing_vowels_on_the_beat(score: &mut [ScorePhoneme]) {
    let is_cons = |sp: &ScorePhoneme| !is_vowel_id(sp.ph_id) && !is_pause_id(sp.ph_id);
    let mut i = 0usize;
    while i < score.len() {
        let mut vowel = i;
        while vowel < score.len()
            && is_cons(&score[vowel])
            && score[vowel].note_index == score[i].note_index
        {
            vowel += 1;
        }
        let opens_note = i == 0 || score[i - 1].note_index != score[i].note_index
            || is_pause_id(score[i - 1].ph_id);
        let has_vowel = vowel < score.len()
            && is_vowel_id(score[vowel].ph_id)
            && score[vowel].note_index == score[i].note_index;
        if vowel == i || !opens_note || !has_vowel {
            i = vowel.max(i + 1);
            continue;
        }

        let inside: f32 = score[i..vowel].iter().map(|sp| sp.base_dur_s).sum();
        // Consonants in a cluster overlap, so each is shorter than on its own.
        let cluster = if vowel - i > 1 { 0.75 } else { 1.0 };
        let want: f32 =
            cluster * score[i..vowel].iter().map(|sp| onset_duration_s(sp.ph_id)).sum::<f32>();

        let donor = score[..i].iter().rposition(|sp| !is_cons(sp));
        let spare = donor.map_or(0.0, |d| {
            let have = score[d].base_dur_s;
            if is_pause_id(score[d].ph_id) {
                have - 0.03
            } else {
                (0.45 * have).min(have - 0.06)
            }
        });
        let before = want.min(spare.max(0.0));
        // Too little room before the beat: the rest comes out of the note itself, up to a point.
        let from_note = (0.6 * want - before)
            .max(0.0)
            .min((0.45 * score[vowel].base_dur_s + inside).min(0.45 * score[vowel].note_dur_s));
        if let Some(d) = donor {
            score[d].base_dur_s -= before;
        }
        score[vowel].base_dur_s += inside - from_note;
        let scale = (before + from_note) * cluster / want;
        for sp in &mut score[i..vowel] {
            sp.base_dur_s = scale * onset_duration_s(sp.ph_id);
        }
        i = vowel + 1;
    }
}

/// Expression and synthesis controls for `VoxFlowModel::infer_score`.
#[derive(Clone, Debug)]
pub struct FlowParams {
    pub singer_id: usize,
    pub seed: u64,
    pub breath: f32,
    pub tension: f32,
    pub prosody_steps: usize,
    pub mel_steps: usize,
    pub init_sigma: f32,
}

impl Default for FlowParams {
    fn default() -> Self {
        Self {
            singer_id: 0,
            seed: 42,
            breath: 0.2,
            tension: 0.0,
            prosody_steps: 4,
            mel_steps: 6,
            init_sigma: 0.5,
        }
    }
}

/// Output of `VOXFLOW1` acoustic + prosody inference.
#[derive(Clone, Debug)]
pub struct FlowOutput {
    /// Number of acoustic frames `T` (each frame = `hop_length` samples = 5 ms at 48 kHz).
    pub n_frames: usize,
    /// Denormalized log-mel spectrogram in channel-major layout `[n_mels, T]`.
    pub mel: Vec<f32>,
    /// Continuous F0 contour in Hz `[T]` (`0.0` on unvoiced frames).
    pub f0_hz: Vec<f32>,
    /// Voicing flag per frame `[T]` (`true` = voiced).
    pub uv: Vec<bool>,
    /// Raw OT-CFM prosody channels `[3, T]`: `[df0_st/3.0, log_energy_norm, uv_logit]`.
    pub prosody: Vec<f32>,
    /// Predicted per-phoneme duration multipliers `[N_ph]`.
    pub dur_scales: Vec<f32>,
    /// How many frames each phoneme of the score is sung for `[N_ph]`; together `n_frames`.
    pub ph_frames: Vec<usize>,
    /// Finishing settings of the voice that sang this, for the vocoder.
    pub finish: Option<VoiceFinish>,
}

/// When each sound of a sung line begins and ends, for a face that sings along: a first line
/// `sound,start_s,end_s`, then one line per sound with its ARPAbet name (`sil` and `br` too).
///
/// `ph_frames` are the frames each phoneme of `score` was sung for ([`FlowOutput::ph_frames`]).
pub fn sounds_csv(score: &[ScorePhoneme], ph_frames: &[usize], frame_s: f64) -> String {
    let mut out = String::from("sound,start_s,end_s\n");
    let mut at = 0usize;
    for (sp, n) in score.iter().zip(ph_frames) {
        let (start, end) = (at as f64 * frame_s, (at + n) as f64 * frame_s);
        out.push_str(&format!("{},{start:.3},{end:.3}\n", id_to_phoneme(sp.ph_id)));
        at += n;
    }
    out
}

/// Pure-Rust `VOXFLOW1` OT-CFM acoustic model.
#[derive(Clone, Debug)]
pub struct VoxFlowModel {
    pub header: VoxFlowHeader,
    pub singer_emb: Vec<f32>,  // [n_singers, 16]
    pub phoneme_emb: Vec<f32>, // [n_phonemes, 24]
    pub dur_c1: Conv1d,        // 92 -> 64, k=3, pad=1
    pub dur_c2: Conv1d,        // 64 -> 64, k=3, pad=1
    pub dur_out: Conv1d,       // 64 -> 1, k=1
    pub cond_proj: Conv1d,     // 98 -> cond_dim(64), k=1
    pub pros_in: Conv1d,       // (3 + 16 + cond_dim = 83) -> pros_ch(64), k=1
    pub pros_blocks: Vec<DilatedResBlock>,
    pub pros_out: Conv1d,      // pros_ch(64) -> 3, k=1
    pub mel_in: Conv1d,        // (n_mels + 16 + cond_dim + 3 = 163) -> mel_ch(128), k=1
    pub mel_blocks: Vec<DilatedResBlock>,
    pub mel_out: Conv1d,       // mel_ch(128) -> n_mels(80), k=1
    pub mel_mean: Vec<f32>,    // [n_mels]
    pub mel_std: Vec<f32>,     // [n_mels]
}

impl VoxFlowModel {
    /// Load a `VOXFLOW1` binary model from disk.
    pub fn from_file<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let data = fs::read(path.as_ref())
            .map_err(|e| format!("failed to read VOXFLOW1 file {:?}: {}", path.as_ref(), e))?;
        Self::from_bytes(&data)
    }

    /// Parse a `VOXFLOW1` binary buffer in exact sequential order.
    pub fn from_bytes(data: &[u8]) -> Result<Self, String> {
        if data.len() < VOXFLOW1_HEADER_BYTES {
            return Err(format!(
                "VOXFLOW1 buffer too short: {} bytes (need >= {})",
                data.len(),
                VOXFLOW1_HEADER_BYTES
            ));
        }
        if &data[0..8] != VOXFLOW1_MAGIC {
            return Err(format!(
                "invalid VOXFLOW1 magic: {:?} (expected {:?})",
                &data[0..8],
                VOXFLOW1_MAGIC
            ));
        }
        let mut cur = 8usize;
        let header = VoxFlowHeader {
            n_singers: read_u32(data, &mut cur)? as usize,
            n_phonemes: read_u32(data, &mut cur)? as usize,
            cond_dim: read_u32(data, &mut cur)? as usize,
            pros_ch: read_u32(data, &mut cur)? as usize,
            mel_ch: read_u32(data, &mut cur)? as usize,
            n_mels: read_u32(data, &mut cur)? as usize,
            pros_blocks: read_u32(data, &mut cur)? as usize,
            mel_blocks: read_u32(data, &mut cur)? as usize,
            sample_rate: read_u32(data, &mut cur)? as usize,
            hop_length: read_u32(data, &mut cur)? as usize,
        };
        debug_assert_eq!(cur, VOXFLOW1_HEADER_BYTES);

        if header.pros_blocks != PROS_DILATIONS.len() {
            return Err(format!(
                "unsupported VOXFLOW1 pros_blocks={} (expected {})",
                header.pros_blocks,
                PROS_DILATIONS.len()
            ));
        }
        if header.mel_blocks != MEL_DILATIONS.len() {
            return Err(format!(
                "unsupported VOXFLOW1 mel_blocks={} (expected {})",
                header.mel_blocks,
                MEL_DILATIONS.len()
            ));
        }

        let singer_emb = read_f16_vec(data, &mut cur, header.n_singers * SINGER_EMB_DIM)?;
        let phoneme_emb = read_f16_vec(data, &mut cur, header.n_phonemes * PHONEME_EMB_DIM)?;

        // Duration Net: 92 -> 64 (k=3,p=1) -> 64 (k=3,p=1) -> 1 (k=1)
        let dur_c1 = Conv1d::read(data, &mut cur, DUR_IN_DIM, DUR_HIDDEN_DIM, 3, 1, 1, 1)?;
        let dur_c2 = Conv1d::read(data, &mut cur, DUR_HIDDEN_DIM, DUR_HIDDEN_DIM, 3, 1, 1, 1)?;
        let dur_out = Conv1d::read(data, &mut cur, DUR_HIDDEN_DIM, 1, 1, 1, 0, 1)?;

        // Condition Encoder: 98 -> cond_dim (k=1)
        let cond_proj = Conv1d::read(data, &mut cur, COND_IN_DIM, header.cond_dim, 1, 1, 0, 1)?;

        // Prosody OT-CFM: (3 + 16 + cond_dim = 83) -> pros_ch -> 4x ResBlock -> 3
        let pros_in_dim = PROS_DIM + TIME_EMB_DIM + header.cond_dim;
        let pros_in = Conv1d::read(data, &mut cur, pros_in_dim, header.pros_ch, 1, 1, 0, 1)?;
        let mut pros_blocks = Vec::with_capacity(header.pros_blocks);
        for &d in &PROS_DILATIONS {
            pros_blocks.push(DilatedResBlock::read(data, &mut cur, header.pros_ch, 5, d)?);
        }
        let pros_out = Conv1d::read(data, &mut cur, header.pros_ch, PROS_DIM, 1, 1, 0, 1)?;

        // Mel OT-CFM: (n_mels + 16 + cond_dim + 3 = 163) -> mel_ch -> 6x ResBlock -> n_mels
        let mel_in_dim = header.n_mels + TIME_EMB_DIM + header.cond_dim + PROS_DIM;
        let mel_in = Conv1d::read(data, &mut cur, mel_in_dim, header.mel_ch, 1, 1, 0, 1)?;
        let mut mel_blocks = Vec::with_capacity(header.mel_blocks);
        for &d in &MEL_DILATIONS {
            mel_blocks.push(DilatedResBlock::read(data, &mut cur, header.mel_ch, 5, d)?);
        }
        let mel_out = Conv1d::read(data, &mut cur, header.mel_ch, header.n_mels, 1, 1, 0, 1)?;

        let mel_mean = read_f32_vec(data, &mut cur, header.n_mels)?;
        let mel_std = read_f32_vec(data, &mut cur, header.n_mels)?;

        if cur != data.len() {
            return Err(format!(
                "VOXFLOW1 trailing bytes: parsed {} bytes, file has {} bytes",
                cur,
                data.len()
            ));
        }

        Ok(Self {
            header,
            singer_emb,
            phoneme_emb,
            dur_c1,
            dur_c2,
            dur_out,
            cond_proj,
            pros_in,
            pros_blocks,
            pros_out,
            mel_in,
            mel_blocks,
            mel_out,
            mel_mean,
            mel_std,
        })
    }

    /// Serialize this model to exact `VOXFLOW1` binary format.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(VOXFLOW1_MAGIC);
        let h = &self.header;
        for &v in &[
            h.n_singers as u32,
            h.n_phonemes as u32,
            h.cond_dim as u32,
            h.pros_ch as u32,
            h.mel_ch as u32,
            h.n_mels as u32,
            h.pros_blocks as u32,
            h.mel_blocks as u32,
            h.sample_rate as u32,
            h.hop_length as u32,
        ] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        debug_assert_eq!(out.len(), VOXFLOW1_HEADER_BYTES);

        write_f16_slice(&mut out, &self.singer_emb);
        write_f16_slice(&mut out, &self.phoneme_emb);

        self.dur_c1.write(&mut out);
        self.dur_c2.write(&mut out);
        self.dur_out.write(&mut out);

        self.cond_proj.write(&mut out);

        self.pros_in.write(&mut out);
        for blk in &self.pros_blocks {
            blk.write(&mut out);
        }
        self.pros_out.write(&mut out);

        self.mel_in.write(&mut out);
        for blk in &self.mel_blocks {
            blk.write(&mut out);
        }
        self.mel_out.write(&mut out);

        write_f32_slice(&mut out, &self.mel_mean);
        write_f32_slice(&mut out, &self.mel_std);
        out
    }

    #[inline]
    fn singer_slice(&self, singer_id: usize) -> &[f32] {
        let id = singer_id.min(self.header.n_singers.saturating_sub(1));
        &self.singer_emb[id * SINGER_EMB_DIM..(id + 1) * SINGER_EMB_DIM]
    }

    #[inline]
    fn phoneme_slice(&self, ph_id: usize) -> &[f32] {
        let id = ph_id.min(self.header.n_phonemes.saturating_sub(1));
        &self.phoneme_emb[id * PHONEME_EMB_DIM..(id + 1) * PHONEME_EMB_DIM]
    }

    /// Run Duration Net on `[92, N_ph]` features, returning `exp(clamp(out, -0.8, 0.8))`.
    pub fn predict_duration_scales(&self, dur_feats: &[f32], n_ph: usize) -> Vec<f32> {
        if n_ph == 0 {
            return Vec::new();
        }
        let (mut h, _) = self.dur_c1.forward(dur_feats, n_ph);
        silu_inplace(&mut h);
        let (mut h, _) = self.dur_c2.forward(&h, n_ph);
        silu_inplace(&mut h);
        let (raw, _) = self.dur_out.forward(&h, n_ph);
        raw.into_iter().map(|v| v.clamp(-0.8, 0.8).exp()).collect()
    }

    /// Run Condition Encoder `SiLU(cond_proj(frame_feats))` on `[98, T]` -> `[cond_dim, T]`.
    pub fn encode_condition(&self, frame_feats: &[f32], n_frames: usize) -> Vec<f32> {
        let (mut cond, _) = self.cond_proj.forward(frame_feats, n_frames);
        silu_inplace(&mut cond);
        cond
    }

    /// Evaluate Prosody OT-CFM vector field `v_prosody(x_t, t, cond)`.
    /// Concatenation order matches PyTorch `VoxFlowNet::v_prosody`: `[x_t (3), t_emb (16), cond (64)]`.
    pub fn v_prosody(&self, x_t: &[f32], t: f32, cond: &[f32], n_frames: usize) -> Vec<f32> {
        let cond_dim = self.header.cond_dim;
        let in_dim = PROS_DIM + TIME_EMB_DIM + cond_dim;
        let mut inp = vec![0.0f32; in_dim * n_frames];

        inp[0..PROS_DIM * n_frames].copy_from_slice(x_t);
        let t_emb = sinusoidal_time_embedding(t);
        let t_off = PROS_DIM * n_frames;
        for (k, &tv) in t_emb.iter().enumerate() {
            inp[t_off + k * n_frames..t_off + (k + 1) * n_frames].fill(tv);
        }
        let cond_off = (PROS_DIM + TIME_EMB_DIM) * n_frames;
        inp[cond_off..cond_off + cond_dim * n_frames].copy_from_slice(cond);

        let (mut h, _) = self.pros_in.forward(&inp, n_frames);
        silu_inplace(&mut h);
        for blk in &self.pros_blocks {
            h = blk.forward(&h, n_frames);
        }
        let (vel, _) = self.pros_out.forward(&h, n_frames);
        vel
    }

    /// Run 4-step Prosody OT-CFM Euler ODE from seeded `x_0 ~ N(0, sigma^2 I)` (or caller-supplied `x0`).
    /// Returns `[3, T]` = `[df0_st/3.0, log_energy_norm, uv_logit]`.
    pub fn sample_prosody(
        &self,
        cond: &[f32],
        n_frames: usize,
        seed: u64,
        steps: usize,
        init_sigma: f32,
        x0_override: Option<&[f32]>,
    ) -> Vec<f32> {
        let steps = steps.max(1);
        let mut x = if let Some(x0) = x0_override {
            debug_assert_eq!(x0.len(), PROS_DIM * n_frames);
            x0.to_vec()
        } else {
            let mut rng = Rng::new(seed);
            let mut buf = vec![0.0f32; PROS_DIM * n_frames];
            for v in buf.iter_mut() {
                *v = rng.randn() * init_sigma;
            }
            buf
        };

        let dt = 1.0f32 / (steps as f32);
        let cond_dim = self.header.cond_dim;
        let in_dim = PROS_DIM + TIME_EMB_DIM + cond_dim;
        let mut inp = vec![0.0f32; in_dim * n_frames];

        // Copy static cond once into [PROS_DIM + TIME_EMB_DIM .. in_dim]
        let t_off = PROS_DIM * n_frames;
        let cond_off = (PROS_DIM + TIME_EMB_DIM) * n_frames;
        inp[cond_off..cond_off + cond_dim * n_frames].copy_from_slice(cond);

        for step in 0..steps {
            let t = (step as f32) * dt;
            let t_emb = sinusoidal_time_embedding(t);

            inp[0..PROS_DIM * n_frames].copy_from_slice(&x);
            for (k, &tv) in t_emb.iter().enumerate() {
                inp[t_off + k * n_frames..t_off + (k + 1) * n_frames].fill(tv);
            }

            let (mut h, _) = self.pros_in.forward(&inp, n_frames);
            silu_inplace(&mut h);
            for blk in &self.pros_blocks {
                h = blk.forward(&h, n_frames);
            }
            let (vel, _) = self.pros_out.forward(&h, n_frames);

            for (xi, &vi) in x.iter_mut().zip(vel.iter()) {
                *xi += dt * vi;
            }
        }
        x
    }

    /// Run 6-step Mel OT-CFM Euler ODE from seeded `x_0 ~ N(0, sigma^2 I)` (or caller-supplied `x0`),
    /// followed by denormalization `mel = x * mel_std + mel_mean`.
    /// Concatenation order matches PyTorch `VoxFlowNet::v_mel`: `[x_t (80), t_emb (16), cond (64), prosody (3)]`.
    /// Returns `[n_mels, T]`.
    pub fn sample_mel(
        &self,
        cond: &[f32],
        prosody: &[f32],
        n_frames: usize,
        seed: u64,
        steps: usize,
        init_sigma: f32,
        x0_override: Option<&[f32]>,
    ) -> Vec<f32> {
        let steps = steps.max(1);
        let n_mels = self.header.n_mels;
        let cond_dim = self.header.cond_dim;

        let mut x = if let Some(x0) = x0_override {
            debug_assert_eq!(x0.len(), n_mels * n_frames);
            x0.to_vec()
        } else {
            let mut rng = Rng::new(seed ^ 0xA5A5_5A5A_1357_9BDF);
            let mut buf = vec![0.0f32; n_mels * n_frames];
            for v in buf.iter_mut() {
                *v = rng.randn() * init_sigma;
            }
            buf
        };

        let dt = 1.0f32 / (steps as f32);
        let in_dim = n_mels + TIME_EMB_DIM + cond_dim + PROS_DIM;
        let mut inp = vec![0.0f32; in_dim * n_frames];

        // Static cond + prosody channels: [x_t, t_emb, cond, prosody]
        let t_off = n_mels * n_frames;
        let cond_off = (n_mels + TIME_EMB_DIM) * n_frames;
        let pros_off = (n_mels + TIME_EMB_DIM + cond_dim) * n_frames;
        inp[cond_off..cond_off + cond_dim * n_frames].copy_from_slice(cond);
        inp[pros_off..pros_off + PROS_DIM * n_frames].copy_from_slice(prosody);

        for step in 0..steps {
            let t = (step as f32) * dt;
            let t_emb = sinusoidal_time_embedding(t);

            inp[0..n_mels * n_frames].copy_from_slice(&x);
            for (k, &tv) in t_emb.iter().enumerate() {
                inp[t_off + k * n_frames..t_off + (k + 1) * n_frames].fill(tv);
            }

            let (mut h, _) = self.mel_in.forward(&inp, n_frames);
            silu_inplace(&mut h);
            for blk in &self.mel_blocks {
                h = blk.forward(&h, n_frames);
            }
            let (vel, _) = self.mel_out.forward(&h, n_frames);

            for (xi, &vi) in x.iter_mut().zip(vel.iter()) {
                *xi += dt * vi;
            }
        }

        // Denormalize: mel = x * mel_std + mel_mean
        for m in 0..n_mels {
            let mean = self.mel_mean[m];
            let std = self.mel_std[m];
            let row = &mut x[m * n_frames..(m + 1) * n_frames];
            for v in row.iter_mut() {
                *v = *v * std + mean;
            }
        }
        x
    }

    /// Full end-to-end `VOXFLOW1` inference from a phoneme score:
    /// 1. Duration Net predicts phoneme duration scales `exp(clamp(out, -0.8, 0.8))`.
    /// 2. Expand phonemes to 5 ms (`hop_length=240`) frame conditioning `[98, T]`.
    /// 3. Condition Encoder -> `cond [64, T]`.
    /// 4. 4-step Prosody OT-CFM -> `[df0_st/3.0, log_energy_norm, uv_logit]`.
    /// 5. 6-step Mel OT-CFM -> denormalized `mel [80, T]`.
    /// 6. Decode continuous `f0_hz[T]` from `score_f0`, `df0_st = 3.0 * prosody[0]`, and `uv = prosody[2] > 0`.
    pub fn infer_score(
        &self,
        score: &[ScorePhoneme],
        params: &FlowParams,
    ) -> Result<FlowOutput, String> {
        if score.is_empty() {
            return Err("score must contain at least one phoneme".to_string());
        }
        let n_ph = score.len();
        let singer_vec = self.singer_slice(params.singer_id);

        // 1. Assemble Duration Net features [92, N_ph] matching train_flow_acoustic.py:
        //    [prev_ph(24), cur_ph(24), next_ph(24), singer(16), dur_scalars(4)]
        //    dur_scalars = [clamp(ln(max(note_dur, 0.02)), -4.0, 2.5), stress, is_consonant, is_phrase_end]
        let mut dur_feats = vec![0.0f32; DUR_IN_DIM * n_ph];
        for (i, sp) in score.iter().enumerate() {
            let prev_id = if i > 0 { score[i - 1].ph_id } else { PH_SIL };
            let next_id = if i + 1 < n_ph {
                score[i + 1].ph_id
            } else {
                PH_SIL
            };
            let prev_vec = self.phoneme_slice(prev_id);
            let curr_vec = self.phoneme_slice(sp.ph_id);
            let next_vec = self.phoneme_slice(next_id);

            for c in 0..24 {
                dur_feats[c * n_ph + i] = prev_vec[c];
                dur_feats[(24 + c) * n_ph + i] = curr_vec[c];
                dur_feats[(48 + c) * n_ph + i] = next_vec[c];
            }
            for c in 0..16 {
                dur_feats[(72 + c) * n_ph + i] = singer_vec[c];
            }
            let is_cons = if !is_vowel_id(sp.ph_id) && !is_pause_id(sp.ph_id) {
                1.0
            } else {
                0.0
            };
            dur_feats[88 * n_ph + i] = sp.note_dur_s.max(0.02).ln().clamp(-4.0, 2.5);
            dur_feats[89 * n_ph + i] = sp.stress;
            dur_feats[90 * n_ph + i] = is_cons;
            dur_feats[91 * n_ph + i] = if sp.is_phrase_end { 1.0 } else { 0.0 };
        }

        let dur_scales = self.predict_duration_scales(&dur_feats, n_ph);

        // 2. Convert scaled phoneme durations into frame counts (each frame = hop_length / sr = 5 ms)
        let frame_s = (self.header.hop_length as f32) / (self.header.sample_rate as f32);
        let mut ph_frames = Vec::with_capacity(n_ph);
        let mut total_frames = 0usize;
        for (i, sp) in score.iter().enumerate() {
            let scaled_s = if is_pause_id(sp.ph_id) {
                sp.base_dur_s
            } else {
                sp.base_dur_s * dur_scales[i]
            };
            let nf = ((scaled_s / frame_s).round() as usize).max(2);
            ph_frames.push(nf);
            total_frames += nf;
        }

        // Precompute neighbor pitched MIDI values for delta_f0_prev / delta_f0_next
        let mut prev_midi = vec![0.0f32; n_ph];
        let mut next_midi = vec![0.0f32; n_ph];
        let mut last_m = 0.0f32;
        for i in 0..n_ph {
            prev_midi[i] = if last_m > 0.0 { last_m } else { score[i].midi };
            if score[i].midi > 0.0 {
                last_m = score[i].midi;
            }
        }
        let mut nxt_m = 0.0f32;
        for i in (0..n_ph).rev() {
            next_midi[i] = if nxt_m > 0.0 { nxt_m } else { score[i].midi };
            if score[i].midi > 0.0 {
                nxt_m = score[i].midi;
            }
        }

        // Assemble frame-level condition features [98, T] matching train_flow_acoustic.py:
        //   [prev_ph(24), cur_ph(24), next_ph(24), singer(16), scalars(10)]
        //   scalars = [log2(f0/220) clamped [-3,3], note_active, rel_pos, clamp(ln(dur+0.01),-4,2)/4,
        //              stress, dp/12, dn/12, breathiness, tension, phrase_pos]
        let mut frame_feats = vec![0.0f32; COND_IN_DIM * total_frames];
        let mut score_f0_hz = vec![0.0f32; total_frames];

        let mut t_cur = 0usize;
        for (i, sp) in score.iter().enumerate() {
            let nf = ph_frames[i];
            let prev_id = if i > 0 { score[i - 1].ph_id } else { PH_SIL };
            let next_id = if i + 1 < n_ph {
                score[i + 1].ph_id
            } else {
                PH_SIL
            };
            let prev_vec = self.phoneme_slice(prev_id);
            let curr_vec = self.phoneme_slice(sp.ph_id);
            let next_vec = self.phoneme_slice(next_id);

            let is_active = sp.ph_id != PH_SIL && (sp.midi > 0.0 || sp.ph_id == PH_BR);
            let dur_s = (nf as f32) * frame_s;
            let log_dur_norm = (dur_s + 0.01).ln().clamp(-4.0, 2.0) / 4.0;
            let f0_score = if sp.midi > 0.0 && !is_pause_id(sp.ph_id) {
                midi_to_hz(sp.midi)
            } else {
                0.0
            };
            let log2_f0 = if f0_score > 0.0 {
                (f0_score.max(20.0) / 220.0).log2().clamp(-3.0, 3.0)
            } else {
                0.0
            };
            let dp = if sp.midi > 0.0 {
                ((sp.midi - prev_midi[i]) / 12.0).clamp(-2.0, 2.0)
            } else {
                0.0
            };
            let dn = if sp.midi > 0.0 {
                ((next_midi[i] - sp.midi) / 12.0).clamp(-2.0, 2.0)
            } else {
                0.0
            };

            for local in 0..nf {
                let t = t_cur + local;
                let rel_pos = if nf > 1 {
                    (local as f32) / ((nf - 1) as f32)
                } else {
                    0.0
                };
                let phrase_pos = if total_frames > 1 {
                    (t as f32) / ((total_frames - 1) as f32)
                } else {
                    0.0
                };

                for c in 0..24 {
                    frame_feats[c * total_frames + t] = prev_vec[c];
                    frame_feats[(24 + c) * total_frames + t] = curr_vec[c];
                    frame_feats[(48 + c) * total_frames + t] = next_vec[c];
                }
                for c in 0..16 {
                    frame_feats[(72 + c) * total_frames + t] = singer_vec[c];
                }

                if is_active {
                    frame_feats[88 * total_frames + t] = log2_f0;
                    frame_feats[89 * total_frames + t] = 1.0;
                    frame_feats[90 * total_frames + t] = rel_pos;
                    frame_feats[91 * total_frames + t] = log_dur_norm;
                    frame_feats[92 * total_frames + t] = sp.stress;
                    frame_feats[93 * total_frames + t] = dp;
                    frame_feats[94 * total_frames + t] = dn;
                    frame_feats[97 * total_frames + t] = phrase_pos;
                }
                // Breathiness and tension are always populated across frames
                frame_feats[95 * total_frames + t] = params.breath.clamp(0.0, 1.0);
                frame_feats[96 * total_frames + t] = params.tension.clamp(-1.0, 1.0);

                score_f0_hz[t] = f0_score;
            }
            t_cur += nf;
        }

        // 3. Condition Encoder
        let cond = self.encode_condition(&frame_feats, total_frames);

        // 4. Prosody OT-CFM (4-step Euler ODE)
        let prosody = self.sample_prosody(
            &cond,
            total_frames,
            params.seed,
            params.prosody_steps,
            params.init_sigma,
            None,
        );

        // 5. Mel OT-CFM (6-step Euler ODE + denormalization)
        let mel = self.sample_mel(
            &cond,
            &prosody,
            total_frames,
            params.seed,
            params.mel_steps,
            params.init_sigma,
            None,
        );

        // 6. Decode continuous F0 contour [T] from prosody[0] (df0_st/3.0), score_f0, and uv = prosody[2] > 0.0
        let (f0_hz, uv) = prosody_to_f0(&prosody, &score_f0_hz, total_frames);

        Ok(FlowOutput {
            n_frames: total_frames,
            mel,
            f0_hz,
            uv,
            prosody,
            dur_scales,
            ph_frames,
            finish: None,
        })
    }
}

/// Exact sinusoidal time embedding: `t_emb[2*k] = sin(2^k * pi * t)`, `t_emb[2*k+1] = cos(2^k * pi * t)` for `k=0..7`.
#[inline]
pub fn sinusoidal_time_embedding(t: f32) -> [f32; TIME_EMB_DIM] {
    let mut out = [0.0f32; TIME_EMB_DIM];
    for k in 0..8 {
        let ang = ((1u32 << k) as f32) * std::f32::consts::PI * t;
        out[2 * k] = ang.sin();
        out[2 * k + 1] = ang.cos();
    }
    out
}

/// Convert MIDI note number to frequency in Hz (`A4 = 69 -> 440.0 Hz`).
#[inline]
pub fn midi_to_hz(midi: f32) -> f32 {
    440.0 * 2.0f32.powf((midi - 69.0) / 12.0)
}

/// Convert `prosody [3, T]` (`[df0_st/3.0, log_energy_norm, uv_logit]`) + `score_f0_hz[T]`
/// into continuous `f0_hz[T]` and `uv[T]`.
pub fn prosody_to_f0(
    prosody: &[f32],
    score_f0_hz: &[f32],
    n_frames: usize,
) -> (Vec<f32>, Vec<bool>) {
    let mut f0_hz = vec![0.0f32; n_frames];
    let mut uv = vec![false; n_frames];
    for t in 0..n_frames {
        let df0_st = (3.0 * prosody[t]).clamp(-12.0, 12.0);
        let uv_logit = prosody[2 * n_frames + t];
        let is_v = (uv_logit > 0.0) && (score_f0_hz[t] > 40.0);
        uv[t] = is_v;
        if is_v {
            let hz = score_f0_hz[t] * 2.0f32.powf(df0_st / 12.0);
            f0_hz[t] = hz.clamp(45.0, 1500.0);
        } else {
            f0_hz[t] = 0.0;
        }
    }
    (f0_hz, uv)
}

/// Detect lyric language automatically from Unicode script / diacritics:
/// - Japanese Hiragana/Katakana (`U+3040..=U+30FF`) -> `"ja"`
/// - Swedish diacritics (`å`, `ä`, `ö`, `Å`, `Ä`, `Ö`) -> `"sv"`
/// - Otherwise -> `"en"`
pub fn detect_lyric_lang(lyrics: &str) -> &'static str {
    let mut has_sv = false;
    for ch in lyrics.chars() {
        if ('\u{3040}'..='\u{30FF}').contains(&ch) {
            return "ja";
        }
        if matches!(ch, 'å' | 'ä' | 'ö' | 'Å' | 'Ä' | 'Ö') {
            has_sv = true;
        }
    }
    if has_sv {
        "sv"
    } else {
        "en"
    }
}

#[inline]
fn normalize_align_lang(lang: &str) -> &'static str {
    match lang.trim().to_ascii_lowercase().as_str() {
        "ja" | "jp" | "japanese" => "ja",
        "sv" | "se" | "swedish" => "sv",
        "en" | "eng" | "english" | "" => "en",
        _ => "en",
    }
}

/// Split a phoneme ID sequence into syllable-sized chunks (maximal onset around each vowel nucleus).
fn split_phoneme_ids_into_syllables(ids: Vec<usize>) -> Vec<Vec<usize>> {
    if ids.is_empty() {
        return Vec::new();
    }
    let vowel_positions: Vec<usize> = ids
        .iter()
        .enumerate()
        .filter_map(|(i, &id)| if is_vowel_id(id) { Some(i) } else { None })
        .collect();
    if vowel_positions.len() <= 1 {
        return vec![ids];
    }

    let mut syllables = Vec::with_capacity(vowel_positions.len());
    let mut start = 0usize;
    for w in 0..vowel_positions.len() - 1 {
        let v1 = vowel_positions[w];
        let v2 = vowel_positions[w + 1];
        let n_between = v2 - v1 - 1;
        let split = if n_between == 0 {
            v2
        } else if n_between == 1 {
            v1 + 1
        } else {
            v2 - 1
        };
        syllables.push(ids[start..split].to_vec());
        start = split;
    }
    syllables.push(ids[start..].to_vec());
    syllables
}

/// Build an aligned phoneme score from lyrics (auto-detecting EN/JA/SV) + MIDI notes (`midi_csv`) + tempo (BPM).
///
/// `midi_csv` supports either:
/// - Plain MIDI note list: `"60,62,64,65,67"` (1 beat per note at `tempo_bpm`), or
/// - MIDI:beats pairs: `"60:1.0,62:0.5,64:1.5,0:0.5"` (MIDI `0` denotes a rest/silence).
pub fn align_lyrics_and_midi(
    lyrics: &str,
    midi_csv: &str,
    tempo_bpm: f32,
) -> Result<Vec<ScorePhoneme>, String> {
    align_lyrics_and_midi_lang(lyrics, midi_csv, tempo_bpm, None)
}

/// Build an aligned phoneme score from lyrics + MIDI notes (`midi_csv`) + tempo (BPM),
/// with optional explicit language override (`"en"`, `"ja"`, `"sv"`). When `lang` is `None`,
/// [`detect_lyric_lang`] selects Japanese for Hiragana/Katakana, Swedish for `å/ä/ö`, or English.
pub fn align_lyrics_and_midi_lang(
    lyrics: &str,
    midi_csv: &str,
    tempo_bpm: f32,
    lang: Option<&str>,
) -> Result<Vec<ScorePhoneme>, String> {
    let beat_s = 60.0 / tempo_bpm.max(20.0);
    let effective_lang = match lang {
        Some(l) if !l.trim().is_empty() => normalize_align_lang(l),
        _ => detect_lyric_lang(lyrics),
    };

    // Parse MIDI notes (midi, dur_s)
    let mut notes: Vec<(f32, f32)> = Vec::new();
    for raw in midi_csv.split(',') {
        let tok = raw.trim();
        if tok.is_empty() {
            continue;
        }
        if let Some((m_str, b_str)) = tok.split_once(':') {
            let m: f32 = m_str
                .trim()
                .parse()
                .map_err(|_| format!("invalid MIDI pitch '{}'", m_str))?;
            let beats: f32 = b_str
                .trim()
                .parse()
                .map_err(|_| format!("invalid beat duration '{}'", b_str))?;
            notes.push((m, (beats * beat_s).max(0.05)));
        } else {
            let m: f32 = tok
                .parse()
                .map_err(|_| format!("invalid MIDI pitch '{}'", tok))?;
            notes.push((m, beat_s));
        }
    }
    if notes.is_empty() {
        return Err("midi_csv must specify at least one MIDI note".to_string());
    }

    // Split lyrics into syllable groups with optional break markers
    let mut syllables: Vec<(Vec<usize>, bool)> = Vec::new();
    for raw_word in lyrics.split_whitespace() {
        let has_break = raw_word.ends_with(',')
            || raw_word.ends_with(';')
            || raw_word.ends_with('.')
            || raw_word.ends_with('!')
            || raw_word.ends_with('?')
            || raw_word.ends_with('、')
            || raw_word.ends_with('。')
            || raw_word.ends_with('！')
            || raw_word.ends_with('？');

        if effective_lang == "en" {
            let word_syls = word_to_syllables(raw_word);
            let n_syls = word_syls.len();
            for (idx, syl) in word_syls.into_iter().enumerate() {
                let ids: Vec<usize> = syl.into_iter().filter_map(phoneme_to_id).collect();
                if !ids.is_empty() {
                    syllables.push((ids, has_break && idx + 1 == n_syls));
                }
            }
        } else {
            let trimmed = raw_word.trim_matches(|c: char| {
                matches!(
                    c,
                    ',' | ';' | '.' | '!' | '?' | '、' | '。' | '！' | '？' | '"' | '「' | '」'
                )
            });
            if trimmed.is_empty() {
                continue;
            }
            let g2p = lyric_to_phonemes_lang(trimmed, effective_lang, None, None);
            let (ids, _warnings) = phonemes_to_ursula_ids(&g2p.phonemes);
            let word_syls = split_phoneme_ids_into_syllables(ids);
            let n_syls = word_syls.len();
            for (idx, syl_ids) in word_syls.into_iter().enumerate() {
                if !syl_ids.is_empty() {
                    syllables.push((syl_ids, has_break && idx + 1 == n_syls));
                }
            }
        }
    }

    let mut out = Vec::new();

    // Phrase-initial studio breath (`br`)
    out.push(ScorePhoneme {
        ph_id: PH_BR,
        midi: 0.0,
        base_dur_s: default_phoneme_duration_s(PH_BR),
        note_dur_s: default_phoneme_duration_s(PH_BR),
        stress: 0.0,
        is_phrase_end: false,
        note_index: 0,
    });

    if syllables.is_empty() {
        let n_notes = notes.len();
        for (ni, &(midi, dur_s)) in notes.iter().enumerate() {
            let ph = if midi <= 0.0 { PH_SIL } else { 2 }; // "aa"
            out.push(ScorePhoneme {
                ph_id: ph,
                midi,
                base_dur_s: dur_s,
                note_dur_s: dur_s,
                stress: if midi > 0.0 { 1.0 } else { 0.0 },
                is_phrase_end: ni + 1 == n_notes,
                note_index: ni + 1,
            });
        }
        return Ok(out);
    }

    // Map syllables to pitched notes (handling rests where midi <= 0)
    let mut syl_idx = 0usize;
    let total_pitched = notes.iter().filter(|&&(m, _)| m > 0.0).count().max(1);
    let mut pitched_seen = 0usize;

    for (ni, &(midi, dur_s)) in notes.iter().enumerate() {
        let note_slot = ni + 1;
        let next_is_rest_or_end = ni + 1 == notes.len() || notes[ni + 1].0 <= 0.0;

        if midi <= 0.0 {
            out.push(ScorePhoneme {
                ph_id: PH_SIL,
                midi: 0.0,
                base_dur_s: dur_s,
                note_dur_s: dur_s,
                stress: 0.0,
                is_phrase_end: false,
                note_index: note_slot,
            });
            continue;
        }

        let rem_notes = total_pitched.saturating_sub(pitched_seen).max(1);
        let rem_syls = syllables.len().saturating_sub(syl_idx);
        let take_count = if rem_syls == 0 {
            0
        } else if rem_notes == 1 {
            rem_syls
        } else {
            ((rem_syls + rem_notes - 1) / rem_notes).max(1)
        };
        pitched_seen += 1;

        let mut note_phs: Vec<usize> = Vec::new();
        let mut trailing_breath = false;
        if take_count > 0 {
            for _ in 0..take_count {
                if syl_idx < syllables.len() {
                    note_phs.extend_from_slice(&syllables[syl_idx].0);
                    trailing_breath = syllables[syl_idx].1;
                    syl_idx += 1;
                }
            }
        } else {
            let last_v = out
                .iter()
                .rev()
                .find(|sp| is_vowel_id(sp.ph_id))
                .map(|sp| sp.ph_id)
                .unwrap_or(2);
            note_phs.push(last_v);
        }

        let mut cons_total = 0.0f32;
        let mut n_vowels = 0usize;
        for &pid in &note_phs {
            if is_vowel_id(pid) {
                n_vowels += 1;
            } else {
                cons_total += default_phoneme_duration_s(pid);
            }
        }
        let max_cons_budget = if n_vowels > 0 { dur_s * 0.45 } else { dur_s };
        let cons_scale = if cons_total > max_cons_budget && cons_total > 0.0 {
            max_cons_budget / cons_total
        } else {
            1.0
        };
        let actual_cons = cons_total * cons_scale;
        let vowel_dur = if n_vowels > 0 {
            ((dur_s - actual_cons) / (n_vowels as f32)).max(0.04)
        } else {
            0.0
        };

        let n_note_phs = note_phs.len();
        for (p_idx, &pid) in note_phs.iter().enumerate() {
            let d = if is_vowel_id(pid) {
                vowel_dur
            } else {
                (default_phoneme_duration_s(pid) * cons_scale).max(0.025)
            };
            let stress = if is_vowel_id(pid) && pid != 17 {
                1.0
            } else {
                0.0
            };
            let is_end = (next_is_rest_or_end || trailing_breath) && p_idx + 1 == n_note_phs;
            out.push(ScorePhoneme {
                ph_id: pid,
                midi,
                base_dur_s: d,
                note_dur_s: dur_s,
                stress,
                is_phrase_end: is_end,
                note_index: note_slot,
            });
        }

        if trailing_breath && syl_idx < syllables.len() {
            out.push(ScorePhoneme {
                ph_id: PH_BR,
                midi: 0.0,
                base_dur_s: 0.11,
                note_dur_s: 0.11,
                stress: 0.0,
                is_phrase_end: false,
                note_index: note_slot,
            });
        }
    }

    // Small trailing silence tail for natural decay
    out.push(ScorePhoneme {
        ph_id: PH_SIL,
        midi: 0.0,
        base_dur_s: 0.08,
        note_dur_s: 0.08,
        stress: 0.0,
        is_phrase_end: false,
        note_index: notes.len() + 1,
    });

    sing_vowels_on_the_beat(&mut out);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::g2p::id_to_phoneme;

    #[test]
    fn earlier_voice_names_still_resolve() {
        for &(hash, id) in &EARLIER_NAMES {
            assert!(id < SINGERS.len());
            assert_eq!(EARLIER_NAMES.iter().filter(|e| e.0 == hash).count(), 1);
        }
        assert_eq!(resolve_singer_id("Laura"), Ok(0));
        assert_eq!(resolve_singer_id("custom_silence"), Ok(23));
        assert!(resolve_singer_id("nobody").is_err());
    }

    fn non_pause_phonemes(score: &[ScorePhoneme]) -> Vec<&'static str> {
        score
            .iter()
            .filter(|sp| !is_pause_id(sp.ph_id))
            .map(|sp| id_to_phoneme(sp.ph_id))
            .collect()
    }

    #[test]
    fn test_align_lyrics_and_midi_swedish_japanese_and_english_compat() {
        assert_eq!(detect_lyric_lang("snälla"), "sv");
        assert_eq!(detect_lyric_lang("ÅÄÖ"), "sv");
        assert_eq!(detect_lyric_lang("ひびけ"), "ja");
        assert_eq!(detect_lyric_lang("ラーメン"), "ja");
        assert_eq!(detect_lyric_lang("she shines in the night"), "en");

        // Swedish: "snälla" must preserve Swedish vowel `eh`/`ae` and NEVER strip `ä` -> "snlla".
        let sv_score = align_lyrics_and_midi("snälla", "60,62", 120.0).expect("sv align");
        let sv_phs = non_pause_phonemes(&sv_score);
        assert_eq!(sv_phs, vec!["s", "n", "eh", "l", "aa"]);
        assert!(sv_phs.contains(&"eh") || sv_phs.contains(&"ae"));

        // Explicit language override works even for ASCII Swedish words without diacritics
        // (`"jag"` -> Swedish `y aa g`, distinct from English `jh ae g`).
        let sv_explicit =
            align_lyrics_and_midi_lang("jag", "60", 120.0, Some("sv")).expect("sv explicit");
        assert_eq!(non_pause_phonemes(&sv_explicit), vec!["y", "aa", "g"]);

        // Japanese: "ひびけ" must produce `hh iy b iy k eh` (NEVER single "aa" fallback).
        let ja_score = align_lyrics_and_midi("ひびけ", "60,62,64", 120.0).expect("ja align");
        let ja_phs = non_pause_phonemes(&ja_score);
        assert_eq!(ja_phs, vec!["hh", "iy", "b", "iy", "k", "eh"]);
        assert!(
            ja_phs != vec!["aa"] && !ja_phs.contains(&"aa"),
            "Japanese kana must never fall back to 'aa': {:?}",
            ja_phs
        );

        // Verify Japanese syllables split cleanly across the 3 MIDI notes (60, 62, 64).
        let ja_notes: Vec<(f32, &'static str)> = ja_score
            .iter()
            .filter(|sp| !is_pause_id(sp.ph_id))
            .map(|sp| (sp.midi, id_to_phoneme(sp.ph_id)))
            .collect();
        assert_eq!(
            ja_notes,
            vec![
                (60.0, "hh"),
                (60.0, "iy"),
                (62.0, "b"),
                (62.0, "iy"),
                (64.0, "k"),
                (64.0, "eh"),
            ]
        );

        // English backward compatibility: auto and explicit `"en"` match exact `word_to_syllables` output.
        let en_lyrics = "she shines in the night";
        let en_auto = align_lyrics_and_midi(en_lyrics, "60,62,64,65,67", 120.0).expect("en auto");
        let en_explicit =
            align_lyrics_and_midi_lang(en_lyrics, "60,62,64,65,67", 120.0, Some("en"))
                .expect("en explicit");
        let expected_en: Vec<&'static str> = en_lyrics
            .split_whitespace()
            .flat_map(word_to_syllables)
            .flatten()
            .collect();
        assert_eq!(non_pause_phonemes(&en_auto), expected_en);
        assert_eq!(non_pause_phonemes(&en_explicit), expected_en);
        assert_eq!(&expected_en[..2], &["sh", "iy"]);
        assert_eq!(&expected_en[expected_en.len() - 3..], &["n", "ay", "t"]);
    }

    #[test]
    fn sound_times_follow_each_other_without_a_gap() {
        let score = align_lyrics_and_midi("show me", "60,62", 100.0).unwrap();
        let frames: Vec<usize> = (0..score.len()).map(|i| 10 + i).collect();
        let csv = sounds_csv(&score, &frames, 0.005);
        let mut lines = csv.lines();
        assert_eq!(lines.next(), Some("sound,start_s,end_s"));
        let mut last = "0.000".to_string();
        let mut names = Vec::new();
        for l in lines {
            let [name, start, end]: [&str; 3] = l.split(',').collect::<Vec<_>>().try_into().unwrap();
            assert_eq!(start, last);
            last = end.to_string();
            names.push(name.to_string());
        }
        assert_eq!(names.len(), score.len());
        assert!(names.join(" ").contains("sh ow m iy"), "{names:?}");
        assert_eq!(last, format!("{:.3}", frames.iter().sum::<usize>() as f64 * 0.005));
    }
}
