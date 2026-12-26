#ifndef URSULA_FFI_H
#define URSULA_FFI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** Opaque handle holding preloaded VOXFLOW2 + VOXVOC01/VOXVOC02 weights and caches in RAM. */
typedef struct UrsulaEngineHandle UrsulaEngineHandle;

/** Opaque thread-safe handle holding an owned phase-continuous streaming HNM-Vocos session. */
typedef struct UrsulaStreamHandle UrsulaStreamHandle;

/** Owned interleaved f32 PCM audio buffer returned by ursula_engine_sing_pcm() / ursula_engine_play_note_pcm() / ursula_engine_synthesize_pcm_v2(). */
typedef struct {
    float* samples;       /* interleaved f32 PCM in [-1.0, 1.0] */
    size_t sample_count;  /* total f32 elements (frames * channels) */
    uint32_t sample_rate; /* 48000 */
    uint32_t channels;    /* 1 (mono) or 2 (stereo double_track / double_width) */
} UrsulaPcmBuffer;

/** Synthesis mode constants for UrsulaSynthOptions.mode. */
enum {
    URSULA_MODE_SING_LYRICS   = 0,
    URSULA_MODE_SING_PHONEMES = 1,
    URSULA_MODE_PLAY_NOTE     = 2
};

/**
 * Versioned, zero-implicit-padding C-ABI synthesis options struct for
 * ursula_engine_synthesize_pcm_v2().
 *
 * Callers MUST set struct_size = sizeof(UrsulaSynthOptions) and _pad0 = 0.
 */
typedef struct {
    size_t struct_size;           /* MUST equal sizeof(UrsulaSynthOptions) */
    uint32_t mode;                /* 0 = sing (lyrics+midi_csv), 1 = sing (phonemes_score), 2 = play_note (vowel+midi_note+dur_sec) */
    uint32_t singer_id;
    const char* lyrics;           /* mode 0 */
    const char* midi_csv;         /* mode 0 */
    const char* phonemes_score;   /* mode 1 */
    const char* vowel;            /* mode 2 */
    const char* lang;             /* NULL/"" = auto-detect EN/JA/SV, or "en"|"ja"|"sv" */
    float tempo;                  /* mode 0 (BPM, <=0 -> 100.0) */
    float midi_note;              /* mode 2 */
    float dur_sec;                /* mode 2 */
    float breath;                 /* [0, 1] */
    float tension;                /* [-1, 1] */
    float clean_studio;           /* [0, 1] */
    float chest;                  /* [-1, 1] */
    float air;                    /* [0, 1] */
    float brightness;             /* [-1, 1] */
    float fry;                    /* [0, 1] */
    uint64_t seed;
    int32_t double_track;         /* 0 = mono, !=0 = parallel stereo double_track */
    int32_t refine_steps;         /* <0 = default (0), >=0 = override */
    int32_t phase_mod_noise;      /* 0 = model default, !=0 = enable FLAG_PHASE_MOD_NOISE */
    int32_t _pad0;                /* explicit alignment padding (must be 0) */
    const char* carrier_mode;     /* NULL/""/"default" | "flat" | "lf" | "brass" | "bowed" | "reed" */
    const char* physics_preset;   /* NULL/""/"neutral" | "vocal_silk" | "operatic_ring" | "breathy_intimate" */
    const char* shell_path;       /* optional .shell path */
    const char* preset_id;        /* optional preset id */
    const char* prompt;           /* optional modifier prompt */
} UrsulaSynthOptions;

/** Return status codes for Ursula C-ABI functions. */
enum {
    URSULA_OK                   =  0,
    URSULA_ERR_NULL_PTR         = -1,
    URSULA_ERR_INVALID_UTF8     = -2,
    URSULA_ERR_INVALID_ARG      = -3,
    URSULA_ERR_MODEL_LOAD       = -4,
    URSULA_ERR_SYNTH            = -5,
    URSULA_ERR_IO               = -6,
    URSULA_ERR_BUFFER_TOO_SMALL = -7,
    URSULA_ERR_PANIC            = -99
};

/**
 * Returns a static NUL-terminated UTF-8 version string (e.g. "0.2.0").
 * The returned pointer is owned by the library and must NOT be freed.
 */
const char* ursula_version(void);

/**
 * Loads VOXFLOW2 acoustic model and VOXVOC01/VOXVOC02 HNM-Vocos vocoder into RAM once
 * so repeated synthesis calls incur 0 ms model-load overhead.
 *
 * Returns a non-NULL handle on success, or NULL on error (writing a NUL-terminated
 * message into err_buf when err_buf != NULL && err_cap > 0).
 * Free the returned handle with ursula_engine_destroy().
 */
UrsulaEngineHandle* ursula_engine_create(
    const char* flow_path,
    const char* vocoder_path,
    char* err_buf,
    size_t err_cap
);

/**
 * Destroys an UrsulaEngineHandle created by ursula_engine_create().
 * Passing NULL is a safe no-op.
 */
void ursula_engine_destroy(UrsulaEngineHandle* handle);

/**
 * Synthesizes a 48 kHz 16-bit PCM WAV file in-process using the preloaded handle.
 *
 * Optional C-string parameters (shell_path, preset_id, prompt) may be NULL or "".
 * Applies presets::apply_slider_dsp post-DSP chain (mono or Haas stereo when widened).
 *
 * Returns URSULA_OK (0) on success, or a negative error code with details in err_buf.
 */
int32_t ursula_engine_sing_wav(
    const UrsulaEngineHandle* handle,
    uint32_t singer_id,
    const char* lyrics,
    const char* midi_csv,
    float tempo,
    float breath,
    float tension,
    float clean_studio,
    const char* shell_path,
    const char* preset_id,
    const char* prompt,
    const char* out_wav_path,
    char* err_buf,
    size_t err_cap
);

/**
 * Extended 6-slider in-process synthesis entry point (0 ms reload).
 *
 * Drives all 6 expression sliders (breath, tension, chest, air, brightness, fry)
 * plus clean_studio, and automatically folds any embedded URSLORA1 adapters from
 * shell_path without mutating the preloaded vocoder weights.
 *
 * Optional C-string parameters (shell_path, preset_id, prompt) may be NULL or "".
 *
 * Returns URSULA_OK (0) on success, or a negative error code with details in err_buf.
 */
int32_t ursula_engine_sing_wav_ex(
    const UrsulaEngineHandle* handle,
    uint32_t singer_id,
    const char* lyrics,
    const char* midi_csv,
    float tempo,
    float breath,
    float tension,
    float chest,
    float air,
    float brightness,
    float fry,
    float clean_studio,
    const char* shell_path,
    const char* preset_id,
    const char* prompt,
    const char* out_wav_path,
    char* err_buf,
    size_t err_cap
);

/**
 * Zero-disk in-RAM PCM streaming synthesis entry point for real-time audio hosts
 * (AVAudioEngine, AUv3, VST3, Moan).
 *
 * Writes interleaved f32 PCM in [-1.0, 1.0] into out_pcm (zeroed on error).
 * Supports caller seed, double_track (non-zero = 2-seed stereo double-track), and
 * explicit refine_steps (< 0 = use slider value or default 0).
 * Always release successful buffers with ursula_engine_free_pcm().
 *
 * Optional C-string parameters (shell_path, preset_id, prompt) may be NULL or "".
 *
 * Returns URSULA_OK (0) on success, or a negative error code with details in err_buf.
 */
int32_t ursula_engine_sing_pcm(
    const UrsulaEngineHandle* handle,
    uint32_t singer_id,
    const char* lyrics,
    const char* midi_csv,
    float tempo,
    float breath,
    float tension,
    float clean_studio,
    float chest,
    float air,
    float brightness,
    float fry,
    uint64_t seed,
    int32_t double_track,
    int32_t refine_steps,
    const char* shell_path,
    const char* preset_id,
    const char* prompt,
    UrsulaPcmBuffer* out_pcm,
    char* err_buf,
    size_t err_cap
);

/**
 * Low-latency single-note live MIDI / piano-key audition in RAM using the preloaded
 * handle (reusing cached URSLORA1 vocoders and the cached preset vault).
 *
 * Builds a sustained single-note score (midi clamped to [36, 96], dur_s clamped to
 * [0.08, 6.0], vowel_ph defaulting to "aa" when NULL or ""), writes interleaved f32
 * PCM in [-1.0, 1.0] into out_pcm (zeroed on error), and must be released with
 * ursula_engine_free_pcm().
 *
 * Optional C-string parameters (vowel_ph, shell_path, preset_id, prompt) may be NULL or "".
 *
 * Returns URSULA_OK (0) on success, or a negative error code with details in err_buf.
 */
int32_t ursula_engine_play_note_pcm(
    const UrsulaEngineHandle* handle,
    uint32_t singer_id,
    const char* vowel_ph,
    float midi,
    float dur_s,
    float breath,
    float tension,
    float clean_studio,
    float chest,
    float air,
    float brightness,
    float fry,
    uint64_t seed,
    int32_t double_track,
    int32_t refine_steps,
    const char* shell_path,
    const char* preset_id,
    const char* prompt,
    UrsulaPcmBuffer* out_pcm,
    char* err_buf,
    size_t err_cap
);

/**
 * Releases an UrsulaPcmBuffer populated by ursula_engine_sing_pcm(),
 * ursula_engine_play_note_pcm(), or ursula_engine_synthesize_pcm_v2() and zeroes all fields.
 * Passing NULL or calling twice is a safe no-op.
 */
void ursula_engine_free_pcm(UrsulaPcmBuffer* pcm);

/**
 * Versioned, extensible in-RAM PCM synthesis entry point driven by UrsulaSynthOptions.
 *
 * Validates opts != NULL, opts->struct_size == sizeof(UrsulaSynthOptions), and
 * opts->_pad0 == 0 (returning URSULA_ERR_INVALID_ARG on mismatch). Dispatches mode 0
 * (lyrics + midi_csv with auto EN/JA/SV or explicit lang), mode 1 (phonemes_score),
 * or mode 2 (play_note), supporting custom carrier_mode, FLAG_PHASE_MOD_NOISE,
 * parallel stereo double_track, and optional in-place physics_preset sculpting before
 * returning out_pcm.
 *
 * Always release successful buffers with ursula_engine_free_pcm().
 *
 * Returns URSULA_OK (0) on success, or a negative error code with details in err_buf.
 */
int32_t ursula_engine_synthesize_pcm_v2(
    const UrsulaEngineHandle* handle,
    const UrsulaSynthOptions* opts,
    UrsulaPcmBuffer* out_pcm,
    char* err_buf,
    size_t err_cap
);

/**
 * Additive continuous 2D XY vowel morphing + linear pitch-bend variant of
 * ursula_engine_synthesize_pcm_v2() (0.0 ms model reload, UrsulaSynthOptions layout
 * 100% unchanged).
 *
 * - has_vowel_xy != 0 enables 2D bilinear vowel coordinate (vx0, vy0) clamped to [0, 1]^2.
 * - has_vowel_xy_end != 0 enables glide end coordinate (vx1, vy1) clamped to [0, 1]^2.
 * - vowel_xy_mix controls blend [0, 1] with score phoneme embeddings.
 * - pitch_bend_start_cents / pitch_bend_end_cents ramp linearly across voiced frames
 *   (clamped to [-3600, 3600] cents).
 *
 * Always release successful buffers with ursula_engine_free_pcm().
 *
 * Returns URSULA_OK (0) on success, or a negative error code with details in err_buf.
 */
int32_t ursula_engine_synthesize_pcm_v2_morph(
    const UrsulaEngineHandle* handle,
    const UrsulaSynthOptions* opts,
    int32_t has_vowel_xy,
    float vx0,
    float vy0,
    int32_t has_vowel_xy_end,
    float vx1,
    float vy1,
    float vowel_xy_mix,
    float pitch_bend_start_cents,
    float pitch_bend_end_cents,
    UrsulaPcmBuffer* out_pcm,
    char* err_buf,
    size_t err_cap
);

/**
 * Creates a phase-continuous, chunked overlap-add streaming HNM-Vocos session backed by
 * an Arc-cloned reference to the preloaded vocoder weights (remains valid even if handle
 * is destroyed afterwards).
 *
 * carrier_mode may be NULL, "", "default", "flat", "lf", "brass", "bowed", or "reed".
 * phase_mod_noise != 0 enables FLAG_PHASE_MOD_NOISE.
 *
 * Returns a non-NULL handle on success, or NULL on error (writing a NUL-terminated
 * message into err_buf when err_buf != NULL && err_cap > 0).
 * Free the returned handle with ursula_stream_destroy().
 */
UrsulaStreamHandle* ursula_stream_create(
    const UrsulaEngineHandle* handle,
    uint32_t left_ctx,
    uint32_t right_ctx,
    const char* carrier_mode,
    int32_t phase_mod_noise,
    uint64_t seed,
    char* err_buf,
    size_t err_cap
);

/**
 * Pushes n_frames of channel-major log-Mel features mel_cm [n_mels * n_frames] and
 * frame-rate f0_hz [n_frames] into the streaming vocoder and writes newly finalized
 * mono f32 PCM samples into out_pcm (samples may be NULL with sample_count == 0 while
 * buffering right_ctx lookahead).
 *
 * Always release out_pcm with ursula_engine_free_pcm().
 *
 * Returns URSULA_OK (0) on success, or a negative error code with details in err_buf.
 */
int32_t ursula_stream_push(
    UrsulaStreamHandle* stream,
    const float* mel_cm,
    const float* f0_hz,
    size_t n_frames,
    UrsulaPcmBuffer* out_pcm,
    char* err_buf,
    size_t err_cap
);

/**
 * Flushes all buffered right_ctx lookahead frames and the iSTFT overlap-add tail from
 * the streaming vocoder, writing remaining mono f32 PCM samples into out_pcm.
 *
 * Always release out_pcm with ursula_engine_free_pcm().
 *
 * Returns URSULA_OK (0) on success, or a negative error code with details in err_buf.
 */
int32_t ursula_stream_flush(
    UrsulaStreamHandle* stream,
    UrsulaPcmBuffer* out_pcm,
    char* err_buf,
    size_t err_cap
);

/**
 * Tells the stream which voice sings the frames it is about to receive, so it applies that
 * voice's finishing settings. Call it right after ursula_stream_create().
 *
 * Returns URSULA_OK (0), or URSULA_ERR_INVALID_ARG when stream is NULL.
 */
int32_t ursula_stream_set_voice(UrsulaStreamHandle* stream, uint32_t singer_id);

/**
 * Destroys an UrsulaStreamHandle created by ursula_stream_create().
 * Passing NULL is a safe no-op.
 */
void ursula_stream_destroy(UrsulaStreamHandle* stream);

/**
 * Zero-disk in-RAM hum-to-sing / voice-to-voice / hum-to-instrument (SVC) conversion
 * through the preloaded 80-mel 48 kHz HNM-Vocos vocoder.
 *
 * Optional C-string parameters (carrier_mode, physics_preset, shell_path, prompt) may be
 * NULL or "". Writes mono f32 PCM in [-1.0, 1.0] into out_pcm (zeroed on error).
 * Always release successful buffers with ursula_engine_free_pcm().
 *
 * Returns URSULA_OK (0) on success, or a negative error code with details in err_buf.
 */
int32_t ursula_svc_pcm(
    const UrsulaEngineHandle* handle,
    const float* input_samples,
    size_t input_count,
    uint32_t input_sr,
    float pitch_shift_st,
    float formant_shift_st,
    const char* carrier_mode,
    int32_t phase_mod_noise,
    const char* physics_preset,
    const char* shell_path,
    const char* prompt,
    uint64_t seed,
    UrsulaPcmBuffer* out_pcm,
    char* err_buf,
    size_t err_cap
);

/**
 * Zero-allocation, sub-millisecond in-RAM RIFF/WAVE PCM16 encoder (exact 44-byte header +
 * clamped little-endian i16 sample encoding matching wav.rs).
 *
 * Writes the exact required size (44 + sample_count * 2) into *out_written on valid inputs.
 * If out_bytes == NULL or out_cap < needed, sets *out_written = needed and returns
 * URSULA_ERR_BUFFER_TOO_SMALL (-7) cleanly (size-probe pattern).
 *
 * Returns URSULA_OK (0) on success, URSULA_ERR_BUFFER_TOO_SMALL (-7) on size probe or
 * insufficient capacity, or another negative error code on invalid arguments.
 */
int32_t ursula_pcm_to_wav16(
    const float* samples,
    size_t sample_count,
    uint32_t sample_rate,
    uint32_t channels,
    uint8_t* out_bytes,
    size_t out_cap,
    size_t* out_written
);

/**
 * Pure-Rust in-RAM PCM acoustic quality verifier (ECHOGRAM E_ih, MPM-FFT median F0,
 * peak/RMS dBFS, and clipping count), writing strict RFC-8259 compact JSON into
 * out_json_buf (always NUL-terminated when out_json_buf != NULL && out_json_cap > 0).
 *
 * Returns URSULA_OK (0) on success, URSULA_ERR_BUFFER_TOO_SMALL (-7) if truncated,
 * or another negative error code on failure.
 */
int32_t ursula_verify_pcm_json(
    const float* samples,
    size_t sample_count,
    uint32_t sample_rate,
    uint32_t channels,
    char* out_json_buf,
    size_t out_json_cap
);

/**
 * Applies zero-disk in-place physical acoustics sculpting (Dang-Honda piriform fossa
 * antiformant, Levine-Schwinger lip radiation, breath floor, and soft limiter) directly
 * to an interleaved f32 PCM buffer.
 *
 * - channels == 1 (mono): sculpts samples[0..sample_count] directly in-place.
 * - channels == 2 (stereo): de-interleaves L/R (ignoring any trailing odd sample),
 *   sculpts L and R independently preserving stereo phase, and re-interleaves in-place.
 * - preset_name: "vocal_silk", "operatic_ring", "breathy_intimate", or "neutral"
 *   (NULL, "", or "neutral" is a bit-exact safe no-op returning URSULA_OK).
 *
 * Returns URSULA_OK (0) on success, URSULA_ERR_INVALID_ARG (-3) on unknown preset or
 * invalid sample_rate/channels, or another negative error code with details in err_buf.
 */
int32_t ursula_physics_sculpt_pcm(
    float* samples,
    size_t sample_count,
    uint32_t sample_rate,
    uint32_t channels,
    const char* preset_name,
    char* err_buf,
    size_t err_cap
);

/**
 * Extracts a verified URSHELL1 voice/instrument shell from wav_path, optionally saves
 * it to out_shell_path (if non-NULL and non-empty), and writes compact shell JSON into
 * out_json_buf (always NUL-terminated when out_json_buf != NULL && out_json_cap > 0).
 *
 * Returns URSULA_OK (0) on success, URSULA_ERR_BUFFER_TOO_SMALL (-7) if truncated,
 * or another negative error code on failure.
 */
int32_t ursula_clone_shell_json(
    const char* wav_path,
    const char* name,
    const char* out_shell_path,
    char* out_json_buf,
    size_t out_json_cap
);

/**
 * Compiles a natural-language vocal modifier prompt into clamped Ursula slider values
 * and matched rule tags, writing compact JSON into out_json_buf.
 *
 * Returns URSULA_OK (0) on success, URSULA_ERR_BUFFER_TOO_SMALL (-7) if truncated,
 * or another negative error code on failure.
 */
int32_t ursula_prompt_to_sliders_json(
    const char* prompt,
    char* out_json_buf,
    size_t out_json_cap
);

#ifdef __cplusplus
}
#endif

#endif /* URSULA_FFI_H */
