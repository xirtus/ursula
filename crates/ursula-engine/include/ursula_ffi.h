#ifndef URSULA_FFI_H
#define URSULA_FFI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** Opaque handle holding preloaded VOXFLOW2 + VOXVOC01/VOXVOC02 weights in RAM. */
typedef struct UrsulaEngineHandle UrsulaEngineHandle;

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
