#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct tv_engine tv_engine;

typedef struct tv_audio {
    float* samples;
    size_t sample_count;
    int sample_rate;
    int64_t* durations;
    size_t duration_count;
} tv_audio;

// Every function returning an error string allocates it with malloc.
// Release it with tv_error_free.
tv_engine* tv_engine_create(const char* model_path, const char* runtime_path,
                            int intra_op_threads, char** error);
void tv_engine_destroy(tv_engine* engine);
int tv_engine_synthesize(tv_engine* engine, const int64_t* tokens, size_t token_count,
                         const int64_t* stress, int voice, float speed,
                         float pitch_shift, float pitch_range, uint64_t seed,
                         tv_audio* output, char** error);
void tv_audio_free(tv_audio* audio);
int tv_audio_write_wav(const tv_audio* audio, const char* path, char** error);
void tv_error_free(char* error);

#ifdef __cplusplus
}
#endif

