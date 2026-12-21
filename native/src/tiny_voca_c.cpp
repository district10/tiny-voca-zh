#include "tiny_voca_c.h"

#include "tiny_voca.hpp"

#include <cstdlib>
#include <cstring>
#include <exception>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

struct tv_engine {
    explicit tv_engine(const char* model, const char* runtime, int threads)
        : value(model ? model : "", runtime ? runtime : "", threads) {}
    tiny_voca::Engine value;
};

namespace {
void set_error(char** target, const std::exception& error) {
    if (!target) return;
    const std::string message = error.what();
    *target = static_cast<char*>(std::malloc(message.size() + 1));
    if (*target) std::memcpy(*target, message.c_str(), message.size() + 1);
}
}

extern "C" tv_engine* tv_engine_create(const char* model_path, const char* runtime_path,
                                        int intra_op_threads, char** error) {
    if (error) *error = nullptr;
    try {
        if (!model_path || !*model_path) throw std::invalid_argument("model_path is required");
        return new tv_engine(model_path, runtime_path, intra_op_threads);
    } catch (const std::exception& exception) {
        set_error(error, exception);
        return nullptr;
    } catch (...) {
        if (error) *error = nullptr;
        return nullptr;
    }
}

extern "C" void tv_engine_destroy(tv_engine* engine) { delete engine; }

extern "C" int tv_engine_synthesize(tv_engine* engine, const int64_t* tokens, size_t token_count,
                                     const int64_t* stress, int voice, float speed, float pitch_shift,
                                     float pitch_range, uint64_t seed, tv_audio* output, char** error) {
    if (error) *error = nullptr;
    if (output) std::memset(output, 0, sizeof(*output));
    try {
        if (!engine || !tokens || !token_count || !output) throw std::invalid_argument("engine, tokens and output are required");
        std::vector<std::int64_t> token_values(tokens, tokens + token_count);
        std::vector<std::int64_t> stress_values;
        if (stress) stress_values.assign(stress, stress + token_count);
        tiny_voca::SynthesisOptions options;
        options.voice = voice;
        options.speed = speed;
        options.pitch_shift = pitch_shift;
        options.pitch_range = pitch_range;
        options.seed = seed;
        const auto result = engine->value.synthesize(token_values, stress_values, options);
        output->sample_count = result.samples.size();
        output->sample_rate = result.sample_rate;
        output->duration_count = result.durations.size();
        output->samples = static_cast<float*>(std::malloc(output->sample_count * sizeof(float)));
        output->durations = static_cast<int64_t*>(std::malloc(output->duration_count * sizeof(int64_t)));
        if ((!output->samples && output->sample_count) || (!output->durations && output->duration_count)) {
            tv_audio_free(output);
            throw std::bad_alloc();
        }
        std::memcpy(output->samples, result.samples.data(), output->sample_count * sizeof(float));
        std::memcpy(output->durations, result.durations.data(), output->duration_count * sizeof(int64_t));
        return 0;
    } catch (const std::exception& exception) {
        tv_audio_free(output);
        set_error(error, exception);
        return 1;
    } catch (...) {
        tv_audio_free(output);
        return 1;
    }
}

extern "C" void tv_audio_free(tv_audio* audio) {
    if (!audio) return;
    std::free(audio->samples);
    std::free(audio->durations);
    std::memset(audio, 0, sizeof(*audio));
}

extern "C" int tv_audio_write_wav(const tv_audio* audio, const char* path, char** error) {
    if (error) *error = nullptr;
    try {
        if (!audio || !path) throw std::invalid_argument("audio and path are required");
        tiny_voca::AudioResult result;
        result.sample_rate = audio->sample_rate;
        if (audio->sample_count) {
            if (!audio->samples) throw std::invalid_argument("audio samples are null");
            result.samples.assign(audio->samples, audio->samples + audio->sample_count);
        }
        if (audio->duration_count) {
            if (!audio->durations) throw std::invalid_argument("audio durations are null");
            result.durations.assign(audio->durations, audio->durations + audio->duration_count);
        }
        tiny_voca::write_wav_f32(path, result);
        return 0;
    } catch (const std::exception& exception) {
        set_error(error, exception);
        return 1;
    }
}

extern "C" void tv_error_free(char* error) { std::free(error); }

