#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace tiny_voca {

struct SynthesisOptions {
    int voice = 0;
    float speed = 1.0f;
    float pitch_shift = 0.0f;
    float pitch_range = 1.0f;
    std::uint64_t seed = 0;
};

struct AudioResult {
    int sample_rate = 24000;
    std::vector<float> samples;
    std::vector<std::int64_t> durations;

    double duration() const noexcept {
        return sample_rate > 0 ? static_cast<double>(samples.size()) / sample_rate : 0.0;
    }
};

struct EngineInfo {
    int sample_rate = 24000;
    int hop = 256;
    int max_tokens = 512;
    int max_frames = 3000;
    std::vector<std::string> voices;
    std::string model;
    std::string runtime;
};

class Engine {
public:
    // The ONNX model must be exported with --external-noise.
    // runtime_path may be empty when TINY_VOCA_ONNXRUNTIME or a platform default is used.
    explicit Engine(const std::string& model_path,
                    const std::string& runtime_path = {},
                    int intra_op_threads = 0);
    ~Engine();
    Engine(Engine&&) noexcept;
    Engine& operator=(Engine&&) noexcept;
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;

    AudioResult synthesize(const std::vector<std::int64_t>& tokens,
                           const std::vector<std::int64_t>& stress = {},
                           const SynthesisOptions& options = {}) const;
    const EngineInfo& info() const noexcept;

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

void write_wav_f32(const std::string& path, const AudioResult& audio);

}  // namespace tiny_voca

