#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include "tiny_voca.hpp"

namespace nb = nanobind;
using namespace nb::literals;

NB_MODULE(_native, module) {
    module.doc() = "C++17 tiny-voca ONNX Runtime core";
    nb::class_<tiny_voca::SynthesisOptions>(module, "SynthesisOptions")
        .def(nb::init<>())
        .def_rw("voice", &tiny_voca::SynthesisOptions::voice)
        .def_rw("speed", &tiny_voca::SynthesisOptions::speed)
        .def_rw("pitch_shift", &tiny_voca::SynthesisOptions::pitch_shift)
        .def_rw("pitch_range", &tiny_voca::SynthesisOptions::pitch_range)
        .def_rw("seed", &tiny_voca::SynthesisOptions::seed);

    nb::class_<tiny_voca::Engine>(module, "Engine")
        .def(nb::init<const std::string&, const std::string&, int>(),
             "model_path"_a, "runtime_path"_a = "", "intra_op_threads"_a = 0)
        .def("info", [](const tiny_voca::Engine& engine) {
            const auto& info = engine.info();
            nb::dict result;
            result["sample_rate"] = info.sample_rate;
            result["hop"] = info.hop;
            result["max_tokens"] = info.max_tokens;
            result["max_frames"] = info.max_frames;
            result["model"] = info.model;
            result["runtime"] = info.runtime;
            result["voices"] = info.voices;
            return result;
        })
        .def("synthesize", [](const tiny_voca::Engine& engine,
                               const std::vector<std::int64_t>& tokens,
                               const std::vector<std::int64_t>& stress,
                               const tiny_voca::SynthesisOptions& options) {
            const auto result = engine.synthesize(tokens, stress, options);
            return nb::make_tuple(result.samples, result.durations, result.sample_rate);
        }, "tokens"_a, "stress"_a = std::vector<std::int64_t>{}, "options"_a = tiny_voca::SynthesisOptions{});

    module.def("write_wav", [](const std::string& path, const std::vector<float>& samples, int sample_rate) {
        tiny_voca::AudioResult audio;
        audio.samples = samples;
        audio.sample_rate = sample_rate;
        tiny_voca::write_wav_f32(path, audio);
    }, "path"_a, "samples"_a, "sample_rate"_a = 24000);
}

