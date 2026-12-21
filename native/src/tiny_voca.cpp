#include "tiny_voca.hpp"

#include "onnxruntime_c_api.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <memory>
#include <random>
#include <sstream>
#include <stdexcept>
#include <utility>

#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace tiny_voca {
namespace {

class DynamicLibrary {
public:
    explicit DynamicLibrary(const std::string& requested) {
        std::vector<std::string> candidates;
        if (!requested.empty()) candidates.push_back(requested);
        if (const char* env = std::getenv("TINY_VOCA_ONNXRUNTIME")) {
            if (*env) candidates.emplace_back(env);
        }
#ifdef _WIN32
        candidates.emplace_back("onnxruntime.dll");
#elif defined(__APPLE__)
        candidates.emplace_back("libonnxruntime.dylib");
        candidates.emplace_back("libonnxruntime.1.dylib");
#else
        candidates.emplace_back("libonnxruntime.so");
        candidates.emplace_back("libonnxruntime.so.1");
#endif
        std::ostringstream errors;
        for (const auto& candidate : candidates) {
#ifdef _WIN32
            handle_ = reinterpret_cast<void*>(LoadLibraryA(candidate.c_str()));
#else
            handle_ = dlopen(candidate.c_str(), RTLD_NOW | RTLD_LOCAL);
#endif
            if (handle_) {
                path_ = candidate;
                break;
            }
            errors << candidate << ": " << last_error() << "\n";
        }
        if (!handle_) {
            throw std::runtime_error("cannot load ONNX Runtime shared library. Pass --runtime or set TINY_VOCA_ONNXRUNTIME.\n" + errors.str());
        }
    }

    ~DynamicLibrary() {
        if (!handle_) return;
#ifdef _WIN32
        FreeLibrary(reinterpret_cast<HMODULE>(handle_));
#else
        dlclose(handle_);
#endif
    }

    DynamicLibrary(const DynamicLibrary&) = delete;

    void* symbol(const char* name) const {
#ifdef _WIN32
        return reinterpret_cast<void*>(GetProcAddress(reinterpret_cast<HMODULE>(handle_), name));
#else
        return dlsym(handle_, name);
#endif
    }

    const std::string& path() const noexcept { return path_; }

private:
    static std::string last_error() {
#ifdef _WIN32
        return "LoadLibrary failed";
#else
        const char* message = dlerror();
        return message ? message : "unknown loader error";
#endif
    }

    void* handle_ = nullptr;
    std::string path_;
};

class OrtFailure : public std::runtime_error {
public:
    explicit OrtFailure(const std::string& message) : std::runtime_error(message) {}
};

void check_status(const OrtApi* api, OrtStatus* status, const char* operation) {
    if (!status) return;
    const char* detail = api->GetErrorMessage(status);
    std::string message = operation;
    if (detail) {
        message += ": ";
        message += detail;
    }
    api->ReleaseStatus(status);
    throw OrtFailure(message);
}

struct OrtValueGuard {
    const OrtApi* api = nullptr;
    OrtValue* value = nullptr;
    ~OrtValueGuard() { if (value) api->ReleaseValue(value); }
};

struct ShapeGuard {
    const OrtApi* api = nullptr;
    OrtTensorTypeAndShapeInfo* value = nullptr;
    ~ShapeGuard() { if (value) api->ReleaseTensorTypeAndShapeInfo(value); }
};

int read_int_field(const std::string& json, const std::string& key, int fallback) {
    const std::string needle = "\"" + key + "\"";
    const auto at = json.find(needle);
    if (at == std::string::npos) return fallback;
    const auto colon = json.find(':', at + needle.size());
    if (colon == std::string::npos) return fallback;
    const char* begin = json.c_str() + colon + 1;
    char* end = nullptr;
    const long value = std::strtol(begin, &end, 10);
    if (end == begin || value < 1 || value > std::numeric_limits<int>::max()) return fallback;
    return static_cast<int>(value);
}

std::vector<std::string> read_voices(const std::string& json) {
    std::vector<std::string> voices;
    const auto at = json.find("\"voices\"");
    if (at == std::string::npos) return voices;
    const auto left = json.find('[', at);
    const auto right = json.find(']', left);
    if (left == std::string::npos || right == std::string::npos) return voices;
    std::size_t pos = left;
    while (pos < right) {
        const auto first = json.find('"', pos + 1);
        if (first == std::string::npos || first >= right) break;
        const auto last = json.find('"', first + 1);
        if (last == std::string::npos || last > right) break;
        voices.push_back(json.substr(first + 1, last - first - 1));
        pos = last + 1;
    }
    return voices;
}

std::string sidecar_path(const std::string& model) {
    const auto dot = model.find_last_of('.');
    return (dot == std::string::npos ? model : model.substr(0, dot)) + ".json";
}

std::vector<float> gaussian_noise(std::size_t count, std::uint64_t seed) {
    std::mt19937_64 generator(seed);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::vector<float> noise(count);
    for (float& value : noise) value = normal(generator);
    return noise;
}

void write_u16(std::ofstream& output, std::uint16_t value) {
    const char bytes[2] = {static_cast<char>(value & 0xff), static_cast<char>((value >> 8) & 0xff)};
    output.write(bytes, sizeof(bytes));
}

void write_u32(std::ofstream& output, std::uint32_t value) {
    const char bytes[4] = {static_cast<char>(value & 0xff), static_cast<char>((value >> 8) & 0xff),
                          static_cast<char>((value >> 16) & 0xff), static_cast<char>((value >> 24) & 0xff)};
    output.write(bytes, sizeof(bytes));
}

}  // namespace

struct Engine::Impl {
    explicit Impl(const std::string& model_path, const std::string& runtime_path, int threads)
        : library(runtime_path), model(model_path) {
        auto get_api_base = reinterpret_cast<const OrtApiBase*(ORT_API_CALL*)()>(library.symbol("OrtGetApiBase"));
        if (!get_api_base) throw std::runtime_error("ONNX Runtime does not export OrtGetApiBase");
        const OrtApiBase* base = get_api_base();
        if (!base) throw std::runtime_error("ONNX Runtime returned a null API base");
        api = base->GetApi(ORT_API_VERSION);
        if (!api) throw std::runtime_error("ONNX Runtime API version mismatch. Rebuild with a matching onnxruntime_c_api.h");

        std::ifstream metadata_file(sidecar_path(model_path));
        if (metadata_file) {
            const std::string metadata((std::istreambuf_iterator<char>(metadata_file)), std::istreambuf_iterator<char>());
            info.sample_rate = read_int_field(metadata, "sample_rate", info.sample_rate);
            info.hop = read_int_field(metadata, "hop", info.hop);
            info.max_tokens = read_int_field(metadata, "max_tokens", info.max_tokens);
            info.max_frames = read_int_field(metadata, "max_frames", info.max_frames);
            info.voices = read_voices(metadata);
        }
        info.model = model_path;
        info.runtime = library.path();

        try {
            check_status(api, api->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "tiny-voca", &env), "CreateEnv");
            check_status(api, api->CreateSessionOptions(&session_options), "CreateSessionOptions");
            if (threads > 0) check_status(api, api->SetIntraOpNumThreads(session_options, threads), "SetIntraOpNumThreads");
            check_status(api, api->SetSessionGraphOptimizationLevel(session_options, ORT_ENABLE_ALL), "SetSessionGraphOptimizationLevel");
#ifdef _WIN32
            std::wstring wide_model(model_path.begin(), model_path.end());
            const ORTCHAR_T* model_name = wide_model.c_str();
#else
            const ORTCHAR_T* model_name = model_path.c_str();
#endif
            check_status(api, api->CreateSession(env, model_name, session_options, &session), "CreateSession");
            check_status(api, api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &memory_info), "CreateCpuMemoryInfo");
        } catch (...) {
            release();
            throw;
        }
    }

    void release() noexcept {
        if (!api) return;
        if (memory_info) api->ReleaseMemoryInfo(memory_info);
        memory_info = nullptr;
        if (session) api->ReleaseSession(session);
        session = nullptr;
        if (session_options) api->ReleaseSessionOptions(session_options);
        session_options = nullptr;
        if (env) api->ReleaseEnv(env);
        env = nullptr;
    }

    ~Impl() { release(); }

    DynamicLibrary library;
    std::string model;
    const OrtApi* api = nullptr;
    OrtEnv* env = nullptr;
    OrtSessionOptions* session_options = nullptr;
    OrtSession* session = nullptr;
    OrtMemoryInfo* memory_info = nullptr;
    EngineInfo info;
};

Engine::Engine(const std::string& model_path, const std::string& runtime_path, int intra_op_threads)
    : impl_(new Impl(model_path, runtime_path, intra_op_threads)) {}

Engine::~Engine() { delete impl_; }

Engine::Engine(Engine&& other) noexcept : impl_(std::exchange(other.impl_, nullptr)) {}

Engine& Engine::operator=(Engine&& other) noexcept {
    if (this != &other) {
        delete impl_;
        impl_ = std::exchange(other.impl_, nullptr);
    }
    return *this;
}

const EngineInfo& Engine::info() const noexcept { return impl_->info; }

AudioResult Engine::synthesize(const std::vector<std::int64_t>& tokens,
                               const std::vector<std::int64_t>& stress,
                               const SynthesisOptions& options) const {
    if (!impl_) throw std::runtime_error("engine is not initialized");
    if (tokens.empty()) throw std::invalid_argument("tokens must not be empty");
    if (tokens.size() > static_cast<std::size_t>(impl_->info.max_tokens)) throw std::invalid_argument("too many tokens");
    if (!stress.empty() && stress.size() != tokens.size()) throw std::invalid_argument("stress must have the same length as tokens");
    if (options.voice < 0 || (!impl_->info.voices.empty() && options.voice >= static_cast<int>(impl_->info.voices.size()))) {
        throw std::invalid_argument("voice index is out of range");
    }
    if (!(std::isfinite(options.speed) && options.speed > 0.0f)) throw std::invalid_argument("speed must be positive and finite");
    if (!std::isfinite(options.pitch_shift) || !std::isfinite(options.pitch_range) || options.pitch_range < 0.0f) {
        throw std::invalid_argument("pitch options must be finite and pitch_range must be non-negative");
    }
    std::vector<std::int64_t> default_stress(tokens.size(), 0);
    const auto& stress_data = stress.empty() ? default_stress : stress;
    std::vector<std::int64_t> shape_tokens{1, static_cast<std::int64_t>(tokens.size())};
    std::vector<std::int64_t> shape_one{1};
    std::vector<float> speed{options.speed};
    std::vector<float> pitch_shift{options.pitch_shift};
    std::vector<float> pitch_range{options.pitch_range};
    std::vector<std::int64_t> voice{options.voice};
    const std::size_t noise_count = static_cast<std::size_t>(impl_->info.max_frames) * static_cast<std::size_t>(impl_->info.hop);
    std::vector<float> noise = gaussian_noise(noise_count, options.seed);

    auto make_tensor = [&](void* data, std::size_t bytes, const std::vector<std::int64_t>& shape,
                           ONNXTensorElementDataType type) {
        OrtValue* value = nullptr;
        check_status(impl_->api, impl_->api->CreateTensorWithDataAsOrtValue(impl_->memory_info, data, bytes,
                       shape.data(), shape.size(), type, &value), "CreateTensorWithDataAsOrtValue");
        return OrtValueGuard{impl_->api, value};
    };
    OrtValueGuard tokens_value = make_tensor(const_cast<std::int64_t*>(tokens.data()), tokens.size() * sizeof(std::int64_t), shape_tokens, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64);
    OrtValueGuard stress_value = make_tensor(const_cast<std::int64_t*>(stress_data.data()), stress_data.size() * sizeof(std::int64_t), shape_tokens, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64);
    OrtValueGuard voice_value = make_tensor(voice.data(), voice.size() * sizeof(std::int64_t), shape_one, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64);
    OrtValueGuard speed_value = make_tensor(speed.data(), speed.size() * sizeof(float), shape_one, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
    OrtValueGuard shift_value = make_tensor(pitch_shift.data(), pitch_shift.size() * sizeof(float), shape_one, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
    OrtValueGuard range_value = make_tensor(pitch_range.data(), pitch_range.size() * sizeof(float), shape_one, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
    const std::vector<std::int64_t> shape_noise{1, static_cast<std::int64_t>(noise.size())};
    OrtValueGuard noise_value = make_tensor(noise.data(), noise.size() * sizeof(float), shape_noise, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
    // The external-noise export has seven inputs. Keeping this explicit makes a
    // model exported without --external-noise fail with a useful message.
    const char* input_names[] = {"tokens", "stress", "voice", "speed", "pitch_shift", "pitch_range", "noise"};
    const OrtValue* input_values[] = {tokens_value.value, stress_value.value, voice_value.value, speed_value.value,
                                      shift_value.value, range_value.value, noise_value.value};
    const char* output_names[] = {"audio", "durations"};
    OrtValue* output_values[2] = {nullptr, nullptr};
    check_status(impl_->api, impl_->api->Run(impl_->session, nullptr, input_names, input_values, 7,
                                              output_names, 2, output_values), "Run");
    OrtValueGuard audio_value{impl_->api, output_values[0]};
    OrtValueGuard durations_value{impl_->api, output_values[1]};
    void* audio_data = nullptr;
    void* durations_data = nullptr;
    check_status(impl_->api, impl_->api->GetTensorMutableData(audio_value.value, &audio_data), "GetTensorMutableData(audio)");
    check_status(impl_->api, impl_->api->GetTensorMutableData(durations_value.value, &durations_data), "GetTensorMutableData(durations)");
    ShapeGuard audio_shape{impl_->api, nullptr};
    ShapeGuard duration_shape{impl_->api, nullptr};
    check_status(impl_->api, impl_->api->GetTensorTypeAndShape(audio_value.value, &audio_shape.value), "GetTensorTypeAndShape(audio)");
    check_status(impl_->api, impl_->api->GetTensorTypeAndShape(durations_value.value, &duration_shape.value), "GetTensorTypeAndShape(durations)");
    std::size_t audio_count = 0;
    std::size_t duration_count = 0;
    check_status(impl_->api, impl_->api->GetTensorShapeElementCount(audio_shape.value, &audio_count), "GetTensorShapeElementCount(audio)");
    check_status(impl_->api, impl_->api->GetTensorShapeElementCount(duration_shape.value, &duration_count), "GetTensorShapeElementCount(durations)");
    AudioResult result;
    result.sample_rate = impl_->info.sample_rate;
    result.samples.assign(static_cast<const float*>(audio_data), static_cast<const float*>(audio_data) + audio_count);
    result.durations.assign(static_cast<const std::int64_t*>(durations_data), static_cast<const std::int64_t*>(durations_data) + duration_count);
    return result;
}

void write_wav_f32(const std::string& path, const AudioResult& audio) {
    if (audio.sample_rate <= 0) throw std::invalid_argument("sample rate must be positive");
    if (audio.samples.size() > (std::numeric_limits<std::uint32_t>::max() - 36u) / sizeof(float)) {
        throw std::invalid_argument("audio is too large for a RIFF WAV file");
    }
    const std::uint32_t data_bytes = static_cast<std::uint32_t>(audio.samples.size() * sizeof(float));
    std::ofstream output(path, std::ios::binary);
    if (!output) throw std::runtime_error("cannot open output WAV: " + path);
    output.write("RIFF", 4);
    write_u32(output, 36u + data_bytes);
    output.write("WAVEfmt ", 8);
    write_u32(output, 16);
    write_u16(output, 3);  // IEEE float
    write_u16(output, 1);  // mono
    write_u32(output, static_cast<std::uint32_t>(audio.sample_rate));
    write_u32(output, static_cast<std::uint32_t>(audio.sample_rate * sizeof(float)));
    write_u16(output, sizeof(float));
    write_u16(output, 32);
    output.write("data", 4);
    write_u32(output, data_bytes);
    output.write(reinterpret_cast<const char*>(audio.samples.data()), static_cast<std::streamsize>(data_bytes));
    if (!output) throw std::runtime_error("failed while writing output WAV: " + path);
}

}  // namespace tiny_voca

