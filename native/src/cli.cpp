#include "tiny_voca.hpp"

#include <cstdlib>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

std::vector<std::int64_t> parse_ids(const std::string& text) {
    std::vector<std::int64_t> result;
    std::string item;
    std::istringstream input(text);
    while (std::getline(input, item, ',')) {
        std::size_t first = item.find_first_not_of(" \t\r\n");
        std::size_t last = item.find_last_not_of(" \t\r\n");
        if (first == std::string::npos) continue;
        result.push_back(std::stoll(item.substr(first, last - first + 1)));
    }
    if (result.empty()) throw std::invalid_argument("--tokens must contain comma-separated integer ids");
    return result;
}

void usage() {
    std::cerr << "Usage: tiny-voca-native --model MODEL --tokens IDS --output FILE [options]\n"
              << "  --stress IDS          comma-separated stress ids, default all zero\n"
              << "  --voice INDEX|NAME    voice index or model voice name, default 0\n"
              << "  --speed VALUE         default 1\n"
              << "  --pitch-shift VALUE   default 0\n"
              << "  --pitch-range VALUE   default 1\n"
              << "  --seed INTEGER        deterministic noise seed, default 0\n"
              << "  --runtime PATH        ONNX Runtime shared library\n"
              << "  --threads INTEGER     intra-op threads\n"
              << "  --info                print model information and exit\n";
}

std::string argument(int& index, int argc, char** argv, const std::string& flag) {
    if (index + 1 >= argc) throw std::invalid_argument(flag + " requires a value");
    return argv[++index];
}

int voice_index(const std::string& value, const tiny_voca::EngineInfo& info) {
    try {
        std::size_t used = 0;
        const int index = std::stoi(value, &used);
        if (used == value.size()) return index;
    } catch (...) {
    }
    for (std::size_t index = 0; index < info.voices.size(); ++index) {
        if (info.voices[index] == value) return static_cast<int>(index);
    }
    throw std::invalid_argument("unknown voice: " + value);
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::string model;
        std::string runtime;
        std::string tokens_text;
        std::string stress_text;
        std::string output;
        std::string voice_text = "0";
        int threads = 0;
        float speed = 1.0f;
        float pitch_shift = 0.0f;
        float pitch_range = 1.0f;
        std::uint64_t seed = 0;
        bool info_only = false;
        for (int index = 1; index < argc; ++index) {
            const std::string flag = argv[index];
            if (flag == "--model") model = argument(index, argc, argv, flag);
            else if (flag == "--runtime") runtime = argument(index, argc, argv, flag);
            else if (flag == "--tokens") tokens_text = argument(index, argc, argv, flag);
            else if (flag == "--stress") stress_text = argument(index, argc, argv, flag);
            else if (flag == "--output") output = argument(index, argc, argv, flag);
            else if (flag == "--voice") voice_text = argument(index, argc, argv, flag);
            else if (flag == "--speed") speed = std::stof(argument(index, argc, argv, flag));
            else if (flag == "--pitch-shift") pitch_shift = std::stof(argument(index, argc, argv, flag));
            else if (flag == "--pitch-range") pitch_range = std::stof(argument(index, argc, argv, flag));
            else if (flag == "--seed") seed = std::stoull(argument(index, argc, argv, flag));
            else if (flag == "--threads") threads = std::stoi(argument(index, argc, argv, flag));
            else if (flag == "--info") info_only = true;
            else if (flag == "--help" || flag == "-h") { usage(); return 0; }
            else throw std::invalid_argument("unknown option: " + flag);
        }
        if (model.empty()) throw std::invalid_argument("--model is required");
        tiny_voca::Engine engine(model, runtime, threads);
        const auto& model_info = engine.info();
        if (info_only) {
            std::cout << "model=" << model_info.model << "\n"
                      << "runtime=" << model_info.runtime << "\n"
                      << "sample_rate=" << model_info.sample_rate << "\n"
                      << "hop=" << model_info.hop << "\n"
                      << "max_tokens=" << model_info.max_tokens << "\n"
                      << "max_frames=" << model_info.max_frames << "\n";
            for (std::size_t index = 0; index < model_info.voices.size(); ++index) {
                std::cout << "voice[" << index << "]= " << model_info.voices[index] << "\n";
            }
            return 0;
        }
        if (tokens_text.empty()) throw std::invalid_argument("--tokens is required");
        if (output.empty()) throw std::invalid_argument("--output is required");
        const auto tokens = parse_ids(tokens_text);
        const auto stress = stress_text.empty() ? std::vector<std::int64_t>{} : parse_ids(stress_text);
        tiny_voca::SynthesisOptions options;
        options.voice = voice_index(voice_text, model_info);
        options.speed = speed;
        options.pitch_shift = pitch_shift;
        options.pitch_range = pitch_range;
        options.seed = seed;
        const auto result = engine.synthesize(tokens, stress, options);
        tiny_voca::write_wav_f32(output, result);
        std::cout << "{\"output\":\"" << output << "\",\"sample_rate\":" << result.sample_rate
                  << ",\"samples\":" << result.samples.size() << ",\"duration\":" << result.duration() << "}\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "tiny-voca-native: " << error.what() << "\n";
        usage();
        return 2;
    }
}

