#include "tiny_voca.hpp"
#include "tiny_voca_c.h"

#include <cassert>
#include <cstdio>
#include <cstdint>
#include <fstream>
#include <string>

int main() {
    tiny_voca::AudioResult audio;
    audio.sample_rate = 24000;
    audio.samples = {0.0f, 0.25f, -0.25f, 1.0f};
    const std::string path = "/tmp/tiny-voca-native-test.wav";
    tiny_voca::write_wav_f32(path, audio);
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    assert(input);
    assert(input.tellg() == 36 + static_cast<std::streamoff>(audio.samples.size() * sizeof(float)));
    input.seekg(0);
    char header[12]{};
    input.read(header, sizeof(header));
    assert(std::string(header, 4) == "RIFF");
    assert(std::string(header + 8, 4) == "WAVE");
    assert(sizeof(tv_audio) > 0);
    std::remove(path.c_str());
    return 0;
}

