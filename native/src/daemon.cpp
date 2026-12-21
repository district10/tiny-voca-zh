#include "tiny_voca.hpp"

#ifndef _WIN32
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

#ifdef _WIN32
int unsupported() {
    std::cerr << "tiny-voca-native-daemon requires Unix domain sockets\n";
    return 2;
}
#else

std::string base64(const std::vector<std::uint8_t>& input) {
    static constexpr char alphabet[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string output;
    output.reserve((input.size() + 2) / 3 * 4);
    for (std::size_t i = 0; i < input.size(); i += 3) {
        const std::size_t remain = std::min<std::size_t>(3, input.size() - i);
        const std::uint32_t block = (static_cast<std::uint32_t>(input[i]) << 16)
                                  | (remain > 1 ? static_cast<std::uint32_t>(input[i + 1]) << 8 : 0)
                                  | (remain > 2 ? static_cast<std::uint32_t>(input[i + 2]) : 0);
        output.push_back(alphabet[(block >> 18) & 63]);
        output.push_back(alphabet[(block >> 12) & 63]);
        output.push_back(remain > 1 ? alphabet[(block >> 6) & 63] : '=');
        output.push_back(remain > 2 ? alphabet[block & 63] : '=');
    }
    return output;
}

std::string json_string(const std::string& line, const std::string& key) {
    const auto at = line.find("\"" + key + "\"");
    if (at == std::string::npos) return {};
    const auto colon = line.find(':', at);
    if (colon == std::string::npos) return {};
    const auto first = line.find('"', colon + 1);
    if (first == std::string::npos) return {};
    const auto last = line.find('"', first + 1);
    return last == std::string::npos ? std::string{} : line.substr(first + 1, last - first - 1);
}

std::string json_number(const std::string& line, const std::string& key, const std::string& fallback) {
    const auto at = line.find("\"" + key + "\"");
    if (at == std::string::npos) return fallback;
    const auto colon = line.find(':', at);
    if (colon == std::string::npos) return fallback;
    const auto first = line.find_first_not_of(" \t\r\n", colon + 1);
    if (first == std::string::npos) return fallback;
    const auto last = line.find_first_of(",}", first);
    return line.substr(first, last == std::string::npos ? std::string::npos : last - first);
}

std::string json_id(const std::string& line) {
    const auto at = line.find("\"id\"");
    if (at == std::string::npos) return "null";
    const auto colon = line.find(':', at);
    if (colon == std::string::npos) return "null";
    const auto first = line.find_first_not_of(" \t\r\n", colon + 1);
    if (first == std::string::npos) return "null";
    if (line[first] == '"') {
        const auto last = line.find('"', first + 1);
        if (last == std::string::npos) return "null";
        return line.substr(first, last - first + 1);
    }
    const auto last = line.find_first_of(",}", first);
    return line.substr(first, last == std::string::npos ? std::string::npos : last - first);
}

int voice_index(const std::string& line, const tiny_voca::EngineInfo& info) {
    const auto at = line.find("\"voice\"");
    if (at == std::string::npos) return 0;
    const auto colon = line.find(':', at);
    if (colon == std::string::npos) return 0;
    const auto first = line.find_first_not_of(" \t\r\n", colon + 1);
    if (first != std::string::npos && line[first] == '"') {
        const std::string name = json_string(line, "voice");
        for (std::size_t index = 0; index < info.voices.size(); ++index) {
            if (info.voices[index] == name) return static_cast<int>(index);
        }
        throw std::invalid_argument("unknown voice: " + name);
    }
    return std::stoi(json_number(line, "voice", "0"));
}

std::vector<std::int64_t> json_array(const std::string& line, const std::string& key) {
    const auto at = line.find("\"" + key + "\"");
    if (at == std::string::npos) return {};
    const auto left = line.find('[', at);
    const auto right = line.find(']', left);
    if (left == std::string::npos || right == std::string::npos) return {};
    std::vector<std::int64_t> values;
    std::istringstream stream(line.substr(left + 1, right - left - 1));
    std::string item;
    while (std::getline(stream, item, ',')) {
        if (!item.empty()) values.push_back(std::stoll(item));
    }
    return values;
}

std::string json_escape(const std::string& value) {
    std::string escaped;
    for (char character : value) {
        if (character == '\\' || character == '"') escaped.push_back('\\');
        escaped.push_back(character);
    }
    return escaped;
}

std::vector<std::uint8_t> wav_bytes(const tiny_voca::AudioResult& audio) {
    const std::string path = "/tmp/tiny-voca-daemon-" + std::to_string(static_cast<long long>(getpid())) + ".wav";
    tiny_voca::write_wav_f32(path, audio);
    std::ifstream input(path, std::ios::binary);
    std::vector<std::uint8_t> result((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
    std::remove(path.c_str());
    return result;
}

class Server {
public:
    Server(tiny_voca::Engine& engine, std::string socket_path)
        : engine_(engine), socket_path_(std::move(socket_path)) {}

    void run() {
        struct stat existing{};
        if (lstat(socket_path_.c_str(), &existing) == 0) {
            if (!S_ISSOCK(existing.st_mode)) throw std::runtime_error("socket path exists and is not a socket: " + socket_path_);
            const int probe = socket(AF_UNIX, SOCK_STREAM, 0);
            if (probe >= 0) {
                sockaddr_un probe_address{};
                probe_address.sun_family = AF_UNIX;
                std::strncpy(probe_address.sun_path, socket_path_.c_str(), sizeof(probe_address.sun_path) - 1);
                const bool active = connect(probe, reinterpret_cast<sockaddr*>(&probe_address), sizeof(probe_address)) == 0;
                close(probe);
                if (active) throw std::runtime_error("a daemon is already listening on " + socket_path_);
            }
            unlink(socket_path_.c_str());
        } else if (errno != ENOENT) {
            throw std::runtime_error(std::string("cannot inspect socket path: ") + std::strerror(errno));
        }
        const int listener = socket(AF_UNIX, SOCK_STREAM, 0);
        if (listener < 0) throw std::runtime_error(std::string("socket: ") + std::strerror(errno));
        sockaddr_un address{};
        address.sun_family = AF_UNIX;
        if (socket_path_.size() >= sizeof(address.sun_path)) throw std::invalid_argument("socket path is too long");
        std::strncpy(address.sun_path, socket_path_.c_str(), sizeof(address.sun_path) - 1);
        if (bind(listener, reinterpret_cast<sockaddr*>(&address), sizeof(address)) < 0) {
            close(listener);
            throw std::runtime_error(std::string("bind: ") + std::strerror(errno));
        }
        chmod(socket_path_.c_str(), 0600);
        if (listen(listener, 16) < 0) {
            close(listener);
            unlink(socket_path_.c_str());
            throw std::runtime_error(std::string("listen: ") + std::strerror(errno));
        }
        std::cerr << "tiny-voca-native-daemon listening on " << socket_path_ << "\n";
        while (true) {
            const int connection = accept(listener, nullptr, nullptr);
            if (connection < 0) {
                if (errno == EINTR) continue;
                break;
            }
            std::thread(&Server::connection, this, connection).detach();
        }
        close(listener);
        unlink(socket_path_.c_str());
    }

private:
    void connection(int socket) {
        std::string buffer;
        char chunk[4096];
        while (true) {
            const ssize_t count = read(socket, chunk, sizeof(chunk));
            if (count <= 0) break;
            buffer.append(chunk, static_cast<std::size_t>(count));
            if (buffer.size() > (1u << 20)) {
                send_line(socket, "{\"id\":null,\"ok\":false,\"error\":\"request too large\"}");
                break;
            }
            std::size_t newline;
            while ((newline = buffer.find('\n')) != std::string::npos) {
                const std::string line = buffer.substr(0, newline);
                buffer.erase(0, newline + 1);
                const std::string response = dispatch(line);
                send_line(socket, response);
                if (line.find("\"action\":\"close\"") != std::string::npos) {
                    close(socket);
                    return;
                }
            }
        }
        close(socket);
    }

    void send_line(int socket, const std::string& value) {
        const std::string line = value + "\n";
        std::size_t offset = 0;
        while (offset < line.size()) {
            const ssize_t count = write(socket, line.data() + offset, line.size() - offset);
            if (count <= 0) break;
            offset += static_cast<std::size_t>(count);
        }
    }

    std::string dispatch(const std::string& line) {
        const std::string id = json_id(line);
        try {
            std::string action = json_string(line, "action");
            if (action.empty()) action = json_string(line, "type");
            if (action.empty()) action = "speak";
            if (action == "ping") return "{\"id\":" + id + ",\"ok\":true,\"protocol\":1}";
            if (action == "info") {
                const auto& info = engine_.info();
                return "{\"id\":" + id + ",\"ok\":true,\"sample_rate\":" + std::to_string(info.sample_rate)
                     + ",\"hop\":" + std::to_string(info.hop) + ",\"max_tokens\":" + std::to_string(info.max_tokens) + "}";
            }
            if (action == "close") return "{\"id\":" + id + ",\"ok\":true,\"closing\":true}";
            if (action != "speak") throw std::invalid_argument("unknown action");
            const auto tokens = json_array(line, "tokens");
            if (tokens.empty()) throw std::invalid_argument("speak requires an integer tokens array");
            const auto stress = json_array(line, "stress");
            tiny_voca::SynthesisOptions options;
            options.voice = voice_index(line, engine_.info());
            options.speed = std::stof(json_number(line, "speed", "1"));
            options.pitch_shift = std::stof(json_number(line, "pitch_shift", "0"));
            options.pitch_range = std::stof(json_number(line, "pitch_range", "1"));
            options.seed = std::stoull(json_number(line, "seed", "0"));
            std::lock_guard<std::mutex> lock(mutex_);
            const auto result = engine_.synthesize(tokens, stress, options);
            const auto bytes = wav_bytes(result);
            return "{\"id\":" + id + ",\"ok\":true,\"audio\":\"" + base64(bytes)
                 + "\",\"audio_format\":\"wav-f32\",\"sample_rate\":" + std::to_string(result.sample_rate)
                 + ",\"duration\":" + std::to_string(result.duration()) + "}";
        } catch (const std::exception& error) {
            return "{\"id\":" + id + ",\"ok\":false,\"error\":{\"type\":\"Error\",\"message\":\"" + json_escape(error.what()) + "\"}}";
        }
    }

    tiny_voca::Engine& engine_;
    std::string socket_path_;
    std::mutex mutex_;
};

#endif
}  // namespace

int main(int argc, char** argv) {
#ifdef _WIN32
    (void)argc;
    (void)argv;
    return unsupported();
#else
    try {
        std::string model;
        std::string runtime;
        std::string socket_path;
        int threads = 0;
        for (int index = 1; index < argc; ++index) {
            const std::string flag = argv[index];
            if (index + 1 >= argc) throw std::invalid_argument(flag + " requires a value");
            if (flag == "--model") model = argv[++index];
            else if (flag == "--runtime") runtime = argv[++index];
            else if (flag == "--socket") socket_path = argv[++index];
            else if (flag == "--threads") threads = std::stoi(argv[++index]);
            else if (flag == "--help" || flag == "-h") {
                std::cout << "Usage: tiny-voca-native-daemon --model MODEL --socket PATH [--runtime PATH] [--threads N]\n";
                return 0;
            } else throw std::invalid_argument("unknown option: " + flag);
        }
        if (model.empty() || socket_path.empty()) throw std::invalid_argument("--model and --socket are required");
        tiny_voca::Engine engine(model, runtime, threads);
        Server(engine, socket_path).run();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "tiny-voca-native-daemon: " << error.what() << "\n";
        return 2;
    }
#endif
}

