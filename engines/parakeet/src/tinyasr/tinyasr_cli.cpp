#include "tinyasr/tinyasr_cli.h"

#include "mel_preprocess.h"
#include "parakeet/cli.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace parakeet::tinyasr::cli {
namespace {

constexpr const char * PROGRAM = "tinyasr";

std::string json_escape(const std::string & text) {
    std::string out;
    out.reserve(text.size() + 8);
    for (unsigned char ch : text) {
        switch (ch) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (ch < 0x20) {
                    char code[8];
                    std::snprintf(code, sizeof(code), "\\u%04x", ch);
                    out += code;
                } else {
                    out += (char) ch;
                }
        }
    }
    return out;
}

bool write_json(const std::string & path, const Result & res) {
    std::ofstream out(path, std::ios::binary);
    if (!out) return false;
    out << "{\n"
        << "  \"text\": \"" << json_escape(res.text) << "\",\n"
        << "  \"language\": \"" << json_escape(res.language) << "\",\n"
        << "  \"backend\": \"" << json_escape(res.backend) << "\",\n"
        << "  \"encoder_used_coreml\": " << (res.encoder_used_coreml ? "true" : "false") << ",\n"
        << "  \"encoder_frames\": " << res.encoder_frames << ",\n"
        << "  \"mean_log_prob\": " << res.mean_log_prob << ",\n"
        << "  \"fbank_ms\": " << res.fbank_ms << ",\n"
        << "  \"encode_ms\": " << res.encode_ms << ",\n"
        << "  \"decode_ms\": " << res.decode_ms << ",\n"
        << "  \"tokens\": [";
    for (size_t i = 0; i < res.tokens.size(); ++i) {
        const auto & tk = res.tokens[i];
        out << (i == 0 ? "\n    " : ",\n    ")
            << "{\"id\": " << tk.id
            << ", \"piece\": \"" << json_escape(tk.piece) << "\""
            << ", \"frame\": " << tk.frame
            << ", \"time_s\": " << tk.time_s
            << ", \"log_prob\": " << tk.log_prob << "}";
    }
    out << (res.tokens.empty() ? "]\n}\n" : "\n  ]\n}\n");
    return (bool) out;
}

} // namespace

void print_usage() {
    std::fprintf(stderr,
        "usage: %s --model tinyasr.gguf --audio speech.wav [--lang en] [--beam 1]\n"
        "       [--hotwords \"term1,term2\"] [--hotword-score 1.5]\n"
        "       [--stream] [--stream-chunk-ms 320] [--tokens] [--out result.json]\n"
        "       [--threads 4] [--gpu] [--backend auto|cpu|metal|coreml|ane|npu|cuda|vulkan|opencl|hexagon]\n"
        "       [--coreml-sync] [--coreml-cache-dir dir] [--backends-dir dir]\n",
        PROGRAM);
}

bool parse_args(int argc, const char * const * argv, CliArgs & args) {
    for (int i = 1; i < argc; ++i) {
        const std::string flag = argv[i];
        auto next = [&]() -> const char * {
            if (i + 1 >= argc) throw std::runtime_error("missing value for " + flag);
            return argv[++i];
        };
        if (flag == "--model")                args.options.model_path = next();
        else if (flag == "--audio")           args.audio_path = next();
        else if (flag == "--lang")            args.request.language = next();
        else if (flag == "--beam")            args.request.beam_size = std::atoi(next());
        else if (flag == "--max-symbols")     args.request.max_symbols_per_step = std::atoi(next());
        else if (flag == "--hotwords") {
            const std::string raw = next();
            size_t start = 0;
            while (start <= raw.size()) {
                size_t comma = raw.find(',', start);
                if (comma == std::string::npos) comma = raw.size();
                if (comma > start) args.request.hotwords.push_back(raw.substr(start, comma - start));
                start = comma + 1;
            }
        }
        else if (flag == "--hotword-score")   args.request.hotword_score = (float) std::atof(next());
        else if (flag == "--stream")          args.stream = true;
        else if (flag == "--stream-chunk-ms") args.stream_chunk_ms = std::atoi(next());
        else if (flag == "--tokens")          args.print_tokens = true;
        else if (flag == "--out")             args.out_path = next();
        else if (flag == "--threads")         args.options.n_threads = std::atoi(next());
        else if (flag == "--gpu")             args.options.use_gpu = true;
        else if (flag == "--backend")          args.options.backend = next();
        else if (flag == "--coreml-sync")      args.options.coreml_sync = true;
        else if (flag == "--coreml-cache-dir") args.options.coreml_cache_dir = next();
        else if (flag == "--backends-dir")     args.options.backends_dir = next();
        else if (flag == "-h" || flag == "--help") return false;
        else {
            std::fprintf(stderr, "[%s] unknown flag: %s\n", PROGRAM, flag.c_str());
            return false;
        }
    }
    return !args.options.model_path.empty() && !args.audio_path.empty();
}

int run(const CliArgs & args) {
    try {
        std::vector<float> pcm;
        int sample_rate = 0;
        if (load_wav_mono_f32(args.audio_path, pcm, sample_rate) != 0) {
            std::fprintf(stderr, "[%s] cannot read WAV: %s\n", PROGRAM, args.audio_path.c_str());
            return 1;
        }

        Engine engine(args.options);
        const char * arch_str = engine.arch() == Arch::Zipformer ? "zipformer" : "zapformer";
        std::fprintf(stderr, "[%s] arch=%s %s backend=%s\n",
                     PROGRAM, arch_str, engine.is_tdt() ? "tdt" : "rnnt", engine.backend_name());

        Result res;
        if (args.stream) {
            auto stream = engine.create_stream(args.request);
            const size_t step = (size_t) std::max(160, (sample_rate * std::max(20, args.stream_chunk_ms)) / 1000);
            for (size_t pos = 0; pos < pcm.size(); pos += step) {
                const size_t count = std::min(step, pcm.size() - pos);
                stream->accept_waveform(pcm.data() + pos, count, sample_rate);
            }
            res = stream->finalize();
        } else {
            res = engine.transcribe(pcm.data(), pcm.size(), sample_rate, args.request);
        }

        if (res.cancelled) {
            std::fprintf(stderr, "[%s] cancelled\n", PROGRAM);
            return 1;
        }

        std::printf("%s\n", res.text.c_str());
        if (args.print_tokens) {
            for (const auto & tk : res.tokens) {
                std::fprintf(stderr, "  [%.2fs] id=%d piece=%s\n", tk.time_s, tk.id, tk.piece.c_str());
            }
        }
        if (!args.out_path.empty() && !write_json(args.out_path, res)) {
            std::fprintf(stderr, "[%s] cannot write %s\n", PROGRAM, args.out_path.c_str());
            return 1;
        }

        const double dur_s = (double) pcm.size() / (double) sample_rate;
        const double total_ms = res.fbank_ms + res.encode_ms + res.decode_ms;
        const double rtfx = total_ms > 0.0 ? (dur_s * 1000.0) / total_ms : 0.0;
        std::fprintf(stderr,
            "[%s] %.2fs audio, lang=%s, %d frames, %zu tokens (fbank %.1f ms, encode %.1f ms, decode %.1f ms, %.1fx RT)\n",
            PROGRAM, dur_s, res.language.c_str(), res.encoder_frames, res.tokens.size(),
            res.fbank_ms, res.encode_ms, res.decode_ms, rtfx);
        return 0;
    } catch (const std::exception & err) {
        std::fprintf(stderr, "[%s] error: %s\n", PROGRAM, err.what());
        return 1;
    }
}

} // namespace parakeet::tinyasr::cli

extern "C" int parakeet_tinyasr_cli_main(int argc, char ** argv) {
    parakeet::tinyasr::cli::CliArgs args;
    try {
        if (!parakeet::tinyasr::cli::parse_args(argc, argv, args)) {
            parakeet::tinyasr::cli::print_usage();
            return 2;
        }
    } catch (const std::exception & err) {
        std::fprintf(stderr, "%s\n", err.what());
        parakeet::tinyasr::cli::print_usage();
        return 2;
    }
    return parakeet::tinyasr::cli::run(args);
}
