#include "tinyasr/tinyasr_cli.h"

#include "fit_util.h"
#include "mel_preprocess.h"
#include "parakeet/cli.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace parakeet::tinyasr::cli {
namespace {

constexpr const char * PROGRAM = "tinyasr";

bool parse_f32_nonneg(const char * s, float & out) {
    if (!s || *s == '\0') return false;
    char * end = nullptr;
    errno = 0;
    const double v = std::strtod(s, &end);
    if (end == s || *end != '\0' || errno == ERANGE || !std::isfinite(v) || v < 0.0 || v > 1e6) {
        return false;
    }
    out = static_cast<float>(v);
    return true;
}

int parse_int_in_range(const std::string & flag, const char * val, int lo, int hi) {
    int out = 0;
    if (!parakeet::fitutil::parse_i32(val, out) || out < lo || out > hi) {
        throw std::runtime_error(
            "invalid value for " + flag + ": '" + std::string(val ? val : "") +
            "' (expected integer in [" + std::to_string(lo) + ", " + std::to_string(hi) + "])");
    }
    return out;
}

bool write_json(const std::string & path, const Result & res) {
    using parakeet::fitutil::json_escape;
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
        else if (flag == "--beam")            args.request.beam_size = parse_int_in_range(flag, next(), 1, 32);
        else if (flag == "--max-symbols")     args.request.max_symbols_per_step = parse_int_in_range(flag, next(), 1, 64);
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
        else if (flag == "--hotword-score") {
            const char * raw = next();
            if (!parse_f32_nonneg(raw, args.request.hotword_score)) {
                throw std::runtime_error("invalid value for --hotword-score: '" + std::string(raw ? raw : "") + "'");
            }
        }
        else if (flag == "--stream")          args.stream = true;
        else if (flag == "--stream-chunk-ms") args.stream_chunk_ms = parse_int_in_range(flag, next(), 20, 60000);
        else if (flag == "--tokens")          args.print_tokens = true;
        else if (flag == "--out")             args.out_path = next();
        else if (flag == "--threads")         args.options.n_threads = parse_int_in_range(flag, next(), 1, 1024);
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
        if (sample_rate <= 0) {
            std::fprintf(stderr, "[%s] invalid sample rate: %d\n", PROGRAM, sample_rate);
            return 1;
        }

        Engine engine(args.options);
        const char * arch_str = engine.arch() == Arch::Zipformer ? "zipformer" : "zapformer";
        std::fprintf(stderr, "[%s] arch=%s %s backend=%s\n",
                     PROGRAM, arch_str, engine.is_tdt() ? "tdt" : "rnnt", engine.backend_name());

        Result res;
        if (args.stream) {
            auto stream = engine.create_stream(args.request);
            const uint64_t clamped_ms = static_cast<uint64_t>(std::clamp(args.stream_chunk_ms, 20, 60000));
            const uint64_t step_u64 = std::max<uint64_t>(
                160ull, (static_cast<uint64_t>(sample_rate) * clamped_ms) / 1000ull);
            const size_t step = static_cast<size_t>(step_u64);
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
