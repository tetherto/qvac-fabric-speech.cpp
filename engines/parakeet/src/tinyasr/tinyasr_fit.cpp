#include "parakeet/tinyasr_fit.h"

#include "fit_util.h"
#include "parakeet_ctc.h"
#include "tinyasr/tinyasr_encoder.h"
#include "tinyasr/tinyasr_fbank.h"
#include "tinyasr/tinyasr_model.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <sstream>

namespace parakeet::tinyasr {
namespace {

using fitutil::sat_add;
using fitutil::sat_mul;

constexpr int MAX_THREADS = 1024;
constexpr double MAX_AUDIO_SECONDS = 3600.0;

void finish_fit(FitResult & result, uint64_t margin_bytes) {
    result.device.total_bytes = sat_add(
        result.device.weights_bytes,
        sat_add(result.device.decoder_state_bytes,
                sat_add(result.device.encoder_compute_bytes,
                        result.device.decoder_compute_bytes)));
    uint64_t required = sat_add(result.device.total_bytes, margin_bytes);
    if (result.device_shares_host_memory) {
        required = sat_add(required, result.host_bytes);
    }
    result.fits = required != std::numeric_limits<uint64_t>::max() &&
                  required <= result.device_free_bytes;
    result.status = result.fits ? FitStatus::Success : FitStatus::Failure;
    result.reason = result.fits ? "fits" : "does-not-fit";

    std::ostringstream report;
    report << "model: tinyasr\ndevice: " << result.device_name
           << "\nweights: " << result.device.weights_bytes
           << " bytes\nencoder compute: " << result.device.encoder_compute_bytes
           << " bytes\ndecoder state: " << result.device.decoder_state_bytes
           << " bytes\ndecoder compute: " << result.device.decoder_compute_bytes
           << " bytes\nhost: " << result.host_bytes
           << " bytes\nmargin: " << margin_bytes << " bytes\nverdict: " << result.reason << '\n';
    result.report = report.str();
}

} // namespace

FitResult fit_params(const Options & options, const TranscribeRequest & request,
                     double audio_seconds, uint64_t margin_bytes) {
    FitResult result;
    result.model_type = "tinyasr";
    if (options.model_path.empty() || options.n_threads < 1 || options.n_threads > MAX_THREADS ||
        !std::isfinite(audio_seconds) || audio_seconds <= 0.0 ||
        request.beam_size < 1 || request.beam_size > 32 ||
        request.max_symbols_per_step < 1 || request.max_symbols_per_step > 64) {
        result.reason = "invalid-arguments";
        return result;
    }
    if (audio_seconds > MAX_AUDIO_SECONDS) {
        result.reason = "workload-too-large";
        return result;
    }
    if (!options.backends_dir.empty()) {
        ::parakeet::set_backends_directory(options.backends_dir);
    }

    try {
        std::string req_low = options.backend;
        std::transform(req_low.begin(), req_low.end(), req_low.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        const bool is_coreml = req_low == "coreml" || req_low == "ane" ||
                               req_low == "npu" || req_low == "neural_engine";
        const bool coreml_disabled = std::getenv("PARAKEET_COREML_DISABLE") != nullptr;
#ifndef PARAKEET_USE_COREML
        if (is_coreml && !coreml_disabled) {
            result.reason = "no-backend-device";
            result.report = "Core ML backend requires building on Apple with PARAKEET_COREML=ON.\n";
            return result;
        }
#endif
        detail::TinyAsrModel model(options.model_path,
                                   is_coreml ? false : options.use_gpu,
                                   options.n_threads,
                                   is_coreml ? std::string("cpu") : options.backend,
                                   /*metadata_only=*/true);
        (void) model.resolve_language(request.language);
#ifdef PARAKEET_USE_COREML
        if (is_coreml && !coreml_disabled) {
            result.reason = "coreml-memory-estimate-unavailable";
            result.report = "Core ML encoder memory cannot be projected by the ggml fit estimator.\n";
            return result;
        }
#endif
        const auto & cfg = model.config();

        const double samples_d = std::ceil(audio_seconds * (double) cfg.sample_rate);
        if (!std::isfinite(samples_d) || samples_d <= 0.0 ||
            samples_d >= (double) std::numeric_limits<size_t>::max()) {
            result.reason = "workload-too-large";
            return result;
        }
        const uint64_t n_samples = (uint64_t) samples_d;
        const int total_fbank = std::max(
            9, (int) ((n_samples + (uint64_t) (detail::FBANK_FRAME_SHIFT / 2)) / (uint64_t) detail::FBANK_FRAME_SHIFT));

        // When streaming_chunks is requested, the encoder runs fixed-size causal chunks;
        // otherwise offline encoding runs over the full utterance frame count.
        const int chunk_fbank = (cfg.arch == Arch::Zipformer)
                                    ? (2 * cfg.chunk_frames + 13)
                                    : (2 * cfg.chunk_frames + 7);
        const int measure_frames = request.streaming_chunks ? std::max(9, chunk_fbank) : total_fbank;
        const int measure_chunk = request.streaming_chunks ? cfg.chunk_frames : -1;

        result = model.measure_weights();
        result.model_type = "tinyasr";

        const detail::EncoderMemory enc_mem = (cfg.arch == Arch::Zipformer)
            ? detail::zipformer_measure_encoder(model, measure_frames, measure_chunk)
            : detail::zapformer_measure_encoder(model, measure_frames, measure_chunk);

        result.device.encoder_compute_bytes = enc_mem.device_bytes;
        result.device.decoder_state_bytes = 0;
        result.device.decoder_compute_bytes = 0;

        // Host buffers: PCM input + Fbank features + encoder output slab + streaming caches +
        // transducer beam search scratch + scheduler host overhead + CPU execution scratch.
        const uint64_t pcm_bytes = sat_mul(n_samples, sizeof(float));
        const uint64_t fbank_bytes = sat_mul(sat_mul((uint64_t) total_fbank, (uint64_t) cfg.n_mels), sizeof(float));
        const uint64_t out_frames = std::max<uint64_t>(1, (uint64_t) total_fbank / 4ull);
        const uint64_t enc_out_bytes = sat_mul(sat_mul(out_frames, (uint64_t) cfg.encoder_out_dim), sizeof(float));
        const uint64_t enc_proj_bytes = sat_mul(sat_mul(out_frames, (uint64_t) cfg.joiner_dim), sizeof(float));
        const uint64_t beam_bytes = sat_mul(
            (uint64_t) request.beam_size,
            sat_add(sat_mul((uint64_t) cfg.joiner_dim, sizeof(float)),
                    sat_mul((uint64_t) cfg.vocab_size, sizeof(float))));
        const uint64_t stream_bytes = request.streaming_chunks ? detail::stream_state_host_bytes(model) : 0ull;

        uint64_t host = result.host_bytes;
        host = sat_add(host, pcm_bytes);
        host = sat_add(host, fbank_bytes);
        host = sat_add(host, enc_out_bytes);
        host = sat_add(host, enc_proj_bytes);
        host = sat_add(host, beam_bytes);
        host = sat_add(host, stream_bytes);
        host = sat_add(host, enc_mem.host_bytes);
        host = sat_add(host, enc_mem.host_compute_bytes);
        host = sat_add(host, enc_mem.cpu_work_bytes);
        result.host_bytes = host;

        finish_fit(result, margin_bytes);
    } catch (const std::exception & err) {
        const std::string msg = err.what();
        result.reason = msg.find("no compute backend") != std::string::npos ? "no-backend-device"
            : msg.find("measurement") != std::string::npos ? "measurement-failed"
            : msg.find("unsupported language") != std::string::npos ? "invalid-arguments"
            : "model-unreadable";
        result.report = msg;
    }

    return result;
}

} // namespace parakeet::tinyasr
