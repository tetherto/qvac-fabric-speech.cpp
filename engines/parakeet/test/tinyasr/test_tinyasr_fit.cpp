#include "tinyasr_fixtures.h"

#include "parakeet/tinyasr_fit.h"
#include "ggml.h"
#include "gguf.h"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <string>

using namespace parakeet;
using namespace parakeet::tinyasr;

namespace {

struct EnvGuard {
    std::string key;
    bool had_old = false;
    std::string old_val;

    explicit EnvGuard(const char * k) : key(k) {
        if (const char * v = std::getenv(k)) {
            had_old = true;
            old_val = v;
        }
    }
    void set(const char * val) const {
#if defined(_WIN32)
        _putenv_s(key.c_str(), val ? val : "");
#else
        if (val) ::setenv(key.c_str(), val, 1);
        else ::unsetenv(key.c_str());
#endif
    }
    ~EnvGuard() {
#if defined(_WIN32)
        _putenv_s(key.c_str(), had_old ? old_val.c_str() : "");
#else
        if (had_old) ::setenv(key.c_str(), old_val.c_str(), 1);
        else ::unsetenv(key.c_str());
#endif
    }
};

void require(bool cond, const std::string & msg) {
    if (!cond) throw std::runtime_error(msg);
}

FitResult project(const std::string & path, double seconds = 2.0,
                  const TranscribeRequest & req = {}, uint64_t margin = 0, int n_threads = 2) {
    Options opts;
    opts.model_path = path;
    opts.backend = "cpu";
    opts.n_threads = n_threads;
    return parakeet::tinyasr::fit_params(opts, req, seconds, margin);
}

void check_projection(const FitResult & fit) {
    require(fit.status != FitStatus::Error, "unexpected Error: " + fit.reason + " / " + fit.report);
    require(fit.model_type == "tinyasr", "expected model_type tinyasr");
    require(fit.device.weights_bytes > 0, "weights_bytes must be > 0");
    require(fit.device.encoder_compute_bytes > 0, "encoder_compute_bytes must be > 0");
    require(fit.host_bytes > 0, "host_bytes must be > 0");
    require(fit.device.total_bytes ==
                fit.device.weights_bytes + fit.device.encoder_compute_bytes +
                    fit.device.decoder_state_bytes + fit.device.decoder_compute_bytes,
            "device component sum mismatch");
}

void check_weightless_parity(const std::string & full_path, const std::string & meta_path,
                             const FitResult & full, const TranscribeRequest & req) {
    ggml_context * tensors = nullptr;
    gguf_context * file = gguf_init_from_file(full_path.c_str(), { true, &tensors });
    require(file != nullptr && tensors != nullptr, "cannot open GGUF for metadata-only copy");
    const bool wrote = gguf_write_to_file(file, meta_path.c_str(), /*only_meta=*/true);
    gguf_free(file);
    ggml_free(tensors);
    require(wrote, "failed to write metadata-only GGUF");

    const FitResult meta = project(meta_path, 2.0, req);
    check_projection(meta);
    require(meta.device.weights_bytes == full.device.weights_bytes, "weightless weights_bytes mismatch");
    require(meta.device.encoder_compute_bytes == full.device.encoder_compute_bytes, "weightless encoder_compute_bytes mismatch");
    require(meta.device.total_bytes == full.device.total_bytes, "weightless total_bytes mismatch");
    require(meta.host_bytes == full.host_bytes, "weightless host_bytes mismatch");
}

void test_arch_fit(const std::string & label, const std::string & model_path,
                   const std::string & meta_path, const std::string & lang) {
    TranscribeRequest req;
    req.language = lang;

    const FitResult short_fit = project(model_path, 2.0, req);
    check_projection(short_fit);
    check_weightless_parity(model_path, meta_path, short_fit, req);

    // Longer offline audio must increase total projected memory (encoder graph + host slab).
    const FitResult long_fit = project(model_path, 12.0, req);
    check_projection(long_fit);
    require(long_fit.device.encoder_compute_bytes > short_fit.device.encoder_compute_bytes,
            label + ": longer offline audio should increase encoder compute bytes");
    require(long_fit.host_bytes > short_fit.host_bytes,
            label + ": longer offline audio should increase host bytes");

    // Streaming mode bounds encoder compute to fixed chunk size even for long audio,
    // and higher beam size increases projected host memory.
    TranscribeRequest stream_req = req;
    stream_req.streaming_chunks = true;
    const FitResult stream_short = project(model_path, 2.0, stream_req);
    const FitResult stream_long = project(model_path, 12.0, stream_req);
    check_projection(stream_short);
    check_projection(stream_long);
    require(stream_short.device.encoder_compute_bytes == stream_long.device.encoder_compute_bytes,
            label + ": streaming encoder compute must stay bounded by chunk size");
    require(stream_long.host_bytes > stream_short.host_bytes,
            label + ": streaming host bytes should scale with audio length");

    TranscribeRequest stream_beam8 = stream_req;
    stream_beam8.beam_size = 8;
    const FitResult stream_b8 = project(model_path, 12.0, stream_beam8);
    check_projection(stream_b8);
    require(stream_b8.host_bytes > stream_long.host_bytes,
            label + ": larger beam_size should increase projected host memory");

    // 1-hour (3600 s) offline fit must complete with shape-only measurement (no huge host alloc).
    const FitResult hour_fit = project(model_path, 3600.0, req);
    check_projection(hour_fit);
    require(hour_fit.device.encoder_compute_bytes > long_fit.device.encoder_compute_bytes,
            label + ": 1-hour offline encoder compute should exceed 12 s");

    // Saturated margin must never overflow into a false Fits verdict.
    const FitResult huge_margin = project(model_path, 2.0, req, std::numeric_limits<uint64_t>::max());
    require(huge_margin.status == FitStatus::Failure && !huge_margin.fits && huge_margin.reason == "does-not-fit",
            label + ": saturated margin must return Failure/does-not-fit");

    // Margin equal to free memory must fail to fit.
    if (short_fit.device_free_bytes > 0) {
        const FitResult tight = project(model_path, 2.0, req, short_fit.device_free_bytes);
        require(tight.status == FitStatus::Failure && !tight.fits,
                label + ": margin == device_free_bytes must fail to fit");
    }
}

void test_invalid_inputs(const std::string & model_path, const std::string & tmp_dir) {
    // Empty model path
    {
        Options opts;
        const FitResult r = fit_params(opts, {}, 2.0, 0);
        require(r.status == FitStatus::Error && r.reason == "invalid-arguments", "empty model_path");
    }
    // Non-positive or non-finite audio_seconds
    for (double bad_s : { 0.0, -1.0, std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity() }) {
        const FitResult r = project(model_path, bad_s);
        require(r.status == FitStatus::Error && r.reason == "invalid-arguments", "bad audio_seconds");
    }
    // Oversized workload
    {
        const FitResult r = project(model_path, 10000.0);
        require(r.status == FitStatus::Error && r.reason == "workload-too-large", "oversized audio_seconds");
    }
    // Invalid thread count & beam size
    {
        const FitResult r1 = project(model_path, 2.0, {}, 0, 0);
        require(r1.status == FitStatus::Error && r1.reason == "invalid-arguments", "zero threads");
        TranscribeRequest bad_req;
        bad_req.beam_size = 0;
        const FitResult r2 = project(model_path, 2.0, bad_req);
        require(r2.status == FitStatus::Error && r2.reason == "invalid-arguments", "zero beam_size");
    }
    // Unknown language
    {
        TranscribeRequest bad_lang;
        bad_lang.language = "zz-nonexistent";
        const FitResult r = project(model_path, 2.0, bad_lang);
        require(r.status == FitStatus::Error && r.reason == "invalid-arguments", "unknown language");
    }
    // Core ML fit contract (QVAC-28901): test all Core ML aliases both active and disabled.
    {
        EnvGuard guard("PARAKEET_COREML_DISABLE");
        for (const char * alias : { "coreml", "ane", "npu", "neural_engine" }) {
            guard.set(nullptr);
            Options cm_opts;
            cm_opts.model_path = model_path;
            cm_opts.backend = alias;
            cm_opts.n_threads = 2;
            const FitResult r = fit_params(cm_opts, {}, 2.0, 0);
            require(r.status == FitStatus::Error,
                    std::string(alias) + ": coreml fit must return Error when Core ML is active/absent");
#ifdef PARAKEET_USE_COREML
            require(r.reason == "coreml-memory-estimate-unavailable",
                    std::string(alias) + ": expected coreml-memory-estimate-unavailable, got " + r.reason);
#else
            require(r.reason == "no-backend-device",
                    std::string(alias) + ": expected no-backend-device without PARAKEET_USE_COREML, got " + r.reason);
#endif
            guard.set("1");
            const FitResult r_dis = fit_params(cm_opts, {}, 2.0, 0);
            require(r_dis.status != FitStatus::Error,
                    std::string(alias) + ": PARAKEET_COREML_DISABLE=1 should fall back cleanly, got " + r_dis.reason);
        }
    }
    // Missing model file
    {
        const FitResult r = project(tmp_dir + "/missing.gguf", 2.0);
        require(r.status == FitStatus::Error && r.reason == "model-unreadable", "missing file");
    }
}

} // namespace

int main() {
    try {
        namespace fs = std::filesystem;
        const fs::path tmp = fs::temp_directory_path() / "parakeet-test-tinyasr-fit";
        fs::create_directories(tmp);
        const std::string zip_path = (tmp / "synth-zip.gguf").string();
        const std::string zip_meta = (tmp / "synth-zip-meta.gguf").string();
        const std::string zap_path = (tmp / "synth-zap.gguf").string();
        const std::string zap_meta = (tmp / "synth-zap-meta.gguf").string();

        tinyasr_fixtures::write_synth_zipformer(zip_path, /*with_lstm=*/true);
        tinyasr_fixtures::write_synth_zapformer(zap_path);

        test_arch_fit("zipformer", zip_path, zip_meta, "en");
        test_arch_fit("zapformer", zap_path, zap_meta, "ja");
        test_invalid_inputs(zip_path, tmp.string());

        fs::remove_all(tmp);
        std::printf("test-tinyasr-fit: ALL PASSED\n");
        return 0;
    } catch (const std::exception & err) {
        std::fprintf(stderr, "test-tinyasr-fit FAILED: %s\n", err.what());
        return 1;
    }
}
