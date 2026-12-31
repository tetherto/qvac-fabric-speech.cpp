// End-to-end Apple Neural Engine (Core ML) test for TinyASR (Zipformer2 + Zapformer).
// Verifies:
//   1. On-device MIL generation + CoreML compile + persistent disk cache hit
//   2. 100% Apple Neural Engine op placement via MLComputePlan (macOS 14.4+)
//   3. Streaming encoder numerical parity (cos >= 0.99) vs GGML CPU reference
//   4. Identical transcripts through Engine::create_stream() and Engine::transcribe()
//   5. Background ANE compilation + wait_coreml() handoff
//
// Self-skips with exit code 77 when TINYASR_COREML_GGUF is unset.

#include "mel_preprocess.h"
#include "parakeet/coreml_exit.h"
#include "parakeet/tinyasr.h"
#include "parakeet/tinyasr_fit.h"
#include "tinyasr/tinyasr_coreml.h"
#include "tinyasr/tinyasr_encoder.h"
#include "tinyasr/tinyasr_fbank.h"
#include "tinyasr/tinyasr_model.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

using namespace parakeet::tinyasr;
using namespace parakeet::tinyasr::detail;

namespace {

int fail(const std::string & msg) {
    std::cerr << "FAIL: " << msg << "\n";
    return 1;
}

} // namespace

int main(int argc, char ** argv) {
    const char * gguf_env = std::getenv("TINYASR_COREML_GGUF");
    const char * wav_env  = std::getenv("TINYASR_COREML_WAV");
    const char * lang_env = std::getenv("TINYASR_COREML_LANG");
    std::string gguf = (argc > 1) ? argv[1] : (gguf_env ? gguf_env : "");
    std::string wav  = (argc > 2) ? argv[2] : (wav_env  ? wav_env  : "");
    std::string lang = (argc > 3) ? argv[3] : (lang_env ? lang_env : "");

    if (gguf.empty() || wav.empty()) {
        std::cout << "SKIP: set TINYASR_COREML_GGUF and TINYASR_COREML_WAV (or pass args)\n";
        return 77;
    }

    std::vector<float> pcm;
    int sr = 0;
    if (parakeet::load_wav_mono_f32(wav, pcm, sr) != 0 || sr != 16000) {
        return fail("cannot load 16 kHz WAV: " + wav);
    }

    namespace fs = std::filesystem;
    const fs::path cache_dir = fs::temp_directory_path() / "qvac-tinyasr-coreml-test-cache";
    std::error_code ec;
    fs::remove_all(cache_dir, ec);
    fs::create_directories(cache_dir, ec);

    // 1. Fit API follows QVAC-28901: refuses active Core ML, falls back when PARAKEET_COREML_DISABLE is set
    {
        ::unsetenv("PARAKEET_COREML_DISABLE");
        Options fit_opts;
        fit_opts.model_path = gguf;
        fit_opts.backend = "coreml";
        TranscribeRequest fit_req;
        fit_req.language = lang;
        fit_req.streaming_chunks = true;
        auto fit = fit_params(fit_opts, fit_req, 10.0, 0);
        if (fit.status != parakeet::FitStatus::Error || fit.reason != "coreml-memory-estimate-unavailable") {
            return fail("expected coreml-memory-estimate-unavailable for active Core ML fit, got status=" +
                        std::to_string((int) fit.status) + " reason=" + fit.reason);
        }
        ::setenv("PARAKEET_COREML_DISABLE", "1", 1);
        auto fit_disabled = fit_params(fit_opts, fit_req, 10.0, 0);
        ::unsetenv("PARAKEET_COREML_DISABLE");
        if (fit_disabled.status != parakeet::FitStatus::Success) {
            return fail("expected fit_params with PARAKEET_COREML_DISABLE=1 to succeed: " + fit_disabled.reason);
        }
    }

    // 2. Direct Core ML ANE encoder: cold compile, MLComputePlan 100% ANE, warm cache hit, cosine parity
    {
        TinyAsrModel model(gguf, false, 4, "cpu");
        const auto & cfg = model.config();
        const int lang_id = model.resolve_language(lang);

        if (TinyAsrCoremlEncoder::has_cached_bundle(model, gguf, cache_dir.string())) {
            return fail("expected cold cache miss before first compile");
        }
        std::string err;
        auto enc_cold = TinyAsrCoremlEncoder::create(model, gguf, cache_dir.string(), &err);
        if (!enc_cold) return fail("cold Core ML compile failed: " + err);
        if (enc_cold->cache_hit()) return fail("expected cache_hit=false on first compile");

        auto plan = enc_cold->inspect_compute_plan();
        if (plan.available) {
            const int total = plan.ane_ops + plan.gpu_ops + plan.cpu_ops + plan.other_ops;
            std::printf("[test-tinyasr-coreml] MLComputePlan: ANE=%d GPU=%d CPU=%d OTHER=%d (%.1f%%)\n",
                        plan.ane_ops, plan.gpu_ops, plan.cpu_ops, plan.other_ops,
                        total ? 100.0 * plan.ane_ops / total : 0.0);
            if (plan.ane_ops == 0 || plan.cpu_ops != 0 || plan.gpu_ops != 0) {
                return fail("expected 100% ANE placement, got non-ANE ops: " + plan.non_ane_ops);
            }
        }

        if (!TinyAsrCoremlEncoder::has_cached_bundle(model, gguf, cache_dir.string())) {
            return fail("expected warm cache bundle after compile");
        }
        auto enc_warm = TinyAsrCoremlEncoder::create(model, gguf, cache_dir.string(), &err);
        if (!enc_warm || !enc_warm->cache_hit()) {
            return fail("expected warm cache hit on second load: " + err);
        }
        std::printf("[test-tinyasr-coreml] cold compile=%.1fms load=%.1fms | warm load=%.1fms\n",
                    enc_cold->compile_ms(), enc_cold->load_ms(), enc_warm->load_ms());

        // Chunk-by-chunk numerical parity vs GGML CPU
        FbankExtractor fb(cfg.sample_rate, cfg.n_mels);
        std::vector<float> padded_pcm = pcm;
        padded_pcm.resize(padded_pcm.size() + static_cast<size_t>(0.64f * cfg.sample_rate), 0.0f);
        int n_frames = 0;
        std::vector<float> feats = fb.compute(padded_pcm.data(), padded_pcm.size(), n_frames);
        const int need = (cfg.arch == Arch::Zipformer) ? (2 * cfg.chunk_frames + 13) : (2 * cfg.chunk_frames + 7);
        const int stride = 2 * cfg.chunk_frames;

        EncoderStreamState ggml_st;
        ggml_st.init(model);
        auto ane_st = enc_warm->create_state(model);
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (int off = 0; off + need <= n_frames; off += stride) {
            const float * ptr = feats.data() + static_cast<size_t>(off) * static_cast<size_t>(cfg.n_mels);
            int gf = 0, af = 0;
            auto go = (cfg.arch == Arch::Zipformer)
                ? zipformer_encode_chunk(model, ptr, need, cfg.chunk_frames, lang_id, ggml_st, gf)
                : zapformer_encode_chunk(model, ptr, need, cfg.chunk_frames, lang_id, ggml_st, gf);
            auto ao = enc_warm->encode_chunk(model, ptr, need, cfg.chunk_frames, lang_id, *ane_st, af);
            if (gf != af || go.size() != ao.size()) {
                return fail("output size mismatch between GGML and Core ML ANE");
            }
            for (size_t i = 0; i < go.size(); ++i) {
                dot += static_cast<double>(go[i]) * static_cast<double>(ao[i]);
                na  += static_cast<double>(go[i]) * static_cast<double>(go[i]);
                nb  += static_cast<double>(ao[i]) * static_cast<double>(ao[i]);
            }
        }
        const double cos_sim = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
        std::printf("[test-tinyasr-coreml] encoder cosine similarity = %.7f\n", cos_sim);
        if (cos_sim < 0.99) {
            return fail("encoder cosine similarity too low: " + std::to_string(cos_sim));
        }
    }

    // 3. Full Engine streaming + transcribe parity (CPU vs CoreML-ANE warm cache)
    Options cpu_opts;
    cpu_opts.model_path = gguf;
    cpu_opts.backend = "cpu";
    Engine cpu_eng(cpu_opts);

    Options ane_opts;
    ane_opts.model_path = gguf;
    ane_opts.backend = "coreml";
    ane_opts.coreml_cache_dir = cache_dir.string();
    Engine ane_eng(ane_opts);
    if (!ane_eng.coreml_ready()) {
        return fail("expected Engine(coreml) to load warm cached bundle synchronously");
    }

    TranscribeRequest req;
    req.language = lang;
    req.beam_size = 1;
    req.streaming_chunks = true;

    Result r_cpu = cpu_eng.transcribe(pcm.data(), pcm.size(), sr, req);
    Result r_ane = ane_eng.transcribe(pcm.data(), pcm.size(), sr, req);
    std::printf("[test-tinyasr-coreml] CPU text (%s): %s\n", r_cpu.backend.c_str(), r_cpu.text.c_str());
    std::printf("[test-tinyasr-coreml] ANE text (%s, coreml=%d): %s\n",
                r_ane.backend.c_str(), (int) r_ane.encoder_used_coreml, r_ane.text.c_str());
    if (!r_ane.encoder_used_coreml) {
        return fail("expected encoder_used_coreml=true on Core ML engine");
    }
    if (r_cpu.text != r_ane.text) {
        return fail("transcript mismatch: CPU='" + r_cpu.text + "' vs ANE='" + r_ane.text + "'");
    }

    // 4. Cold background compilation handoff via parakeet_coreml + wait_coreml() + PARAKEET_COREML_DISABLE policy
    fs::remove_all(cache_dir, ec);
    fs::create_directories(cache_dir, ec);
    {
        ::setenv("PARAKEET_COREML_DISABLE", "1", 1);
        Options dis_opts;
        dis_opts.model_path = gguf;
        dis_opts.backend = "ane";
        dis_opts.coreml_cache_dir = cache_dir.string();
        dis_opts.coreml_sync = true;
        Engine dis_eng(dis_opts);
        ::unsetenv("PARAKEET_COREML_DISABLE");
        if (dis_eng.coreml_ready()) {
            return fail("expected PARAKEET_COREML_DISABLE=1 to keep TinyASR off Core ML");
        }
    }
    {
        (void) parakeet::coreml_arm_exit_guard();
        Options bg_opts;
        bg_opts.model_path = gguf;
        bg_opts.backend = "ane";
        bg_opts.coreml_cache_dir = cache_dir.string();
        bg_opts.coreml_sync = false;
        Engine bg_eng(bg_opts);
        if (!bg_eng.wait_coreml(60000) || !bg_eng.coreml_ready()) {
            return fail("background Core ML ANE compile did not become ready");
        }
        auto st = bg_eng.create_stream(req);
        st->accept_waveform(pcm.data(), pcm.size(), sr);
        Result r_bg = st->finalize();
        if (!r_bg.encoder_used_coreml || r_bg.text != r_cpu.text) {
            return fail("background ANE stream failed parity: coreml=" +
                        std::to_string(r_bg.encoder_used_coreml) + " text='" + r_bg.text + "'");
        }
    }

    fs::remove_all(cache_dir, ec);
    std::printf("PASS: test-tinyasr-coreml (%s)\n", gguf.c_str());
    return 0;
}
