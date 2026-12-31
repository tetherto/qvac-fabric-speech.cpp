#include "parakeet/tinyasr.h"

#include "tinyasr/tinyasr_decoder.h"
#include "tinyasr/tinyasr_encoder.h"
#include "tinyasr/tinyasr_fbank.h"
#include "tinyasr/tinyasr_model.h"
#if defined(PARAKEET_USE_COREML)
#include "tinyasr/tinyasr_coreml.h"
#include "tinyasr/tinyasr_coreml_mil.h"
#if defined(QVAC_COREML_NS)
#include "qvac_coreml/manager.h"
#include "qvac_coreml/options.h"
#include "qvac_coreml/slot.h"
#endif
#endif

#include "parakeet_ctc.h"
#include "parakeet_log.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#if !defined(_WIN32)
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace parakeet::tinyasr {
namespace {

using Clock = std::chrono::steady_clock;

constexpr int MAX_THREADS = 1024;
constexpr int MAX_BEAM_SIZE = 32;
constexpr int MAX_SYMBOLS_PER_STEP = 64;
constexpr size_t MAX_HOTWORDS = 512;
constexpr size_t MAX_HOTWORD_BYTES = 128;
constexpr float MAX_TAIL_SILENCE_S = 30.0f;
constexpr size_t STREAM_FEED_BLOCK_SAMPLES = 160000; // 10 s at 16 kHz

double elapsed_ms(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

[[noreturn]] void fail(const std::string & msg) {
    throw std::runtime_error("tinyasr: " + msg);
}

void validate_options(const Options & options) {
    if (options.model_path.empty()) fail("model_path is required");
    if (options.n_threads < 1 || options.n_threads > MAX_THREADS) {
        fail("n_threads must be between 1 and " + std::to_string(MAX_THREADS));
    }
}

void validate_request(const TranscribeRequest & request) {
    if (request.beam_size < 1 || request.beam_size > MAX_BEAM_SIZE) {
        fail("beam_size must be between 1 and " + std::to_string(MAX_BEAM_SIZE));
    }
    if (request.max_symbols_per_step < 1 || request.max_symbols_per_step > MAX_SYMBOLS_PER_STEP) {
        fail("max_symbols_per_step must be between 1 and " + std::to_string(MAX_SYMBOLS_PER_STEP));
    }
    if (!std::isfinite(request.hotword_score) || request.hotword_score < 0.0f) {
        fail("hotword_score must be a finite non-negative number");
    }
    if (request.hotwords.size() > MAX_HOTWORDS) {
        fail("hotwords exceeds limit of " + std::to_string(MAX_HOTWORDS));
    }
    for (const std::string & hw : request.hotwords) {
        if (hw.size() > MAX_HOTWORD_BYTES) {
            fail("hotword entry exceeds limit of " + std::to_string(MAX_HOTWORD_BYTES) + " bytes");
        }
    }
}

void validate_pcm(const float * pcm, size_t samples) {
    for (size_t i = 0; i < samples; ++i) {
        if (!std::isfinite(pcm[i])) {
            fail("audio contains non-finite sample (NaN or Inf)");
        }
    }
}

bool is_coreml_backend_request(const std::string & req) {
    std::string low = req;
    std::transform(low.begin(), low.end(), low.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return low == "coreml" || low == "ane" || low == "npu" || low == "neural_engine";
}

#if defined(PARAKEET_USE_COREML) && defined(QVAC_COREML_NS)
namespace qcm = QVAC_COREML_NS;

std::string canonical_path_str(const std::string & path) {
    if (path.empty()) return path;
    std::error_code ec;
    std::filesystem::path p = std::filesystem::weakly_canonical(path, ec);
    if (ec) p = std::filesystem::absolute(path, ec).lexically_normal();
    return ec ? path : p.string();
}

bool dir_is_writable(const std::string & dir) {
    if (dir.empty()) return false;
#if !defined(_WIN32)
    return ::access(dir.c_str(), W_OK | X_OK) == 0;
#else
    return true;
#endif
}

bool source_matches_disk(const qcm::SourceStat & expected) {
    if (expected.changed || expected.path.empty()) return false;
#if !defined(_WIN32)
    struct stat st{};
    if (::stat(expected.path.c_str(), &st) != 0) return false;
    const uint64_t sz = static_cast<uint64_t>(st.st_size);
#if defined(__APPLE__)
    const int64_t mtime_ns = static_cast<int64_t>(st.st_mtimespec.tv_sec) * 1000000000LL + st.st_mtimespec.tv_nsec;
#else
    const int64_t mtime_ns = static_cast<int64_t>(st.st_mtim.tv_sec) * 1000000000LL + st.st_mtim.tv_nsec;
#endif
    return sz == expected.size &&
           mtime_ns == expected.mtime_ns &&
           static_cast<uint64_t>(st.st_ino) == expected.ino &&
           static_cast<uint64_t>(st.st_dev) == expected.dev;
#else
    return true;
#endif
}

bool loaded_stat_matches_source(const detail::LoadedFileStat & st, const qcm::SourceStat & expected) {
    if (!st.valid || st.changed || expected.changed) return false;
    return st.size == expected.size &&
           st.mtime_ns == expected.mtime_ns &&
           st.ino == expected.ino &&
           st.dev == expected.dev;
}

detail::CoremlUnits map_compute_units(qcm::ComputeUnits u) {
    switch (u) {
        case qcm::ComputeUnits::all:         return detail::CoremlUnits::all;
        case qcm::ComputeUnits::cpu_and_gpu: return detail::CoremlUnits::cpu_and_gpu;
        case qcm::ComputeUnits::cpu_only:    return detail::CoremlUnits::cpu_only;
        case qcm::ComputeUnits::cpu_and_ane:
        default:                             return detail::CoremlUnits::cpu_and_ane;
    }
}

void on_tinyasr_compile_phase(void * ctx_ptr) {
    if (auto * ctx = static_cast<qcm::PrepareContext *>(ctx_ptr)) {
        ctx->phase(qcm::PreparePhase::compiling);
    }
}

bool on_tinyasr_abandoned(void * ctx_ptr) {
    auto * ctx = static_cast<qcm::PrepareContext *>(ctx_ptr);
    return ctx != nullptr && ctx->abandoned();
}

// Plain function pointer: captures no Engine or model state, safe across
// Engine destruction and process exit (coordinated by parakeet_coreml).
qcm::PrepareResult prepare_tinyasr_coreml_slot(const qcm::PrepareRequest & req, qcm::PrepareContext & ctx) {
    qcm::PrepareResult out;
    if (ctx.abandoned()) {
        out.error = qcm::Error::transient("prepare abandoned");
        return out;
    }
    if (!source_matches_disk(req.source)) {
        out.error = qcm::Error::transient("source_changed: GGUF replaced since engine loaded", "qvac.coreml", 1);
        return out;
    }
    try {
        ctx.phase(qcm::PreparePhase::digesting);
        // Fast path: check cache with metadata-only header open (0 weight bytes loaded).
        {
            detail::TinyAsrModel meta_model(req.source.path, /*use_gpu=*/false, /*n_threads=*/1, "cpu", /*metadata_only=*/true);
            if (!source_matches_disk(req.source)) {
                out.error = qcm::Error::transient("source_changed: GGUF replaced during digest", "qvac.coreml", 1);
                return out;
            }
            const std::string cached =
                detail::TinyAsrCoremlEncoder::resolve_cached_bundle(meta_model, req.source.path, req.cache_dir);
            if (detail::TinyAsrCoremlEncoder::is_valid_compiled_bundle(cached)) {
                out.artifact_path = canonical_path_str(cached);
                out.artifact_key = req.key;
                out.cache_hit = true;
                return out;
            }
        }

        if (req.options == "generate=never") {
            out.error = qcm::Error::deterministic("Core ML bundle absent and generate=never");
            return out;
        }
        if (ctx.abandoned()) {
            out.error = qcm::Error::transient("prepare abandoned");
            return out;
        }

        ctx.phase(qcm::PreparePhase::generating);
        detail::TinyAsrModel model(req.source.path, /*use_gpu=*/false, /*n_threads=*/2, "cpu");
        if (!loaded_stat_matches_source(model.source_stat(), req.source) || !source_matches_disk(req.source)) {
            out.error = qcm::Error::transient("source_changed: GGUF replaced during Core ML preparation", "qvac.coreml", 1);
            return out;
        }
        if (ctx.abandoned()) {
            out.error = qcm::Error::transient("prepare abandoned");
            return out;
        }

        bool cache_hit = false;
        double compile_ms = 0.0;
        std::string err;
        bool would_block = false;
        bool det_err = false;
        const std::string bundle = detail::TinyAsrCoremlEncoder::prepare_compiled_bundle(
            model, req.source.path, req.cache_dir,
            &cache_hit, &compile_ms, &err, &would_block, &det_err,
            &on_tinyasr_compile_phase, &on_tinyasr_abandoned, &ctx);
        if (would_block) {
            out.would_block = true;
            return out;
        }
        if (bundle.empty()) {
            const std::string msg = err.empty() ? "Core ML prepare failed" : err;
            out.error = det_err ? qcm::Error::deterministic(msg) : qcm::Error::transient(msg);
            return out;
        }
        out.artifact_path = canonical_path_str(bundle);
        out.artifact_key = req.key;
        out.cache_hit = cache_hit;
        return out;
    } catch (const std::exception & e) {
        out.error = qcm::Error::transient(e.what());
        return out;
    } catch (...) {
        out.error = qcm::Error::transient("unknown error preparing TinyASR Core ML bundle");
        return out;
    }
}

qcm::LoadResult load_tinyasr_coreml_slot(const qcm::LoadRequest & req) {
    qcm::LoadResult out;
    if (req.artifact_path.empty() || !detail::TinyAsrCoremlEncoder::is_valid_compiled_bundle(req.artifact_path)) {
        out.artifact_gone = true;
        out.error = qcm::Error::transient("compiled Core ML bundle is missing or incomplete");
        return out;
    }
    std::string err;
    auto enc = detail::TinyAsrCoremlEncoder::load_compiled_bundle(
        req.artifact_path, map_compute_units(req.units), /*cache_hit=*/true, /*compile_ms=*/0.0, &err, req.geometry);
    if (!enc) {
        // Quarantine the broken/mismatched bundle and signal artifact_gone so the
        // shared scheduler regenerates it cleanly (bounded by its retry limit).
        detail::TinyAsrCoremlEncoder::quarantine_bundle(req.artifact_path);
        out.rejected = true;
        out.artifact_gone = true;
        out.error = qcm::Error::transient(err.empty() ? "MLModel load failed" : err);
        return out;
    }
    out.model = std::shared_ptr<detail::TinyAsrCoremlEncoder>(std::move(enc));
    return out;
}
#endif

} // namespace

struct Engine::Impl {
    Options options;
    std::unique_ptr<detail::TinyAsrModel> model;
    std::unique_ptr<detail::FbankExtractor> fbank;
    std::atomic<uint64_t> cancel_gen{ 0 };
    std::mutex mutex;

#if defined(PARAKEET_USE_COREML) && defined(QVAC_COREML_NS)
    std::shared_ptr<qcm::Slot> coreml_slot;
    std::shared_ptr<qcm::Group> coreml_group;
    bool coreml_strict = false;
    qcm::Wait coreml_acquire_wait = qcm::Wait::none;
    std::optional<int64_t> coreml_strict_wait_ms;

    qcm::Handle acquire_coreml_if_ready() const {
        if (!coreml_slot || coreml_slot->state() != qcm::SlotState::ready) return {};
        try {
            auto acq = coreml_slot->acquire(qcm::Demand::if_ready);
            return std::move(acq.model);
        } catch (const qcm::CoremlError &) {
            return {};
        }
    }

    qcm::Handle acquire_coreml_for_stream() const {
        if (!coreml_slot) {
            if (coreml_strict) {
                fail("Core ML ANE is required but no Core ML slot is configured");
            }
            return {};
        }
        if (coreml_strict) {
            // Strict policy: ALWAYS demand a live Core ML model and propagate terminal/retire/timeout errors.
            auto acq = coreml_slot->acquire(qcm::Demand::now);
            if (!acq.model) {
                fail("Core ML ANE acquisition returned no model under strict policy");
            }
            return std::move(acq.model);
        }
        try {
            const qcm::Demand demand = (coreml_acquire_wait == qcm::Wait::call)
                ? qcm::Demand::now
                : qcm::Demand::if_ready;
            auto acq = coreml_slot->acquire(demand);
            return std::move(acq.model);
        } catch (const qcm::CoremlError &) {
            return {};
        }
    }

    bool coreml_ready() const noexcept {
        return coreml_slot != nullptr && coreml_slot->state() == qcm::SlotState::ready;
    }

    bool wait_coreml(int timeout_ms) {
        if (!coreml_slot) return false;
        if (coreml_ready()) return true;
        if (timeout_ms <= 0 || !coreml_group) return false;
        coreml_group->wait(std::chrono::milliseconds(timeout_ms));
        return coreml_ready();
    }
#endif

    void load() {
        validate_options(options);
        if (!options.backends_dir.empty()) {
            ::parakeet::set_backends_directory(options.backends_dir);
        }

        const bool want_coreml = is_coreml_backend_request(options.backend);
        // Honor options.use_gpu for the GGML fallback path when Core ML is unavailable/compiling.
        const bool ggml_use_gpu = options.use_gpu;
        const std::string ggml_backend = want_coreml
            ? (options.use_gpu ? std::string("auto") : std::string("cpu"))
            : options.backend;

        model = std::make_unique<detail::TinyAsrModel>(
            options.model_path, ggml_use_gpu, options.n_threads, ggml_backend);
        const auto & cfg = model->config();
        fbank = std::make_unique<detail::FbankExtractor>(cfg.sample_rate, cfg.n_mels);

        if (want_coreml) {
#if defined(PARAKEET_USE_COREML) && defined(QVAC_COREML_NS)
            qcm::Options cm_opts;
            if (!options.coreml_cache_dir.empty()) {
                cm_opts.cache_dir = options.coreml_cache_dir;
            }
            const qcm::Resolved resolved = qcm::resolve_coreml(cm_opts, "PARAKEET");
            for (const std::string & w : resolved.warnings) {
                PARAKEET_LOG_WARN("tinyasr: Core ML option warning: %s\n", w.c_str());
            }
            if (!resolved.enabled()) {
                PARAKEET_LOG_INFO("tinyasr: Core ML disabled (%s); running on %s\n",
                                  resolved.disabled_reason.c_str(), model->backend_name());
                return;
            }

            coreml_strict = resolved.strict();
            coreml_acquire_wait = resolved.acquire_wait();
            coreml_strict_wait_ms = resolved.strict_wait_ms;

            const std::string canon_model = canonical_path_str(options.model_path);
            std::string cache_dir = resolved.cache_dir;
            if (cache_dir.empty()) {
                const std::string parent = std::filesystem::path(canon_model).parent_path().string();
                if (dir_is_writable(parent)) {
                    cache_dir = parent;
                }
            }
            if (cache_dir.empty()) {
                const std::string msg = "no writable Core ML cache directory (set coreml_cache_dir or QVAC_COREML_CACHE_DIR)";
                if (coreml_strict) fail("Core ML ANE unavailable: " + msg);
                PARAKEET_LOG_WARN("tinyasr: %s; running on %s\n", msg.c_str(), model->backend_name());
                return;
            }

            const std::string cached_bundle =
                detail::TinyAsrCoremlEncoder::resolve_cached_bundle(*model, canon_model, cache_dir);
            const bool warm = detail::TinyAsrCoremlEncoder::is_valid_compiled_bundle(cached_bundle);
            if (!warm && resolved.generate == qcm::Generate::never) {
                const std::string msg = "no cached Core ML bundle and generate=never";
                if (coreml_strict) fail("Core ML ANE unavailable: " + msg);
                PARAKEET_LOG_INFO("tinyasr: %s; running on %s\n", msg.c_str(), model->backend_name());
                return;
            }

            const auto & fstat = model->source_stat();
            qcm::SourceStat src_stat;
            src_stat.path = fstat.valid ? fstat.path : canon_model;
            src_stat.size = fstat.size;
            src_stat.mtime_ns = fstat.mtime_ns;
            src_stat.ino = fstat.ino;
            src_stat.dev = fstat.dev;
            src_stat.changed = !fstat.valid || fstat.changed;

            const qcm::ComputeUnits resolved_units = resolved.units_or(qcm::ComputeUnits::cpu_and_ane);

            // Always route through Route::generate so a corrupt/quarantined cached
            // bundle can self-heal via regeneration; warm hits return in < 1 ms.
            qcm::SlotSpec spec;
            spec.engine = "tinyasr";
            spec.stage = "encoder";
            spec.units = resolved_units;
            spec.route = qcm::Route::generate;
            spec.load_fn = &load_tinyasr_coreml_slot;
            spec.prepare_fn = &prepare_tinyasr_coreml_slot;
            spec.shareable = true;
            spec.geometry = {
                static_cast<int64_t>(cfg.arch),
                static_cast<int64_t>(cfg.chunk_frames),
                static_cast<int64_t>(cfg.n_mels),
                static_cast<int64_t>(cfg.encoder_out_dim),
            };
            if (qcm::units_include_ane(resolved_units)) {
                spec.ane_compile_reserve_bytes =
                    static_cast<uint64_t>(static_cast<double>(model->weights_bytes()) * 1.6);
            }
            spec.prepare.source = src_stat;
            spec.prepare.cache_dir = cache_dir;
            spec.prepare.options = (resolved.generate == qcm::Generate::never) ? "generate=never" : "out=fp16";
            if (!src_stat.changed) {
                spec.prepare.key = "tinyasr-v" + std::to_string(detail::TINYASR_COREML_SCHEMA_VERSION) + "\n" +
                                   cache_dir + "\n" + src_stat.path + "\n" +
                                   std::to_string(src_stat.size) + "\n" + std::to_string(src_stat.mtime_ns) + "\n" +
                                   std::to_string(src_stat.ino) + "\n" + std::to_string(src_stat.dev);
            }

            qcm::SlotPolicy policy = qcm::SlotPolicy::from(resolved);
            policy.cache_dir = cache_dir;
            auto manager = qcm::Manager::instance();
            coreml_slot = manager->make_slot(std::move(spec), std::move(policy));

            const bool sync_wait = options.coreml_sync || warm || coreml_strict ||
                                   resolved.wait == qcm::Wait::construct;
            coreml_group = manager->issue_group(
                qcm::GroupKind::construction,
                { qcm::GroupRequest{ coreml_slot, qcm::Priority::minimal } },
                /*waited=*/sync_wait);

            if (sync_wait) {
                if (coreml_strict && coreml_strict_wait_ms.has_value()) {
                    coreml_group->wait(std::chrono::milliseconds(*coreml_strict_wait_ms));
                } else {
                    coreml_group->wait();
                }
                if (!coreml_ready()) {
                    const qcm::SlotStatus st = coreml_slot->status();
                    const std::string reason = st.reason.empty() ? "unknown error" : st.reason;
                    if (coreml_strict) {
                        fail("Core ML ANE unavailable and Core ML is required: " + reason);
                    }
                    PARAKEET_LOG_WARN("tinyasr: Core ML ANE unavailable (%s); falling back to %s\n",
                                      reason.c_str(), model->backend_name());
                }
            }
#else
            if (std::getenv("PARAKEET_COREML_DISABLE") != nullptr) {
                PARAKEET_LOG_INFO("tinyasr: Core ML disabled (PARAKEET_COREML_DISABLE); running on %s\n",
                                  model->backend_name());
                return;
            }
            fail("Core ML / Neural Engine backend requires building on Apple with PARAKEET_COREML=ON");
#endif
        }
    }
};

struct Stream::Impl {
    // Declared FIRST so `engine` (owning TinyAsrModel & ggml backends) is destroyed
    // AFTER `enc_state` (ggml_backend_sched_t), `fbank_stream`, `decoder`, and `coreml_handle`.
    std::shared_ptr<Engine::Impl> engine;
    mutable std::mutex stream_mutex;

    enum class Lifecycle { Active, Finalized, Failed };
    Lifecycle lifecycle = Lifecycle::Active;
    Result final_result;
    uint64_t start_cancel_gen = 0;

    int lang_id = 0;
    int beam_size = 1;
    int max_symbols_per_step = 10;

    detail::FbankStream fbank_stream;
    detail::EncoderStreamState enc_state;
    detail::TransducerDecoder decoder;

#if defined(PARAKEET_USE_COREML) && defined(QVAC_COREML_NS)
    qcm::Handle coreml_handle;
    std::unique_ptr<detail::TinyAsrCoremlState> coreml_state;
#endif
    bool used_coreml = false;
    bool chunk_started = false;
    bool cancelled = false;

    // Sliding fbank buffer holding unconsumed 100 Hz frames with read cursor to avoid O(N^2) erase.
    std::vector<float> pending_fbank;
    size_t pending_offset_frames = 0;
    int pending_frames = 0;

    double fbank_ms = 0.0;
    double encode_ms = 0.0;
    double decode_ms = 0.0;

    Impl(std::shared_ptr<Engine::Impl> eng, const TranscribeRequest & req)
        : engine(std::move(eng)),
          start_cancel_gen(engine->cancel_gen.load(std::memory_order_relaxed)),
          lang_id(engine->model->resolve_language(req.language)),
          beam_size(req.beam_size),
          max_symbols_per_step(req.max_symbols_per_step),
          fbank_stream(*engine->fbank),
          decoder(*engine->model, lang_id, beam_size, max_symbols_per_step, req.hotwords, req.hotword_score) {
        enc_state.init(*engine->model);
        attach_coreml_if_ready();
    }

    bool is_cancelled() const noexcept {
        return cancelled || engine->cancel_gen.load(std::memory_order_relaxed) != start_cancel_gen;
    }

    const float * pending_data() const noexcept {
        const int n_mels = engine->model->config().n_mels;
        return pending_fbank.data() + pending_offset_frames * static_cast<size_t>(n_mels);
    }

    void consume_pending(int n_frames) {
        const int take = std::min(n_frames, pending_frames);
        pending_offset_frames += static_cast<size_t>(take);
        pending_frames -= take;
        if (pending_frames == 0) {
            pending_fbank.clear();
            pending_offset_frames = 0;
        } else if (pending_offset_frames >= 256 && pending_offset_frames >= static_cast<size_t>(pending_frames)) {
            const int n_mels = engine->model->config().n_mels;
            const size_t drop_elems = pending_offset_frames * static_cast<size_t>(n_mels);
            const size_t keep_elems = static_cast<size_t>(pending_frames) * static_cast<size_t>(n_mels);
            std::memmove(pending_fbank.data(), pending_fbank.data() + drop_elems, keep_elems * sizeof(float));
            pending_fbank.resize(keep_elems);
            pending_offset_frames = 0;
        }
    }

    void clear_pending() {
        pending_fbank.clear();
        pending_offset_frames = 0;
        pending_frames = 0;
    }

    void attach_coreml_if_ready() {
#if defined(PARAKEET_USE_COREML) && defined(QVAC_COREML_NS)
        if (chunk_started) return;
        qcm::Handle h = engine->acquire_coreml_for_stream();
        if (h) {
            auto * new_enc = h->as<detail::TinyAsrCoremlEncoder>();
            auto * cur_enc = coreml_handle ? coreml_handle->as<detail::TinyAsrCoremlEncoder>() : nullptr;
            if (new_enc != cur_enc || !coreml_state) {
                coreml_handle = std::move(h);
                coreml_state = new_enc->create_state(*engine->model);
            } else {
                coreml_handle = std::move(h);
                coreml_state->reset(*engine->model);
            }
        } else {
            coreml_handle.reset();
            coreml_state.reset();
        }
#endif
    }

    int chunk_required_fbank() const noexcept {
        const auto & cfg = engine->model->config();
        const int C = cfg.chunk_frames;
        // Zipformer needs 3 lookahead 50 Hz frames (= 6 fbank frames) for symmetric 7x7 ConvNeXt.
        // Zapformer ConvNeXt is causal (left_pad 6, 0 lookahead).
        return (cfg.arch == Arch::Zipformer) ? (2 * C + 13) : (2 * C + 7);
    }

    int chunk_stride_fbank() const noexcept {
        return 2 * engine->model->config().chunk_frames;
    }

    std::vector<float> run_coreml_chunk(const detail::TinyAsrModel & model,
                                        const float * fbank_chunk,
                                        int chunk_fbank_frames,
                                        int valid_50hz,
                                        int & out_frames) {
#if defined(PARAKEET_USE_COREML) && defined(QVAC_COREML_NS)
        try {
            auto pred_lock = coreml_handle->lock_for_prediction();
            auto * enc = coreml_handle->as<detail::TinyAsrCoremlEncoder>();
            return enc->encode_chunk(model, fbank_chunk, chunk_fbank_frames, valid_50hz, lang_id, *coreml_state, out_frames);
        } catch (const std::exception & e) {
            coreml_handle->retire(e.what());
            coreml_handle.reset();
            coreml_state.reset();
            lifecycle = Lifecycle::Failed;
            PARAKEET_LOG_WARN("tinyasr: Core ML prediction failed (%s); retiring Core ML encoder\n", e.what());
            throw;
        }
#else
        (void) model; (void) fbank_chunk; (void) chunk_fbank_frames; (void) valid_50hz; (void) out_frames;
        fail("Core ML not compiled");
#endif
    }

    void process_available_chunks() {
        const auto & model = *engine->model;
        const auto & cfg = model.config();
        const int need = chunk_required_fbank();
        const int stride = chunk_stride_fbank();

        if (!chunk_started && pending_frames >= need) {
            attach_coreml_if_ready();
        }

        while (pending_frames >= need) {
            if (is_cancelled()) {
                cancelled = true;
                return;
            }
            chunk_started = true;
            const auto t_enc = Clock::now();
            int out_frames = 0;
            std::vector<float> enc_out;
            try {
                std::lock_guard<std::mutex> lock(engine->mutex);
#if defined(PARAKEET_USE_COREML) && defined(QVAC_COREML_NS)
                if (coreml_handle && coreml_state) {
                    enc_out = run_coreml_chunk(model, pending_data(), need, cfg.chunk_frames, out_frames);
                    used_coreml = true;
                } else
#endif
                if (cfg.arch == Arch::Zipformer) {
                    enc_out = detail::zipformer_encode_chunk(
                        model, pending_data(), need, cfg.chunk_frames, lang_id, enc_state, out_frames);
                } else {
                    enc_out = detail::zapformer_encode_chunk(
                        model, pending_data(), need, cfg.chunk_frames, lang_id, enc_state, out_frames);
                }
            } catch (...) {
                lifecycle = Lifecycle::Failed;
                throw;
            }
            encode_ms += elapsed_ms(t_enc);

            if (is_cancelled()) {
                cancelled = true;
                return;
            }

            const auto t_dec = Clock::now();
            const bool dec_ok = decoder.decode_frames(
                enc_out.data(), out_frames, &engine->cancel_gen, start_cancel_gen);
            decode_ms += elapsed_ms(t_dec);
            if (!dec_ok) {
                cancelled = true;
                return;
            }

            consume_pending(stride);
        }
    }

    void flush_remaining_fbank() {
        const auto & model = *engine->model;
        const auto & cfg = model.config();
        const int n_mels = cfg.n_mels;
        const int need = chunk_required_fbank();

        // Fewer than 9 fbank frames yields zero 50 Hz subsampling frames: nothing to encode.
        if (pending_frames < 9) {
            clear_pending();
            return;
        }
        if (!chunk_started) {
            attach_coreml_if_ready();
        }

        // Loop until all remaining 50 Hz frames are drained (handles Zipformer remainders
        // of 2*chunk + 9 .. 2*chunk + 12 frames where > chunk_frames 50 Hz frames remain).
        std::vector<float> padded;
        while (pending_frames >= 9) {
            if (is_cancelled()) {
                cancelled = true;
                clear_pending();
                return;
            }
            chunk_started = true;
            const int avail_50hz = (pending_frames - 7) / 2;
            const int valid_50hz = std::min(avail_50hz, cfg.chunk_frames);
            if (valid_50hz <= 0) break;

            const bool use_coreml_now =
#if defined(PARAKEET_USE_COREML) && defined(QVAC_COREML_NS)
                (coreml_handle && coreml_state);
#else
                false;
#endif
            const int target_fb = (use_coreml_now || cfg.arch == Arch::Zipformer)
                ? need
                : (2 * valid_50hz + 7);
            const int copy_fb = std::min(pending_frames, target_fb);
            padded.assign(static_cast<size_t>(target_fb) * static_cast<size_t>(n_mels), 0.0f);
            std::memcpy(padded.data(), pending_data(),
                        static_cast<size_t>(copy_fb) * static_cast<size_t>(n_mels) * sizeof(float));

            const auto t_enc = Clock::now();
            int out_frames = 0;
            std::vector<float> enc_out;
            try {
                std::lock_guard<std::mutex> lock(engine->mutex);
#if defined(PARAKEET_USE_COREML) && defined(QVAC_COREML_NS)
                if (coreml_handle && coreml_state) {
                    enc_out = run_coreml_chunk(model, padded.data(), target_fb, valid_50hz, out_frames);
                    used_coreml = true;
                } else
#endif
                if (cfg.arch == Arch::Zipformer) {
                    enc_out = detail::zipformer_encode_chunk(
                        model, padded.data(), target_fb, valid_50hz, lang_id, enc_state, out_frames);
                } else {
                    enc_out = detail::zapformer_encode_chunk(
                        model, padded.data(), target_fb, valid_50hz, lang_id, enc_state, out_frames);
                }
            } catch (...) {
                lifecycle = Lifecycle::Failed;
                throw;
            }
            encode_ms += elapsed_ms(t_enc);

            if (is_cancelled()) {
                cancelled = true;
                clear_pending();
                return;
            }

            const auto t_dec = Clock::now();
            const bool dec_ok = decoder.decode_frames(
                enc_out.data(), out_frames, &engine->cancel_gen, start_cancel_gen);
            decode_ms += elapsed_ms(t_dec);
            if (!dec_ok) {
                cancelled = true;
                clear_pending();
                return;
            }

            consume_pending(2 * valid_50hz);
        }

        clear_pending();
    }

    Result snapshot(bool finalized) const {
        Result res;
        decoder.extract_result(res, finalized);
        res.cancelled = cancelled || is_cancelled();
        res.fbank_ms = fbank_ms;
        res.encode_ms = encode_ms;
        res.decode_ms = decode_ms;
        res.encoder_used_coreml = used_coreml;
#if defined(PARAKEET_USE_COREML) && defined(QVAC_COREML_NS)
        if (used_coreml && coreml_handle) {
            res.backend = coreml_handle->as<detail::TinyAsrCoremlEncoder>()->backend_label();
        } else {
            res.backend = engine->model->backend_name();
        }
#else
        res.backend = engine->model->backend_name();
#endif
        return res;
    }
};

Stream::Stream(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Stream::~Stream() = default;
Stream::Stream(Stream &&) noexcept = default;
Stream & Stream::operator=(Stream &&) noexcept = default;

void Stream::accept_waveform(const float * pcm, size_t samples, int sample_rate) {
    if (!impl_) fail("stream moved from");
    std::lock_guard<std::mutex> lock(impl_->stream_mutex);
    if (impl_->lifecycle != Impl::Lifecycle::Active) {
        fail("stream is not active (finalized or failed); call reset() before accepting more audio");
    }
    if (sample_rate != impl_->engine->model->config().sample_rate) {
        fail("audio sample rate must match " + std::to_string(impl_->engine->model->config().sample_rate) + " Hz");
    }
    if (!pcm || samples == 0) return;
    validate_pcm(pcm, samples);
    if (impl_->is_cancelled()) {
        impl_->cancelled = true;
        return;
    }

    const auto t0 = Clock::now();
    const int n_new = impl_->fbank_stream.push(pcm, samples, impl_->pending_fbank);
    impl_->pending_frames += n_new;
    impl_->fbank_ms += elapsed_ms(t0);

    impl_->process_available_chunks();
}

Result Stream::partial() const {
    if (!impl_) fail("stream moved from");
    std::lock_guard<std::mutex> lock(impl_->stream_mutex);
    if (impl_->lifecycle == Impl::Lifecycle::Finalized) {
        return impl_->final_result;
    }
    return impl_->snapshot(/*finalized=*/false);
}

Result Stream::finalize(float tail_silence_s) {
    if (!impl_) fail("stream moved from");
    std::lock_guard<std::mutex> lock(impl_->stream_mutex);
    if (impl_->lifecycle == Impl::Lifecycle::Finalized) {
        return impl_->final_result;
    }
    if (impl_->lifecycle == Impl::Lifecycle::Failed) {
        fail("stream failed; call reset() before finalizing");
    }
    if (!std::isfinite(tail_silence_s) || tail_silence_s < 0.0f || tail_silence_s > MAX_TAIL_SILENCE_S) {
        fail("tail_silence_s must be finite and in [0, 30] seconds");
    }
    if (impl_->is_cancelled()) {
        impl_->cancelled = true;
        impl_->final_result = impl_->snapshot(/*finalized=*/true);
        impl_->lifecycle = Impl::Lifecycle::Finalized;
        return impl_->final_result;
    }

    const auto & cfg = impl_->engine->model->config();
    if (tail_silence_s > 0.0f) {
        const size_t n_sil = static_cast<size_t>(std::llround(
            static_cast<double>(tail_silence_s) * static_cast<double>(cfg.sample_rate)));
        if (n_sil > 0) {
            std::vector<float> zeros(n_sil, 0.0f);
            const auto t0 = Clock::now();
            const int n_new = impl_->fbank_stream.push(zeros.data(), zeros.size(), impl_->pending_fbank);
            impl_->pending_frames += n_new;
            impl_->fbank_ms += elapsed_ms(t0);
            impl_->process_available_chunks();
        }
    }
    if (!impl_->is_cancelled()) {
        const auto t0 = Clock::now();
        const int n_new = impl_->fbank_stream.flush(impl_->pending_fbank);
        impl_->pending_frames += n_new;
        impl_->fbank_ms += elapsed_ms(t0);
        impl_->process_available_chunks();
        impl_->flush_remaining_fbank();
    } else {
        impl_->cancelled = true;
    }

    impl_->final_result = impl_->snapshot(/*finalized=*/true);
    impl_->lifecycle = Impl::Lifecycle::Finalized;
    return impl_->final_result;
}

void Stream::reset(const TranscribeRequest & request) {
    if (!impl_) fail("stream moved from");
    std::lock_guard<std::mutex> lock(impl_->stream_mutex);
    validate_request(request);
    impl_->lifecycle = Impl::Lifecycle::Active;
    impl_->final_result = Result{};
    impl_->start_cancel_gen = impl_->engine->cancel_gen.load(std::memory_order_relaxed);
    impl_->cancelled = false;
    impl_->lang_id = impl_->engine->model->resolve_language(request.language);
    impl_->beam_size = request.beam_size;
    impl_->max_symbols_per_step = request.max_symbols_per_step;
    impl_->fbank_stream.reset();
    impl_->enc_state.init(*impl_->engine->model);
    impl_->used_coreml = false;
    impl_->chunk_started = false;
    impl_->attach_coreml_if_ready();
    impl_->decoder.reset(impl_->lang_id, impl_->beam_size, impl_->max_symbols_per_step,
                         request.hotwords, request.hotword_score);
    impl_->clear_pending();
    impl_->fbank_ms = 0.0;
    impl_->encode_ms = 0.0;
    impl_->decode_ms = 0.0;
}

Engine::Engine(const Options & options) : impl_(std::make_shared<Impl>()) {
    impl_->options = options;
    impl_->load();
}

Engine::~Engine() = default;

Result Engine::transcribe(const float * pcm, size_t samples, int sample_rate, const TranscribeRequest & request) {
    validate_request(request);
    if (sample_rate != impl_->model->config().sample_rate) {
        fail("audio must be sampled at " + std::to_string(impl_->model->config().sample_rate) + " Hz");
    }
    if (!pcm || samples == 0) {
        fail("audio must not be empty");
    }
    validate_pcm(pcm, samples);

    const uint64_t start_gen = impl_->cancel_gen.load(std::memory_order_relaxed);
    const int lang_id = impl_->model->resolve_language(request.language);

    // Explicit encoding mode: streaming_chunks=true runs causal chunked streaming
    // (using Core ML ANE when ready); streaming_chunks=false always runs deterministic
    // bidirectional offline GGML encoding regardless of Core ML readiness.
    if (request.streaming_chunks) {
        auto stream = create_stream(request);
        for (size_t pos = 0; pos < samples; pos += STREAM_FEED_BLOCK_SAMPLES) {
            if (impl_->cancel_gen.load(std::memory_order_relaxed) != start_gen) {
                Result cancelled_res = stream->partial();
                cancelled_res.cancelled = true;
                return cancelled_res;
            }
            const size_t n = std::min(STREAM_FEED_BLOCK_SAMPLES, samples - pos);
            stream->accept_waveform(pcm + pos, n, sample_rate);
        }
        return stream->finalize();
    }

    Result res;
    res.language = impl_->model->config().lang_codes[(size_t) lang_id];
    res.backend = impl_->model->backend_name();

    const auto t_fb = Clock::now();
    int n_frames = 0;
    const std::vector<float> feats = impl_->fbank->compute(pcm, samples, n_frames);
    res.fbank_ms = elapsed_ms(t_fb);
    if (impl_->cancel_gen.load(std::memory_order_relaxed) != start_gen) {
        res.cancelled = true;
        return res;
    }
    if (n_frames < 9) {
        return res;
    }

    const auto t_enc = Clock::now();
    int out_frames = 0;
    std::vector<float> enc_out;
    {
        std::lock_guard<std::mutex> lock(impl_->mutex);
        if (impl_->model->config().arch == Arch::Zipformer) {
            enc_out = detail::zipformer_encode_offline(
                *impl_->model, feats.data(), n_frames, lang_id, out_frames, -1, &impl_->cancel_gen, start_gen);
        } else {
            enc_out = detail::zapformer_encode_offline(
                *impl_->model, feats.data(), n_frames, lang_id, out_frames, -1, &impl_->cancel_gen, start_gen);
        }
    }
    res.encode_ms = elapsed_ms(t_enc);

    if (impl_->cancel_gen.load(std::memory_order_relaxed) != start_gen) {
        res.cancelled = true;
        return res;
    }

    const auto t_dec = Clock::now();
    detail::TransducerDecoder dec(*impl_->model, lang_id, request.beam_size, request.max_symbols_per_step,
                                  request.hotwords, request.hotword_score);
    const bool dec_ok = dec.decode_frames(enc_out.data(), out_frames, &impl_->cancel_gen, start_gen);
    dec.extract_result(res, /*finalized=*/true);
    res.decode_ms = elapsed_ms(t_dec);
    res.backend = impl_->model->backend_name();
    if (!dec_ok || impl_->cancel_gen.load(std::memory_order_relaxed) != start_gen) {
        res.cancelled = true;
    }
    return res;
}

std::unique_ptr<Stream> Engine::create_stream(const TranscribeRequest & request) {
    validate_request(request);
    return std::unique_ptr<Stream>(new Stream(std::make_unique<Stream::Impl>(impl_, request)));
}

void Engine::cancel() noexcept {
    impl_->cancel_gen.fetch_add(1, std::memory_order_relaxed);
}

Arch Engine::arch() const noexcept { return impl_->model->config().arch; }
bool Engine::is_tdt() const noexcept { return impl_->model->config().is_tdt(); }
int Engine::sample_rate() const noexcept { return impl_->model->config().sample_rate; }
int Engine::chunk_frames() const noexcept { return impl_->model->config().chunk_frames; }
const std::vector<std::string> & Engine::languages() const noexcept { return impl_->model->config().lang_codes; }
const char * Engine::backend_name() const noexcept {
    try {
#if defined(PARAKEET_USE_COREML) && defined(QVAC_COREML_NS)
        if (auto h = impl_->acquire_coreml_if_ready()) {
            return h->as<detail::TinyAsrCoremlEncoder>()->backend_label();
        }
#endif
    } catch (...) {
    }
    return impl_->model->backend_name();
}

bool Engine::coreml_ready() const noexcept {
#if defined(PARAKEET_USE_COREML) && defined(QVAC_COREML_NS)
    return impl_->coreml_ready();
#else
    return false;
#endif
}

bool Engine::wait_coreml(int timeout_ms) {
#if defined(PARAKEET_USE_COREML) && defined(QVAC_COREML_NS)
    return impl_->wait_coreml(timeout_ms);
#else
    (void) timeout_ms;
    return false;
#endif
}

} // namespace parakeet::tinyasr
