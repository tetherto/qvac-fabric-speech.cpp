#include "parakeet/tinyasr.h"

#include "tinyasr/tinyasr_decoder.h"
#include "tinyasr/tinyasr_encoder.h"
#include "tinyasr/tinyasr_fbank.h"
#include "tinyasr/tinyasr_model.h"
#ifdef PARAKEET_USE_COREML
#include "tinyasr/tinyasr_coreml.h"
#endif

#include "parakeet_ctc.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <thread>

namespace parakeet::tinyasr {
namespace {

using Clock = std::chrono::steady_clock;

constexpr int MAX_THREADS = 1024;
constexpr int MAX_BEAM_SIZE = 32;
constexpr int MAX_SYMBOLS_PER_STEP = 64;
constexpr size_t MAX_HOTWORDS = 512;
constexpr size_t MAX_HOTWORD_BYTES = 128;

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

} // namespace

struct Engine::Impl {
    Options options;
    std::unique_ptr<detail::TinyAsrModel> model;
    std::unique_ptr<detail::FbankExtractor> fbank;
    std::atomic<bool> cancel_requested{ false };
    std::mutex mutex;

#ifdef PARAKEET_USE_COREML
    std::mutex coreml_mutex;
    std::condition_variable coreml_cv;
    std::shared_ptr<detail::TinyAsrCoremlEncoder> coreml_encoder;
    bool coreml_done = true;
    std::string coreml_error;
    std::thread coreml_thread;

    ~Impl() {
        if (coreml_thread.joinable()) {
            coreml_thread.join();
        }
    }

    std::shared_ptr<detail::TinyAsrCoremlEncoder> get_coreml() {
        std::lock_guard<std::mutex> lk(coreml_mutex);
        return coreml_encoder;
    }

    bool wait_coreml(int timeout_ms) {
        std::unique_lock<std::mutex> lk(coreml_mutex);
        if (timeout_ms <= 0) {
            return coreml_encoder != nullptr;
        }
        coreml_cv.wait_for(lk, std::chrono::milliseconds(timeout_ms), [&] { return coreml_done; });
        return coreml_encoder != nullptr;
    }
#endif

    void load() {
        validate_options(options);
        if (!options.backends_dir.empty()) {
            ::parakeet::set_backends_directory(options.backends_dir);
        }

        const bool want_coreml = is_coreml_backend_request(options.backend);
        const bool ggml_use_gpu = want_coreml ? false : options.use_gpu;
        const std::string ggml_backend = want_coreml ? std::string("cpu") : options.backend;

        model = std::make_unique<detail::TinyAsrModel>(
            options.model_path, ggml_use_gpu, options.n_threads, ggml_backend);
        const auto & cfg = model->config();
        fbank = std::make_unique<detail::FbankExtractor>(cfg.sample_rate, cfg.n_mels);

        if (want_coreml) {
#ifdef PARAKEET_USE_COREML
            const bool warm = detail::TinyAsrCoremlEncoder::has_cached_bundle(
                *model, options.model_path, options.coreml_cache_dir);
            if (options.coreml_sync || warm) {
                std::string err;
                auto enc = detail::TinyAsrCoremlEncoder::create(
                    *model, options.model_path, options.coreml_cache_dir, &err);
                std::lock_guard<std::mutex> lk(coreml_mutex);
                coreml_encoder = std::move(enc);
                coreml_error = std::move(err);
                coreml_done = true;
                if (!coreml_encoder && !coreml_error.empty()) {
                    std::fprintf(stderr, "[tinyasr] Core ML ANE unavailable (%s); falling back to %s\n",
                                 coreml_error.c_str(), model->backend_name());
                }
            } else {
                {
                    std::lock_guard<std::mutex> lk(coreml_mutex);
                    coreml_done = false;
                }
                const std::string mpath = options.model_path;
                const std::string cdir = options.coreml_cache_dir;
                coreml_thread = std::thread([this, mpath, cdir]() {
                    std::string err;
                    auto enc = detail::TinyAsrCoremlEncoder::create(*model, mpath, cdir, &err);
                    {
                        std::lock_guard<std::mutex> lk(coreml_mutex);
                        coreml_encoder = std::move(enc);
                        coreml_error = std::move(err);
                        coreml_done = true;
                    }
                    coreml_cv.notify_all();
                    if (!coreml_encoder && !coreml_error.empty()) {
                        std::fprintf(stderr, "[tinyasr] background Core ML ANE compile failed (%s); staying on %s\n",
                                     coreml_error.c_str(), model->backend_name());
                    }
                });
            }
#else
            fail("Core ML / Neural Engine backend requires building on Apple with PARAKEET_COREML=ON");
#endif
        }
    }
};

struct Stream::Impl {
    Engine::Impl * engine = nullptr;
    int lang_id = 0;
    int beam_size = 1;
    int max_symbols_per_step = 10;

    detail::FbankStream fbank_stream;
    detail::EncoderStreamState enc_state;
    detail::TransducerDecoder decoder;

#ifdef PARAKEET_USE_COREML
    std::shared_ptr<detail::TinyAsrCoremlEncoder> coreml_enc;
    std::unique_ptr<detail::TinyAsrCoremlState> coreml_state;
#endif
    bool used_coreml = false;
    bool chunk_started = false;

    // Sliding fbank buffer holding unconsumed 100 Hz frames [n_pending, n_mels].
    std::vector<float> pending_fbank;
    int pending_frames = 0;

    double fbank_ms = 0.0;
    double encode_ms = 0.0;
    double decode_ms = 0.0;

    Impl(Engine::Impl * eng, const TranscribeRequest & req)
        : engine(eng),
          lang_id(eng->model->resolve_language(req.language)),
          beam_size(req.beam_size),
          max_symbols_per_step(req.max_symbols_per_step),
          fbank_stream(*eng->fbank),
          decoder(*eng->model, lang_id, beam_size, max_symbols_per_step, req.hotwords, req.hotword_score) {
        enc_state.init(*eng->model);
        attach_coreml_if_ready();
    }

    void attach_coreml_if_ready() {
#ifdef PARAKEET_USE_COREML
        if (chunk_started) return;
        auto enc = engine->get_coreml();
        if (enc && enc != coreml_enc) {
            coreml_enc = std::move(enc);
            coreml_state = coreml_enc->create_state(*engine->model);
        } else if (coreml_enc && coreml_state) {
            coreml_state->reset(*engine->model);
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

    void process_available_chunks() {
        const auto & model = *engine->model;
        const auto & cfg = model.config();
        const int need = chunk_required_fbank();
        const int stride = chunk_stride_fbank();
        const int n_mels = cfg.n_mels;

        if (!chunk_started && pending_frames >= need) {
            attach_coreml_if_ready();
        }

        while (pending_frames >= need) {
            chunk_started = true;
            const auto t_enc = Clock::now();
            int out_frames = 0;
            std::vector<float> enc_out;
            {
                std::lock_guard<std::mutex> lock(engine->mutex);
#ifdef PARAKEET_USE_COREML
                if (coreml_enc && coreml_state) {
                    enc_out = coreml_enc->encode_chunk(
                        model, pending_fbank.data(), need, cfg.chunk_frames, lang_id, *coreml_state, out_frames);
                    used_coreml = true;
                } else
#endif
                if (cfg.arch == Arch::Zipformer) {
                    enc_out = detail::zipformer_encode_chunk(
                        model, pending_fbank.data(), need, cfg.chunk_frames, lang_id, enc_state, out_frames);
                } else {
                    enc_out = detail::zapformer_encode_chunk(
                        model, pending_fbank.data(), need, cfg.chunk_frames, lang_id, enc_state, out_frames);
                }
            }
            encode_ms += elapsed_ms(t_enc);

            const auto t_dec = Clock::now();
            decoder.decode_frames(enc_out.data(), out_frames);
            decode_ms += elapsed_ms(t_dec);

            // Slide window forward by `stride` fbank frames.
            pending_fbank.erase(pending_fbank.begin(),
                                pending_fbank.begin() + (ptrdiff_t) ((size_t) stride * (size_t) n_mels));
            pending_frames -= stride;
        }
    }

    void flush_remaining_fbank() {
        const auto & model = *engine->model;
        const auto & cfg = model.config();
        const int n_mels = cfg.n_mels;
        const int need = chunk_required_fbank();

        // Drain any remaining fbank frames by zero-padding up to one final chunk.
        if (pending_frames <= 7) {
            return;
        }
        if (!chunk_started) {
            attach_coreml_if_ready();
        }
        chunk_started = true;

        const int valid_50hz = std::max(1, (pending_frames - 7) / 2);
        std::vector<float> padded = pending_fbank;
        if (pending_frames < need) {
            padded.resize((size_t) need * (size_t) n_mels, 0.0f);
        }

        const auto t_enc = Clock::now();
        int out_frames = 0;
        std::vector<float> enc_out;
        {
            std::lock_guard<std::mutex> lock(engine->mutex);
#ifdef PARAKEET_USE_COREML
            if (coreml_enc && coreml_state) {
                enc_out = coreml_enc->encode_chunk(
                    model, padded.data(), need, std::min(valid_50hz, cfg.chunk_frames), lang_id, *coreml_state, out_frames);
                used_coreml = true;
            } else
#endif
            if (cfg.arch == Arch::Zipformer) {
                enc_out = detail::zipformer_encode_chunk(
                    model, padded.data(), need, std::min(valid_50hz, cfg.chunk_frames), lang_id, enc_state, out_frames);
            } else {
                const int chunk_fb = std::max(9, pending_frames);
                enc_out = detail::zapformer_encode_chunk(
                    model, pending_fbank.data(), chunk_fb, valid_50hz, lang_id, enc_state, out_frames);
            }
        }
        encode_ms += elapsed_ms(t_enc);

        const auto t_dec = Clock::now();
        decoder.decode_frames(enc_out.data(), out_frames);
        decode_ms += elapsed_ms(t_dec);

        pending_fbank.clear();
        pending_frames = 0;
    }

    Result snapshot() const {
        Result res;
        decoder.extract_result(res);
        res.fbank_ms = fbank_ms;
        res.encode_ms = encode_ms;
        res.decode_ms = decode_ms;
        res.encoder_used_coreml = used_coreml;
#ifdef PARAKEET_USE_COREML
        if (used_coreml && coreml_enc) {
            res.backend = coreml_enc->backend_label();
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
    if (sample_rate != impl_->engine->model->config().sample_rate) {
        fail("audio sample rate must match " + std::to_string(impl_->engine->model->config().sample_rate) + " Hz");
    }
    if (!pcm || samples == 0) return;
    validate_pcm(pcm, samples);

    const auto t0 = Clock::now();
    const int n_new = impl_->fbank_stream.push(pcm, samples, impl_->pending_fbank);
    impl_->pending_frames += n_new;
    impl_->fbank_ms += elapsed_ms(t0);

    impl_->process_available_chunks();
}

Result Stream::partial() const {
    if (!impl_) fail("stream moved from");
    return impl_->snapshot();
}

Result Stream::finalize(float tail_silence_s) {
    if (!impl_) fail("stream moved from");
    const auto & cfg = impl_->engine->model->config();
    if (tail_silence_s > 0.0f) {
        const size_t n_sil = (size_t) std::max<int64_t>(0, (int64_t) (tail_silence_s * (float) cfg.sample_rate));
        if (n_sil > 0) {
            std::vector<float> zeros(n_sil, 0.0f);
            const auto t0 = Clock::now();
            const int n_new = impl_->fbank_stream.push(zeros.data(), zeros.size(), impl_->pending_fbank);
            impl_->pending_frames += n_new;
            impl_->fbank_ms += elapsed_ms(t0);
            impl_->process_available_chunks();
        }
    }
    {
        const auto t0 = Clock::now();
        const int n_new = impl_->fbank_stream.flush(impl_->pending_fbank);
        impl_->pending_frames += n_new;
        impl_->fbank_ms += elapsed_ms(t0);
    }
    impl_->process_available_chunks();
    impl_->flush_remaining_fbank();
    return impl_->snapshot();
}

void Stream::reset(const TranscribeRequest & request) {
    if (!impl_) fail("stream moved from");
    validate_request(request);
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
    impl_->pending_fbank.clear();
    impl_->pending_frames = 0;
    impl_->fbank_ms = 0.0;
    impl_->encode_ms = 0.0;
    impl_->decode_ms = 0.0;
}

Engine::Engine(const Options & options) : impl_(std::make_unique<Impl>()) {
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

    impl_->cancel_requested.store(false);
    const int lang_id = impl_->model->resolve_language(request.language);

    // Use Core ML ANE chunked streaming for explicit streaming_chunks or utterances > 3 s;
    // keep very short (<= 3 s) offline calls bidirectional for crisp short-slice scoring.
    const bool use_coreml_streaming = coreml_ready() && (request.streaming_chunks || samples > (size_t) (3 * sample_rate));
    if (request.streaming_chunks || use_coreml_streaming) {
        auto stream = create_stream(request);
        stream->accept_waveform(pcm, samples, sample_rate);
        return stream->finalize();
    }

    Result res;
    res.language = impl_->model->config().lang_codes[(size_t) lang_id];
    res.backend = impl_->model->backend_name();

    const auto t_fb = Clock::now();
    int n_frames = 0;
    const std::vector<float> feats = impl_->fbank->compute(pcm, samples, n_frames);
    res.fbank_ms = elapsed_ms(t_fb);
    if (impl_->cancel_requested.load()) {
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
                *impl_->model, feats.data(), n_frames, lang_id, out_frames, -1, &impl_->cancel_requested);
        } else {
            enc_out = detail::zapformer_encode_offline(
                *impl_->model, feats.data(), n_frames, lang_id, out_frames, -1, &impl_->cancel_requested);
        }
    }
    res.encode_ms = elapsed_ms(t_enc);

    if (impl_->cancel_requested.load()) {
        res.cancelled = true;
        return res;
    }

    const auto t_dec = Clock::now();
    detail::TransducerDecoder dec(*impl_->model, lang_id, request.beam_size, request.max_symbols_per_step,
                                  request.hotwords, request.hotword_score);
    dec.decode_frames(enc_out.data(), out_frames);
    dec.extract_result(res);
    res.decode_ms = elapsed_ms(t_dec);
    res.backend = impl_->model->backend_name();
    return res;
}

std::unique_ptr<Stream> Engine::create_stream(const TranscribeRequest & request) {
    validate_request(request);
    return std::unique_ptr<Stream>(new Stream(std::make_unique<Stream::Impl>(impl_.get(), request)));
}

void Engine::cancel() noexcept {
    impl_->cancel_requested.store(true);
}

Arch Engine::arch() const noexcept { return impl_->model->config().arch; }
bool Engine::is_tdt() const noexcept { return impl_->model->config().is_tdt(); }
int Engine::sample_rate() const noexcept { return impl_->model->config().sample_rate; }
int Engine::chunk_frames() const noexcept { return impl_->model->config().chunk_frames; }
const std::vector<std::string> & Engine::languages() const noexcept { return impl_->model->config().lang_codes; }
const char * Engine::backend_name() const noexcept {
#ifdef PARAKEET_USE_COREML
    if (auto enc = impl_->get_coreml()) {
        return enc->backend_label();
    }
#endif
    return impl_->model->backend_name();
}

bool Engine::coreml_ready() const noexcept {
#ifdef PARAKEET_USE_COREML
    return impl_->get_coreml() != nullptr;
#else
    return false;
#endif
}

bool Engine::wait_coreml(int timeout_ms) {
#ifdef PARAKEET_USE_COREML
    return impl_->wait_coreml(timeout_ms);
#else
    (void) timeout_ms;
    return false;
#endif
}

} // namespace parakeet::tinyasr
