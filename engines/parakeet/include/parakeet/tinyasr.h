#pragma once

// Clean-room Apache-2.0 ggml runtime for TelegramMessenger/TinyASR checkpoints
// (Apache-2.0): supports both Icefall Zipformer2 and Zapformer (Zipformer 3)
// architectures, RNN-T and TDT joiners, optional Conv2 / LSTM decoder branches,
// multilingual vocabulary masking, context biasing (hotwords), and offline +
// causal streaming inference.

#include "parakeet/export.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace parakeet::tinyasr {

enum class Arch {
    Zipformer = 0,
    Zapformer = 1,
};

struct Options {
    std::string model_path;
    int n_threads = 4;
    bool use_gpu = false;
    std::string backends_dir;
    // "auto" follows use_gpu. An explicit backend (e.g. "cpu", "metal", "coreml",
    // "ane", "npu", "cuda", "vulkan", "opencl", "hexagon", or an exact device name
    // such as "CUDA0") overrides use_gpu and throws if unavailable.
    std::string backend = "auto";
    // Optional directory for caching compiled Core ML `.mlmodelc` bundles when
    // using the Apple Neural Engine ("coreml" / "ane" / "npu"). When empty,
    // falls back to `QVAC_COREML_CACHE_DIR` or (if writable) `model_path`'s
    // parent directory.
    std::string coreml_cache_dir;
    // When false (default) and no cached `.mlmodelc` exists yet, Core ML compiles
    // on a background thread while GGML serves immediate takes. When true (or when
    // a cached bundle already exists on disk), loads synchronously during init.
    bool coreml_sync = false;
};

struct TranscribeRequest {
    // Language code from Engine::languages() (e.g. "en", "es", "it", "ja") or
    // decimal language index. Empty selects language 0.
    std::string language;
    // 1 = greedy search; > 1 = modified beam search (e.g. 4).
    int beam_size = 1;
    // Guardrail cap on non-blank emissions per encoder frame.
    int max_symbols_per_step = 10;
    // When true in Engine::transcribe(), runs causal chunked streaming over the
    // full audio instead of full-context offline encoding.
    bool streaming_chunks = false;
    // Optional context-biasing phrases (hotwords) boosted during decoding.
    // At most 512 entries, each up to 128 bytes.
    std::vector<std::string> hotwords;
    // Per-token context-biasing bonus applied to matching hotword sequences.
    float hotword_score = 1.5f;
};

struct TokenSpan {
    int32_t id = 0;
    std::string piece;
    int frame = 0;       // 25 Hz encoder frame index
    double time_s = 0.0; // frame * 0.04
    float log_prob = 0.0f;
};

struct Result {
    std::string text;
    std::string language;
    std::vector<TokenSpan> tokens;
    bool cancelled = false;
    int encoder_frames = 0;
    float mean_log_prob = 0.0f;
    double fbank_ms = 0.0;
    double encode_ms = 0.0;
    double decode_ms = 0.0;
    std::string backend;
    bool encoder_used_coreml = false;
};

class Engine;

class PARAKEET_API Stream {
public:
    ~Stream();
    Stream(const Stream &) = delete;
    Stream & operator=(const Stream &) = delete;
    Stream(Stream &&) noexcept;
    Stream & operator=(Stream &&) noexcept;

    // Feed 16 kHz mono float32 PCM samples in [-1, 1]. Complete causal encoder
    // chunks are encoded and decoded incrementally as audio arrives.
    // Throws if the stream was finalized or failed until `reset()` is called.
    void accept_waveform(const float * pcm, size_t samples, int sample_rate);

    // Current hypothesis without finalizing the stream. Thread-safe with
    // concurrent `accept_waveform()` calls on the same Stream.
    Result partial() const;

    // Flush trailing frames (plus optional right-context silence padding in
    // [0, 30] seconds) and return the final transcript. Calling `finalize()`
    // again on an already-finalized stream returns the cached final Result.
    Result finalize(float tail_silence_s = 0.64f);

    // Clear streaming state and begin a new utterance (optionally changing language).
    void reset(const TranscribeRequest & request = {});

private:
    friend class Engine;
    struct Impl;
    explicit Stream(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

class PARAKEET_API Engine {
public:
    explicit Engine(const Options & options);
    ~Engine();
    Engine(const Engine &) = delete;
    Engine & operator=(const Engine &) = delete;

    Result transcribe(const float * pcm, size_t samples, int sample_rate,
                      const TranscribeRequest & request = {});

    std::unique_ptr<Stream> create_stream(const TranscribeRequest & request = {});

    void cancel() noexcept;

    Arch arch() const noexcept;
    bool is_tdt() const noexcept;
    int sample_rate() const noexcept;
    int chunk_frames() const noexcept;
    const std::vector<std::string> & languages() const noexcept;
    const char * backend_name() const noexcept;
    bool coreml_ready() const noexcept;
    bool wait_coreml(int timeout_ms = 60000);

private:
    friend class Stream;
    struct Impl;
    std::shared_ptr<Impl> impl_;
};

} // namespace parakeet::tinyasr
