#pragma once

#include "tinyasr/tinyasr_model.h"

#include <atomic>
#include <cstdint>
#include <vector>

namespace parakeet::tinyasr::detail {

// Persistent host-side streaming caches for a single utterance.
// Kept in host float32 vectors between chunks so multiple Stream objects can
// share a single TinyAsrModel cleanly without mutating model weights.
struct ZipformerLayerCache {
    std::vector<float> key;         // [key_dim, left_s]
    std::vector<float> nonlin_attn; // [nonlin_dim, left_s]
    std::vector<float> val1;        // [val_dim, left_s]
    std::vector<float> val2;        // [val_dim, left_s]
    std::vector<float> conv1;       // [left_pad, dim]
    std::vector<float> conv2;       // [left_pad, dim]
};

struct ZapformerLayerCache {
    std::vector<float> key;        // [key_dim, left_s]
    std::vector<float> value;      // [val_dim, left_s]
    std::vector<float> conv;       // [left_pad, dim] (empty when kernel == 0)
    float norm_stats = 0.0f;       // cumulative sum of mean(x^2) + ballast
    float norm_len = 0.0f;         // cumulative frame count + ballast_frames
    std::vector<float> attn_wm_sum;// [val_dim]
    int64_t attn_wm_frames = 0;
    std::vector<float> conv_wm_sum;// [dim] (empty when kernel == 0)
    int64_t conv_wm_frames = 0;
};

struct EncoderMemory {
    uint64_t device_bytes = 0;
    uint64_t host_compute_bytes = 0;
    uint64_t host_bytes = 0;
    uint64_t cpu_work_bytes = 0;
};

struct EncoderStreamState {
    int processed_50hz_frames = 0;
    // ConvNeXt left padding: [19, pad_h, 128] where pad_h = 3 (Zipformer) or 6 (Zapformer).
    std::vector<float> convnext_cache;
    std::vector<ZipformerLayerCache> zip_layers;
    std::vector<ZapformerLayerCache> zap_layers;
    // Persistent scheduler reused across streaming chunks so GPU/Metal backends
    // avoid per-chunk scheduler creation and buffer pool teardown.
    ggml_backend_sched_t sched = nullptr;
    size_t sched_max_nodes = 0;

    EncoderStreamState() = default;
    ~EncoderStreamState() { release_scheduler(); }
    EncoderStreamState(const EncoderStreamState &) = delete;
    EncoderStreamState & operator=(const EncoderStreamState &) = delete;
    EncoderStreamState(EncoderStreamState && other) noexcept
        : processed_50hz_frames(other.processed_50hz_frames),
          convnext_cache(std::move(other.convnext_cache)),
          zip_layers(std::move(other.zip_layers)),
          zap_layers(std::move(other.zap_layers)),
          sched(other.sched),
          sched_max_nodes(other.sched_max_nodes) {
        other.sched = nullptr;
        other.sched_max_nodes = 0;
    }
    EncoderStreamState & operator=(EncoderStreamState && other) noexcept {
        if (this != &other) {
            release_scheduler();
            processed_50hz_frames = other.processed_50hz_frames;
            convnext_cache = std::move(other.convnext_cache);
            zip_layers = std::move(other.zip_layers);
            zap_layers = std::move(other.zap_layers);
            sched = other.sched;
            sched_max_nodes = other.sched_max_nodes;
            other.sched = nullptr;
            other.sched_max_nodes = 0;
        }
        return *this;
    }

    void release_scheduler() noexcept {
        if (sched) {
            ggml_backend_sched_free(sched);
            sched = nullptr;
            sched_max_nodes = 0;
        }
    }

    ggml_backend_sched_t ensure_scheduler(const TinyAsrModel & model, size_t max_nodes);

    void init(const TinyAsrModel & model);
};

uint64_t stream_state_host_bytes(const TinyAsrModel & model);

EncoderMemory zipformer_measure_encoder(const TinyAsrModel & model, int n_frames, int chunk_size = -1);
EncoderMemory zipformer_measure_streaming_encoder(const TinyAsrModel & model);
EncoderMemory zapformer_measure_encoder(const TinyAsrModel & model, int n_frames, int chunk_size = -1);
EncoderMemory zapformer_measure_streaming_encoder(const TinyAsrModel & model);

// Offline full-context encoder forward (Zipformer2 or Zapformer).
// fbank: row-major [n_frames, 80] (n_frames >= 9).
// Returns row-major [out_frames, encoder_out_dim].
// If chunk_size > 0, simulates causal chunked attention/conv (for parity testing).
std::vector<float> zipformer_encode_offline(const TinyAsrModel & model,
                                            const float * fbank,
                                            int n_frames,
                                            int lang_id,
                                            int & out_frames,
                                            int chunk_size = -1,
                                            const std::atomic<uint64_t> * cancel_gen = nullptr,
                                            uint64_t start_gen = 0);

std::vector<float> zipformer_encode_chunk(const TinyAsrModel & model,
                                          const float * fbank_chunk,
                                          int chunk_fbank_frames,
                                          int valid_50hz_frames,
                                          int lang_id,
                                          EncoderStreamState & state,
                                          int & out_frames);

std::vector<float> zapformer_encode_offline(const TinyAsrModel & model,
                                            const float * fbank,
                                            int n_frames,
                                            int lang_id,
                                            int & out_frames,
                                            int chunk_size = -1,
                                            const std::atomic<uint64_t> * cancel_gen = nullptr,
                                            uint64_t start_gen = 0);

std::vector<float> zapformer_encode_chunk(const TinyAsrModel & model,
                                          const float * fbank_chunk,
                                          int chunk_fbank_frames,
                                          int valid_50hz_frames,
                                          int lang_id,
                                          EncoderStreamState & state,
                                          int & out_frames);

} // namespace parakeet::tinyasr::detail
