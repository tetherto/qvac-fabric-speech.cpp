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

struct EncoderStreamState {
    int processed_50hz_frames = 0;
    // ConvNeXt left padding: [19, pad_h, 128] where pad_h = 3 (Zipformer) or 6 (Zapformer).
    std::vector<float> convnext_cache;
    std::vector<ZipformerLayerCache> zip_layers;
    std::vector<ZapformerLayerCache> zap_layers;

    void init(const TinyAsrModel & model);
};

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
                                            const std::atomic<bool> * cancel = nullptr);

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
                                            const std::atomic<bool> * cancel = nullptr);

std::vector<float> zapformer_encode_chunk(const TinyAsrModel & model,
                                          const float * fbank_chunk,
                                          int chunk_fbank_frames,
                                          int valid_50hz_frames,
                                          int lang_id,
                                          EncoderStreamState & state,
                                          int & out_frames);

} // namespace parakeet::tinyasr::detail
