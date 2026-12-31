#pragma once

#include "parakeet/fit.h"
#include "parakeet/tinyasr.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <cstdint>
#include <string>
#include <vector>

struct gguf_context;

namespace parakeet::tinyasr::detail {

struct LangMeta {
    std::string code;
    std::string own;
    std::string full_stop = ".";
    std::string quotes;
    std::string units;
    std::string ends;
    std::string trim;
};

struct ModelConfig {
    Arch arch = Arch::Zipformer;
    std::string name;
    int sample_rate = 16000;
    int n_mels = 80;
    int n_stacks = 0;
    int output_downsampling_factor = 2;
    int chunk_frames = 16;
    int left_context_frames = 128;
    int pos_dim = 0;    // Zipformer
    int num_freqs = 64; // Zapformer

    std::vector<int> num_encoder_layers;
    std::vector<int> downsampling_factor;
    std::vector<int> encoder_dim;
    std::vector<int> feedforward_dim;
    std::vector<int> num_heads;
    std::vector<int> query_head_dim;
    std::vector<int> value_head_dim;
    std::vector<int> pos_head_dim;
    std::vector<int> cnn_module_kernel;

    int vocab_size = 0;
    int blank_id = 0;
    int decoder_dim = 512;
    int joiner_dim = 512;
    int encoder_out_dim = 512;
    int context_size = 2;
    int dec_conv2_k = 0;
    int dec_lstm_hidden = 0;
    int num_durations = 0;
    std::vector<int> tdt_durations;

    int n_langs = 1;
    int shared_vocab = 32;
    int lang_vocab_size = 0;
    bool first_block_all = false;
    std::vector<LangMeta> langs;
    std::vector<std::string> lang_codes;
    std::vector<std::string> tokens;

    bool is_tdt() const noexcept { return num_durations > 0; }
    int max_downsampling_factor() const noexcept;
    int lcm_downsampling_factor() const noexcept;
    int total_layers() const noexcept;
};

// Identity of the GGUF file loaded by TinyAsrModel (matches qvac_coreml::SourceStat).
struct LoadedFileStat {
    std::string path;
    uint64_t size = 0;
    int64_t mtime_ns = 0;
    uint64_t ino = 0;
    uint64_t dev = 0;
    bool valid = false;
    bool changed = false;
};

// Subsampling weights (shared layout between Zipformer & Zapformer)
struct SubsamplingWeights {
    ggml_tensor * conv0_w = nullptr;
    ggml_tensor * conv0_b = nullptr;
    ggml_tensor * conv1_w = nullptr;
    ggml_tensor * conv1_b = nullptr;
    ggml_tensor * conv2_w = nullptr;
    ggml_tensor * conv2_b = nullptr;
    ggml_tensor * cn_dw_w = nullptr;
    ggml_tensor * cn_dw_b = nullptr;
    ggml_tensor * cn_pw1_w = nullptr;
    ggml_tensor * cn_pw1_b = nullptr;
    ggml_tensor * cn_pw2_w = nullptr;
    ggml_tensor * cn_pw2_b = nullptr;
    ggml_tensor * out_w = nullptr;
    ggml_tensor * out_b = nullptr;
    // Zipformer only:
    ggml_tensor * norm_bias = nullptr;
    float norm_scale = 1.0f; // exp(log_scale)
};

// Zipformer2 layer weights
struct ZipformerConvWeights {
    ggml_tensor * in_w = nullptr;
    ggml_tensor * in_b = nullptr;
    ggml_tensor * dw_c_w = nullptr;
    ggml_tensor * dw_c_b = nullptr;
    ggml_tensor * dw_k_w = nullptr;
    ggml_tensor * dw_k_b = nullptr;
    ggml_tensor * dw_s = nullptr; // [kernel, dim, 2]
    ggml_tensor * out_w = nullptr;
    ggml_tensor * out_b = nullptr;
    std::vector<float> dw_s_host; // host copy for computing chunk_scale for any T
};

struct ZipformerLayerWeights {
    ggml_tensor * aw_in_w = nullptr;
    ggml_tensor * aw_in_b = nullptr;
    ggml_tensor * aw_pos_w = nullptr;
    ggml_tensor * sa1_in_w = nullptr;
    ggml_tensor * sa1_in_b = nullptr;
    ggml_tensor * sa1_out_w = nullptr;
    ggml_tensor * sa1_out_b = nullptr;
    ggml_tensor * sa2_in_w = nullptr;
    ggml_tensor * sa2_in_b = nullptr;
    ggml_tensor * sa2_out_w = nullptr;
    ggml_tensor * sa2_out_b = nullptr;
    ggml_tensor * na_in_w = nullptr;
    ggml_tensor * na_in_b = nullptr;
    ggml_tensor * na_out_w = nullptr;
    ggml_tensor * na_out_b = nullptr;
    ggml_tensor * ff1_in_w = nullptr;
    ggml_tensor * ff1_in_b = nullptr;
    ggml_tensor * ff1_out_w = nullptr;
    ggml_tensor * ff1_out_b = nullptr;
    ggml_tensor * ff2_in_w = nullptr;
    ggml_tensor * ff2_in_b = nullptr;
    ggml_tensor * ff2_out_w = nullptr;
    ggml_tensor * ff2_out_b = nullptr;
    ggml_tensor * ff3_in_w = nullptr;
    ggml_tensor * ff3_in_b = nullptr;
    ggml_tensor * ff3_out_w = nullptr;
    ggml_tensor * ff3_out_b = nullptr;
    ZipformerConvWeights c1;
    ZipformerConvWeights c2;
    ggml_tensor * norm_bias = nullptr;
    float norm_scale = 1.0f; // exp(log_scale)
    ggml_tensor * byp_mid = nullptr;
    ggml_tensor * byp = nullptr;
};

struct ZipformerStackWeights {
    ggml_tensor * ds_bias = nullptr;   // null for ds == 1
    ggml_tensor * comb_scale = nullptr; // null for ds == 1
    std::vector<float> ds_weights_host; // softmax(ds_bias)
    std::vector<ZipformerLayerWeights> layers;
};

// Zapformer layer weights
struct ZapformerLayerWeights {
    ggml_tensor * ff1_in_w = nullptr;
    ggml_tensor * ff1_in_b = nullptr;
    ggml_tensor * ff1_out_w = nullptr;
    ggml_tensor * ff1_out_b = nullptr;

    float sa_norm_scale = 1.0f;
    float sa_norm_eps = 0.1f;
    ggml_tensor * sa_qkp_w = nullptr;
    ggml_tensor * sa_qkp_b = nullptr;
    ggml_tensor * sa_rpos_w = nullptr; // [2*num_freqs, pos_head_dim, num_heads]
    ggml_tensor * sa_vg_w = nullptr;
    ggml_tensor * sa_vg_b = nullptr;
    ggml_tensor * sa_wm = nullptr;
    ggml_tensor * sa_out_w = nullptr;
    ggml_tensor * sa_out_b = nullptr;

    bool has_conv = false;
    ggml_tensor * conv_in_w = nullptr;
    ggml_tensor * conv_in_b = nullptr;
    ggml_tensor * conv_dw_w = nullptr;
    ggml_tensor * conv_wm = nullptr;
    ggml_tensor * conv_out_w = nullptr;
    ggml_tensor * conv_out_b = nullptr;

    ggml_tensor * ff2_in_w = nullptr;
    ggml_tensor * ff2_in_b = nullptr;
    ggml_tensor * ff2_out_w = nullptr;
    ggml_tensor * ff2_out_b = nullptr;

    float norm_scale = 0.5f;
    float norm_offset = 0.0f;
    float norm_ballast_rms = 0.1f;
    float norm_ballast_frames = 0.05f;
};

struct ZapformerStackWeights {
    ggml_tensor * proj_w = nullptr; // [full_dim, dim], orthogonal scale already folded
    std::vector<float> residual_scales;
    float input_scale = 1.0f;
    std::vector<ZapformerLayerWeights> layers;
};

// Host-side F32 decoder + joiner weights for ultra-low-latency token-by-token search
struct HostDecoderJoinerWeights {
    // Decoder
    std::vector<float> emb;        // [vocab_size, decoder_dim]
    std::vector<float> conv_w;     // [decoder_dim, 4, k1]
    int conv_k1 = 0;

    // Optional Zapformer conv2 gated branch
    int conv2_k = 0;
    std::vector<float> c2_dw_w;    // [decoder_dim, conv2_k]
    std::vector<float> c2_dw_b;    // [decoder_dim]
    std::vector<float> c2_in_w;    // [decoder_dim, decoder_dim]
    std::vector<float> c2_in_b;    // [decoder_dim]
    std::vector<float> c2_out_w;   // [decoder_dim, decoder_dim/2]
    float c2_gate = 0.0f;

    // Optional v7 LSTM branch
    int lstm_hidden = 0;
    std::vector<float> lstm_w_ih;  // [4*H, decoder_dim]
    std::vector<float> lstm_w_hh;  // [4*H, H]
    std::vector<float> lstm_b_ih;  // [4*H]
    std::vector<float> lstm_b_hh;  // [4*H]
    std::vector<float> lstm_proj_w;// [decoder_dim, H]
    float lstm_gate = 0.0f;

    // Optional language embeddings
    std::vector<float> lang_embed; // [n_lang_rows, d0]
    int lang_embed_rows = 0;
    int lang_embed_dim = 0;

    std::vector<float> lang_dec;   // [n_lang_rows, decoder_dim]
    int lang_dec_rows = 0;

    // Joiner
    std::vector<float> join_enc_w; // [joiner_dim, encoder_out_dim]
    std::vector<float> join_enc_b; // [joiner_dim]
    std::vector<float> join_dec_w; // [joiner_dim, decoder_dim]
    std::vector<float> join_dec_b; // [joiner_dim]
    std::vector<float> join_out_w; // [vocab_size, joiner_dim]
    std::vector<float> join_out_b; // [vocab_size]
    std::vector<float> join_dur_w; // [num_durations, joiner_dim]
    std::vector<float> join_dur_b; // [num_durations]
};

class TinyAsrModel {
public:
    TinyAsrModel(const std::string & model_path, bool use_gpu, int n_threads,
                 const std::string & requested_backend, bool metadata_only = false);
    ~TinyAsrModel();
    TinyAsrModel(const TinyAsrModel &) = delete;
    TinyAsrModel & operator=(const TinyAsrModel &) = delete;

    bool metadata_only() const noexcept { return metadata_only_; }
    FitResult measure_weights() const;
    uint64_t weights_bytes() const noexcept { return measured_weights_bytes_; }
    uint64_t host_dj_bytes() const noexcept { return host_dj_bytes_; }
    size_t gguf_meta_bytes() const noexcept { return gguf_meta_bytes_; }
    const LoadedFileStat & source_stat() const noexcept { return source_stat_; }

    const ModelConfig & config() const noexcept { return cfg_; }
    const SubsamplingWeights & subsampling() const noexcept { return sub_; }
    const std::vector<ZipformerStackWeights> & zip_stacks() const noexcept { return zip_stacks_; }
    const std::vector<float> & zip_out_ds_weights() const noexcept { return zip_out_ds_weights_; }
    const std::vector<ZapformerStackWeights> & zap_stacks() const noexcept { return zap_stacks_; }
    float zap_out_norm_scale() const noexcept { return zap_out_norm_scale_; }
    float zap_out_norm_eps() const noexcept { return zap_out_norm_eps_; }
    const HostDecoderJoinerWeights & dj() const noexcept { return dj_; }

    ggml_backend_t backend() const noexcept { return backend_; }
    ggml_backend_t cpu_backend() const noexcept { return cpu_backend_; }
    const char * backend_name() const noexcept { return backend_name_.c_str(); }
    int n_threads() const noexcept { return n_threads_; }

    int resolve_language(const std::string & language) const;
    std::vector<int32_t> allowed_token_ids(int lang_id) const;

private:
    ModelConfig cfg_;
    SubsamplingWeights sub_;
    std::vector<ZipformerStackWeights> zip_stacks_;
    std::vector<float> zip_out_ds_weights_;
    std::vector<ZapformerStackWeights> zap_stacks_;
    float zap_out_norm_scale_ = 1.0f;
    float zap_out_norm_eps_ = 0.1f;
    HostDecoderJoinerWeights dj_;

    ggml_backend_t backend_ = nullptr;
    ggml_backend_t cpu_backend_ = nullptr;
    std::string backend_name_;
    int n_threads_ = 4;

    ggml_context * weights_ctx_ = nullptr;
    ggml_backend_buffer_t weights_buf_ = nullptr;
    bool metadata_only_ = false;
    uint64_t measured_weights_bytes_ = 0;
    uint64_t host_dj_bytes_ = 0;
    size_t gguf_meta_bytes_ = 0;
    LoadedFileStat source_stat_;
};

} // namespace parakeet::tinyasr::detail
