#include "tinyasr/tinyasr_model.h"

#include "backend_util.h"
#include "fit_util.h"
#include "parakeet_ctc.h"

#include "gguf.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <fstream>
#include <set>
#include <stdexcept>

namespace parakeet::tinyasr::detail {
namespace {

[[noreturn]] void fail(const std::string & msg) {
    throw std::runtime_error("tinyasr: " + msg);
}

int64_t require_key(const gguf_context * file, const std::string & key) {
    const int64_t idx = gguf_find_key(file, key.c_str());
    if (idx < 0) {
        fail("missing GGUF metadata key: " + key);
    }
    return idx;
}

uint32_t get_u32(const gguf_context * file, const std::string & key) {
    const int64_t idx = require_key(file, key);
    const gguf_type t = gguf_get_kv_type(file, idx);
    if (t == GGUF_TYPE_UINT32) return gguf_get_val_u32(file, idx);
    if (t == GGUF_TYPE_INT32)  return (uint32_t) gguf_get_val_i32(file, idx);
    fail("expected integer metadata key: " + key);
}

uint32_t get_u32_or(const gguf_context * file, const std::string & key, uint32_t fallback) {
    const int64_t idx = gguf_find_key(file, key.c_str());
    if (idx < 0) return fallback;
    const gguf_type t = gguf_get_kv_type(file, idx);
    if (t == GGUF_TYPE_UINT32) return gguf_get_val_u32(file, idx);
    if (t == GGUF_TYPE_INT32)  return (uint32_t) gguf_get_val_i32(file, idx);
    return fallback;
}

bool get_bool_or(const gguf_context * file, const std::string & key, bool fallback) {
    const int64_t idx = gguf_find_key(file, key.c_str());
    if (idx < 0) return fallback;
    if (gguf_get_kv_type(file, idx) == GGUF_TYPE_BOOL) return gguf_get_val_bool(file, idx);
    return fallback;
}

std::string get_str(const gguf_context * file, const std::string & key) {
    const int64_t idx = require_key(file, key);
    if (gguf_get_kv_type(file, idx) != GGUF_TYPE_STRING) {
        fail("expected string metadata key: " + key);
    }
    return gguf_get_val_str(file, idx);
}

std::string get_str_or(const gguf_context * file, const std::string & key, const std::string & fallback) {
    const int64_t idx = gguf_find_key(file, key.c_str());
    if (idx < 0 || gguf_get_kv_type(file, idx) != GGUF_TYPE_STRING) return fallback;
    return gguf_get_val_str(file, idx);
}

std::vector<int> get_int_array(const gguf_context * file, const std::string & key) {
    const int64_t idx = require_key(file, key);
    if (gguf_get_kv_type(file, idx) != GGUF_TYPE_ARRAY) {
        fail("expected array metadata key: " + key);
    }
    const size_t n = gguf_get_arr_n(file, idx);
    const gguf_type et = gguf_get_arr_type(file, idx);
    const void * data = gguf_get_arr_data(file, idx);
    std::vector<int> out(n);
    if (et == GGUF_TYPE_INT32) {
        const auto * p = static_cast<const int32_t *>(data);
        for (size_t i = 0; i < n; ++i) out[i] = p[i];
    } else if (et == GGUF_TYPE_UINT32) {
        const auto * p = static_cast<const uint32_t *>(data);
        for (size_t i = 0; i < n; ++i) out[i] = (int) p[i];
    } else {
        fail("unsupported int array element type for key: " + key);
    }
    return out;
}

std::vector<std::string> get_str_array(const gguf_context * file, const std::string & key) {
    const int64_t idx = require_key(file, key);
    if (gguf_get_kv_type(file, idx) != GGUF_TYPE_ARRAY ||
        gguf_get_arr_type(file, idx) != GGUF_TYPE_STRING) {
        fail("expected string array metadata key: " + key);
    }
    const size_t n = gguf_get_arr_n(file, idx);
    std::vector<std::string> out;
    out.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        out.emplace_back(gguf_get_arr_str(file, idx, i));
    }
    return out;
}

std::vector<std::string> get_str_array_or(const gguf_context * file, const std::string & key, size_t n, const std::string & def) {
    const int64_t idx = gguf_find_key(file, key.c_str());
    if (idx < 0) return std::vector<std::string>(n, def);
    return get_str_array(file, key);
}

ggml_tensor * req_tensor(ggml_context * ctx, const std::string & name) {
    ggml_tensor * t = ggml_get_tensor(ctx, name.c_str());
    if (!t) fail("missing required tensor: " + name);
    return t;
}

ggml_tensor * opt_tensor(ggml_context * ctx, const std::string & name) {
    return ggml_get_tensor(ctx, name.c_str());
}

// Read any GGUF tensor directly from disk and dequantize to F32 host memory.
std::vector<float> read_tensor_f32(std::ifstream & fh, const gguf_context * gf, const std::string & name,
                                   const ggml_tensor * t) {
    const int64_t tid = gguf_find_tensor(gf, name.c_str());
    if (tid < 0) fail("missing GGUF tensor: " + name);
    const size_t nbytes = gguf_get_tensor_size(gf, tid);
    const size_t offset = gguf_get_data_offset(gf) + gguf_get_tensor_offset(gf, tid);
    if (!fh.seekg((std::streamoff) offset)) {
        fail("cannot seek to tensor: " + name);
    }
    std::vector<uint8_t> raw(nbytes);
    if (nbytes > 0 && !fh.read(reinterpret_cast<char *>(raw.data()), (std::streamsize) nbytes)) {
        fail("short read on tensor: " + name);
    }
    const int64_t nelem = ggml_nelements(t);
    std::vector<float> out((size_t) nelem);
    if (t->type == GGML_TYPE_F32) {
        std::memcpy(out.data(), raw.data(), (size_t) nelem * sizeof(float));
    } else if (t->type == GGML_TYPE_F16) {
        ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t *>(raw.data()), out.data(), nelem);
    } else {
        const auto * traits = ggml_get_type_traits(t->type);
        if (!traits || !traits->to_float) {
            fail("cannot dequantize tensor " + name + " of type " + ggml_type_name(t->type));
        }
        const int64_t cols = t->ne[0];
        const int64_t rows = nelem / cols;
        const size_t row_bytes = ggml_row_size(t->type, cols);
        for (int64_t r = 0; r < rows; ++r) {
            traits->to_float(raw.data() + (size_t) r * row_bytes, out.data() + (size_t) r * (size_t) cols, cols);
        }
    }
    return out;
}

float read_scalar_f32(std::ifstream & fh, const gguf_context * gf, const std::string & name, const ggml_tensor * t) {
    auto v = read_tensor_f32(fh, gf, name, t);
    if (v.empty()) fail("empty scalar tensor: " + name);
    return v[0];
}

std::vector<float> softmax_vec(const std::vector<float> & x) {
    std::vector<float> out(x.size());
    if (x.empty()) return out;
    const float mx = *std::max_element(x.begin(), x.end());
    double sum = 0.0;
    for (size_t i = 0; i < x.size(); ++i) {
        out[i] = std::exp(x[i] - mx);
        sum += out[i];
    }
    for (float & v : out) v = (float) (v / sum);
    return out;
}

std::string to_lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return (char) std::tolower(c); });
    return s;
}

// Decode UTF-8 codepoints for language-exclusive character masking (`lang_own`).
std::vector<uint32_t> utf8_codepoints(const std::string & s) {
    std::vector<uint32_t> cps;
    size_t i = 0;
    while (i < s.size()) {
        unsigned char c = (unsigned char) s[i];
        uint32_t cp = 0;
        size_t len = 1;
        if (c < 0x80) { cp = c; len = 1; }
        else if ((c & 0xE0) == 0xC0 && i + 1 < s.size()) {
            cp = ((uint32_t) (c & 0x1F) << 6) | ((uint32_t) s[i + 1] & 0x3F);
            len = 2;
        } else if ((c & 0xF0) == 0xE0 && i + 2 < s.size()) {
            cp = ((uint32_t) (c & 0x0F) << 12) | (((uint32_t) s[i + 1] & 0x3F) << 6) | ((uint32_t) s[i + 2] & 0x3F);
            len = 3;
        } else if ((c & 0xF8) == 0xF0 && i + 3 < s.size()) {
            cp = ((uint32_t) (c & 0x07) << 18) | (((uint32_t) s[i + 1] & 0x3F) << 12) |
                 (((uint32_t) s[i + 2] & 0x3F) << 6) | ((uint32_t) s[i + 3] & 0x3F);
            len = 4;
        } else {
            cp = c;
            len = 1;
        }
        cps.push_back(cp);
        i += len;
    }
    return cps;
}

bool is_special_non_emittable(const std::string & piece, int32_t id, int32_t blank_id) {
    if (id == blank_id) return false;
    if (piece.empty()) return true;
    if (piece == "<sos/eos>" || piece == "<unk>" || piece == "<unused>") return true;
    if (piece.rfind("<reserved", 0) == 0) return true;
    if (piece.rfind("<dup:", 0) == 0) return true;
    return false;
}

} // namespace

int ModelConfig::max_downsampling_factor() const noexcept {
    int m = 1;
    for (int d : downsampling_factor) m = std::max(m, d);
    return m;
}

int ModelConfig::total_layers() const noexcept {
    int s = 0;
    for (int n : num_encoder_layers) s += n;
    return s;
}

TinyAsrModel::TinyAsrModel(const std::string & model_path, bool use_gpu, int n_threads,
                           const std::string & requested_backend, bool metadata_only)
    : n_threads_(std::max(1, n_threads)), metadata_only_(metadata_only) {
    gguf_init_params gparams = { /*no_alloc=*/true, &weights_ctx_ };
    gguf_context * gf = gguf_init_from_file(model_path.c_str(), gparams);
    if (!gf || !weights_ctx_) {
        if (gf) gguf_free(gf);
        fail("cannot open GGUF file: " + model_path);
    }

    auto cleanup_gf = [&]() {
        if (gf) { gguf_free(gf); gf = nullptr; }
    };

    try {
        gguf_meta_bytes_ = gguf_get_meta_size(gf);
        const std::string general_arch = get_str(gf, "general.architecture");
        if (general_arch != "tinyasr") {
            fail("unexpected general.architecture '" + general_arch + "' (expected 'tinyasr')");
        }

        const std::string arch_str = get_str(gf, "tinyasr.arch");
        if (arch_str == "zipformer") {
            cfg_.arch = Arch::Zipformer;
        } else if (arch_str == "zapformer") {
            cfg_.arch = Arch::Zapformer;
        } else {
            fail("unsupported tinyasr.arch: " + arch_str);
        }

        cfg_.name = get_str_or(gf, "general.name", "tinyasr");
        cfg_.sample_rate = (int) get_u32_or(gf, "tinyasr.sample_rate", 16000);
        cfg_.n_mels = (int) get_u32_or(gf, "tinyasr.n_mels", 80);
        cfg_.n_stacks = (int) get_u32(gf, "tinyasr.n_stacks");
        cfg_.output_downsampling_factor = (int) get_u32_or(gf, "tinyasr.output_downsampling_factor", 2);
        cfg_.chunk_frames = (int) get_u32_or(gf, "tinyasr.chunk_frames", 16);
        cfg_.left_context_frames = (int) get_u32_or(gf, "tinyasr.left_context_frames", 128);
        cfg_.pos_dim = (int) get_u32_or(gf, "tinyasr.pos_dim", 0);
        cfg_.num_freqs = (int) get_u32_or(gf, "tinyasr.num_freqs", 64);

        cfg_.num_encoder_layers  = get_int_array(gf, "tinyasr.num_encoder_layers");
        cfg_.downsampling_factor = get_int_array(gf, "tinyasr.downsampling_factor");
        cfg_.encoder_dim         = get_int_array(gf, "tinyasr.encoder_dim");
        cfg_.feedforward_dim     = get_int_array(gf, "tinyasr.feedforward_dim");
        cfg_.num_heads           = get_int_array(gf, "tinyasr.num_heads");
        cfg_.query_head_dim      = get_int_array(gf, "tinyasr.query_head_dim");
        cfg_.value_head_dim      = get_int_array(gf, "tinyasr.value_head_dim");
        cfg_.pos_head_dim        = get_int_array(gf, "tinyasr.pos_head_dim");
        cfg_.cnn_module_kernel   = get_int_array(gf, "tinyasr.cnn_module_kernel");

        if (cfg_.n_stacks <= 0 || cfg_.n_stacks > 16 ||
            cfg_.sample_rate <= 0 || cfg_.n_mels <= 0 || cfg_.n_mels > 512 ||
            cfg_.output_downsampling_factor <= 0 || cfg_.chunk_frames <= 0 || cfg_.left_context_frames <= 0 ||
            (int) cfg_.num_encoder_layers.size() != cfg_.n_stacks ||
            (int) cfg_.downsampling_factor.size() != cfg_.n_stacks ||
            (int) cfg_.encoder_dim.size() != cfg_.n_stacks ||
            (int) cfg_.feedforward_dim.size() != cfg_.n_stacks ||
            (int) cfg_.num_heads.size() != cfg_.n_stacks ||
            (int) cfg_.query_head_dim.size() != cfg_.n_stacks ||
            (int) cfg_.value_head_dim.size() != cfg_.n_stacks ||
            (int) cfg_.pos_head_dim.size() != cfg_.n_stacks ||
            (int) cfg_.cnn_module_kernel.size() != cfg_.n_stacks) {
            fail("inconsistent or out-of-range per-stack metadata arrays");
        }
        for (int s = 0; s < cfg_.n_stacks; ++s) {
            if (cfg_.num_encoder_layers[(size_t) s] <= 0 || cfg_.downsampling_factor[(size_t) s] <= 0 ||
                cfg_.encoder_dim[(size_t) s] <= 0 || cfg_.feedforward_dim[(size_t) s] <= 0 ||
                cfg_.num_heads[(size_t) s] <= 0 || cfg_.query_head_dim[(size_t) s] <= 0 ||
                cfg_.value_head_dim[(size_t) s] <= 0 || cfg_.pos_head_dim[(size_t) s] <= 0 ||
                cfg_.cnn_module_kernel[(size_t) s] < 0) {
                fail("invalid non-positive stack parameter in stack " + std::to_string(s));
            }
        }

        cfg_.vocab_size = (int) get_u32(gf, "tinyasr.vocab_size");
        cfg_.blank_id = (int) get_u32_or(gf, "tinyasr.blank_id", 0);
        cfg_.decoder_dim = (int) get_u32(gf, "tinyasr.decoder_dim");
        cfg_.joiner_dim = (int) get_u32(gf, "tinyasr.joiner_dim");
        cfg_.encoder_out_dim = (int) get_u32(gf, "tinyasr.encoder_out_dim");
        cfg_.context_size = (int) get_u32_or(gf, "tinyasr.context_size", 2);
        if (cfg_.vocab_size <= 0 || cfg_.blank_id < 0 || cfg_.blank_id >= cfg_.vocab_size ||
            cfg_.decoder_dim <= 0 || cfg_.joiner_dim <= 0 || cfg_.encoder_out_dim <= 0 ||
            cfg_.context_size <= 0 || cfg_.context_size > 16) {
            fail("invalid decoder/joiner/vocab dimensions in GGUF metadata");
        }
        cfg_.dec_conv2_k = (int) get_u32_or(gf, "tinyasr.dec_conv2_k", 0);
        cfg_.dec_lstm_hidden = (int) get_u32_or(gf, "tinyasr.dec_lstm_hidden", 0);
        cfg_.num_durations = (int) get_u32_or(gf, "tinyasr.num_durations", 0);
        if (cfg_.num_durations > 0) {
            if (gguf_find_key(gf, "tinyasr.tdt_durations") >= 0) {
                cfg_.tdt_durations = get_int_array(gf, "tinyasr.tdt_durations");
            } else {
                cfg_.tdt_durations.resize((size_t) cfg_.num_durations);
                for (int i = 0; i < cfg_.num_durations; ++i) cfg_.tdt_durations[(size_t) i] = i;
            }
        }

        cfg_.n_langs = (int) get_u32_or(gf, "tinyasr.n_langs", 1);
        cfg_.shared_vocab = (int) get_u32_or(gf, "tinyasr.shared_vocab", (uint32_t) cfg_.vocab_size);
        cfg_.lang_vocab_size = (int) get_u32_or(gf, "tinyasr.lang_vocab_size", 0);
        cfg_.first_block_all = get_bool_or(gf, "tinyasr.first_block_all", cfg_.arch == Arch::Zipformer);

        cfg_.lang_codes = get_str_array_or(gf, "tinyasr.langs", (size_t) cfg_.n_langs, "und");
        auto lang_own   = get_str_array_or(gf, "tinyasr.lang_own", (size_t) cfg_.n_langs, "");
        auto lang_fs    = get_str_array_or(gf, "tinyasr.lang_full_stop", (size_t) cfg_.n_langs, ".");
        auto lang_q     = get_str_array_or(gf, "tinyasr.lang_quotes", (size_t) cfg_.n_langs, "");
        auto lang_u     = get_str_array_or(gf, "tinyasr.lang_units", (size_t) cfg_.n_langs, "");
        auto lang_ends  = get_str_array_or(gf, "tinyasr.lang_ends", (size_t) cfg_.n_langs, "");
        auto lang_trim  = get_str_array_or(gf, "tinyasr.lang_trim", (size_t) cfg_.n_langs, "");

        cfg_.langs.resize((size_t) cfg_.n_langs);
        for (int i = 0; i < cfg_.n_langs; ++i) {
            cfg_.langs[(size_t) i].code      = cfg_.lang_codes[(size_t) i];
            cfg_.langs[(size_t) i].own       = lang_own[(size_t) i];
            cfg_.langs[(size_t) i].full_stop = lang_fs[(size_t) i];
            cfg_.langs[(size_t) i].quotes    = lang_q[(size_t) i];
            cfg_.langs[(size_t) i].units     = lang_u[(size_t) i];
            cfg_.langs[(size_t) i].ends      = lang_ends[(size_t) i];
            cfg_.langs[(size_t) i].trim      = lang_trim[(size_t) i];
        }

        cfg_.tokens = get_str_array(gf, "tokenizer.ggml.tokens");
        if ((int) cfg_.tokens.size() != cfg_.vocab_size) {
            fail("tokenizer.ggml.tokens size mismatch with tinyasr.vocab_size");
        }

        // Initialize compute backend via shared parakeet backend registry.
        backend_ = ::parakeet::init_engine_backend(use_gpu, requested_backend);
        if (!backend_) {
            fail("no compute backend available for request: " + requested_backend);
        }
        backend_name_ = ggml_backend_name(backend_);
        if (!::parakeet::backend_is_cpu(backend_)) {
            cpu_backend_ = ::parakeet::init_engine_cpu_backend();
            if (!cpu_backend_) {
                fail("cannot open CPU fallback backend");
            }
        }

        // Measure or allocate all GGUF tensors on the selected backend's weight buffer.
        ggml_backend_buffer_type_t buft = ::parakeet::weight_buffer_type(backend_);
        measured_weights_bytes_ = ggml_backend_alloc_ctx_tensors_from_buft_size(weights_ctx_, buft);

        std::ifstream fh;
        if (metadata_only_) {
            weights_buf_ = ggml_backend_buft_alloc_buffer(buft, 0);
            if (!weights_buf_) {
                fail("weight measurement buffer failed on backend " + backend_name_);
            }
            ggml_backend_buffer_set_usage(weights_buf_, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            for (ggml_tensor * t = ggml_get_first_tensor(weights_ctx_); t; t = ggml_get_next_tensor(weights_ctx_, t)) {
                t->buffer = weights_buf_;
                t->data = reinterpret_cast<void *>(uintptr_t(1));
            }
        } else {
            weights_buf_ = ggml_backend_alloc_ctx_tensors_from_buft(weights_ctx_, buft);
            if (!weights_buf_) {
                fail("failed to allocate weight buffer on backend " + backend_name_);
            }
            ggml_backend_buffer_set_usage(weights_buf_, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

            // Stream tensor bytes from GGUF file onto backend buffer.
            fh.open(model_path, std::ios::binary);
            if (!fh) {
                fail("cannot reopen GGUF file for tensor upload: " + model_path);
            }
            const bool is_host = ggml_backend_buffer_is_host(weights_buf_);
            std::vector<uint8_t> scratch;
            for (ggml_tensor * t = ggml_get_first_tensor(weights_ctx_); t; t = ggml_get_next_tensor(weights_ctx_, t)) {
                const char * name = ggml_get_name(t);
                const int64_t tid = gguf_find_tensor(gf, name);
                if (tid < 0) fail(std::string("tensor missing from GGUF table: ") + name);
                const size_t nbytes = ggml_nbytes(t);
                if (gguf_get_tensor_size(gf, tid) != nbytes) {
                    fail(std::string("tensor byte size mismatch for: ") + name);
                }
                const size_t offset = gguf_get_data_offset(gf) + gguf_get_tensor_offset(gf, tid);
                if (!fh.seekg((std::streamoff) offset)) {
                    fail(std::string("cannot seek to tensor: ") + name);
                }
                if (is_host) {
                    if (nbytes > 0 && !fh.read(static_cast<char *>(t->data), (std::streamsize) nbytes)) {
                        fail(std::string("short read on tensor: ") + name);
                    }
                } else {
                    scratch.resize(nbytes);
                    if (nbytes > 0 && !fh.read(reinterpret_cast<char *>(scratch.data()), (std::streamsize) nbytes)) {
                        fail(std::string("short read on tensor: ") + name);
                    }
                    if (nbytes > 0) {
                        ggml_backend_tensor_set(t, scratch.data(), 0, nbytes);
                    }
                }
            }
        }

        auto load_f32_or_dummy = [&](const std::string & name, const ggml_tensor * t) -> std::vector<float> {
            const int64_t nelem = ggml_nelements(t);
            if (metadata_only_) {
                return std::vector<float>((size_t) nelem, 0.0f);
            }
            return read_tensor_f32(fh, gf, name, t);
        };
        auto load_scalar_or_dummy = [&](const std::string & name, const ggml_tensor * t, float def = 1.0f) -> float {
            if (metadata_only_) {
                if (ggml_nelements(t) <= 0) fail("empty scalar tensor: " + name);
                return def;
            }
            return read_scalar_f32(fh, gf, name, t);
        };
        auto account_dj = [&](const ggml_tensor * t) {
            host_dj_bytes_ = fitutil::sat_add(host_dj_bytes_, fitutil::sat_mul((uint64_t) ggml_nelements(t), sizeof(float)));
        };

        // Bind subsampling tensors.
        sub_.conv0_w = req_tensor(weights_ctx_, "enc_emb.conv0.weight");
        sub_.conv0_b = req_tensor(weights_ctx_, "enc_emb.conv0.bias");
        sub_.conv1_w = req_tensor(weights_ctx_, "enc_emb.conv1.weight");
        sub_.conv1_b = req_tensor(weights_ctx_, "enc_emb.conv1.bias");
        sub_.conv2_w = req_tensor(weights_ctx_, "enc_emb.conv2.weight");
        sub_.conv2_b = req_tensor(weights_ctx_, "enc_emb.conv2.bias");
        sub_.cn_dw_w = req_tensor(weights_ctx_, "enc_emb.cn.dw.weight");
        sub_.cn_dw_b = req_tensor(weights_ctx_, "enc_emb.cn.dw.bias");
        sub_.cn_pw1_w = req_tensor(weights_ctx_, "enc_emb.cn.pw1.weight");
        sub_.cn_pw1_b = req_tensor(weights_ctx_, "enc_emb.cn.pw1.bias");
        sub_.cn_pw2_w = req_tensor(weights_ctx_, "enc_emb.cn.pw2.weight");
        sub_.cn_pw2_b = req_tensor(weights_ctx_, "enc_emb.cn.pw2.bias");
        sub_.out_w = req_tensor(weights_ctx_, "enc_emb.out.weight");
        sub_.out_b = req_tensor(weights_ctx_, "enc_emb.out.bias");

        if (cfg_.arch == Arch::Zipformer) {
            sub_.norm_bias = req_tensor(weights_ctx_, "enc_emb.norm.bias");
            ggml_tensor * ls = req_tensor(weights_ctx_, "enc_emb.norm.log_scale");
            sub_.norm_scale = std::exp(load_scalar_or_dummy("enc_emb.norm.log_scale", ls, 0.0f));

            zip_stacks_.resize((size_t) cfg_.n_stacks);
            for (int s = 0; s < cfg_.n_stacks; ++s) {
                auto & st = zip_stacks_[(size_t) s];
                if (cfg_.downsampling_factor[(size_t) s] > 1) {
                    const std::string ds_name = "enc.s" + std::to_string(s) + ".ds.bias";
                    st.ds_bias = req_tensor(weights_ctx_, ds_name);
                    st.ds_weights_host = softmax_vec(load_f32_or_dummy(ds_name, st.ds_bias));
                    st.comb_scale = req_tensor(weights_ctx_, "enc.s" + std::to_string(s) + ".comb.scale");
                }
                const int nl = cfg_.num_encoder_layers[(size_t) s];
                st.layers.resize((size_t) nl);
                for (int l = 0; l < nl; ++l) {
                    auto & ly = st.layers[(size_t) l];
                    const std::string p = "enc.s" + std::to_string(s) + ".l" + std::to_string(l);
                    ly.aw_in_w  = req_tensor(weights_ctx_, p + ".aw.in.weight");
                    ly.aw_in_b  = req_tensor(weights_ctx_, p + ".aw.in.bias");
                    ly.aw_pos_w = req_tensor(weights_ctx_, p + ".aw.pos.weight");
                    ly.sa1_in_w  = req_tensor(weights_ctx_, p + ".sa1.in.weight");
                    ly.sa1_in_b  = req_tensor(weights_ctx_, p + ".sa1.in.bias");
                    ly.sa1_out_w = req_tensor(weights_ctx_, p + ".sa1.out.weight");
                    ly.sa1_out_b = req_tensor(weights_ctx_, p + ".sa1.out.bias");
                    ly.sa2_in_w  = req_tensor(weights_ctx_, p + ".sa2.in.weight");
                    ly.sa2_in_b  = req_tensor(weights_ctx_, p + ".sa2.in.bias");
                    ly.sa2_out_w = req_tensor(weights_ctx_, p + ".sa2.out.weight");
                    ly.sa2_out_b = req_tensor(weights_ctx_, p + ".sa2.out.bias");
                    ly.na_in_w  = req_tensor(weights_ctx_, p + ".na.in.weight");
                    ly.na_in_b  = req_tensor(weights_ctx_, p + ".na.in.bias");
                    ly.na_out_w = req_tensor(weights_ctx_, p + ".na.out.weight");
                    ly.na_out_b = req_tensor(weights_ctx_, p + ".na.out.bias");
                    ly.ff1_in_w  = req_tensor(weights_ctx_, p + ".ff1.in.weight");
                    ly.ff1_in_b  = req_tensor(weights_ctx_, p + ".ff1.in.bias");
                    ly.ff1_out_w = req_tensor(weights_ctx_, p + ".ff1.out.weight");
                    ly.ff1_out_b = req_tensor(weights_ctx_, p + ".ff1.out.bias");
                    ly.ff2_in_w  = req_tensor(weights_ctx_, p + ".ff2.in.weight");
                    ly.ff2_in_b  = req_tensor(weights_ctx_, p + ".ff2.in.bias");
                    ly.ff2_out_w = req_tensor(weights_ctx_, p + ".ff2.out.weight");
                    ly.ff2_out_b = req_tensor(weights_ctx_, p + ".ff2.out.bias");
                    ly.ff3_in_w  = req_tensor(weights_ctx_, p + ".ff3.in.weight");
                    ly.ff3_in_b  = req_tensor(weights_ctx_, p + ".ff3.in.bias");
                    ly.ff3_out_w = req_tensor(weights_ctx_, p + ".ff3.out.weight");
                    ly.ff3_out_b = req_tensor(weights_ctx_, p + ".ff3.out.bias");

                    auto load_conv = [&](ZipformerConvWeights & cw, const std::string & cp) {
                        cw.in_w   = req_tensor(weights_ctx_, cp + ".in.weight");
                        cw.in_b   = req_tensor(weights_ctx_, cp + ".in.bias");
                        cw.dw_c_w = req_tensor(weights_ctx_, cp + ".dw_c.weight");
                        cw.dw_c_b = req_tensor(weights_ctx_, cp + ".dw_c.bias");
                        cw.dw_k_w = req_tensor(weights_ctx_, cp + ".dw_k.weight");
                        cw.dw_k_b = req_tensor(weights_ctx_, cp + ".dw_k.bias");
                        cw.dw_s   = req_tensor(weights_ctx_, cp + ".dw_s");
                        cw.dw_s_host = load_f32_or_dummy(cp + ".dw_s", cw.dw_s);
                        account_dj(cw.dw_s);
                        cw.out_w  = req_tensor(weights_ctx_, cp + ".out.weight");
                        cw.out_b  = req_tensor(weights_ctx_, cp + ".out.bias");
                    };
                    load_conv(ly.c1, p + ".c1");
                    load_conv(ly.c2, p + ".c2");

                    ly.norm_bias = req_tensor(weights_ctx_, p + ".norm.bias");
                    ggml_tensor * nls = req_tensor(weights_ctx_, p + ".norm.log_scale");
                    ly.norm_scale = std::exp(load_scalar_or_dummy(p + ".norm.log_scale", nls, 0.0f));
                    ly.byp_mid = req_tensor(weights_ctx_, p + ".byp_mid");
                    ly.byp = req_tensor(weights_ctx_, p + ".byp");
                }
            }
            ggml_tensor * out_ds = req_tensor(weights_ctx_, "enc.out_ds.bias");
            zip_out_ds_weights_ = softmax_vec(load_f32_or_dummy("enc.out_ds.bias", out_ds));
        } else {
            zap_stacks_.resize((size_t) cfg_.n_stacks);
            for (int s = 0; s < cfg_.n_stacks; ++s) {
                auto & st = zap_stacks_[(size_t) s];
                const std::string sp = "enc.s" + std::to_string(s);
                st.proj_w = req_tensor(weights_ctx_, sp + ".proj.weight");
                ggml_tensor * rs = req_tensor(weights_ctx_, sp + ".res_scales");
                st.residual_scales = load_f32_or_dummy(sp + ".res_scales", rs);
                ggml_tensor * is = req_tensor(weights_ctx_, sp + ".in_scale");
                st.input_scale = load_scalar_or_dummy(sp + ".in_scale", is, 1.0f);

                const int nl = cfg_.num_encoder_layers[(size_t) s];
                if ((int) st.residual_scales.size() != nl + 1) {
                    fail("zapformer residual_scales length mismatch in stack " + std::to_string(s));
                }
                st.layers.resize((size_t) nl);
                const bool has_conv = cfg_.cnn_module_kernel[(size_t) s] > 0;
                for (int l = 0; l < nl; ++l) {
                    auto & ly = st.layers[(size_t) l];
                    const std::string p = sp + ".l" + std::to_string(l);
                    ly.ff1_in_w  = req_tensor(weights_ctx_, p + ".ff1.in.weight");
                    ly.ff1_in_b  = req_tensor(weights_ctx_, p + ".ff1.in.bias");
                    ly.ff1_out_w = req_tensor(weights_ctx_, p + ".ff1.out.weight");
                    ly.ff1_out_b = req_tensor(weights_ctx_, p + ".ff1.out.bias");

                    ly.sa_norm_scale = load_scalar_or_dummy(p + ".sa.norm.scale",
                                                            req_tensor(weights_ctx_, p + ".sa.norm.scale"), 1.0f);
                    ly.sa_norm_eps   = load_scalar_or_dummy(p + ".sa.norm.eps",
                                                            req_tensor(weights_ctx_, p + ".sa.norm.eps"), 0.1f);
                    ly.sa_qkp_w  = req_tensor(weights_ctx_, p + ".sa.qkp.weight");
                    ly.sa_qkp_b  = req_tensor(weights_ctx_, p + ".sa.qkp.bias");
                    ly.sa_rpos_w = req_tensor(weights_ctx_, p + ".sa.rpos.weight");
                    ly.sa_vg_w   = req_tensor(weights_ctx_, p + ".sa.vg.weight");
                    ly.sa_vg_b   = req_tensor(weights_ctx_, p + ".sa.vg.bias");
                    ly.sa_wm     = req_tensor(weights_ctx_, p + ".sa.wm");
                    ly.sa_out_w  = req_tensor(weights_ctx_, p + ".sa.out.weight");
                    ly.sa_out_b  = req_tensor(weights_ctx_, p + ".sa.out.bias");

                    ly.has_conv = has_conv;
                    if (has_conv) {
                        ly.conv_in_w  = req_tensor(weights_ctx_, p + ".conv.in.weight");
                        ly.conv_in_b  = req_tensor(weights_ctx_, p + ".conv.in.bias");
                        ly.conv_dw_w  = req_tensor(weights_ctx_, p + ".conv.dw.weight");
                        ly.conv_wm    = req_tensor(weights_ctx_, p + ".conv.wm");
                        ly.conv_out_w = req_tensor(weights_ctx_, p + ".conv.out.weight");
                        ly.conv_out_b = req_tensor(weights_ctx_, p + ".conv.out.bias");

                        ly.ff2_in_w  = req_tensor(weights_ctx_, p + ".ff2.in.weight");
                        ly.ff2_in_b  = req_tensor(weights_ctx_, p + ".ff2.in.bias");
                        ly.ff2_out_w = req_tensor(weights_ctx_, p + ".ff2.out.weight");
                        ly.ff2_out_b = req_tensor(weights_ctx_, p + ".ff2.out.bias");
                    }

                    ly.norm_scale          = load_scalar_or_dummy(p + ".norm.scale",
                                                                  req_tensor(weights_ctx_, p + ".norm.scale"), 0.5f);
                    ly.norm_offset         = load_scalar_or_dummy(p + ".norm.offset",
                                                                  req_tensor(weights_ctx_, p + ".norm.offset"), 0.0f);
                    ly.norm_ballast_rms    = load_scalar_or_dummy(p + ".norm.b_rms",
                                                                  req_tensor(weights_ctx_, p + ".norm.b_rms"), 0.1f);
                    ly.norm_ballast_frames = load_scalar_or_dummy(p + ".norm.b_frm",
                                                                  req_tensor(weights_ctx_, p + ".norm.b_frm"), 0.05f);
                }
            }
            zap_out_norm_scale_ = load_scalar_or_dummy("enc.out_norm.scale",
                                                       req_tensor(weights_ctx_, "enc.out_norm.scale"), 1.0f);
            zap_out_norm_eps_   = load_scalar_or_dummy("enc.out_norm.eps",
                                                       req_tensor(weights_ctx_, "enc.out_norm.eps"), 0.1f);
        }

        // Load or measure host-side F32 decoder, joiner, and language embedding weights.
        auto load_dj = [&](const std::string & name, const ggml_tensor * t) -> std::vector<float> {
            account_dj(t);
            if (metadata_only_) return {};
            return read_tensor_f32(fh, gf, name, t);
        };
        dj_.emb = load_dj("dec.emb.weight", req_tensor(weights_ctx_, "dec.emb.weight"));
        if (ggml_tensor * dc = opt_tensor(weights_ctx_, "dec.conv.weight")) {
            dj_.conv_k1 = (int) dc->ne[0];
            dj_.conv_w = load_dj("dec.conv.weight", dc);
        }
        if (cfg_.dec_conv2_k > 1) {
            dj_.conv2_k  = cfg_.dec_conv2_k;
            dj_.c2_dw_w  = load_dj("dec.c2.dw.weight", req_tensor(weights_ctx_, "dec.c2.dw.weight"));
            dj_.c2_dw_b  = load_dj("dec.c2.dw.bias",   req_tensor(weights_ctx_, "dec.c2.dw.bias"));
            dj_.c2_in_w  = load_dj("dec.c2.in.weight", req_tensor(weights_ctx_, "dec.c2.in.weight"));
            dj_.c2_in_b  = load_dj("dec.c2.in.bias",   req_tensor(weights_ctx_, "dec.c2.in.bias"));
            dj_.c2_out_w = load_dj("dec.c2.out.weight",req_tensor(weights_ctx_, "dec.c2.out.weight"));
            dj_.c2_gate  = load_scalar_or_dummy("dec.c2.gate", req_tensor(weights_ctx_, "dec.c2.gate"), 0.0f);
        }
        if (cfg_.dec_lstm_hidden > 0) {
            dj_.lstm_hidden = cfg_.dec_lstm_hidden;
            dj_.lstm_w_ih   = load_dj("dec.lstm.w_ih",        req_tensor(weights_ctx_, "dec.lstm.w_ih"));
            dj_.lstm_w_hh   = load_dj("dec.lstm.w_hh",        req_tensor(weights_ctx_, "dec.lstm.w_hh"));
            dj_.lstm_b_ih   = load_dj("dec.lstm.b_ih",        req_tensor(weights_ctx_, "dec.lstm.b_ih"));
            dj_.lstm_b_hh   = load_dj("dec.lstm.b_hh",        req_tensor(weights_ctx_, "dec.lstm.b_hh"));
            dj_.lstm_proj_w = load_dj("dec.lstm.proj.weight", req_tensor(weights_ctx_, "dec.lstm.proj.weight"));
            dj_.lstm_gate   = load_scalar_or_dummy("dec.lstm.gate", req_tensor(weights_ctx_, "dec.lstm.gate"), 0.0f);
        }
        if (ggml_tensor * le = opt_tensor(weights_ctx_, "lang_embed.weight")) {
            dj_.lang_embed_dim  = (int) le->ne[0];
            dj_.lang_embed_rows = (int) le->ne[1];
            account_dj(le);
            dj_.lang_embed = load_f32_or_dummy("lang_embed.weight", le);
        }
        if (ggml_tensor * ld = opt_tensor(weights_ctx_, "lang_dec.weight")) {
            dj_.lang_dec_rows = (int) ld->ne[1];
            dj_.lang_dec = load_dj("lang_dec.weight", ld);
        }

        dj_.join_enc_w = load_dj("join.enc.weight", req_tensor(weights_ctx_, "join.enc.weight"));
        dj_.join_enc_b = load_dj("join.enc.bias",   req_tensor(weights_ctx_, "join.enc.bias"));
        dj_.join_dec_w = load_dj("join.dec.weight", req_tensor(weights_ctx_, "join.dec.weight"));
        dj_.join_dec_b = load_dj("join.dec.bias",   req_tensor(weights_ctx_, "join.dec.bias"));
        dj_.join_out_w = load_dj("join.out.weight", req_tensor(weights_ctx_, "join.out.weight"));
        dj_.join_out_b = load_dj("join.out.bias",   req_tensor(weights_ctx_, "join.out.bias"));
        if (cfg_.num_durations > 0) {
            dj_.join_dur_w = load_dj("join.dur.weight", req_tensor(weights_ctx_, "join.dur.weight"));
            dj_.join_dur_b = load_dj("join.dur.bias",   req_tensor(weights_ctx_, "join.dur.bias"));
        }

        cleanup_gf();
    } catch (...) {
        cleanup_gf();
        if (weights_buf_) { ggml_backend_buffer_free(weights_buf_); weights_buf_ = nullptr; }
        if (weights_ctx_) { ggml_free(weights_ctx_); weights_ctx_ = nullptr; }
        if (cpu_backend_) { ggml_backend_free(cpu_backend_); cpu_backend_ = nullptr; }
        if (backend_)     { ggml_backend_free(backend_); backend_ = nullptr; }
        throw;
    }
}

TinyAsrModel::~TinyAsrModel() {
    if (weights_buf_) ggml_backend_buffer_free(weights_buf_);
    if (weights_ctx_) ggml_free(weights_ctx_);
    if (cpu_backend_) ggml_backend_free(cpu_backend_);
    if (backend_)     ggml_backend_free(backend_);
}

FitResult TinyAsrModel::measure_weights() const {
    if (!metadata_only_) fail("measurement requires a metadata-only model");
    FitResult result;
    const auto device = ggml_backend_get_device(backend_);
    if (!device) fail("no compute backend available");
    result.device_name = ggml_backend_dev_name(device);
    result.device_is_cpu = ::parakeet::backend_is_cpu(backend_);
    result.device_shares_host_memory = ::parakeet::backend_shares_host_memory(backend_);
    size_t free_bytes = 0, total_bytes = 0;
    ::parakeet::backend_device_memory(backend_, free_bytes, total_bytes);
    result.device_free_bytes = free_bytes;
    result.device_total_bytes = total_bytes;
    result.device.weights_bytes = measured_weights_bytes_;
    result.host_bytes = fitutil::sat_add(
        (uint64_t) gguf_meta_bytes_,
        fitutil::sat_add((uint64_t) ggml_get_mem_size(weights_ctx_) + ggml_context_overhead(),
                         host_dj_bytes_));
    return result;
}

int TinyAsrModel::resolve_language(const std::string & language) const {
    if (language.empty()) return 0;
    const std::string req = to_lower(language);
    // Exact case-insensitive match first.
    for (int i = 0; i < cfg_.n_langs; ++i) {
        if (to_lower(cfg_.lang_codes[(size_t) i]) == req) return i;
    }
    // Primary subtag match (e.g. "uz" matches "uz-Latn" if exact absent).
    for (int i = 0; i < cfg_.n_langs; ++i) {
        const std::string code = to_lower(cfg_.lang_codes[(size_t) i]);
        const size_t dash = code.find('-');
        if (dash != std::string::npos && code.substr(0, dash) == req) return i;
    }
    // Numeric index fallback.
    bool all_digits = !req.empty();
    for (char c : req) {
        if (!std::isdigit((unsigned char) c)) { all_digits = false; break; }
    }
    if (all_digits) {
        const int idx = std::stoi(req);
        if (idx >= 0 && idx < cfg_.n_langs) return idx;
    }
    std::string available;
    for (int i = 0; i < cfg_.n_langs; ++i) {
        if (i > 0) available += ", ";
        available += cfg_.lang_codes[(size_t) i];
    }
    fail("unsupported language '" + language + "' (available: " + available + ")");
}

std::vector<int32_t> TinyAsrModel::allowed_token_ids(int lang_id) const {
    if (lang_id < 0 || lang_id >= cfg_.n_langs) {
        fail("language index out of range");
    }

    std::vector<uint8_t> allowed((size_t) cfg_.vocab_size, 0);

    if (cfg_.lang_vocab_size <= 0) {
        std::fill(allowed.begin(), allowed.end(), 1);
    } else {
        const int shared = std::min(cfg_.shared_vocab, cfg_.vocab_size);
        for (int i = 0; i < shared; ++i) {
            allowed[(size_t) i] = 1;
        }
        auto allow_block = [&](int block_idx) {
            const int start = cfg_.shared_vocab + block_idx * cfg_.lang_vocab_size;
            const int end = std::min(start + cfg_.lang_vocab_size, cfg_.vocab_size);
            for (int i = std::max(0, start); i < end; ++i) {
                allowed[(size_t) i] = 1;
            }
        };
        if (cfg_.first_block_all) {
            allow_block(0);
        }
        allow_block(lang_id);
    }

    // Build forbidden codepoint set from other languages' `own` exclusive characters.
    std::set<uint32_t> my_own;
    for (uint32_t cp : utf8_codepoints(cfg_.langs[(size_t) lang_id].own)) {
        my_own.insert(cp);
    }
    std::set<uint32_t> forbid;
    for (int i = 0; i < cfg_.n_langs; ++i) {
        if (i == lang_id) continue;
        for (uint32_t cp : utf8_codepoints(cfg_.langs[(size_t) i].own)) {
            if (!my_own.count(cp)) forbid.insert(cp);
        }
    }

    std::vector<int32_t> out;
    out.reserve((size_t) cfg_.vocab_size);
    for (int32_t tid = 0; tid < cfg_.vocab_size; ++tid) {
        if (!allowed[(size_t) tid]) continue;
        const std::string & piece = cfg_.tokens[(size_t) tid];
        if (is_special_non_emittable(piece, tid, cfg_.blank_id)) continue;
        if (!forbid.empty() && tid != cfg_.blank_id) {
            bool bad = false;
            for (uint32_t cp : utf8_codepoints(piece)) {
                if (forbid.count(cp)) { bad = true; break; }
            }
            if (bad) continue;
        }
        out.push_back(tid);
    }
    return out;
}

} // namespace parakeet::tinyasr::detail
