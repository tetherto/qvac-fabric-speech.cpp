#include "tinyasr/tinyasr_model.h"

#include "backend_util.h"
#include "fit_util.h"
#include "parakeet_ctc.h"

#include "gguf.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numeric>
#include <set>
#include <stdexcept>

#if !defined(_WIN32)
#include <sys/stat.h>
#endif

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

int get_i32_nonneg(const gguf_context * file, const std::string & key) {
    const int64_t idx = require_key(file, key);
    const gguf_type t = gguf_get_kv_type(file, idx);
    if (t == GGUF_TYPE_UINT32) {
        const uint32_t v = gguf_get_val_u32(file, idx);
        if (v > (uint32_t) std::numeric_limits<int>::max()) {
            fail("integer metadata overflow for key: " + key);
        }
        return (int) v;
    }
    if (t == GGUF_TYPE_INT32) {
        const int32_t v = gguf_get_val_i32(file, idx);
        if (v < 0) fail("negative metadata value for key: " + key);
        return (int) v;
    }
    fail("expected integer metadata key: " + key);
}

int get_i32_nonneg_or(const gguf_context * file, const std::string & key, int fallback) {
    const int64_t idx = gguf_find_key(file, key.c_str());
    if (idx < 0) return fallback;
    return get_i32_nonneg(file, key);
}

bool get_bool_or(const gguf_context * file, const std::string & key, bool fallback) {
    const int64_t idx = gguf_find_key(file, key.c_str());
    if (idx < 0) return fallback;
    if (gguf_get_kv_type(file, idx) == GGUF_TYPE_BOOL) return gguf_get_val_bool(file, idx);
    fail("expected bool metadata key: " + key);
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
    if (idx < 0) return fallback;
    if (gguf_get_kv_type(file, idx) != GGUF_TYPE_STRING) {
        fail("expected string metadata key: " + key);
    }
    return gguf_get_val_str(file, idx);
}

std::vector<int> get_int_array(const gguf_context * file, const std::string & key) {
    const int64_t idx = require_key(file, key);
    if (gguf_get_kv_type(file, idx) != GGUF_TYPE_ARRAY) {
        fail("expected array metadata key: " + key);
    }
    // Check element type BEFORE gguf_get_arr_data(), which asserts on string arrays.
    const gguf_type et = gguf_get_arr_type(file, idx);
    if (et != GGUF_TYPE_INT32 && et != GGUF_TYPE_UINT32) {
        fail("unsupported int array element type for key: " + key);
    }
    const size_t n = gguf_get_arr_n(file, idx);
    if (n > 1024) {
        fail("int array metadata exceeds limit for key: " + key);
    }
    const void * data = gguf_get_arr_data(file, idx);
    std::vector<int> out(n);
    if (et == GGUF_TYPE_INT32) {
        const auto * p = static_cast<const int32_t *>(data);
        for (size_t i = 0; i < n; ++i) out[i] = p[i];
    } else {
        const auto * p = static_cast<const uint32_t *>(data);
        for (size_t i = 0; i < n; ++i) {
            if (p[i] > (uint32_t) std::numeric_limits<int>::max()) {
                fail("int array element overflow for key: " + key);
            }
            out[i] = (int) p[i];
        }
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
    auto arr = get_str_array(file, key);
    if (arr.size() != n) {
        fail("string array metadata length mismatch for key '" + key + "': expected " +
             std::to_string(n) + ", got " + std::to_string(arr.size()));
    }
    return arr;
}

bool capture_file_stat(const std::string & path, LoadedFileStat & out) {
#if !defined(_WIN32)
    struct stat st{};
    if (::stat(path.c_str(), &st) != 0) return false;
    std::error_code ec;
    auto canon = std::filesystem::weakly_canonical(path, ec);
    out.path = ec ? path : canon.string();
    out.size = static_cast<uint64_t>(st.st_size);
#if defined(__APPLE__)
    out.mtime_ns = static_cast<int64_t>(st.st_mtimespec.tv_sec) * 1000000000LL + st.st_mtimespec.tv_nsec;
#else
    out.mtime_ns = static_cast<int64_t>(st.st_mtim.tv_sec) * 1000000000LL + st.st_mtim.tv_nsec;
#endif
    out.ino = static_cast<uint64_t>(st.st_ino);
    out.dev = static_cast<uint64_t>(st.st_dev);
    out.valid = true;
    out.changed = false;
    return true;
#else
    (void) path;
    out = LoadedFileStat{};
    return false;
#endif
}

bool same_file_stat(const LoadedFileStat & a, const LoadedFileStat & b) {
    return a.valid && b.valid && a.size == b.size && a.mtime_ns == b.mtime_ns &&
           a.ino == b.ino && a.dev == b.dev && a.path == b.path;
}

int64_t checked_mul_i64(int64_t a, int64_t b, const char * ctx_msg) {
    if (a < 0 || b < 0) fail(std::string("negative dimension product in ") + ctx_msg);
    if (a != 0 && b > std::numeric_limits<int64_t>::max() / a) {
        fail(std::string("dimension product overflow in ") + ctx_msg);
    }
    return a * b;
}

void check_tensor_type(const ggml_tensor * t, const std::string & name, bool require_f32) {
    if (require_f32) {
        if (t->type != GGML_TYPE_F32) {
            fail("tensor '" + name + "' must have type F32, got " + ggml_type_name(t->type));
        }
        return;
    }
    if (t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_F16) return;
    const auto * traits = ggml_get_type_traits(t->type);
    const int64_t bs = ggml_blck_size(t->type);
    if (!traits || !traits->to_float || bs <= 0 || (t->ne[0] % bs) != 0) {
        fail("tensor '" + name + "' has unsupported or unaligned type " + ggml_type_name(t->type));
    }
}

void check_tensor_dims(const ggml_tensor * t, const std::string & name,
                       int64_t e0, int64_t e1 = 1, int64_t e2 = 1, int64_t e3 = 1,
                       bool require_f32 = false) {
    if (!t) fail("missing required tensor: " + name);
    if (t->ne[0] != e0 || t->ne[1] != e1 || t->ne[2] != e2 || t->ne[3] != e3) {
        fail("tensor '" + name + "' shape mismatch: expected [" +
             std::to_string(e0) + ", " + std::to_string(e1) + ", " +
             std::to_string(e2) + ", " + std::to_string(e3) + "], got [" +
             std::to_string(t->ne[0]) + ", " + std::to_string(t->ne[1]) + ", " +
             std::to_string(t->ne[2]) + ", " + std::to_string(t->ne[3]) + "]");
    }
    const int64_t n01 = checked_mul_i64(t->ne[0], t->ne[1], name.c_str());
    const int64_t n23 = checked_mul_i64(t->ne[2], t->ne[3], name.c_str());
    const int64_t tot = checked_mul_i64(n01, n23, name.c_str());
    if (tot <= 0 || tot != ggml_nelements(t)) {
        fail("tensor '" + name + "' element count mismatch");
    }
    check_tensor_type(t, name, require_f32);
}

ggml_tensor * req_tensor(ggml_context * ctx, const std::string & name) {
    ggml_tensor * t = ggml_get_tensor(ctx, name.c_str());
    if (!t) fail("missing required tensor: " + name);
    return t;
}

ggml_tensor * req_tensor_dims(ggml_context * ctx, const std::string & name,
                              int64_t e0, int64_t e1 = 1, int64_t e2 = 1, int64_t e3 = 1,
                              bool require_f32 = false) {
    ggml_tensor * t = req_tensor(ctx, name);
    check_tensor_dims(t, name, e0, e1, e2, e3, require_f32);
    return t;
}

ggml_tensor * req_tensor_1d_or_scalar_f32(ggml_context * ctx, const std::string & name, int64_t dim) {
    ggml_tensor * t = req_tensor(ctx, name);
    if (!((t->ne[0] == dim || t->ne[0] == 1) && t->ne[1] == 1 && t->ne[2] == 1 && t->ne[3] == 1)) {
        fail("tensor '" + name + "' must have shape [" + std::to_string(dim) + "] or [1]");
    }
    check_tensor_type(t, name, /*require_f32=*/true);
    return t;
}

ggml_tensor * opt_tensor(ggml_context * ctx, const std::string & name) {
    return ggml_get_tensor(ctx, name.c_str());
}

void check_finite_vec(const std::vector<float> & v, const std::string & name) {
    for (float x : v) {
        if (!std::isfinite(x)) {
            fail("non-finite weight value in tensor: " + name);
        }
    }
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

int ModelConfig::lcm_downsampling_factor() const noexcept {
    int l = std::max(1, output_downsampling_factor);
    for (int d : downsampling_factor) {
        if (d > 0) l = std::lcm(l, d);
    }
    return l;
}

int ModelConfig::total_layers() const noexcept {
    int s = 0;
    for (int n : num_encoder_layers) s += n;
    return s;
}

TinyAsrModel::TinyAsrModel(const std::string & model_path, bool use_gpu, int n_threads,
                           const std::string & requested_backend, bool metadata_only)
    : n_threads_(std::max(1, n_threads)), metadata_only_(metadata_only) {
    LoadedFileStat stat_before;
    const bool ok_before = capture_file_stat(model_path, stat_before);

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
        cfg_.sample_rate = get_i32_nonneg_or(gf, "tinyasr.sample_rate", 16000);
        cfg_.n_mels = get_i32_nonneg_or(gf, "tinyasr.n_mels", 80);
        cfg_.n_stacks = get_i32_nonneg(gf, "tinyasr.n_stacks");
        cfg_.output_downsampling_factor = get_i32_nonneg_or(gf, "tinyasr.output_downsampling_factor", 2);
        cfg_.chunk_frames = get_i32_nonneg_or(gf, "tinyasr.chunk_frames", 16);
        cfg_.left_context_frames = get_i32_nonneg_or(gf, "tinyasr.left_context_frames", 128);
        cfg_.pos_dim = get_i32_nonneg_or(gf, "tinyasr.pos_dim", 0);
        cfg_.num_freqs = get_i32_nonneg_or(gf, "tinyasr.num_freqs", 64);

        cfg_.num_encoder_layers  = get_int_array(gf, "tinyasr.num_encoder_layers");
        cfg_.downsampling_factor = get_int_array(gf, "tinyasr.downsampling_factor");
        cfg_.encoder_dim         = get_int_array(gf, "tinyasr.encoder_dim");
        cfg_.feedforward_dim     = get_int_array(gf, "tinyasr.feedforward_dim");
        cfg_.num_heads           = get_int_array(gf, "tinyasr.num_heads");
        cfg_.query_head_dim      = get_int_array(gf, "tinyasr.query_head_dim");
        cfg_.value_head_dim      = get_int_array(gf, "tinyasr.value_head_dim");
        cfg_.pos_head_dim        = get_int_array(gf, "tinyasr.pos_head_dim");
        cfg_.cnn_module_kernel   = get_int_array(gf, "tinyasr.cnn_module_kernel");

        if (cfg_.sample_rate != 16000) {
            fail("unsupported tinyasr.sample_rate " + std::to_string(cfg_.sample_rate) + " (expected 16000)");
        }
        if (cfg_.n_mels != 80) {
            fail("unsupported tinyasr.n_mels " + std::to_string(cfg_.n_mels) + " (expected 80)");
        }
        if (cfg_.n_stacks <= 0 || cfg_.n_stacks > 16 ||
            cfg_.output_downsampling_factor <= 0 || cfg_.output_downsampling_factor > 16 ||
            cfg_.chunk_frames <= 0 || cfg_.chunk_frames > 1024 ||
            cfg_.left_context_frames <= 0 || cfg_.left_context_frames > 8192 ||
            (cfg_.chunk_frames % cfg_.output_downsampling_factor) != 0 ||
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
        if (cfg_.arch == Arch::Zipformer) {
            if (cfg_.pos_dim < 2 || cfg_.pos_dim > 1024 || (cfg_.pos_dim % 2) != 0) {
                fail("invalid zipformer tinyasr.pos_dim (must be even in [2, 1024])");
            }
        } else {
            if (cfg_.num_freqs < 2 || cfg_.num_freqs > 1024) {
                fail("invalid zapformer tinyasr.num_freqs (must be in [2, 1024])");
            }
        }

        int max_enc_dim = 0;
        int total_layers = 0;
        for (int s = 0; s < cfg_.n_stacks; ++s) {
            const int nl = cfg_.num_encoder_layers[(size_t) s];
            const int ds = cfg_.downsampling_factor[(size_t) s];
            const int d  = cfg_.encoder_dim[(size_t) s];
            const int ff = cfg_.feedforward_dim[(size_t) s];
            const int H  = cfg_.num_heads[(size_t) s];
            const int qd = cfg_.query_head_dim[(size_t) s];
            const int vd = cfg_.value_head_dim[(size_t) s];
            const int pd = cfg_.pos_head_dim[(size_t) s];
            const int k  = cfg_.cnn_module_kernel[(size_t) s];
            if (nl <= 0 || nl > 64 || ds <= 0 || ds > 32 ||
                d < 4 || d > 4096 || ff <= 0 || ff > 32768 ||
                H <= 0 || H > 64 || qd <= 0 || qd > 512 ||
                vd <= 0 || vd > 512 || pd <= 0 || pd > 512) {
                fail("out-of-range stack parameter in stack " + std::to_string(s));
            }
            if ((cfg_.chunk_frames % ds) != 0 || (cfg_.left_context_frames % ds) != 0 ||
                (cfg_.left_context_frames / ds) < 1) {
                fail("stack " + std::to_string(s) + " downsampling_factor does not divide chunk/left_context");
            }
            if (cfg_.arch == Arch::Zipformer) {
                if ((d % 4) != 0) {
                    fail("zipformer encoder_dim must be divisible by 4 in stack " + std::to_string(s));
                }
                if (k < 3 || (k % 2) == 0 || k > 127) {
                    fail("zipformer cnn_module_kernel must be odd in [3, 127] in stack " + std::to_string(s));
                }
            } else {
                if (k < 0 || k == 1 || k > 127) {
                    fail("zapformer cnn_module_kernel must be 0 or in [2, 127] in stack " + std::to_string(s));
                }
            }
            max_enc_dim = std::max(max_enc_dim, d);
            total_layers += nl;
        }
        if (total_layers <= 0 || total_layers > 256) {
            fail("total encoder layers out of range");
        }

        cfg_.vocab_size = get_i32_nonneg(gf, "tinyasr.vocab_size");
        cfg_.blank_id = get_i32_nonneg_or(gf, "tinyasr.blank_id", 0);
        cfg_.decoder_dim = get_i32_nonneg(gf, "tinyasr.decoder_dim");
        cfg_.joiner_dim = get_i32_nonneg(gf, "tinyasr.joiner_dim");
        cfg_.encoder_out_dim = get_i32_nonneg(gf, "tinyasr.encoder_out_dim");
        cfg_.context_size = get_i32_nonneg_or(gf, "tinyasr.context_size", 2);
        if (cfg_.vocab_size < 2 || cfg_.vocab_size > 500000 ||
            cfg_.blank_id < 0 || cfg_.blank_id >= cfg_.vocab_size ||
            cfg_.decoder_dim < 4 || cfg_.decoder_dim > 4096 ||
            cfg_.joiner_dim <= 0 || cfg_.joiner_dim > 4096 ||
            cfg_.encoder_out_dim <= 0 || cfg_.encoder_out_dim > 4096 ||
            cfg_.context_size <= 0 || cfg_.context_size > 16) {
            fail("invalid decoder/joiner/vocab dimensions in GGUF metadata");
        }
        if (cfg_.context_size > 1 && (cfg_.decoder_dim % 4) != 0) {
            fail("tinyasr.decoder_dim must be divisible by 4 when context_size > 1");
        }
        if (cfg_.arch == Arch::Zipformer && cfg_.encoder_out_dim != max_enc_dim) {
            fail("zipformer encoder_out_dim must equal max(encoder_dim)");
        }
        cfg_.dec_conv2_k = get_i32_nonneg_or(gf, "tinyasr.dec_conv2_k", 0);
        if (cfg_.dec_conv2_k == 1 || cfg_.dec_conv2_k > cfg_.context_size) {
            fail("invalid tinyasr.dec_conv2_k");
        }
        if (cfg_.dec_conv2_k > 1 && (cfg_.decoder_dim % 2) != 0) {
            fail("tinyasr.decoder_dim must be even when dec_conv2_k > 1");
        }
        cfg_.dec_lstm_hidden = get_i32_nonneg_or(gf, "tinyasr.dec_lstm_hidden", 0);
        if (cfg_.dec_lstm_hidden > 4096) {
            fail("tinyasr.dec_lstm_hidden exceeds limit");
        }
        cfg_.num_durations = get_i32_nonneg_or(gf, "tinyasr.num_durations", 0);
        if (cfg_.num_durations > 32) {
            fail("tinyasr.num_durations exceeds limit");
        }
        if (cfg_.num_durations > 0) {
            if (gguf_find_key(gf, "tinyasr.tdt_durations") >= 0) {
                cfg_.tdt_durations = get_int_array(gf, "tinyasr.tdt_durations");
                if ((int) cfg_.tdt_durations.size() != cfg_.num_durations) {
                    fail("tinyasr.tdt_durations length mismatch with tinyasr.num_durations");
                }
            } else {
                cfg_.tdt_durations.resize((size_t) cfg_.num_durations);
                for (int i = 0; i < cfg_.num_durations; ++i) cfg_.tdt_durations[(size_t) i] = i;
            }
            bool has_positive_dur = false;
            for (int d : cfg_.tdt_durations) {
                if (d < 0 || d > 32) fail("invalid TDT duration value in tinyasr.tdt_durations");
                if (d >= 1) has_positive_dur = true;
            }
            if (!has_positive_dur) {
                fail("tinyasr.tdt_durations must contain at least one positive duration");
            }
        }

        cfg_.n_langs = get_i32_nonneg_or(gf, "tinyasr.n_langs", 1);
        if (cfg_.n_langs <= 0 || cfg_.n_langs > 256) {
            fail("tinyasr.n_langs out of range");
        }
        cfg_.shared_vocab = get_i32_nonneg_or(gf, "tinyasr.shared_vocab", cfg_.vocab_size);
        cfg_.lang_vocab_size = get_i32_nonneg_or(gf, "tinyasr.lang_vocab_size", 0);
        if (cfg_.shared_vocab > cfg_.vocab_size || cfg_.lang_vocab_size > cfg_.vocab_size) {
            fail("shared_vocab / lang_vocab_size exceeds vocab_size");
        }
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

        // Bind and strictly validate ALL required & optional tensor shapes and types BEFORE
        // allocating any backend memory or reading tensor payloads (shared by both normal
        // loading and metadata_only fit preflight).
        sub_.conv0_w = req_tensor(weights_ctx_, "enc_emb.conv0.weight");
        const int64_t sub_c1 = sub_.conv0_w->ne[3];
        if (sub_c1 <= 0 || sub_c1 > 512) fail("invalid enc_emb.conv0.weight output channels");
        check_tensor_dims(sub_.conv0_w, "enc_emb.conv0.weight", 3, 3, 1, sub_c1, /*require_f32=*/true);
        sub_.conv0_b = req_tensor_dims(weights_ctx_, "enc_emb.conv0.bias", sub_c1, 1, 1, 1, true);

        sub_.conv1_w = req_tensor(weights_ctx_, "enc_emb.conv1.weight");
        const int64_t sub_c2 = sub_.conv1_w->ne[3];
        if (sub_c2 <= 0 || sub_c2 > 512) fail("invalid enc_emb.conv1.weight output channels");
        check_tensor_dims(sub_.conv1_w, "enc_emb.conv1.weight", 3, 3, sub_c1, sub_c2, true);
        sub_.conv1_b = req_tensor_dims(weights_ctx_, "enc_emb.conv1.bias", sub_c2, 1, 1, 1, true);

        sub_.conv2_w = req_tensor_dims(weights_ctx_, "enc_emb.conv2.weight", 3, 3, sub_c2, 128, true);
        sub_.conv2_b = req_tensor_dims(weights_ctx_, "enc_emb.conv2.bias", 128, 1, 1, 1, true);

        sub_.cn_dw_w = req_tensor_dims(weights_ctx_, "enc_emb.cn.dw.weight", 7, 7, 1, 128, true);
        sub_.cn_dw_b = req_tensor_dims(weights_ctx_, "enc_emb.cn.dw.bias", 128, 1, 1, 1, true);

        sub_.cn_pw1_w = req_tensor(weights_ctx_, "enc_emb.cn.pw1.weight");
        const int64_t cn_hidden = sub_.cn_pw1_w->ne[1];
        if (cn_hidden <= 0 || cn_hidden > 4096) fail("invalid enc_emb.cn.pw1.weight hidden dim");
        check_tensor_dims(sub_.cn_pw1_w, "enc_emb.cn.pw1.weight", 128, cn_hidden);
        sub_.cn_pw1_b = req_tensor_dims(weights_ctx_, "enc_emb.cn.pw1.bias", cn_hidden, 1, 1, 1, true);
        sub_.cn_pw2_w = req_tensor_dims(weights_ctx_, "enc_emb.cn.pw2.weight", cn_hidden, 128);
        sub_.cn_pw2_b = req_tensor_dims(weights_ctx_, "enc_emb.cn.pw2.bias", 128, 1, 1, 1, true);

        sub_.out_w = req_tensor(weights_ctx_, "enc_emb.out.weight");
        const int64_t d0 = sub_.out_w->ne[1];
        if (d0 <= 0 || d0 > 4096) fail("invalid enc_emb.out.weight output dim");
        if (cfg_.arch == Arch::Zipformer && d0 != cfg_.encoder_dim[0]) {
            fail("zipformer enc_emb.out.weight output dim mismatch with encoder_dim[0]");
        }
        if (cfg_.arch == Arch::Zapformer && d0 * cfg_.output_downsampling_factor != cfg_.encoder_out_dim) {
            fail("zapformer enc_emb.out.weight dim * output_downsampling_factor != encoder_out_dim");
        }
        check_tensor_dims(sub_.out_w, "enc_emb.out.weight", 19 * 128, d0);
        sub_.out_b = req_tensor_dims(weights_ctx_, "enc_emb.out.bias", d0, 1, 1, 1, true);

        ggml_tensor * zip_sub_norm_ls = nullptr;
        ggml_tensor * zip_out_ds = nullptr;
        std::vector<std::vector<ggml_tensor *>> zip_layer_norm_ls;

        ggml_tensor * zap_out_norm_scale_t = nullptr;
        ggml_tensor * zap_out_norm_eps_t = nullptr;
        struct ZapStackMetaTensors {
            ggml_tensor * res_scales = nullptr;
            ggml_tensor * in_scale = nullptr;
            struct Layer {
                ggml_tensor * sa_norm_scale = nullptr;
                ggml_tensor * sa_norm_eps = nullptr;
                ggml_tensor * norm_scale = nullptr;
                ggml_tensor * norm_offset = nullptr;
                ggml_tensor * norm_b_rms = nullptr;
                ggml_tensor * norm_b_frm = nullptr;
            };
            std::vector<Layer> layers;
        };
        std::vector<ZapStackMetaTensors> zap_meta_t;

        if (cfg_.arch == Arch::Zipformer) {
            sub_.norm_bias = req_tensor_dims(weights_ctx_, "enc_emb.norm.bias", d0, 1, 1, 1, true);
            zip_sub_norm_ls = req_tensor_dims(weights_ctx_, "enc_emb.norm.log_scale", 1, 1, 1, 1, true);

            zip_stacks_.resize((size_t) cfg_.n_stacks);
            zip_layer_norm_ls.resize((size_t) cfg_.n_stacks);
            for (int s = 0; s < cfg_.n_stacks; ++s) {
                auto & st = zip_stacks_[(size_t) s];
                const int d = cfg_.encoder_dim[(size_t) s];
                const int ds = cfg_.downsampling_factor[(size_t) s];
                const int nl = cfg_.num_encoder_layers[(size_t) s];
                const int H = cfg_.num_heads[(size_t) s];
                const int qd = cfg_.query_head_dim[(size_t) s];
                const int vd = cfg_.value_head_dim[(size_t) s];
                const int pd = cfg_.pos_head_dim[(size_t) s];
                const int k = cfg_.cnn_module_kernel[(size_t) s];
                const int kh = (k + 1) / 2;
                const int na_dim = (3 * d) / 4;
                const int64_t qkp_out = checked_mul_i64(H, 2 * qd + pd, "zipformer qkp_out");
                const int64_t v_dim = checked_mul_i64(H, vd, "zipformer v_dim");
                const int64_t p_dim = checked_mul_i64(H, pd, "zipformer p_dim");

                if (ds > 1) {
                    st.ds_bias = req_tensor_dims(weights_ctx_, "enc.s" + std::to_string(s) + ".ds.bias", ds, 1, 1, 1, true);
                    st.comb_scale = req_tensor_1d_or_scalar_f32(weights_ctx_, "enc.s" + std::to_string(s) + ".comb.scale", d);
                }
                st.layers.resize((size_t) nl);
                zip_layer_norm_ls[(size_t) s].resize((size_t) nl);
                for (int l = 0; l < nl; ++l) {
                    auto & ly = st.layers[(size_t) l];
                    const std::string p = "enc.s" + std::to_string(s) + ".l" + std::to_string(l);
                    ly.aw_in_w  = req_tensor_dims(weights_ctx_, p + ".aw.in.weight", d, qkp_out);
                    ly.aw_in_b  = req_tensor_dims(weights_ctx_, p + ".aw.in.bias", qkp_out, 1, 1, 1, true);
                    ly.aw_pos_w = req_tensor_dims(weights_ctx_, p + ".aw.pos.weight", cfg_.pos_dim, p_dim);

                    ly.sa1_in_w  = req_tensor_dims(weights_ctx_, p + ".sa1.in.weight", d, v_dim);
                    ly.sa1_in_b  = req_tensor_dims(weights_ctx_, p + ".sa1.in.bias", v_dim, 1, 1, 1, true);
                    ly.sa1_out_w = req_tensor_dims(weights_ctx_, p + ".sa1.out.weight", v_dim, d);
                    ly.sa1_out_b = req_tensor_dims(weights_ctx_, p + ".sa1.out.bias", d, 1, 1, 1, true);

                    ly.sa2_in_w  = req_tensor_dims(weights_ctx_, p + ".sa2.in.weight", d, v_dim);
                    ly.sa2_in_b  = req_tensor_dims(weights_ctx_, p + ".sa2.in.bias", v_dim, 1, 1, 1, true);
                    ly.sa2_out_w = req_tensor_dims(weights_ctx_, p + ".sa2.out.weight", v_dim, d);
                    ly.sa2_out_b = req_tensor_dims(weights_ctx_, p + ".sa2.out.bias", d, 1, 1, 1, true);

                    ly.na_in_w  = req_tensor_dims(weights_ctx_, p + ".na.in.weight", d, 3 * na_dim);
                    ly.na_in_b  = req_tensor_dims(weights_ctx_, p + ".na.in.bias", 3 * na_dim, 1, 1, 1, true);
                    ly.na_out_w = req_tensor_dims(weights_ctx_, p + ".na.out.weight", na_dim, d);
                    ly.na_out_b = req_tensor_dims(weights_ctx_, p + ".na.out.bias", d, 1, 1, 1, true);

                    auto bind_ffn = [&](const std::string & fp, ggml_tensor *& in_w, ggml_tensor *& in_b,
                                        ggml_tensor *& out_w, ggml_tensor *& out_b) {
                        in_w = req_tensor(weights_ctx_, fp + ".in.weight");
                        const int64_t fh = in_w->ne[1];
                        if (fh <= 0 || fh > 65536) fail("invalid FFN hidden dim in " + fp);
                        check_tensor_dims(in_w, fp + ".in.weight", d, fh);
                        in_b  = req_tensor_dims(weights_ctx_, fp + ".in.bias", fh, 1, 1, 1, true);
                        out_w = req_tensor_dims(weights_ctx_, fp + ".out.weight", fh, d);
                        out_b = req_tensor_dims(weights_ctx_, fp + ".out.bias", d, 1, 1, 1, true);
                    };
                    bind_ffn(p + ".ff1", ly.ff1_in_w, ly.ff1_in_b, ly.ff1_out_w, ly.ff1_out_b);
                    bind_ffn(p + ".ff2", ly.ff2_in_w, ly.ff2_in_b, ly.ff2_out_w, ly.ff2_out_b);
                    bind_ffn(p + ".ff3", ly.ff3_in_w, ly.ff3_in_b, ly.ff3_out_w, ly.ff3_out_b);

                    auto bind_conv = [&](ZipformerConvWeights & cw, const std::string & cp) {
                        cw.in_w   = req_tensor_dims(weights_ctx_, cp + ".in.weight", d, 2 * d);
                        cw.in_b   = req_tensor_dims(weights_ctx_, cp + ".in.bias", 2 * d, 1, 1, 1, true);
                        cw.dw_c_w = req_tensor_dims(weights_ctx_, cp + ".dw_c.weight", kh, 1, d, 1, true);
                        cw.dw_c_b = req_tensor_dims(weights_ctx_, cp + ".dw_c.bias", d, 1, 1, 1, true);
                        cw.dw_k_w = req_tensor_dims(weights_ctx_, cp + ".dw_k.weight", k, 1, d, 1, true);
                        cw.dw_k_b = req_tensor_dims(weights_ctx_, cp + ".dw_k.bias", d, 1, 1, 1, true);
                        cw.dw_s   = req_tensor_dims(weights_ctx_, cp + ".dw_s", k, d, 2, 1, true);
                        cw.out_w  = req_tensor_dims(weights_ctx_, cp + ".out.weight", d, d);
                        cw.out_b  = req_tensor_dims(weights_ctx_, cp + ".out.bias", d, 1, 1, 1, true);
                    };
                    bind_conv(ly.c1, p + ".c1");
                    bind_conv(ly.c2, p + ".c2");

                    ly.norm_bias = req_tensor_dims(weights_ctx_, p + ".norm.bias", d, 1, 1, 1, true);
                    zip_layer_norm_ls[(size_t) s][(size_t) l] =
                        req_tensor_dims(weights_ctx_, p + ".norm.log_scale", 1, 1, 1, 1, true);
                    ly.byp_mid = req_tensor_1d_or_scalar_f32(weights_ctx_, p + ".byp_mid", d);
                    ly.byp     = req_tensor_1d_or_scalar_f32(weights_ctx_, p + ".byp", d);
                }
            }
            zip_out_ds = req_tensor_dims(weights_ctx_, "enc.out_ds.bias", cfg_.output_downsampling_factor, 1, 1, 1, true);
        } else {
            zap_stacks_.resize((size_t) cfg_.n_stacks);
            zap_meta_t.resize((size_t) cfg_.n_stacks);
            for (int s = 0; s < cfg_.n_stacks; ++s) {
                auto & st = zap_stacks_[(size_t) s];
                auto & sm = zap_meta_t[(size_t) s];
                const int d = cfg_.encoder_dim[(size_t) s];
                const int ds = cfg_.downsampling_factor[(size_t) s];
                const int nl = cfg_.num_encoder_layers[(size_t) s];
                const int H = cfg_.num_heads[(size_t) s];
                const int qd = cfg_.query_head_dim[(size_t) s];
                const int vd = cfg_.value_head_dim[(size_t) s];
                const int pd = cfg_.pos_head_dim[(size_t) s];
                const int k = cfg_.cnn_module_kernel[(size_t) s];
                const int64_t full_d = checked_mul_i64(d0, ds, "zapformer full_d");
                const int64_t qkp_out = checked_mul_i64(H, 2 * qd + pd, "zapformer qkp_out");
                const int64_t v_dim = checked_mul_i64(H, vd, "zapformer v_dim");

                const std::string sp = "enc.s" + std::to_string(s);
                st.proj_w     = req_tensor_dims(weights_ctx_, sp + ".proj.weight", full_d, d, 1, 1, true);
                sm.res_scales = req_tensor_dims(weights_ctx_, sp + ".res_scales", nl + 1, 1, 1, 1, true);
                sm.in_scale   = req_tensor_dims(weights_ctx_, sp + ".in_scale", 1, 1, 1, 1, true);

                st.layers.resize((size_t) nl);
                sm.layers.resize((size_t) nl);
                const bool has_conv = k > 0;
                for (int l = 0; l < nl; ++l) {
                    auto & ly = st.layers[(size_t) l];
                    auto & lm = sm.layers[(size_t) l];
                    const std::string p = sp + ".l" + std::to_string(l);

                    auto bind_ffn = [&](const std::string & fp, ggml_tensor *& in_w, ggml_tensor *& in_b,
                                        ggml_tensor *& out_w, ggml_tensor *& out_b) {
                        in_w = req_tensor(weights_ctx_, fp + ".in.weight");
                        const int64_t fh = in_w->ne[1];
                        if (fh <= 0 || fh > 65536) fail("invalid FFN hidden dim in " + fp);
                        check_tensor_dims(in_w, fp + ".in.weight", d, fh);
                        in_b  = req_tensor_dims(weights_ctx_, fp + ".in.bias", fh, 1, 1, 1, true);
                        out_w = req_tensor_dims(weights_ctx_, fp + ".out.weight", fh, d);
                        out_b = req_tensor_dims(weights_ctx_, fp + ".out.bias", d, 1, 1, 1, true);
                    };
                    bind_ffn(p + ".ff1", ly.ff1_in_w, ly.ff1_in_b, ly.ff1_out_w, ly.ff1_out_b);

                    lm.sa_norm_scale = req_tensor_dims(weights_ctx_, p + ".sa.norm.scale", 1, 1, 1, 1, true);
                    lm.sa_norm_eps   = req_tensor_dims(weights_ctx_, p + ".sa.norm.eps", 1, 1, 1, 1, true);
                    ly.sa_qkp_w  = req_tensor_dims(weights_ctx_, p + ".sa.qkp.weight", d, qkp_out);
                    ly.sa_qkp_b  = req_tensor_dims(weights_ctx_, p + ".sa.qkp.bias", qkp_out, 1, 1, 1, true);
                    ly.sa_rpos_w = req_tensor_dims(weights_ctx_, p + ".sa.rpos.weight", 2 * cfg_.num_freqs, pd, H, 1, true);
                    ly.sa_vg_w   = req_tensor_dims(weights_ctx_, p + ".sa.vg.weight", d, 3 * v_dim);
                    ly.sa_vg_b   = req_tensor_dims(weights_ctx_, p + ".sa.vg.bias", 3 * v_dim, 1, 1, 1, true);
                    ly.sa_wm     = req_tensor_dims(weights_ctx_, p + ".sa.wm", v_dim, 1, 1, 1, true);
                    ly.sa_out_w  = req_tensor_dims(weights_ctx_, p + ".sa.out.weight", v_dim, d);
                    ly.sa_out_b  = req_tensor_dims(weights_ctx_, p + ".sa.out.bias", d, 1, 1, 1, true);

                    ly.has_conv = has_conv;
                    if (has_conv) {
                        ly.conv_in_w  = req_tensor_dims(weights_ctx_, p + ".conv.in.weight", d, 2 * d);
                        ly.conv_in_b  = req_tensor_dims(weights_ctx_, p + ".conv.in.bias", 2 * d, 1, 1, 1, true);
                        ly.conv_dw_w  = req_tensor_dims(weights_ctx_, p + ".conv.dw.weight", k, 1, d, 1, true);
                        ly.conv_wm    = req_tensor_dims(weights_ctx_, p + ".conv.wm", d, 1, 1, 1, true);
                        ly.conv_out_w = req_tensor_dims(weights_ctx_, p + ".conv.out.weight", d, d);
                        ly.conv_out_b = req_tensor_dims(weights_ctx_, p + ".conv.out.bias", d, 1, 1, 1, true);

                        bind_ffn(p + ".ff2", ly.ff2_in_w, ly.ff2_in_b, ly.ff2_out_w, ly.ff2_out_b);
                    }

                    lm.norm_scale  = req_tensor_dims(weights_ctx_, p + ".norm.scale", 1, 1, 1, 1, true);
                    lm.norm_offset = req_tensor_dims(weights_ctx_, p + ".norm.offset", 1, 1, 1, 1, true);
                    lm.norm_b_rms  = req_tensor_dims(weights_ctx_, p + ".norm.b_rms", 1, 1, 1, 1, true);
                    lm.norm_b_frm  = req_tensor_dims(weights_ctx_, p + ".norm.b_frm", 1, 1, 1, 1, true);
                }
            }
            zap_out_norm_scale_t = req_tensor_dims(weights_ctx_, "enc.out_norm.scale", 1, 1, 1, 1, true);
            zap_out_norm_eps_t   = req_tensor_dims(weights_ctx_, "enc.out_norm.eps", 1, 1, 1, 1, true);
        }

        // Validate decoder, joiner, and optional language embedding tensor shapes BEFORE allocation.
        ggml_tensor * dec_emb_t = req_tensor_dims(weights_ctx_, "dec.emb.weight", cfg_.decoder_dim, cfg_.vocab_size);
        ggml_tensor * dec_conv_t = opt_tensor(weights_ctx_, "dec.conv.weight");
        if (cfg_.context_size > 1) {
            if (!dec_conv_t) fail("missing required tensor: dec.conv.weight");
            const int expected_k1 = (cfg_.dec_conv2_k > 1) ? (cfg_.context_size - cfg_.dec_conv2_k + 1) : cfg_.context_size;
            if (expected_k1 <= 0) fail("invalid decoder context_size / dec_conv2_k combination");
            check_tensor_dims(dec_conv_t, "dec.conv.weight", expected_k1, 4, cfg_.decoder_dim);
        }
        ggml_tensor * c2_dw_w_t = nullptr, * c2_dw_b_t = nullptr, * c2_in_w_t = nullptr,
                    * c2_in_b_t = nullptr, * c2_out_w_t = nullptr, * c2_gate_t = nullptr;
        if (cfg_.dec_conv2_k > 1) {
            if (cfg_.context_size <= 1) fail("dec_conv2_k > 1 requires context_size > 1");
            c2_dw_w_t  = req_tensor_dims(weights_ctx_, "dec.c2.dw.weight", cfg_.dec_conv2_k, 1, cfg_.decoder_dim);
            c2_dw_b_t  = req_tensor_dims(weights_ctx_, "dec.c2.dw.bias", cfg_.decoder_dim);
            c2_in_w_t  = req_tensor_dims(weights_ctx_, "dec.c2.in.weight", cfg_.decoder_dim, cfg_.decoder_dim);
            c2_in_b_t  = req_tensor_dims(weights_ctx_, "dec.c2.in.bias", cfg_.decoder_dim);
            c2_out_w_t = req_tensor_dims(weights_ctx_, "dec.c2.out.weight", cfg_.decoder_dim / 2, cfg_.decoder_dim);
            c2_gate_t  = req_tensor_dims(weights_ctx_, "dec.c2.gate", 1);
        }
        ggml_tensor * lstm_w_ih_t = nullptr, * lstm_w_hh_t = nullptr, * lstm_b_ih_t = nullptr,
                    * lstm_b_hh_t = nullptr, * lstm_proj_w_t = nullptr, * lstm_gate_t = nullptr;
        if (cfg_.dec_lstm_hidden > 0) {
            const int H = cfg_.dec_lstm_hidden;
            lstm_w_ih_t   = req_tensor_dims(weights_ctx_, "dec.lstm.w_ih", cfg_.decoder_dim, 4 * H);
            lstm_w_hh_t   = req_tensor_dims(weights_ctx_, "dec.lstm.w_hh", H, 4 * H);
            lstm_b_ih_t   = req_tensor_dims(weights_ctx_, "dec.lstm.b_ih", 4 * H);
            lstm_b_hh_t   = req_tensor_dims(weights_ctx_, "dec.lstm.b_hh", 4 * H);
            lstm_proj_w_t = req_tensor_dims(weights_ctx_, "dec.lstm.proj.weight", H, cfg_.decoder_dim);
            lstm_gate_t   = req_tensor_dims(weights_ctx_, "dec.lstm.gate", 1);
        }
        ggml_tensor * lang_emb_t = opt_tensor(weights_ctx_, "lang_embed.weight");
        if (lang_emb_t) {
            if (lang_emb_t->ne[0] != d0 || lang_emb_t->ne[1] < cfg_.n_langs ||
                lang_emb_t->ne[1] > 1024 || lang_emb_t->ne[2] != 1 || lang_emb_t->ne[3] != 1) {
                fail("lang_embed.weight shape mismatch");
            }
            check_tensor_type(lang_emb_t, "lang_embed.weight", false);
        }
        ggml_tensor * lang_dec_t = opt_tensor(weights_ctx_, "lang_dec.weight");
        if (lang_dec_t) {
            if (lang_dec_t->ne[0] != cfg_.decoder_dim || lang_dec_t->ne[1] < cfg_.n_langs ||
                lang_dec_t->ne[1] > 1024 || lang_dec_t->ne[2] != 1 || lang_dec_t->ne[3] != 1) {
                fail("lang_dec.weight shape mismatch");
            }
            check_tensor_type(lang_dec_t, "lang_dec.weight", false);
        }
        ggml_tensor * join_enc_w_t = req_tensor_dims(weights_ctx_, "join.enc.weight", cfg_.encoder_out_dim, cfg_.joiner_dim);
        ggml_tensor * join_enc_b_t = req_tensor_dims(weights_ctx_, "join.enc.bias", cfg_.joiner_dim);
        ggml_tensor * join_dec_w_t = req_tensor_dims(weights_ctx_, "join.dec.weight", cfg_.decoder_dim, cfg_.joiner_dim);
        ggml_tensor * join_dec_b_t = req_tensor_dims(weights_ctx_, "join.dec.bias", cfg_.joiner_dim);
        ggml_tensor * join_out_w_t = req_tensor_dims(weights_ctx_, "join.out.weight", cfg_.joiner_dim, cfg_.vocab_size);
        ggml_tensor * join_out_b_t = req_tensor_dims(weights_ctx_, "join.out.bias", cfg_.vocab_size);
        ggml_tensor * join_dur_w_t = nullptr, * join_dur_b_t = nullptr;
        if (cfg_.num_durations > 0) {
            join_dur_w_t = req_tensor_dims(weights_ctx_, "join.dur.weight", cfg_.joiner_dim, cfg_.num_durations);
            join_dur_b_t = req_tensor_dims(weights_ctx_, "join.dur.bias", cfg_.num_durations);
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
            // Stream tensor bytes from GGUF file onto backend buffer.
            fh.open(model_path, std::ios::binary);
            if (!fh) {
                fail("cannot reopen GGUF file for tensor upload: " + model_path);
            }
            fh.seekg(0, std::ios::end);
            const std::streamoff file_size_off = fh.tellg();
            if (file_size_off < 0) fail("cannot determine GGUF file size: " + model_path);
            const uint64_t file_size = static_cast<uint64_t>(file_size_off);

            // Validate every tensor offset & size against file bounds before allocating buffers.
            const uint64_t data_off = static_cast<uint64_t>(gguf_get_data_offset(gf));
            for (ggml_tensor * t = ggml_get_first_tensor(weights_ctx_); t; t = ggml_get_next_tensor(weights_ctx_, t)) {
                const char * name = ggml_get_name(t);
                const int64_t tid = gguf_find_tensor(gf, name);
                if (tid < 0) fail(std::string("tensor missing from GGUF table: ") + name);
                const size_t nbytes = ggml_nbytes(t);
                if (gguf_get_tensor_size(gf, tid) != nbytes) {
                    fail(std::string("tensor byte size mismatch for: ") + name);
                }
                const uint64_t toff = static_cast<uint64_t>(gguf_get_tensor_offset(gf, tid));
                if (data_off > file_size || toff > file_size - data_off || nbytes > file_size - data_off - toff) {
                    fail(std::string("tensor payload out of file bounds: ") + name);
                }
            }

            weights_buf_ = ggml_backend_alloc_ctx_tensors_from_buft(weights_ctx_, buft);
            if (!weights_buf_) {
                fail("failed to allocate weight buffer on backend " + backend_name_);
            }
            ggml_backend_buffer_set_usage(weights_buf_, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

            const bool is_host = ggml_backend_buffer_is_host(weights_buf_);
            std::vector<uint8_t> scratch;
            for (ggml_tensor * t = ggml_get_first_tensor(weights_ctx_); t; t = ggml_get_next_tensor(weights_ctx_, t)) {
                const char * name = ggml_get_name(t);
                const int64_t tid = gguf_find_tensor(gf, name);
                const size_t nbytes = ggml_nbytes(t);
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
            auto v = read_tensor_f32(fh, gf, name, t);
            check_finite_vec(v, name);
            return v;
        };
        auto load_scalar_or_dummy = [&](const std::string & name, const ggml_tensor * t, float def = 1.0f) -> float {
            if (metadata_only_) {
                if (ggml_nelements(t) <= 0) fail("empty scalar tensor: " + name);
                return def;
            }
            const float v = read_scalar_f32(fh, gf, name, t);
            if (!std::isfinite(v)) fail("non-finite scalar tensor: " + name);
            return v;
        };
        auto account_dj = [&](const ggml_tensor * t) {
            host_dj_bytes_ = fitutil::sat_add(host_dj_bytes_, fitutil::sat_mul((uint64_t) ggml_nelements(t), sizeof(float)));
        };

        if (cfg_.arch == Arch::Zipformer) {
            sub_.norm_scale = std::exp(load_scalar_or_dummy("enc_emb.norm.log_scale", zip_sub_norm_ls, 0.0f));
            for (int s = 0; s < cfg_.n_stacks; ++s) {
                auto & st = zip_stacks_[(size_t) s];
                if (cfg_.downsampling_factor[(size_t) s] > 1) {
                    const std::string ds_name = "enc.s" + std::to_string(s) + ".ds.bias";
                    st.ds_weights_host = softmax_vec(load_f32_or_dummy(ds_name, st.ds_bias));
                }
                const int nl = cfg_.num_encoder_layers[(size_t) s];
                for (int l = 0; l < nl; ++l) {
                    auto & ly = st.layers[(size_t) l];
                    const std::string p = "enc.s" + std::to_string(s) + ".l" + std::to_string(l);
                    ly.c1.dw_s_host = load_f32_or_dummy(p + ".c1.dw_s", ly.c1.dw_s);
                    account_dj(ly.c1.dw_s);
                    ly.c2.dw_s_host = load_f32_or_dummy(p + ".c2.dw_s", ly.c2.dw_s);
                    account_dj(ly.c2.dw_s);
                    ly.norm_scale = std::exp(load_scalar_or_dummy(
                        p + ".norm.log_scale", zip_layer_norm_ls[(size_t) s][(size_t) l], 0.0f));
                }
            }
            zip_out_ds_weights_ = softmax_vec(load_f32_or_dummy("enc.out_ds.bias", zip_out_ds));
        } else {
            for (int s = 0; s < cfg_.n_stacks; ++s) {
                auto & st = zap_stacks_[(size_t) s];
                const auto & sm = zap_meta_t[(size_t) s];
                const std::string sp = "enc.s" + std::to_string(s);
                st.residual_scales = load_f32_or_dummy(sp + ".res_scales", sm.res_scales);
                st.input_scale = load_scalar_or_dummy(sp + ".in_scale", sm.in_scale, 1.0f);
                const int nl = cfg_.num_encoder_layers[(size_t) s];
                for (int l = 0; l < nl; ++l) {
                    auto & ly = st.layers[(size_t) l];
                    const auto & lm = sm.layers[(size_t) l];
                    const std::string p = sp + ".l" + std::to_string(l);
                    ly.sa_norm_scale       = load_scalar_or_dummy(p + ".sa.norm.scale", lm.sa_norm_scale, 1.0f);
                    ly.sa_norm_eps         = load_scalar_or_dummy(p + ".sa.norm.eps", lm.sa_norm_eps, 0.1f);
                    ly.norm_scale          = load_scalar_or_dummy(p + ".norm.scale", lm.norm_scale, 0.5f);
                    ly.norm_offset         = load_scalar_or_dummy(p + ".norm.offset", lm.norm_offset, 0.0f);
                    ly.norm_ballast_rms    = load_scalar_or_dummy(p + ".norm.b_rms", lm.norm_b_rms, 0.1f);
                    ly.norm_ballast_frames = load_scalar_or_dummy(p + ".norm.b_frm", lm.norm_b_frm, 0.05f);
                }
            }
            zap_out_norm_scale_ = load_scalar_or_dummy("enc.out_norm.scale", zap_out_norm_scale_t, 1.0f);
            zap_out_norm_eps_   = load_scalar_or_dummy("enc.out_norm.eps", zap_out_norm_eps_t, 0.1f);
        }

        // Load or measure host-side F32 decoder, joiner, and language embedding weights.
        auto load_dj = [&](const std::string & name, const ggml_tensor * t) -> std::vector<float> {
            account_dj(t);
            if (metadata_only_) return {};
            auto v = read_tensor_f32(fh, gf, name, t);
            check_finite_vec(v, name);
            return v;
        };
        dj_.emb = load_dj("dec.emb.weight", dec_emb_t);
        if (dec_conv_t) {
            dj_.conv_k1 = (int) dec_conv_t->ne[0];
            dj_.conv_w = load_dj("dec.conv.weight", dec_conv_t);
        }
        if (cfg_.dec_conv2_k > 1) {
            dj_.conv2_k  = cfg_.dec_conv2_k;
            dj_.c2_dw_w  = load_dj("dec.c2.dw.weight", c2_dw_w_t);
            dj_.c2_dw_b  = load_dj("dec.c2.dw.bias",   c2_dw_b_t);
            dj_.c2_in_w  = load_dj("dec.c2.in.weight", c2_in_w_t);
            dj_.c2_in_b  = load_dj("dec.c2.in.bias",   c2_in_b_t);
            dj_.c2_out_w = load_dj("dec.c2.out.weight",c2_out_w_t);
            dj_.c2_gate  = load_scalar_or_dummy("dec.c2.gate", c2_gate_t, 0.0f);
        }
        if (cfg_.dec_lstm_hidden > 0) {
            dj_.lstm_hidden = cfg_.dec_lstm_hidden;
            dj_.lstm_w_ih   = load_dj("dec.lstm.w_ih",        lstm_w_ih_t);
            dj_.lstm_w_hh   = load_dj("dec.lstm.w_hh",        lstm_w_hh_t);
            dj_.lstm_b_ih   = load_dj("dec.lstm.b_ih",        lstm_b_ih_t);
            dj_.lstm_b_hh   = load_dj("dec.lstm.b_hh",        lstm_b_hh_t);
            dj_.lstm_proj_w = load_dj("dec.lstm.proj.weight", lstm_proj_w_t);
            dj_.lstm_gate   = load_scalar_or_dummy("dec.lstm.gate", lstm_gate_t, 0.0f);
        }
        if (lang_emb_t) {
            dj_.lang_embed_dim  = (int) lang_emb_t->ne[0];
            dj_.lang_embed_rows = (int) lang_emb_t->ne[1];
            account_dj(lang_emb_t);
            dj_.lang_embed = load_f32_or_dummy("lang_embed.weight", lang_emb_t);
        }
        if (lang_dec_t) {
            dj_.lang_dec_rows = (int) lang_dec_t->ne[1];
            dj_.lang_dec = load_dj("lang_dec.weight", lang_dec_t);
        }

        dj_.join_enc_w = load_dj("join.enc.weight", join_enc_w_t);
        dj_.join_enc_b = load_dj("join.enc.bias",   join_enc_b_t);
        dj_.join_dec_w = load_dj("join.dec.weight", join_dec_w_t);
        dj_.join_dec_b = load_dj("join.dec.bias",   join_dec_b_t);
        dj_.join_out_w = load_dj("join.out.weight", join_out_w_t);
        dj_.join_out_b = load_dj("join.out.bias",   join_out_b_t);
        if (cfg_.num_durations > 0) {
            dj_.join_dur_w = load_dj("join.dur.weight", join_dur_w_t);
            dj_.join_dur_b = load_dj("join.dur.bias",   join_dur_b_t);
        }

        LoadedFileStat stat_after;
        const bool ok_after = capture_file_stat(model_path, stat_after);
        if (ok_before && ok_after && same_file_stat(stat_before, stat_after)) {
            source_stat_ = stat_after;
        } else {
            source_stat_ = ok_after ? stat_after : stat_before;
            source_stat_.changed = true;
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
