#if !__has_feature(objc_arc)
#error "tinyasr_coreml.mm must be compiled with -fobjc-arc"
#endif

#include "tinyasr/tinyasr_coreml.h"
#include "tinyasr/tinyasr_coreml_mil.h"

#if defined(QVAC_COREML_NS)
#include "qvac_coreml/options.h"
#endif

#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>

#include <errno.h>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/sysctl.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace parakeet::tinyasr::detail {
namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

inline uint16_t encode_f16(float value) {
    return tinyasr_f32_to_f16(value, /*reject_nan=*/false);
}

inline float decode_f16(uint16_t h) noexcept {
    return tinyasr_f16_to_f32(h);
}

std::string ns_exception_msg(NSException * ex) {
    if (!ex) return "Objective-C exception";
    const char * nm = ex.name.UTF8String;
    const char * rs = ex.reason.UTF8String;
    return std::string(nm ? nm : "NSException") + ": " + std::string(rs ? rs : "unknown");
}

std::string macos_build_version() {
    char buf[64] = {};
    size_t len = sizeof(buf) - 1;
    if (::sysctlbyname("kern.osversion", buf, &len, nullptr, 0) == 0 && len > 0) {
        return std::string(buf);
    }
    return "unknown";
}

MLComputeUnits to_ml_compute_units(CoremlUnits u, const char ** label_out) {
    switch (u) {
        case CoremlUnits::all:
            if (label_out) *label_out = "CoreML-ALL";
            return MLComputeUnitsAll;
        case CoremlUnits::cpu_and_gpu:
            if (label_out) *label_out = "CoreML-GPU";
            return MLComputeUnitsCPUAndGPU;
        case CoremlUnits::cpu_only:
            if (label_out) *label_out = "CoreML-CPU";
            return MLComputeUnitsCPUOnly;
        case CoremlUnits::cpu_and_ane:
        default:
            if (label_out) *label_out = "CoreML-ANE";
            return MLComputeUnitsCPUAndNeuralEngine;
    }
}

CoremlUnits env_compute_units() {
    const char * env = std::getenv("PARAKEET_COREML_COMPUTE_UNITS");
    if (env && *env) {
#if defined(QVAC_COREML_NS)
        if (auto parsed = QVAC_COREML_NS::parse_compute_units(env)) {
            switch (*parsed) {
                case QVAC_COREML_NS::ComputeUnits::all:         return CoremlUnits::all;
                case QVAC_COREML_NS::ComputeUnits::cpu_and_gpu: return CoremlUnits::cpu_and_gpu;
                case QVAC_COREML_NS::ComputeUnits::cpu_only:    return CoremlUnits::cpu_only;
                case QVAC_COREML_NS::ComputeUnits::cpu_and_ane: return CoremlUnits::cpu_and_ane;
            }
        }
#else
        std::string s(env);
        std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        if (s == "all") return CoremlUnits::all;
        if (s == "cpu_and_gpu") return CoremlUnits::cpu_and_gpu;
        if (s == "cpu_only") return CoremlUnits::cpu_only;
#endif
    }
    return CoremlUnits::cpu_and_ane;
}

MLMultiArray * make_fp16_array(const std::vector<int64_t> & shape, bool zero, std::string & err_out) {
    @try {
        NSMutableArray<NSNumber *> * ns_shape = [NSMutableArray arrayWithCapacity:shape.size()];
        for (int64_t d : shape) {
            [ns_shape addObject:@(d)];
        }
        NSError * err = nil;
        MLMultiArray * arr = [[MLMultiArray alloc] initWithShape:ns_shape
                                                        dataType:MLMultiArrayDataTypeFloat16
                                                           error:&err];
        if (!arr) {
            const char * msg = err ? err.localizedDescription.UTF8String : "unknown error";
            err_out = std::string("MLMultiArray allocation failed: ") + (msg ? msg : "");
            return nil;
        }
        if (zero && arr.count > 0) {
            [arr getMutableBytesWithHandler:^(void * mutableBytes, NSInteger size, NSArray<NSNumber *> * /*strides*/) {
                if (mutableBytes && size > 0) {
                    std::memset(mutableBytes, 0, static_cast<size_t>(size));
                }
            }];
        }
        return arr;
    } @catch (NSException * ex) {
        err_out = "MLMultiArray allocation exception: " + ns_exception_msg(ex);
        return nil;
    }
}

bool valid_compiled_bundle(const std::filesystem::path & p) {
    std::error_code ec;
    return std::filesystem::is_directory(p, ec) &&
           std::filesystem::is_regular_file(p / "coremldata.bin", ec) &&
           std::filesystem::is_regular_file(p / "model.mil", ec) &&
           std::filesystem::is_regular_file(p / "weights" / "weight.bin", ec);
}

void fsync_path(const std::filesystem::path & p, bool is_dir) {
    const int flags = is_dir ? (O_RDONLY | O_DIRECTORY) : O_RDONLY;
    const int fd = ::open(p.c_str(), flags);
    if (fd >= 0) {
        ::fsync(fd);
        ::close(fd);
    }
}

void fsync_tree(const std::filesystem::path & root) {
    namespace fs = std::filesystem;
    std::error_code ec;
    for (auto it = fs::recursive_directory_iterator(root, ec); !ec && it != fs::recursive_directory_iterator(); ++it) {
        if (it->is_regular_file(ec)) {
            fsync_path(it->path(), false);
        } else if (it->is_directory(ec)) {
            fsync_path(it->path(), true);
        }
    }
    fsync_path(root, true);
}

std::string random_hex8() {
    static std::mutex mu;
    static std::mt19937_64 rng(std::random_device{}());
    uint32_t v = 0;
    {
        std::lock_guard<std::mutex> lk(mu);
        v = static_cast<uint32_t>(rng());
    }
    char buf[16];
    std::snprintf(buf, sizeof(buf), "%08x", v);
    return std::string(buf);
}

// Atomic, cross-process-safe first-writer-wins bundle publication:
//   1) Stage into a temporary sibling in `dst.parent_path()` (handles EXDEV cleanly).
//   2) fsync every file and directory inside staging.
//   3) Atomic rename(staging, dst) WITHOUT deleting an existing valid dst.
//   4) On EEXIST/ENOTEMPTY, keep the existing valid bundle and discard staging.
bool publish_bundle_atomic(const std::filesystem::path & src,
                           const std::filesystem::path & dst,
                           const std::string & tag,
                           std::string * err_out) {
    namespace fs = std::filesystem;
    const fs::path cache_root = dst.parent_path();
    const fs::path staging = cache_root / (".qvac-coreml-tinyasr-stage-" + tag + ".mlmodelc");
    struct StagingGuard {
        fs::path p;
        ~StagingGuard() {
            if (!p.empty()) {
                std::error_code e;
                fs::remove_all(p, e);
            }
        }
    } stage_guard{ staging };

    // Step 1: Move or copy `src` into sibling `staging` on the target volume.
    if (::rename(src.c_str(), staging.c_str()) != 0) {
        bool copied = false;
        std::string copy_err;
        @autoreleasepool {
            @try {
                NSFileManager * fm = NSFileManager.defaultManager;
                NSError * err = nil;
                NSString * s = @(src.c_str());
                NSString * d = @(staging.c_str());
                [fm removeItemAtPath:d error:nil];
                if ([fm copyItemAtPath:s toPath:d error:&err]) {
                    copied = true;
                } else {
                    copy_err = err ? std::string(err.localizedDescription.UTF8String ?: "") : "copy failed";
                }
            } @catch (NSException * ex) {
                copy_err = ns_exception_msg(ex);
            }
        }
        if (!copied) {
            if (err_out) *err_out = copy_err;
            return false;
        }
        std::error_code ec;
        fs::remove_all(src, ec);
    }

    // Step 2: Verify completeness and fsync staging tree before exposing.
    if (!valid_compiled_bundle(staging)) {
        if (err_out) *err_out = "compiled Core ML bundle failed completeness check";
        return false;
    }
    fsync_tree(staging);

    // Step 3: Atomic first-writer-wins rename.
    if (::rename(staging.c_str(), dst.c_str()) == 0) {
        stage_guard.p.clear();
        fsync_path(cache_root, true);
        return true;
    }

    const int err_no = errno;
    if ((err_no == EEXIST || err_no == ENOTEMPTY) && valid_compiled_bundle(dst)) {
        // Another process published a valid bundle concurrently — keep theirs!
        return true;
    }
    if (err_out) {
        *err_out = std::string("atomic publish rename failed: ") + std::strerror(err_no);
    }
    return false;
}

bool check_array_shape(MLMultiArray * arr, const std::vector<int64_t> & expected) {
    if (!arr || arr.shape.count != expected.size()) return false;
    for (size_t i = 0; i < expected.size(); ++i) {
        if (arr.shape[i].longLongValue != expected[i]) return false;
    }
    return true;
}

// Read all elements of a 1D-channel [1, C, 1, 1] MLMultiArray into a host F32 vector
// using the non-deprecated `getBytesWithHandler:` API.
bool read_channel_vec_f32(MLMultiArray * arr, int C, std::vector<float> & out, std::string & err_out) {
    if (!check_array_shape(arr, { 1, C, 1, 1 })) {
        err_out = "unexpected Core ML cache vector shape";
        return false;
    }
    const int64_t stride_c = arr.strides[1].longLongValue;
    out.resize(static_cast<size_t>(C));
    __block bool ok = true;
    @try {
        [arr getBytesWithHandler:^(const void * bytes, NSInteger size) {
            if (!bytes || size <= 0) { ok = false; return; }
            if (arr.dataType == MLMultiArrayDataTypeFloat16) {
                const int64_t max_idx = size / static_cast<NSInteger>(sizeof(uint16_t));
                const auto * src = static_cast<const uint16_t *>(bytes);
                for (int c = 0; c < C; ++c) {
                    const int64_t idx = static_cast<int64_t>(c) * stride_c;
                    if (idx < 0 || idx >= max_idx) { ok = false; return; }
                    out[static_cast<size_t>(c)] = decode_f16(src[idx]);
                }
            } else if (arr.dataType == MLMultiArrayDataTypeFloat32) {
                const int64_t max_idx = size / static_cast<NSInteger>(sizeof(float));
                const auto * src = static_cast<const float *>(bytes);
                for (int c = 0; c < C; ++c) {
                    const int64_t idx = static_cast<int64_t>(c) * stride_c;
                    if (idx < 0 || idx >= max_idx) { ok = false; return; }
                    out[static_cast<size_t>(c)] = src[idx];
                }
            } else {
                ok = false;
            }
        }];
    } @catch (NSException * ex) {
        err_out = "Core ML buffer read exception: " + ns_exception_msg(ex);
        return false;
    }
    if (!ok) {
        err_out = "Core ML buffer read failed or out-of-bounds";
        return false;
    }
    for (float v : out) {
        if (!std::isfinite(v)) {
            err_out = "non-finite value in Core ML recurrent output";
            return false;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// Per-stream Core ML state (zero-copy MLMultiArray KV/conv ping-pong +
// FP64 host master statistics for Zapformer weighted-mean & sequence-norm)
// ---------------------------------------------------------------------------
struct CoremlStreamStateImpl final : public TinyAsrCoremlState {
    Arch arch = Arch::Zipformer;
    int processed_50hz = 0;
    int chunk_fbank = 0;
    int chunk_50hz = 0;
    int n_mels = 80;
    int n_stacks = 0;
    int d0 = 0;
    int cn_pad = 3;

    MLMultiArray * fbank_arr = nil;
    MLMultiArray * lang_emb_arr = nil;
    MLMultiArray * cn_cache = nil;

    struct StackState {
        int ds = 1;
        int nl = 0;
        int T_s = 0;
        int left_s = 0;
        int k_len = 0;
        int kv_c = 0;
        int conv_c = 0;
        int conv_pad = 0;
        int wm_c = 0;
        bool has_conv = false;

        NSString * k_attn_mask = nil;
        NSString * k_valid_mask = nil;
        NSString * k_kv_in = nil;
        NSString * k_kv_out = nil;
        NSString * k_conv_in = nil;
        NSString * k_conv_out = nil;
        // Zapformer only (v2 schema: delta-form beta + host FP64 master sums):
        NSString * k_wm_beta = nil;
        NSString * k_wm_in = nil;
        NSString * k_wm_chunk_out = nil;
        NSString * k_norm_beta = nil;
        NSString * k_norm_msq_in = nil;
        NSString * k_norm_chunk_msq_out = nil;

        MLMultiArray * attn_mask = nil;
        MLMultiArray * valid_mask = nil;
        MLMultiArray * kv_cache = nil;
        MLMultiArray * conv_cache = nil;
        // Zapformer only:
        MLMultiArray * wm_beta = nil;
        MLMultiArray * wm_mean = nil;
        MLMultiArray * norm_beta = nil;
        MLMultiArray * norm_msq = nil;

        // FP64 master accumulators (zero FP16 stall/drift even over multi-hour streams)
        std::vector<double> wm_sum;     // [wm_c]
        int64_t wm_frames = 0;
        std::vector<double> norm_stats; // [nl] cumulative sum of mean(x^2) + ballast
        std::vector<double> norm_len;   // [nl] cumulative frame count + ballast_frames
        std::vector<double> init_norm_stats;
        std::vector<double> init_norm_len;
    };

    std::vector<StackState> stacks;

    explicit CoremlStreamStateImpl(const TinyAsrModel & model) {
        const auto & cfg = model.config();
        arch = cfg.arch;
        chunk_50hz = cfg.chunk_frames;
        chunk_fbank = (arch == Arch::Zipformer) ? (2 * chunk_50hz + 13) : (2 * chunk_50hz + 7);
        cn_pad = (arch == Arch::Zipformer) ? 3 : 6;
        n_mels = cfg.n_mels;
        n_stacks = cfg.n_stacks;
        d0 = (arch == Arch::Zipformer) ? cfg.encoder_dim[0] : static_cast<int>(model.subsampling().out_w->ne[1]);

        std::string pool_err;
        @autoreleasepool {
            fbank_arr = make_fp16_array({ 1, 1, chunk_fbank, n_mels }, true, pool_err);
            if (!pool_err.empty()) goto done_init;
            lang_emb_arr = make_fp16_array({ 1, d0, 1, 1 }, true, pool_err);
            if (!pool_err.empty()) goto done_init;
            stacks.resize(static_cast<size_t>(n_stacks));
            for (int s = 0; s < n_stacks; ++s) {
                auto & ss = stacks[static_cast<size_t>(s)];
                const int d = cfg.encoder_dim[static_cast<size_t>(s)];
                const int H = cfg.num_heads[static_cast<size_t>(s)];
                const int qd = cfg.query_head_dim[static_cast<size_t>(s)];
                const int vd = cfg.value_head_dim[static_cast<size_t>(s)];
                const int kernel = cfg.cnn_module_kernel[static_cast<size_t>(s)];
                ss.ds = cfg.downsampling_factor[static_cast<size_t>(s)];
                ss.nl = cfg.num_encoder_layers[static_cast<size_t>(s)];
                ss.T_s = chunk_50hz / ss.ds;
                ss.left_s = cfg.left_context_frames / ss.ds;
                ss.k_len = ss.left_s + ss.T_s;
                ss.has_conv = (arch == Arch::Zipformer) || (kernel > 0);
                if (arch == Arch::Zipformer) {
                    const int na_dim = (3 * d) / 4;
                    ss.kv_c = ss.nl * (H * qd + na_dim + 2 * H * vd);
                    ss.conv_c = ss.nl * 2 * d;
                    ss.conv_pad = kernel / 2;
                } else {
                    ss.kv_c = ss.nl * (H * qd + H * vd);
                    ss.wm_c = ss.nl * (H * vd + (ss.has_conv ? d : 0));
                    ss.conv_c = ss.has_conv ? (ss.nl * d) : 0;
                    ss.conv_pad = ss.has_conv ? (kernel - 1) : 0;
                }

                std::string sp = "s" + std::to_string(s) + "_";
                ss.k_attn_mask  = @((sp + "attn_mask").c_str());
                ss.k_valid_mask = @((sp + "valid_mask").c_str());
                ss.k_kv_in      = @((sp + "kv_cache").c_str());
                ss.k_kv_out     = @((sp + "kv_cache_out").c_str());
                ss.k_conv_in    = @((sp + "conv_cache").c_str());
                ss.k_conv_out   = @((sp + "conv_cache_out").c_str());

                ss.attn_mask  = make_fp16_array({ 1, 1, 1, ss.k_len }, true, pool_err);
                if (!pool_err.empty()) goto done_init;
                ss.valid_mask = make_fp16_array({ 1, 1, 1, ss.T_s }, true, pool_err);
                if (!pool_err.empty()) goto done_init;

                if (arch == Arch::Zapformer) {
                    ss.k_wm_beta            = @((sp + "wm_beta").c_str());
                    ss.k_wm_in              = @((sp + "wm_mean").c_str());
                    ss.k_wm_chunk_out       = @((sp + "wm_chunk_mean_out").c_str());
                    ss.k_norm_beta          = @((sp + "norm_beta").c_str());
                    ss.k_norm_msq_in        = @((sp + "norm_msq").c_str());
                    ss.k_norm_chunk_msq_out = @((sp + "norm_chunk_msq_out").c_str());

                    ss.wm_beta   = make_fp16_array({ 1, 1, 1, ss.T_s }, true, pool_err);
                    if (!pool_err.empty()) goto done_init;
                    ss.wm_mean   = make_fp16_array({ 1, ss.wm_c, 1, 1 }, true, pool_err);
                    if (!pool_err.empty()) goto done_init;
                    ss.norm_beta = make_fp16_array({ 1, ss.nl, 1, ss.T_s }, true, pool_err);
                    if (!pool_err.empty()) goto done_init;
                    ss.norm_msq  = make_fp16_array({ 1, ss.nl, 1, 1 }, true, pool_err);
                    if (!pool_err.empty()) goto done_init;

                    ss.init_norm_len.resize(static_cast<size_t>(ss.nl));
                    ss.init_norm_stats.resize(static_cast<size_t>(ss.nl));
                    const auto & st = model.zap_stacks()[static_cast<size_t>(s)];
                    for (int l = 0; l < ss.nl; ++l) {
                        const auto & ly = st.layers[static_cast<size_t>(l)];
                        const double bf = 100.0 * std::fabs(static_cast<double>(ly.norm_ballast_frames));
                        ss.init_norm_len[static_cast<size_t>(l)] = bf;
                        ss.init_norm_stats[static_cast<size_t>(l)] =
                            bf * static_cast<double>(ly.norm_ballast_rms) * static_cast<double>(ly.norm_ballast_rms);
                    }
                }
            }
        done_init:;
        }
        if (!pool_err.empty()) {
            throw std::runtime_error(pool_err);
        }
        reset(model);
    }

    void reset(const TinyAsrModel & model) override {
        (void) model;
        processed_50hz = 0;
        std::string pool_err;
        @autoreleasepool {
            cn_cache = make_fp16_array({ 1, 128, cn_pad, 19 }, /*zero=*/true, pool_err);
            if (!pool_err.empty()) goto done_reset;
            for (int s = 0; s < n_stacks; ++s) {
                auto & ss = stacks[static_cast<size_t>(s)];
                ss.kv_cache = make_fp16_array({ 1, ss.kv_c, 1, ss.left_s }, true, pool_err);
                if (!pool_err.empty()) goto done_reset;
                if (ss.has_conv) {
                    ss.conv_cache = make_fp16_array({ 1, ss.conv_c, 1, ss.conv_pad }, true, pool_err);
                    if (!pool_err.empty()) goto done_reset;
                }
                if (arch == Arch::Zapformer) {
                    ss.wm_sum.assign(static_cast<size_t>(ss.wm_c), 0.0);
                    ss.wm_frames = 0;
                    ss.norm_stats = ss.init_norm_stats;
                    ss.norm_len = ss.init_norm_len;
                }
            }
        done_reset:;
        }
        if (!pool_err.empty()) {
            throw std::runtime_error(pool_err);
        }
    }
};

// ---------------------------------------------------------------------------
// Core ML Encoder Implementation
// ---------------------------------------------------------------------------
class TinyAsrCoremlEncoderImpl final : public TinyAsrCoremlEncoder {
public:
    TinyAsrCoremlEncoderImpl(MLModel * ml_model, MLComputeUnits units, const char * label,
                             std::string compiled_path, double compile_ms, double load_ms, bool cache_hit)
        : ml_model_(ml_model),
          units_(units),
          label_(label),
          compiled_path_(std::move(compiled_path)),
          compile_ms_(compile_ms),
          load_ms_(load_ms),
          cache_hit_(cache_hit) {}

    std::unique_ptr<TinyAsrCoremlState> create_state(const TinyAsrModel & model) const override {
        return std::make_unique<CoremlStreamStateImpl>(model);
    }

    std::vector<float> encode_chunk(const TinyAsrModel & model,
                                    const float * fbank_chunk,
                                    int chunk_fbank_frames,
                                    int valid_50hz_frames,
                                    int lang_id,
                                    TinyAsrCoremlState & state_base,
                                    int & out_frames) const override {
        out_frames = 0;
        if (!fbank_chunk || valid_50hz_frames <= 0) return {};

        auto & st = static_cast<CoremlStreamStateImpl &>(state_base);
        const auto & cfg = model.config();
        const int need_fbank = st.chunk_fbank;
        const int n_mels = st.n_mels;
        const int copy_frames = std::min(chunk_fbank_frames, need_fbank);
        const int eff_valid_50hz = std::min(valid_50hz_frames, st.chunk_50hz);
        const int enc_dim = cfg.encoder_out_dim;

        std::vector<float> result;
        int valid_out = 0;
        std::string pool_err;

        @autoreleasepool {
            @try {
                // 1) Fill fbank [1, 1, need_fbank, n_mels] FP16 (zero-pad tail if partial)
                const size_t copy_elems = static_cast<size_t>(copy_frames) * static_cast<size_t>(n_mels);
                const size_t total_elems = static_cast<size_t>(need_fbank) * static_cast<size_t>(n_mels);
                [st.fbank_arr getMutableBytesWithHandler:^(void * mutableBytes, NSInteger size, NSArray<NSNumber *> * /*strides*/) {
                    if (!mutableBytes || size < static_cast<NSInteger>(total_elems * sizeof(uint16_t))) return;
                    auto * fb_dst = static_cast<uint16_t *>(mutableBytes);
                    for (size_t i = 0; i < copy_elems; ++i) {
                        fb_dst[i] = encode_f16(fbank_chunk[i]);
                    }
                    if (copy_elems < total_elems) {
                        std::memset(fb_dst + copy_elems, 0, (total_elems - copy_elems) * sizeof(uint16_t));
                    }
                }];

                // 2) Fill lang_emb [1, d0, 1, 1] FP16
                const auto & dj = model.dj();
                [st.lang_emb_arr getMutableBytesWithHandler:^(void * mutableBytes, NSInteger size, NSArray<NSNumber *> * /*strides*/) {
                    if (!mutableBytes || size < static_cast<NSInteger>(static_cast<size_t>(st.d0) * sizeof(uint16_t))) return;
                    auto * le_dst = static_cast<uint16_t *>(mutableBytes);
                    if (!dj.lang_embed.empty() && lang_id >= 0 && lang_id < dj.lang_embed_rows && dj.lang_embed_dim == st.d0) {
                        const float * row = dj.lang_embed.data() + static_cast<size_t>(lang_id) * static_cast<size_t>(st.d0);
                        for (int i = 0; i < st.d0; ++i) le_dst[i] = encode_f16(row[i]);
                    } else {
                        std::memset(le_dst, 0, static_cast<size_t>(st.d0) * sizeof(uint16_t));
                    }
                }];

                // 3) Build feature dictionary and per-stack masks / delta-form weights
                NSMutableDictionary<NSString *, id> * dict = [NSMutableDictionary dictionaryWithCapacity:48];
                dict[@"fbank"]    = st.fbank_arr;
                dict[@"lang_emb"] = st.lang_emb_arr;
                dict[@"cn_cache"] = st.cn_cache;

                const uint16_t f16_zero = encode_f16(0.0f);
                const uint16_t f16_one  = encode_f16(1.0f);
                const uint16_t f16_mask = encode_f16(-1000.0f);

                for (int s = 0; s < st.n_stacks; ++s) {
                    auto & ss = st.stacks[static_cast<size_t>(s)];
                    const int valid_left = std::min(st.processed_50hz / ss.ds, ss.left_s);
                    const int valid_cur  = std::min(ss.T_s, (eff_valid_50hz + ss.ds - 1) / ss.ds);

                    [ss.attn_mask getMutableBytesWithHandler:^(void * mutableBytes, NSInteger size, NSArray<NSNumber *> * /*strides*/) {
                        if (!mutableBytes || size < static_cast<NSInteger>(static_cast<size_t>(ss.k_len) * sizeof(uint16_t))) return;
                        auto * am = static_cast<uint16_t *>(mutableBytes);
                        for (int i = 0; i < ss.k_len; ++i) am[i] = f16_zero;
                        for (int i = 0; i < ss.left_s - valid_left; ++i) am[i] = f16_mask;
                        for (int i = valid_cur; i < ss.T_s; ++i) am[ss.left_s + i] = f16_mask;
                    }];

                    if (ss.has_conv) {
                        [ss.valid_mask getMutableBytesWithHandler:^(void * mutableBytes, NSInteger size, NSArray<NSNumber *> * /*strides*/) {
                            if (!mutableBytes || size < static_cast<NSInteger>(static_cast<size_t>(ss.T_s) * sizeof(uint16_t))) return;
                            auto * vm = static_cast<uint16_t *>(mutableBytes);
                            for (int i = 0; i < ss.T_s; ++i) vm[i] = (i < valid_cur) ? f16_one : f16_zero;
                        }];
                    }

                    dict[ss.k_attn_mask] = ss.attn_mask;
                    dict[ss.k_kv_in]     = ss.kv_cache;
                    if (ss.has_conv) {
                        dict[ss.k_valid_mask] = ss.valid_mask;
                        dict[ss.k_conv_in]    = ss.conv_cache;
                    }

                    if (st.arch == Arch::Zapformer) {
                        // Feed FP16 prev_mean & prev_msq_s rounded from exact FP64 host masters.
                        [ss.wm_beta getMutableBytesWithHandler:^(void * mutableBytes, NSInteger size, NSArray<NSNumber *> * /*strides*/) {
                            if (!mutableBytes || size < static_cast<NSInteger>(static_cast<size_t>(ss.T_s) * sizeof(uint16_t))) return;
                            auto * wb = static_cast<uint16_t *>(mutableBytes);
                            for (int t = 0; t < ss.T_s; ++t) {
                                wb[t] = encode_f16(static_cast<float>(1.0 / static_cast<double>(ss.wm_frames + t + 1)));
                            }
                        }];
                        [ss.wm_mean getMutableBytesWithHandler:^(void * mutableBytes, NSInteger size, NSArray<NSNumber *> * /*strides*/) {
                            if (!mutableBytes || size < static_cast<NSInteger>(static_cast<size_t>(ss.wm_c) * sizeof(uint16_t))) return;
                            auto * wm = static_cast<uint16_t *>(mutableBytes);
                            const double inv_n = (ss.wm_frames > 0) ? (1.0 / static_cast<double>(ss.wm_frames)) : 0.0;
                            for (int c = 0; c < ss.wm_c; ++c) {
                                wm[c] = encode_f16(static_cast<float>(ss.wm_sum[static_cast<size_t>(c)] * inv_n));
                            }
                        }];
                        [ss.norm_beta getMutableBytesWithHandler:^(void * mutableBytes, NSInteger size, NSArray<NSNumber *> * /*strides*/) {
                            if (!mutableBytes || size < static_cast<NSInteger>(static_cast<size_t>(ss.nl * ss.T_s) * sizeof(uint16_t))) return;
                            auto * nb = static_cast<uint16_t *>(mutableBytes);
                            for (int l = 0; l < ss.nl; ++l) {
                                const double nlen = ss.norm_len[static_cast<size_t>(l)];
                                for (int t = 0; t < ss.T_s; ++t) {
                                    nb[l * ss.T_s + t] = encode_f16(static_cast<float>(1.0 / (nlen + static_cast<double>(t + 1))));
                                }
                            }
                        }];
                        [ss.norm_msq getMutableBytesWithHandler:^(void * mutableBytes, NSInteger size, NSArray<NSNumber *> * /*strides*/) {
                            if (!mutableBytes || size < static_cast<NSInteger>(static_cast<size_t>(ss.nl) * sizeof(uint16_t))) return;
                            auto * nm = static_cast<uint16_t *>(mutableBytes);
                            for (int l = 0; l < ss.nl; ++l) {
                                const double nlen = ss.norm_len[static_cast<size_t>(l)];
                                // Scaled by 1/16 matching `xs = src * 0.25` in the MIL graph.
                                const double msq_s = (nlen > 0.0) ? (ss.norm_stats[static_cast<size_t>(l)] / (nlen * 16.0)) : 0.0;
                                nm[l] = encode_f16(static_cast<float>(msq_s));
                            }
                        }];
                        dict[ss.k_wm_beta]     = ss.wm_beta;
                        dict[ss.k_wm_in]       = ss.wm_mean;
                        dict[ss.k_norm_beta]   = ss.norm_beta;
                        dict[ss.k_norm_msq_in] = ss.norm_msq;
                    }
                }

                NSError * err = nil;
                MLDictionaryFeatureProvider * provider =
                    [[MLDictionaryFeatureProvider alloc] initWithDictionary:dict error:&err];
                if (!provider) {
                    pool_err = std::string("Core ML feature provider failed: ") +
                               (err && err.localizedDescription.UTF8String ? err.localizedDescription.UTF8String : "unknown");
                    goto done_predict;
                }

                id<MLFeatureProvider> out = [ml_model_ predictionFromFeatures:provider error:&err];
                if (!out) {
                    pool_err = std::string("Core ML prediction failed: ") +
                               (err && err.localizedDescription.UTF8String ? err.localizedDescription.UTF8String : "unknown");
                    goto done_predict;
                }

                // 4) Validate ALL outputs into local buffers BEFORE mutating any stream state.
                MLMultiArray * next_cn = [out featureValueForName:@"cn_cache_out"].multiArrayValue;
                if (!check_array_shape(next_cn, { 1, 128, st.cn_pad, 19 })) {
                    pool_err = "Core ML missing or malformed cn_cache_out";
                    goto done_predict;
                }

                std::vector<MLMultiArray *> next_kvs(static_cast<size_t>(st.n_stacks), nil);
                std::vector<MLMultiArray *> next_convs(static_cast<size_t>(st.n_stacks), nil);
                std::vector<std::vector<float>> chunk_wm_means(static_cast<size_t>(st.n_stacks));
                std::vector<std::vector<float>> chunk_norm_msqs(static_cast<size_t>(st.n_stacks));

                for (int s = 0; s < st.n_stacks; ++s) {
                    const auto & ss = st.stacks[static_cast<size_t>(s)];
                    MLMultiArray * next_kv = [out featureValueForName:ss.k_kv_out].multiArrayValue;
                    if (!check_array_shape(next_kv, { 1, ss.kv_c, 1, ss.left_s })) {
                        pool_err = "Core ML missing or malformed kv_cache_out";
                        goto done_predict;
                    }
                    next_kvs[static_cast<size_t>(s)] = next_kv;
                    if (ss.has_conv) {
                        MLMultiArray * next_conv = [out featureValueForName:ss.k_conv_out].multiArrayValue;
                        if (!check_array_shape(next_conv, { 1, ss.conv_c, 1, ss.conv_pad })) {
                            pool_err = "Core ML missing or malformed conv_cache_out";
                            goto done_predict;
                        }
                        next_convs[static_cast<size_t>(s)] = next_conv;
                    }
                    if (st.arch == Arch::Zapformer) {
                        MLMultiArray * wm_cm = [out featureValueForName:ss.k_wm_chunk_out].multiArrayValue;
                        MLMultiArray * nm_cm = [out featureValueForName:ss.k_norm_chunk_msq_out].multiArrayValue;
                        if (!read_channel_vec_f32(wm_cm, ss.wm_c, chunk_wm_means[static_cast<size_t>(s)], pool_err) ||
                            !read_channel_vec_f32(nm_cm, ss.nl, chunk_norm_msqs[static_cast<size_t>(s)], pool_err)) {
                            goto done_predict;
                        }
                        for (float msq : chunk_norm_msqs[static_cast<size_t>(s)]) {
                            if (msq < 0.0f) {
                                pool_err = "negative mean-square in Core ML norm_chunk_msq_out";
                                goto done_predict;
                            }
                        }
                    }
                }

                // 5) Validate & read encoder_out [1, encoder_out_dim, 1, T_out] via getBytesWithHandler:
                MLMultiArray * enc = [out featureValueForName:@"encoder_out"].multiArrayValue;
                if (!enc || enc.shape.count != 4 ||
                    enc.shape[0].longLongValue != 1 ||
                    enc.shape[1].longLongValue != enc_dim ||
                    enc.shape[2].longLongValue != 1 ||
                    enc.shape[3].longLongValue <= 0) {
                    pool_err = "Core ML missing or malformed encoder_out";
                    goto done_predict;
                }
                const int T_out = static_cast<int>(enc.shape[3].longLongValue);
                valid_out = std::min(T_out, (eff_valid_50hz + cfg.output_downsampling_factor - 1) / cfg.output_downsampling_factor);
                result.resize(static_cast<size_t>(valid_out) * static_cast<size_t>(enc_dim));
                float * res_ptr = result.data();
                const int64_t stride_c = enc.strides[1].longLongValue;
                const int64_t stride_t = enc.strides[3].longLongValue;

                __block bool read_ok = true;
                [enc getBytesWithHandler:^(const void * bytes, NSInteger size) {
                    if (!bytes || size <= 0) { read_ok = false; return; }
                    if (enc.dataType == MLMultiArrayDataTypeFloat16) {
                        const int64_t max_idx = size / static_cast<NSInteger>(sizeof(uint16_t));
                        const auto * src = static_cast<const uint16_t *>(bytes);
                        for (int t = 0; t < valid_out; ++t) {
                            float * dst_row = res_ptr + static_cast<size_t>(t) * static_cast<size_t>(enc_dim);
                            for (int c = 0; c < enc_dim; ++c) {
                                const int64_t idx = static_cast<int64_t>(c) * stride_c + static_cast<int64_t>(t) * stride_t;
                                if (idx < 0 || idx >= max_idx) { read_ok = false; return; }
                                dst_row[c] = decode_f16(src[idx]);
                            }
                        }
                    } else if (enc.dataType == MLMultiArrayDataTypeFloat32) {
                        const int64_t max_idx = size / static_cast<NSInteger>(sizeof(float));
                        const auto * src = static_cast<const float *>(bytes);
                        for (int t = 0; t < valid_out; ++t) {
                            float * dst_row = res_ptr + static_cast<size_t>(t) * static_cast<size_t>(enc_dim);
                            for (int c = 0; c < enc_dim; ++c) {
                                const int64_t idx = static_cast<int64_t>(c) * stride_c + static_cast<int64_t>(t) * stride_t;
                                if (idx < 0 || idx >= max_idx) { read_ok = false; return; }
                                dst_row[c] = src[idx];
                            }
                        }
                    } else {
                        read_ok = false;
                    }
                }];
                if (!read_ok) {
                    pool_err = "unexpected or out-of-bounds Core ML encoder_out buffer";
                    goto done_predict;
                }
                for (float v : result) {
                    if (!std::isfinite(v)) {
                        pool_err = "non-finite value in Core ML encoder_out";
                        goto done_predict;
                    }
                }

                // 6) Atomic commit of validated outputs into stream state.
                st.cn_cache = next_cn;
                for (int s = 0; s < st.n_stacks; ++s) {
                    auto & ss = st.stacks[static_cast<size_t>(s)];
                    ss.kv_cache = next_kvs[static_cast<size_t>(s)];
                    if (ss.has_conv) {
                        ss.conv_cache = next_convs[static_cast<size_t>(s)];
                    }
                    if (st.arch == Arch::Zapformer) {
                        const auto & wm_cm = chunk_wm_means[static_cast<size_t>(s)];
                        for (int c = 0; c < ss.wm_c; ++c) {
                            ss.wm_sum[static_cast<size_t>(c)] +=
                                static_cast<double>(wm_cm[static_cast<size_t>(c)]) * static_cast<double>(ss.T_s);
                        }
                        ss.wm_frames += ss.T_s;
                        const auto & nm_cm = chunk_norm_msqs[static_cast<size_t>(s)];
                        for (int l = 0; l < ss.nl; ++l) {
                            // Unscale 1/16 factor back to full sum(mean(src^2)) in FP64.
                            ss.norm_stats[static_cast<size_t>(l)] +=
                                static_cast<double>(nm_cm[static_cast<size_t>(l)]) * 16.0 * static_cast<double>(ss.T_s);
                            ss.norm_len[static_cast<size_t>(l)] += static_cast<double>(ss.T_s);
                        }
                    }
                }
                st.processed_50hz += eff_valid_50hz;
            } @catch (NSException * ex) {
                pool_err = "Core ML prediction exception: " + ns_exception_msg(ex);
            }
        done_predict:;
        }

        if (!pool_err.empty()) {
            throw std::runtime_error(pool_err);
        }
        out_frames = valid_out;
        return result;
    }

    const char * backend_label() const noexcept override { return label_; }
    const std::string & compiled_path() const noexcept override { return compiled_path_; }
    double compile_ms() const noexcept override { return compile_ms_; }
    double load_ms() const noexcept override { return load_ms_; }
    bool cache_hit() const noexcept override { return cache_hit_; }

    CoremlPlanStats inspect_compute_plan() const override {
        CoremlPlanStats stats;
        if (@available(macOS 14.4, iOS 17.4, *)) {
            @autoreleasepool {
                @try {
                    NSURL * url = [NSURL fileURLWithPath:@(compiled_path_.c_str()) isDirectory:YES];
                    MLModelConfiguration * cfg = [MLModelConfiguration new];
                    cfg.computeUnits = units_;
                    dispatch_semaphore_t sem = dispatch_semaphore_create(0);
                    __block CoremlPlanStats res;
                    [MLComputePlan loadContentsOfURL:url
                                       configuration:cfg
                                   completionHandler:^(MLComputePlan * plan, NSError * /*err*/) {
                        if (plan && plan.modelStructure.program) {
                            res.available = true;
                            MLModelStructureProgramFunction * fn = plan.modelStructure.program.functions[@"main"];
                            std::ostringstream non_ane;
                            int non_ane_listed = 0;
                            for (MLModelStructureProgramOperation * op in fn.block.operations) {
                                if ([op.operatorName isEqualToString:@"const"]) continue;
                                MLComputePlanDeviceUsage * usage = [plan computeDeviceUsageForMLProgramOperation:op];
                                id<MLComputeDeviceProtocol> dev = usage.preferredComputeDevice;
                                if ([dev isKindOfClass:[MLNeuralEngineComputeDevice class]]) {
                                    ++res.ane_ops;
                                } else if ([dev isKindOfClass:[MLGPUComputeDevice class]]) {
                                    ++res.gpu_ops;
                                    if (non_ane_listed++ < 16) non_ane << op.operatorName.UTF8String << "(GPU) ";
                                } else if ([dev isKindOfClass:[MLCPUComputeDevice class]]) {
                                    ++res.cpu_ops;
                                    if (non_ane_listed++ < 16) non_ane << op.operatorName.UTF8String << "(CPU) ";
                                } else {
                                    ++res.other_ops;
                                }
                            }
                            res.non_ane_ops = non_ane.str();
                        }
                        dispatch_semaphore_signal(sem);
                    }];
                    dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
                    stats = std::move(res);
                } @catch (NSException *) {
                    stats = CoremlPlanStats{};
                }
            }
        }
        return stats;
    }

private:
    MLModel * ml_model_ = nil;
    MLComputeUnits units_ = MLComputeUnitsCPUAndNeuralEngine;
    const char * label_ = "CoreML-ANE";
    std::string compiled_path_;
    double compile_ms_ = 0.0;
    double load_ms_ = 0.0;
    bool cache_hit_ = false;
};

std::filesystem::path resolve_cached_bundle_path(const TinyAsrModel & model,
                                                 const std::string & model_path,
                                                 const std::string & cache_dir,
                                                 std::string * key_out = nullptr) {
    namespace fs = std::filesystem;
    const std::string key = tinyasr_coreml_cache_key(model, model_path);
    if (key_out) *key_out = key;
    const std::string os_build = macos_build_version();
    const fs::path src_p(model_path);
    const std::string stem = src_p.stem().string();
    const std::string bundle_name =
        stem + ".ane-v" + std::to_string(TINYASR_COREML_SCHEMA_VERSION) +
        "-" + key.substr(0, 24) + "-" + os_build + ".mlmodelc";
    const fs::path cache_root = cache_dir.empty() ? src_p.parent_path() : fs::path(cache_dir);
    return cache_root / bundle_name;
}

bool validate_loaded_model_geometry(MLModel * m, const std::vector<int64_t> & geom, std::string & err_out) {
    if (geom.size() < 4) return true;
    const Arch arch = static_cast<Arch>(geom[0]);
    const int64_t chunk_frames = geom[1];
    const int64_t n_mels = geom[2];
    const int64_t enc_out_dim = geom[3];
    const int64_t expect_fbank = (arch == Arch::Zipformer) ? (2 * chunk_frames + 13) : (2 * chunk_frames + 7);

    NSDictionary<NSString *, MLFeatureDescription *> * ins = m.modelDescription.inputDescriptionsByName;
    NSDictionary<NSString *, MLFeatureDescription *> * outs = m.modelDescription.outputDescriptionsByName;
    MLFeatureDescription * fb_desc = ins[@"fbank"];
    MLFeatureDescription * enc_desc = outs[@"encoder_out"];
    if (!fb_desc || !fb_desc.multiArrayConstraint || !enc_desc || !enc_desc.multiArrayConstraint) {
        err_out = "loaded Core ML bundle missing fbank or encoder_out feature description";
        return false;
    }
    NSArray<NSNumber *> * fb_sh = fb_desc.multiArrayConstraint.shape;
    NSArray<NSNumber *> * enc_sh = enc_desc.multiArrayConstraint.shape;
    if (fb_sh.count != 4 || fb_sh[2].longLongValue != expect_fbank || fb_sh[3].longLongValue != n_mels) {
        err_out = "loaded Core ML bundle fbank shape mismatch";
        return false;
    }
    if (enc_sh.count != 4 || enc_sh[1].longLongValue != enc_out_dim || enc_sh[3].longLongValue <= 0) {
        err_out = "loaded Core ML bundle encoder_out shape mismatch";
        return false;
    }
    if (!outs[@"cn_cache_out"]) {
        err_out = "loaded Core ML bundle missing cn_cache_out";
        return false;
    }
    return true;
}

} // namespace

std::string TinyAsrCoremlEncoder::resolve_cached_bundle(const TinyAsrModel & model,
                                                        const std::string & model_path,
                                                        const std::string & cache_dir) {
    return resolve_cached_bundle_path(model, model_path, cache_dir).string();
}

bool TinyAsrCoremlEncoder::is_valid_compiled_bundle(const std::string & bundle_path) {
    try {
        return !bundle_path.empty() && valid_compiled_bundle(std::filesystem::path(bundle_path));
    } catch (...) {
        return false;
    }
}

bool TinyAsrCoremlEncoder::has_cached_bundle(const TinyAsrModel & model,
                                             const std::string & model_path,
                                             const std::string & cache_dir) {
    try {
        return valid_compiled_bundle(resolve_cached_bundle_path(model, model_path, cache_dir));
    } catch (...) {
        return false;
    }
}

void TinyAsrCoremlEncoder::quarantine_bundle(const std::string & bundle_path) {
    namespace fs = std::filesystem;
    try {
        const fs::path p(bundle_path);
        if (p.empty()) return;
        const std::string tag = std::to_string(::getpid()) + "-" + random_hex8();
        const fs::path q = p.parent_path() / (".qvac-coreml-tinyasr-quarantine-" + p.filename().string() + "-" + tag);
        if (::rename(p.c_str(), q.c_str()) == 0) {
            std::error_code ec;
            fs::remove_all(q, ec);
        }
    } catch (...) {
    }
}

std::string TinyAsrCoremlEncoder::prepare_compiled_bundle(const TinyAsrModel & model,
                                                          const std::string & model_path,
                                                          const std::string & cache_dir,
                                                          bool * cache_hit_out,
                                                          double * compile_ms_out,
                                                          std::string * err_out,
                                                          bool * would_block_out,
                                                          bool * deterministic_err_out,
                                                          void (*on_compile_start)(void *),
                                                          bool (*abandoned_fn)(void *),
                                                          void * cb_ctx) {
    namespace fs = std::filesystem;
    if (cache_hit_out) *cache_hit_out = false;
    if (compile_ms_out) *compile_ms_out = 0.0;
    if (would_block_out) *would_block_out = false;
    if (deterministic_err_out) *deterministic_err_out = false;
    try {
        std::string key;
        const fs::path cached_bundle = resolve_cached_bundle_path(model, model_path, cache_dir, &key);
        const fs::path cache_root = cached_bundle.parent_path();
        std::error_code ec;
        if (!cache_root.empty()) {
            fs::create_directories(cache_root, ec);
            if (ec) {
                if (err_out) *err_out = "cannot create cache directory: " + ec.message();
                return {};
            }
        }

        if (valid_compiled_bundle(cached_bundle)) {
            if (cache_hit_out) *cache_hit_out = true;
            return cached_bundle.string();
        }

        // Per-key advisory lock so concurrent processes never duplicate compilation or race publication.
        const fs::path lock_path = cache_root / (".qvac-coreml-tinyasr-" + key.substr(0, 24) + ".lock");
        const int lock_fd = ::open(lock_path.c_str(), O_CREAT | O_RDWR, 0600);
        struct LockGuard {
            int fd = -1;
            ~LockGuard() {
                if (fd >= 0) {
                    ::flock(fd, LOCK_UN);
                    ::close(fd);
                }
            }
        } lock_guard{ lock_fd };
        if (lock_fd >= 0) {
            const int flg = would_block_out ? (LOCK_EX | LOCK_NB) : LOCK_EX;
            if (::flock(lock_fd, flg) != 0) {
                if (errno == EWOULDBLOCK && would_block_out) {
                    *would_block_out = true;
                    return {};
                }
            }
        }

        // Re-check under lock in case another process just published the bundle.
        if (valid_compiled_bundle(cached_bundle)) {
            if (cache_hit_out) *cache_hit_out = true;
            return cached_bundle.string();
        }
        if (abandoned_fn && abandoned_fn(cb_ctx)) {
            if (err_out) *err_out = "prepare abandoned";
            return {};
        }

        // Cold path: emit `.mlpackage` with `qvac-coreml-` prefix so routine $TMPDIR
        // pruning cleans any orphaned compile artifacts on crash.
        const auto t_compile = Clock::now();
        const std::string tag = std::to_string(::getpid()) + "-" + random_hex8();
        const fs::path tmp_pkg = cache_root / ("qvac-coreml-tinyasr-" + key.substr(0, 16) + "-" + tag + ".mlpackage");
        struct TempGuard {
            fs::path p;
            ~TempGuard() {
                if (!p.empty()) {
                    std::error_code e;
                    fs::remove_all(p, e);
                }
            }
        } pkg_guard{ tmp_pkg };

        generate_tinyasr_coreml_mlpackage(model, tmp_pkg.string(), abandoned_fn, cb_ctx);

        if (abandoned_fn && abandoned_fn(cb_ctx)) {
            if (err_out) *err_out = "prepare abandoned";
            return {};
        }
        if (on_compile_start) on_compile_start(cb_ctx);

        std::string compiled_tmp;
        std::string compile_err;
        bool compile_rejected = false;
        @autoreleasepool {
            @try {
                NSURL * in_url = [NSURL fileURLWithPath:@(tmp_pkg.c_str()) isDirectory:YES];
                __block NSURL * out_url = nil;
                __block NSError * err = nil;
                dispatch_semaphore_t sem = dispatch_semaphore_create(0);
                [MLModel compileModelAtURL:in_url
                         completionHandler:^(NSURL * u, NSError * e) {
                    out_url = u;
                    err = e;
                    dispatch_semaphore_signal(sem);
                }];
                dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
                if (!out_url) {
                    compile_rejected = true;
                    compile_err = "MLModel compile failed: " +
                                  std::string(err && err.localizedDescription.UTF8String ? err.localizedDescription.UTF8String : "unknown");
                } else {
                    compiled_tmp = out_url.path.UTF8String ?: "";
                }
            } @catch (NSException * ex) {
                compile_rejected = true;
                compile_err = "MLModel compile exception: " + ns_exception_msg(ex);
            }
        }

        if (compiled_tmp.empty()) {
            if (deterministic_err_out && compile_rejected) *deterministic_err_out = true;
            if (err_out) *err_out = compile_err.empty() ? "Core ML compiler returned empty bundle path" : compile_err;
            return {};
        }

        // RAII guard ensures $TMPDIR compiled output is always cleaned up even on publish failure.
        TempGuard compiled_guard{ fs::path(compiled_tmp) };

        std::string pub_err;
        if (!publish_bundle_atomic(compiled_guard.p, cached_bundle, tag, &pub_err)) {
            if (err_out) *err_out = "failed to publish compiled Core ML bundle into cache: " + pub_err;
            return {};
        }
        compiled_guard.p.clear(); // moved/deleted during publish
        if (compile_ms_out) *compile_ms_out = ms_since(t_compile);
        return cached_bundle.string();
    } catch (const std::exception & e) {
        if (err_out) *err_out = e.what();
        return {};
    } catch (...) {
        if (err_out) *err_out = "unknown error preparing TinyASR Core ML bundle";
        return {};
    }
}

std::unique_ptr<TinyAsrCoremlEncoder> TinyAsrCoremlEncoder::load_compiled_bundle(
    const std::string & bundle_path,
    CoremlUnits units_req,
    bool cache_hit,
    double compile_ms,
    std::string * err_out,
    const std::vector<int64_t> & expected_geometry) {
    try {
        const char * label = "CoreML-ANE";
        const MLComputeUnits units = to_ml_compute_units(units_req, &label);
        std::unique_ptr<TinyAsrCoremlEncoder> enc;
        std::string pool_err;
        @autoreleasepool {
            @try {
                const auto t_load = Clock::now();
                NSURL * url = [NSURL fileURLWithPath:@(bundle_path.c_str()) isDirectory:YES];
                MLModelConfiguration * cfg = [MLModelConfiguration new];
                cfg.computeUnits = units;
                NSError * err = nil;
                MLModel * m = [MLModel modelWithContentsOfURL:url configuration:cfg error:&err];
                if (!m) {
                    pool_err = err && err.localizedDescription.UTF8String
                        ? std::string(err.localizedDescription.UTF8String)
                        : "MLModel load failed";
                } else if (!validate_loaded_model_geometry(m, expected_geometry, pool_err)) {
                    m = nil;
                } else {
                    enc = std::make_unique<TinyAsrCoremlEncoderImpl>(
                        m, units, label, bundle_path, compile_ms, ms_since(t_load), cache_hit);
                }
            } @catch (NSException * ex) {
                pool_err = "MLModel load exception: " + ns_exception_msg(ex);
            }
        }
        if (!enc && err_out) *err_out = pool_err;
        return enc;
    } catch (const std::exception & e) {
        if (err_out) *err_out = e.what();
        return nullptr;
    } catch (...) {
        if (err_out) *err_out = "unknown error loading TinyASR Core ML bundle";
        return nullptr;
    }
}

std::unique_ptr<TinyAsrCoremlEncoder> TinyAsrCoremlEncoder::create(const TinyAsrModel & model,
                                                                   const std::string & model_path,
                                                                   const std::string & cache_dir,
                                                                   std::string * err_out) {
    const CoremlUnits units = env_compute_units();
    const auto & cfg = model.config();
    const std::vector<int64_t> geom = {
        static_cast<int64_t>(cfg.arch),
        static_cast<int64_t>(cfg.chunk_frames),
        static_cast<int64_t>(cfg.n_mels),
        static_cast<int64_t>(cfg.encoder_out_dim),
    };
    bool cache_hit = false;
    double compile_ms = 0.0;
    std::string bundle = prepare_compiled_bundle(model, model_path, cache_dir, &cache_hit, &compile_ms, err_out);
    if (bundle.empty()) return nullptr;
    if (auto enc = load_compiled_bundle(bundle, units, cache_hit, compile_ms, err_out, geom)) {
        return enc;
    }
    if (cache_hit) {
        // Stale or corrupt cache entry: quarantine atomically and recompile once.
        quarantine_bundle(bundle);
        bundle = prepare_compiled_bundle(model, model_path, cache_dir, &cache_hit, &compile_ms, err_out);
        if (bundle.empty()) return nullptr;
        return load_compiled_bundle(bundle, units, false, compile_ms, err_out, geom);
    }
    return nullptr;
}

} // namespace parakeet::tinyasr::detail
