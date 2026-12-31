#if !__has_feature(objc_arc)
#error "tinyasr_coreml.mm must be compiled with -fobjc-arc"
#endif

#include "tinyasr/tinyasr_coreml.h"
#include "tinyasr/tinyasr_coreml_mil.h"

#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>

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

uint16_t encode_f16(float value) {
    if (!std::isfinite(value)) {
        value = std::isnan(value) ? 0.0f : (value > 0.0f ? 65504.0f : -65504.0f);
    } else if (value > 65504.0f) {
        value = 65504.0f;
    } else if (value < -65504.0f) {
        value = -65504.0f;
    }
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const uint32_t exp  = (bits >> 23) & 0xffu;
    uint32_t mant = bits & 0x7fffffu;
    const int32_t half_exp = static_cast<int32_t>(exp) - 127 + 15;
    if (half_exp >= 31) return static_cast<uint16_t>(sign | 0x7bffu);
    if (half_exp <= 0) {
        if (half_exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - half_exp);
        uint32_t rounded = mant >> shift;
        const uint32_t halfway = 1u << (shift - 1);
        if ((mant & (halfway - 1)) != 0 || ((mant & halfway) != 0 && (rounded & 1u) != 0)) {
            ++rounded;
        }
        return static_cast<uint16_t>(sign | rounded);
    }
    uint32_t rounded = mant + 0xfffu + ((mant >> 13) & 1u);
    if ((rounded & 0x800000u) != 0) {
        rounded = 0;
        if (half_exp + 1 >= 31) return static_cast<uint16_t>(sign | 0x7bffu);
        return static_cast<uint16_t>(sign | (static_cast<uint32_t>(half_exp + 1) << 10));
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(half_exp) << 10) | (rounded >> 13));
}

float decode_f16(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x3ffu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            int shift = 0;
            uint32_t m = mant;
            do { m <<= 1; ++shift; } while ((m & 0x400u) == 0);
            bits = sign | (static_cast<uint32_t>(127 - 15 - shift + 1) << 23) | ((m & 0x3ffu) << 13);
        }
    } else if (exp == 0x1fu) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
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
        std::string s(env);
        std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        if (s == "all") return CoremlUnits::all;
        if (s == "cpu_and_gpu") return CoremlUnits::cpu_and_gpu;
        if (s == "cpu_only") return CoremlUnits::cpu_only;
    }
    return CoremlUnits::cpu_and_ane;
}

MLMultiArray * make_fp16_array(const std::vector<int64_t> & shape, bool zero = true) {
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
        throw std::runtime_error(std::string("MLMultiArray allocation failed: ") + (msg ? msg : ""));
    }
    if (zero && arr.count > 0) {
        std::memset(arr.dataPointer, 0, static_cast<size_t>(arr.count) * sizeof(uint16_t));
    }
    return arr;
}

bool valid_compiled_bundle(const std::filesystem::path & p) {
    std::error_code ec;
    return std::filesystem::is_directory(p, ec) &&
           (std::filesystem::is_regular_file(p / "coremldata.bin", ec) ||
            std::filesystem::is_regular_file(p / "model.mil", ec));
}

bool move_bundle_atomic(const std::filesystem::path & src, const std::filesystem::path & dst, std::string * err_out) {
    std::error_code ec;
    std::filesystem::remove_all(dst, ec);
    if (::rename(src.c_str(), dst.c_str()) == 0) {
        return true;
    }
    @autoreleasepool {
        NSFileManager * fm = NSFileManager.defaultManager;
        NSError * err = nil;
        NSString * s = @(src.c_str());
        NSString * d = @(dst.c_str());
        [fm removeItemAtPath:d error:nil];
        if (![fm copyItemAtPath:s toPath:d error:&err]) {
            [fm removeItemAtPath:d error:nil];
            if (err_out) *err_out = err ? std::string(err.localizedDescription.UTF8String ?: "") : "copy failed";
            return false;
        }
        [fm removeItemAtPath:s error:nil];
    }
    return true;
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

// ---------------------------------------------------------------------------
// Per-stream Core ML state (zero-copy MLMultiArray cache ping-pong)
// ---------------------------------------------------------------------------
struct CoremlStreamStateImpl final : public TinyAsrCoremlState {
    Arch arch = Arch::Zipformer;
    int processed_50hz = 0;
    int chunk_fbank = 0;
    int chunk_50hz = 0;
    int n_mels = 80;
    int n_stacks = 0;
    int d0 = 0;

    MLMultiArray * fbank_arr = nil;
    MLMultiArray * lang_emb_arr = nil;
    MLMultiArray * cn_cache = nil;

    struct StackState {
        int ds = 1;
        int nl = 0;
        int T_s = 0;
        int left_s = 0;
        int k_len = 0;
        bool has_conv = false;

        NSString * k_attn_mask = nil;
        NSString * k_valid_mask = nil;
        NSString * k_kv_in = nil;
        NSString * k_kv_out = nil;
        NSString * k_conv_in = nil;
        NSString * k_conv_out = nil;
        // Zapformer only:
        NSString * k_wm_alpha = nil;
        NSString * k_wm_beta = nil;
        NSString * k_wm_in = nil;
        NSString * k_wm_out = nil;
        NSString * k_norm_alpha = nil;
        NSString * k_norm_beta = nil;
        NSString * k_norm_msq_in = nil;
        NSString * k_norm_msq_out = nil;

        MLMultiArray * attn_mask = nil;
        MLMultiArray * valid_mask = nil;
        MLMultiArray * kv_cache = nil;
        MLMultiArray * conv_cache = nil;
        // Zapformer only:
        MLMultiArray * wm_alpha = nil;
        MLMultiArray * wm_beta = nil;
        MLMultiArray * wm_mean = nil;
        MLMultiArray * norm_alpha = nil;
        MLMultiArray * norm_beta = nil;
        MLMultiArray * norm_msq = nil;
        int64_t wm_frames = 0;
        std::vector<float> norm_len;
        std::vector<float> init_norm_len;
        std::vector<float> init_norm_msq;
    };

    std::vector<StackState> stacks;

    explicit CoremlStreamStateImpl(const TinyAsrModel & model) {
        const auto & cfg = model.config();
        arch = cfg.arch;
        chunk_50hz = cfg.chunk_frames;
        chunk_fbank = (arch == Arch::Zipformer) ? (2 * chunk_50hz + 13) : (2 * chunk_50hz + 7);
        n_mels = cfg.n_mels;
        n_stacks = cfg.n_stacks;
        d0 = (arch == Arch::Zipformer) ? cfg.encoder_dim[0] : static_cast<int>(model.subsampling().out_w->ne[1]);

        @autoreleasepool {
            fbank_arr = make_fp16_array({ 1, 1, chunk_fbank, n_mels });
            lang_emb_arr = make_fp16_array({ 1, d0, 1, 1 });
            stacks.resize(static_cast<size_t>(n_stacks));
            for (int s = 0; s < n_stacks; ++s) {
                auto & ss = stacks[static_cast<size_t>(s)];
                ss.ds = cfg.downsampling_factor[static_cast<size_t>(s)];
                ss.nl = cfg.num_encoder_layers[static_cast<size_t>(s)];
                ss.T_s = chunk_50hz / ss.ds;
                ss.left_s = cfg.left_context_frames / ss.ds;
                ss.k_len = ss.left_s + ss.T_s;
                const int kernel = cfg.cnn_module_kernel[static_cast<size_t>(s)];
                ss.has_conv = (arch == Arch::Zipformer) || (kernel > 0);

                std::string sp = "s" + std::to_string(s) + "_";
                ss.k_attn_mask  = @((sp + "attn_mask").c_str());
                ss.k_valid_mask = @((sp + "valid_mask").c_str());
                ss.k_kv_in      = @((sp + "kv_cache").c_str());
                ss.k_kv_out     = @((sp + "kv_cache_out").c_str());
                ss.k_conv_in    = @((sp + "conv_cache").c_str());
                ss.k_conv_out   = @((sp + "conv_cache_out").c_str());

                ss.attn_mask  = make_fp16_array({ 1, 1, 1, ss.k_len });
                ss.valid_mask = make_fp16_array({ 1, 1, 1, ss.T_s });

                if (arch == Arch::Zapformer) {
                    ss.k_wm_alpha     = @((sp + "wm_alpha").c_str());
                    ss.k_wm_beta      = @((sp + "wm_beta").c_str());
                    ss.k_wm_in        = @((sp + "wm_mean").c_str());
                    ss.k_wm_out       = @((sp + "wm_mean_out").c_str());
                    ss.k_norm_alpha   = @((sp + "norm_alpha").c_str());
                    ss.k_norm_beta    = @((sp + "norm_beta").c_str());
                    ss.k_norm_msq_in  = @((sp + "norm_msq").c_str());
                    ss.k_norm_msq_out = @((sp + "norm_msq_out").c_str());

                    ss.wm_alpha   = make_fp16_array({ 1, 1, 1, ss.T_s });
                    ss.wm_beta    = make_fp16_array({ 1, 1, 1, ss.T_s });
                    ss.norm_alpha = make_fp16_array({ 1, ss.nl, 1, ss.T_s });
                    ss.norm_beta  = make_fp16_array({ 1, ss.nl, 1, ss.T_s });

                    ss.init_norm_len.resize(static_cast<size_t>(ss.nl));
                    ss.init_norm_msq.resize(static_cast<size_t>(ss.nl));
                    const auto & st = model.zap_stacks()[static_cast<size_t>(s)];
                    for (int l = 0; l < ss.nl; ++l) {
                        const auto & ly = st.layers[static_cast<size_t>(l)];
                        ss.init_norm_len[static_cast<size_t>(l)] = 100.0f * std::fabs(ly.norm_ballast_frames);
                        ss.init_norm_msq[static_cast<size_t>(l)] = ly.norm_ballast_rms * ly.norm_ballast_rms;
                    }
                }
            }
        }
        reset(model);
    }

    void reset(const TinyAsrModel & model) override {
        const auto & cfg = model.config();
        processed_50hz = 0;
        @autoreleasepool {
            const int cn_pad = (arch == Arch::Zipformer) ? 3 : 6;
            cn_cache = make_fp16_array({ 1, 128, cn_pad, 19 }, /*zero=*/true);
            for (int s = 0; s < n_stacks; ++s) {
                auto & ss = stacks[static_cast<size_t>(s)];
                const int d = cfg.encoder_dim[static_cast<size_t>(s)];
                const int H = cfg.num_heads[static_cast<size_t>(s)];
                const int qd = cfg.query_head_dim[static_cast<size_t>(s)];
                const int vd = cfg.value_head_dim[static_cast<size_t>(s)];
                const int kernel = cfg.cnn_module_kernel[static_cast<size_t>(s)];
                if (arch == Arch::Zipformer) {
                    const int na_dim = (3 * d) / 4;
                    const int kv_c = ss.nl * (H * qd + na_dim + 2 * H * vd);
                    const int conv_pad = kernel / 2;
                    ss.kv_cache = make_fp16_array({ 1, kv_c, 1, ss.left_s }, true);
                    ss.conv_cache = make_fp16_array({ 1, ss.nl * 2 * d, 1, conv_pad }, true);
                } else {
                    const int kv_c = ss.nl * (H * qd + H * vd);
                    const int wm_c = ss.nl * (H * vd + (ss.has_conv ? d : 0));
                    ss.kv_cache = make_fp16_array({ 1, kv_c, 1, ss.left_s }, true);
                    ss.wm_mean = make_fp16_array({ 1, wm_c, 1, 1 }, true);
                    ss.wm_frames = 0;
                    if (ss.has_conv) {
                        ss.conv_cache = make_fp16_array({ 1, ss.nl * d, 1, kernel - 1 }, true);
                    }
                    ss.norm_len = ss.init_norm_len;
                    ss.norm_msq = make_fp16_array({ 1, ss.nl, 1, 1 }, false);
                    auto * dst = static_cast<uint16_t *>(ss.norm_msq.dataPointer);
                    for (int l = 0; l < ss.nl; ++l) {
                        dst[l] = encode_f16(ss.init_norm_msq[static_cast<size_t>(l)]);
                    }
                }
            }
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

        @autoreleasepool {
            // 1) Fill fbank [1, 1, need_fbank, n_mels] FP16 (zero-pad tail if partial)
            auto * fb_dst = static_cast<uint16_t *>(st.fbank_arr.dataPointer);
            const size_t copy_elems = static_cast<size_t>(copy_frames) * static_cast<size_t>(n_mels);
            const size_t total_elems = static_cast<size_t>(need_fbank) * static_cast<size_t>(n_mels);
            for (size_t i = 0; i < copy_elems; ++i) {
                fb_dst[i] = encode_f16(fbank_chunk[i]);
            }
            if (copy_elems < total_elems) {
                std::memset(fb_dst + copy_elems, 0, (total_elems - copy_elems) * sizeof(uint16_t));
            }

            // 2) Fill lang_emb [1, d0, 1, 1] FP16
            auto * le_dst = static_cast<uint16_t *>(st.lang_emb_arr.dataPointer);
            const auto & dj = model.dj();
            if (!dj.lang_embed.empty() && lang_id >= 0 && lang_id < dj.lang_embed_rows && dj.lang_embed_dim == st.d0) {
                const float * row = dj.lang_embed.data() + static_cast<size_t>(lang_id) * static_cast<size_t>(st.d0);
                for (int i = 0; i < st.d0; ++i) le_dst[i] = encode_f16(row[i]);
            } else {
                std::memset(le_dst, 0, static_cast<size_t>(st.d0) * sizeof(uint16_t));
            }

            // 3) Build feature dictionary and per-stack masks/recurrence weights
            NSMutableDictionary<NSString *, id> * dict = [NSMutableDictionary dictionaryWithCapacity:48];
            dict[@"fbank"]    = st.fbank_arr;
            dict[@"lang_emb"] = st.lang_emb_arr;
            dict[@"cn_cache"] = st.cn_cache;

            const uint16_t f16_zero = encode_f16(0.0f);
            const uint16_t f16_one  = encode_f16(1.0f);
            const uint16_t f16_mask = encode_f16(-1000.0f);

            const int eff_valid_50hz = std::min(valid_50hz_frames, st.chunk_50hz);

            for (int s = 0; s < st.n_stacks; ++s) {
                auto & ss = st.stacks[static_cast<size_t>(s)];
                const int valid_left = std::min(st.processed_50hz / ss.ds, ss.left_s);
                const int valid_cur  = std::min(ss.T_s, (eff_valid_50hz + ss.ds - 1) / ss.ds);

                auto * am = static_cast<uint16_t *>(ss.attn_mask.dataPointer);
                for (int i = 0; i < ss.k_len; ++i) am[i] = f16_zero;
                for (int i = 0; i < ss.left_s - valid_left; ++i) am[i] = f16_mask;
                for (int i = valid_cur; i < ss.T_s; ++i) am[ss.left_s + i] = f16_mask;

                auto * vm = static_cast<uint16_t *>(ss.valid_mask.dataPointer);
                for (int i = 0; i < ss.T_s; ++i) vm[i] = (i < valid_cur) ? f16_one : f16_zero;

                dict[ss.k_attn_mask]  = ss.attn_mask;
                dict[ss.k_kv_in]      = ss.kv_cache;
                if (ss.has_conv) {
                    dict[ss.k_valid_mask] = ss.valid_mask;
                    dict[ss.k_conv_in]    = ss.conv_cache;
                }

                if (st.arch == Arch::Zapformer) {
                    auto * wa = static_cast<uint16_t *>(ss.wm_alpha.dataPointer);
                    auto * wb = static_cast<uint16_t *>(ss.wm_beta.dataPointer);
                    for (int t = 0; t < ss.T_s; ++t) {
                        const double denom = static_cast<double>(ss.wm_frames + t + 1);
                        wa[t] = encode_f16(static_cast<float>(static_cast<double>(ss.wm_frames) / denom));
                        wb[t] = encode_f16(static_cast<float>(1.0 / denom));
                    }
                    auto * na = static_cast<uint16_t *>(ss.norm_alpha.dataPointer);
                    auto * nb = static_cast<uint16_t *>(ss.norm_beta.dataPointer);
                    for (int l = 0; l < ss.nl; ++l) {
                        const double nlen = static_cast<double>(ss.norm_len[static_cast<size_t>(l)]);
                        for (int t = 0; t < ss.T_s; ++t) {
                            const double denom = nlen + static_cast<double>(t + 1);
                            na[l * ss.T_s + t] = encode_f16(static_cast<float>(nlen / denom));
                            nb[l * ss.T_s + t] = encode_f16(static_cast<float>(1.0 / denom));
                        }
                    }
                    dict[ss.k_wm_alpha]    = ss.wm_alpha;
                    dict[ss.k_wm_beta]     = ss.wm_beta;
                    dict[ss.k_wm_in]       = ss.wm_mean;
                    dict[ss.k_norm_alpha]  = ss.norm_alpha;
                    dict[ss.k_norm_beta]   = ss.norm_beta;
                    dict[ss.k_norm_msq_in] = ss.norm_msq;
                }
            }

            NSError * err = nil;
            MLDictionaryFeatureProvider * provider =
                [[MLDictionaryFeatureProvider alloc] initWithDictionary:dict error:&err];
            if (!provider) {
                throw std::runtime_error(std::string("Core ML feature provider failed: ") +
                                         (err ? err.localizedDescription.UTF8String : "unknown"));
            }

            id<MLFeatureProvider> out = [ml_model_ predictionFromFeatures:provider error:&err];
            if (!out) {
                throw std::runtime_error(std::string("Core ML prediction failed: ") +
                                         (err ? err.localizedDescription.UTF8String : "unknown"));
            }

            // 4) Zero-copy cache handoff from output MLMultiArrays back to state
            MLMultiArray * next_cn = [out featureValueForName:@"cn_cache_out"].multiArrayValue;
            if (!next_cn) throw std::runtime_error("Core ML missing cn_cache_out");
            st.cn_cache = next_cn;

            for (int s = 0; s < st.n_stacks; ++s) {
                auto & ss = st.stacks[static_cast<size_t>(s)];
                MLMultiArray * next_kv = [out featureValueForName:ss.k_kv_out].multiArrayValue;
                if (!next_kv) throw std::runtime_error("Core ML missing kv_cache_out");
                ss.kv_cache = next_kv;
                if (ss.has_conv) {
                    MLMultiArray * next_conv = [out featureValueForName:ss.k_conv_out].multiArrayValue;
                    if (!next_conv) throw std::runtime_error("Core ML missing conv_cache_out");
                    ss.conv_cache = next_conv;
                }
                if (st.arch == Arch::Zapformer) {
                    MLMultiArray * next_wm = [out featureValueForName:ss.k_wm_out].multiArrayValue;
                    MLMultiArray * next_ns = [out featureValueForName:ss.k_norm_msq_out].multiArrayValue;
                    if (!next_wm || !next_ns) throw std::runtime_error("Core ML missing Zapformer norm/wm cache out");
                    ss.wm_mean = next_wm;
                    ss.norm_msq = next_ns;
                    ss.wm_frames += ss.T_s;
                    for (int l = 0; l < ss.nl; ++l) {
                        ss.norm_len[static_cast<size_t>(l)] += static_cast<float>(ss.T_s);
                    }
                }
            }

            // 5) Extract encoder_out [1, encoder_out_dim, 1, T_out] -> row-major [valid_out, encoder_out_dim] F32
            MLMultiArray * enc = [out featureValueForName:@"encoder_out"].multiArrayValue;
            if (!enc) throw std::runtime_error("Core ML missing encoder_out");
            const int enc_dim = cfg.encoder_out_dim;
            const int T_out = static_cast<int>(enc.shape[3].longLongValue);
            const int valid_out = std::min(T_out, (eff_valid_50hz + cfg.output_downsampling_factor - 1) / cfg.output_downsampling_factor);

            std::vector<float> result(static_cast<size_t>(valid_out) * static_cast<size_t>(enc_dim));
            const int64_t stride_c = enc.strides[1].longLongValue;
            const int64_t stride_t = enc.strides[3].longLongValue;
            if (enc.dataType == MLMultiArrayDataTypeFloat16) {
                const auto * src = static_cast<const uint16_t *>(enc.dataPointer);
                for (int t = 0; t < valid_out; ++t) {
                    float * dst_row = result.data() + static_cast<size_t>(t) * static_cast<size_t>(enc_dim);
                    for (int c = 0; c < enc_dim; ++c) {
                        dst_row[c] = decode_f16(src[static_cast<int64_t>(c) * stride_c + static_cast<int64_t>(t) * stride_t]);
                    }
                }
            } else if (enc.dataType == MLMultiArrayDataTypeFloat32) {
                const auto * src = static_cast<const float *>(enc.dataPointer);
                for (int t = 0; t < valid_out; ++t) {
                    float * dst_row = result.data() + static_cast<size_t>(t) * static_cast<size_t>(enc_dim);
                    for (int c = 0; c < enc_dim; ++c) {
                        dst_row[c] = src[static_cast<int64_t>(c) * stride_c + static_cast<int64_t>(t) * stride_t];
                    }
                }
            } else {
                throw std::runtime_error("unexpected Core ML encoder_out dataType");
            }

            st.processed_50hz += eff_valid_50hz;
            out_frames = valid_out;
            return result;
        }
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

} // namespace

namespace {

std::filesystem::path resolve_cached_bundle_path(const TinyAsrModel & model,
                                                 const std::string & model_path,
                                                 const std::string & cache_dir) {
    namespace fs = std::filesystem;
    const std::string key = tinyasr_coreml_cache_key(model, model_path);
    const std::string os_build = macos_build_version();
    const fs::path src_p(model_path);
    const std::string stem = src_p.stem().string();
    const std::string bundle_name =
        stem + ".ane-v" + std::to_string(TINYASR_COREML_SCHEMA_VERSION) +
        "-" + key.substr(0, 12) + "-" + os_build + ".mlmodelc";
    const fs::path cache_root = cache_dir.empty() ? src_p.parent_path() : fs::path(cache_dir);
    return cache_root / bundle_name;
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

std::string TinyAsrCoremlEncoder::prepare_compiled_bundle(const TinyAsrModel & model,
                                                          const std::string & model_path,
                                                          const std::string & cache_dir,
                                                          bool * cache_hit_out,
                                                          double * compile_ms_out,
                                                          std::string * err_out) {
    namespace fs = std::filesystem;
    if (cache_hit_out) *cache_hit_out = false;
    if (compile_ms_out) *compile_ms_out = 0.0;
    try {
        const fs::path cached_bundle = resolve_cached_bundle_path(model, model_path, cache_dir);
        const fs::path cache_root = cached_bundle.parent_path();
        std::error_code ec;
        if (!cache_root.empty()) {
            fs::create_directories(cache_root, ec);
        }

        if (valid_compiled_bundle(cached_bundle)) {
            if (cache_hit_out) *cache_hit_out = true;
            return cached_bundle.string();
        }

        // Cold path: emit `.mlpackage`, compile on-device via CoreML.framework, cache atomically.
        const auto t_compile = Clock::now();
        const std::string tag = std::to_string(::getpid()) + "-" + random_hex8();
        const fs::path tmp_pkg = cache_root / (".tinyasr-ane-" + tag + ".mlpackage");
        struct TempGuard {
            fs::path p;
            ~TempGuard() {
                std::error_code e;
                fs::remove_all(p, e);
            }
        } pkg_guard{ tmp_pkg };

        generate_tinyasr_coreml_mlpackage(model, tmp_pkg.string());

        std::string compiled_tmp;
        @autoreleasepool {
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
                if (err_out) {
                    *err_out = "MLModel compile failed: " +
                               std::string(err && err.localizedDescription.UTF8String ? err.localizedDescription.UTF8String : "unknown");
                }
                return {};
            }
            compiled_tmp = out_url.path.UTF8String ?: "";
        }

        if (compiled_tmp.empty()) {
            if (err_out) *err_out = "Core ML compiler returned empty bundle path";
            return {};
        }

        const fs::path tmp_compiled(compiled_tmp);
        std::string move_err;
        if (!move_bundle_atomic(tmp_compiled, cached_bundle, &move_err)) {
            fs::remove_all(tmp_compiled, ec);
            if (err_out) *err_out = "failed to move compiled Core ML bundle into cache: " + move_err;
            return {};
        }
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

std::unique_ptr<TinyAsrCoremlEncoder> TinyAsrCoremlEncoder::load_compiled_bundle(const std::string & bundle_path,
                                                                                 CoremlUnits units_req,
                                                                                 bool cache_hit,
                                                                                 double compile_ms,
                                                                                 std::string * err_out) {
    try {
        const char * label = "CoreML-ANE";
        const MLComputeUnits units = to_ml_compute_units(units_req, &label);
        @autoreleasepool {
            const auto t_load = Clock::now();
            NSURL * url = [NSURL fileURLWithPath:@(bundle_path.c_str()) isDirectory:YES];
            MLModelConfiguration * cfg = [MLModelConfiguration new];
            cfg.computeUnits = units;
            NSError * err = nil;
            MLModel * m = [MLModel modelWithContentsOfURL:url configuration:cfg error:&err];
            if (!m) {
                if (err_out) *err_out = err ? std::string(err.localizedDescription.UTF8String ?: "") : "MLModel load failed";
                return nullptr;
            }
            return std::make_unique<TinyAsrCoremlEncoderImpl>(
                m, units, label, bundle_path, compile_ms, ms_since(t_load), cache_hit);
        }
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
    namespace fs = std::filesystem;
    const CoremlUnits units = env_compute_units();
    bool cache_hit = false;
    double compile_ms = 0.0;
    std::string bundle = prepare_compiled_bundle(model, model_path, cache_dir, &cache_hit, &compile_ms, err_out);
    if (bundle.empty()) return nullptr;
    if (auto enc = load_compiled_bundle(bundle, units, cache_hit, compile_ms, err_out)) {
        return enc;
    }
    if (cache_hit) {
        // Stale or corrupt cache entry: remove and recompile once.
        std::error_code ec;
        fs::remove_all(bundle, ec);
        bundle = prepare_compiled_bundle(model, model_path, cache_dir, &cache_hit, &compile_ms, err_out);
        if (bundle.empty()) return nullptr;
        return load_compiled_bundle(bundle, units, false, compile_ms, err_out);
    }
    return nullptr;
}

} // namespace parakeet::tinyasr::detail
