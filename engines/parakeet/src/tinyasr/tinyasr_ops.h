#pragma once

// Shared ggml graph primitives for Zipformer2 and Zapformer encoders.

#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace parakeet::tinyasr::detail {

// Linear layer: y = W * x + b where x is [in_dim, ...], W is [in_dim, out_dim].
inline ggml_tensor * linear(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w, ggml_tensor * b = nullptr) {
    ggml_tensor * y = ggml_mul_mat(ctx, w, x);
    if (b) {
        y = ggml_add(ctx, y, b);
    }
    return y;
}

// SwooshL(x) = log(1 + exp(x - 4)) - 0.08 * x - 0.035
inline ggml_tensor * swoosh_l(ggml_context * ctx, ggml_tensor * x) {
    ggml_tensor * shifted = ggml_scale_bias(ctx, x, 1.0f, -4.0f);
    ggml_tensor * sp = ggml_softplus(ctx, shifted);
    ggml_tensor * lin = ggml_scale_bias(ctx, x, -0.08f, -0.035f);
    return ggml_add(ctx, sp, lin);
}

// SwooshR(x) = log(1 + exp(x - 1)) - 0.08 * x - 0.313261687
inline ggml_tensor * swoosh_r(ggml_context * ctx, ggml_tensor * x) {
    ggml_tensor * shifted = ggml_scale_bias(ctx, x, 1.0f, -1.0f);
    ggml_tensor * sp = ggml_softplus(ctx, shifted);
    ggml_tensor * lin = ggml_scale_bias(ctx, x, -0.08f, -0.313261687f);
    return ggml_add(ctx, sp, lin);
}

// Swash(x) = 0.25 * log(1 + exp(4 * x - 1)) - 0.08 * x - 0.07831542175
inline ggml_tensor * swash(ggml_context * ctx, ggml_tensor * x) {
    ggml_tensor * shifted = ggml_scale_bias(ctx, x, 4.0f, -1.0f);
    ggml_tensor * sp = ggml_scale(ctx, ggml_softplus(ctx, shifted), 0.25f);
    ggml_tensor * lin = ggml_scale_bias(ctx, x, -0.08f, -0.07831542175f);
    return ggml_add(ctx, sp, lin);
}

// Zipformer BiasNorm: x * (mean((x - bias)^2, dim=0)^-0.5 * exp(log_scale))
// x: [C, T], bias: [C], scale = exp(log_scale)
inline ggml_tensor * bias_norm(ggml_context * ctx, ggml_tensor * x, ggml_tensor * bias, float exp_log_scale) {
    ggml_tensor * diff = ggml_sub(ctx, x, bias);
    ggml_tensor * sq = ggml_sqr(ctx, diff);
    ggml_tensor * m = ggml_mean(ctx, sq); // [1, T]
    ggml_tensor * inv = ggml_scale(ctx, ggml_sqrt(ctx, ggml_scale_bias(ctx, m, 1.0f, 1e-20f)), 1.0f);
    // Use div(exp_log_scale, sqrt(m)) via x * (exp_log_scale / sqrt(m)) == div(scale(x, exp_log_scale), sqrt(m))
    return ggml_div(ctx, ggml_scale(ctx, x, exp_log_scale), inv);
}

// Zapformer RmsNorm: x * scale / sqrt(mean(x^2, dim=0) + eps^2)
// x: [C, T]
inline ggml_tensor * zap_rms_norm(ggml_context * ctx, ggml_tensor * x, float scale, float eps) {
    ggml_tensor * sq = ggml_sqr(ctx, x);
    ggml_tensor * m = ggml_mean(ctx, sq); // [1, T]
    ggml_tensor * denom = ggml_sqrt(ctx, ggml_scale_bias(ctx, m, 1.0f, eps * eps));
    return ggml_div(ctx, ggml_scale(ctx, x, scale), denom);
}

// Zero-pad along dim 0 (ne[0]): front zeros, then x, then back zeros.
inline ggml_tensor * zero_pad_dim0(ggml_context * ctx, ggml_tensor * x, int front, int back) {
    if (front <= 0 && back <= 0) return x;
    ggml_tensor * y = x;
    int rem = front;
    while (rem > 0) {
        const int64_t chunk = std::min<int64_t>(rem, y->ne[0]);
        ggml_tensor * head = ggml_view_4d(ctx, y, chunk, y->ne[1], y->ne[2], y->ne[3],
                                          y->nb[1], y->nb[2], y->nb[3], 0);
        ggml_tensor * z = ggml_scale(ctx, ggml_cont(ctx, head), 0.0f);
        y = ggml_concat(ctx, z, y, 0);
        rem -= (int) chunk;
    }
    rem = back;
    while (rem > 0) {
        const int64_t chunk = std::min<int64_t>(rem, y->ne[0]);
        ggml_tensor * tail = ggml_view_4d(ctx, y, chunk, y->ne[1], y->ne[2], y->ne[3],
                                          y->nb[1], y->nb[2], y->nb[3], 0);
        ggml_tensor * z = ggml_scale(ctx, ggml_cont(ctx, tail), 0.0f);
        y = ggml_concat(ctx, y, z, 0);
        rem -= (int) chunk;
    }
    return y;
}

// Zero-pad along dim 1 (ne[1]): front zeros, then x, then back zeros.
inline ggml_tensor * zero_pad_dim1(ggml_context * ctx, ggml_tensor * x, int front, int back) {
    if (front <= 0 && back <= 0) return x;
    ggml_tensor * y = x;
    int rem = front;
    while (rem > 0) {
        const int64_t chunk = std::min<int64_t>(rem, y->ne[1]);
        ggml_tensor * head = ggml_view_4d(ctx, y, y->ne[0], chunk, y->ne[2], y->ne[3],
                                          y->nb[1], y->nb[2], y->nb[3], 0);
        ggml_tensor * z = ggml_scale(ctx, ggml_cont(ctx, head), 0.0f);
        y = ggml_concat(ctx, z, y, 1);
        rem -= (int) chunk;
    }
    rem = back;
    while (rem > 0) {
        const int64_t chunk = std::min<int64_t>(rem, y->ne[1]);
        ggml_tensor * tail = ggml_view_4d(ctx, y, y->ne[0], chunk, y->ne[2], y->ne[3],
                                          y->nb[1], y->nb[2], y->nb[3], 0);
        ggml_tensor * z = ggml_scale(ctx, ggml_cont(ctx, tail), 0.0f);
        y = ggml_concat(ctx, y, z, 1);
        rem -= (int) chunk;
    }
    return y;
}

// Repeat-last-frame padding along dim 1 (ne[1]) for [C, T] tensors.
inline ggml_tensor * repeat_last_pad_dim1(ggml_context * ctx, ggml_tensor * x, int pad) {
    if (pad <= 0) return x;
    const int64_t C = x->ne[0];
    const int64_t T = x->ne[1];
    ggml_tensor * last = ggml_view_2d(ctx, x, C, 1, x->nb[1], (size_t) (T - 1) * x->nb[1]);
    ggml_tensor * y = x;
    for (int i = 0; i < pad; ++i) {
        y = ggml_concat(ctx, y, last, 1);
    }
    return y;
}

// F32 Conv2D via im2col + mul_mat (works on CPU + Metal + CUDA + Vulkan + OpenCL with F32 kernels).
// kernel: [KW, KH, IC, OC] F32, input: [W, H, IC, 1] F32, bias: [OC] F32
// output: [OW, OH, OC, 1] F32
inline ggml_tensor * conv2d_f32(ggml_context * ctx,
                                ggml_tensor * kernel,
                                ggml_tensor * bias,
                                ggml_tensor * input,
                                int sw, int sh, int pw, int ph) {
    ggml_tensor * kf32 = kernel->type == GGML_TYPE_F32 ? kernel : ggml_cast(ctx, kernel, GGML_TYPE_F32);
    ggml_tensor * col = ggml_im2col(ctx, kf32, input, sw, sh, pw, ph, 1, 1, /*is_2D=*/true, GGML_TYPE_F32);
    // col: [KW*KH*IC, OW, OH, 1]
    const int64_t K = col->ne[0];
    const int64_t OW = col->ne[1];
    const int64_t OH = col->ne[2];
    const int64_t OC = kf32->ne[3];
    ggml_tensor * col2d = ggml_reshape_2d(ctx, col, K, OW * OH);
    ggml_tensor * k2d = ggml_reshape_2d(ctx, kf32, K, OC);
    // mul_mat(col2d[K, OW*OH], k2d[K, OC]) -> [OW*OH, OC]
    ggml_tensor * out = ggml_mul_mat(ctx, col2d, k2d);
    out = ggml_reshape_4d(ctx, out, OW, OH, OC, 1);
    if (bias) {
        out = ggml_add(ctx, out, ggml_reshape_4d(ctx, bias, 1, 1, OC, 1));
    }
    return out;
}

// Depthwise 1D convolution via ggml_conv_2d_dw_direct on planar [T, 1, C, 1].
// input: [T_in, C] F32 (time fastest, channel dim 1), kernel: [K, 1, C] F32, bias: [C] or null.
// output: [T_out, C] F32 where T_out = T_in + 2*pad - K + 1.
inline ggml_tensor * dw_conv1d_planar(ggml_context * ctx,
                                      ggml_tensor * kernel,
                                      ggml_tensor * bias,
                                      ggml_tensor * input_tc,
                                      int pad) {
    const int64_t T = input_tc->ne[0];
    const int64_t C = input_tc->ne[1];
    const int64_t K = kernel->ne[0];
    ggml_tensor * k4 = ggml_reshape_4d(ctx, kernel, K, 1, 1, C);
    ggml_tensor * x4 = ggml_reshape_4d(ctx, input_tc, T, 1, C, 1);
    ggml_tensor * y4 = ggml_conv_2d_dw_direct(ctx, k4, x4, 1, 1, pad, 0, 1, 1);
    ggml_tensor * y = ggml_reshape_2d(ctx, y4, y4->ne[0], C);
    if (bias) {
        y = ggml_add(ctx, y, ggml_reshape_2d(ctx, bias, 1, C));
    }
    return y;
}

// Relative-to-absolute position shift (Icefall Zipformer & Zapformer rel_pos).
// Input pos_scores: [seq_len2, seq_len, num_heads] where seq_len2 = 2*seq_len + left_context - 1.
// Output: [k_len, seq_len, num_heads] where k_len = seq_len + left_context,
//         out[j, t, h] = in[(seq_len - 1 - t) + j, t, h].
inline ggml_tensor * rel_pos_shift(ggml_context * ctx, ggml_tensor * pos_scores, int seq_len, int left_context) {
    if (seq_len <= 1) {
        return pos_scores;
    }
    const int64_t k_len = (int64_t) seq_len + (int64_t) left_context;
    const int64_t H = pos_scores->ne[2];
    const size_t elem_size = ggml_element_size(pos_scores);
    const size_t nb0 = elem_size;
    const size_t nb1 = pos_scores->nb[1] - nb0; // step t -> t+1 moves -1 along dim0
    const size_t nb2 = pos_scores->nb[2];
    const size_t offset = (size_t) (seq_len - 1) * nb0;
    ggml_tensor * shifted = ggml_view_3d(ctx, pos_scores, k_len, seq_len, H, nb1, nb2, offset);
    return ggml_cont(ctx, shifted);
}

// Compute Zipformer CompactRelPositionalEncoding table on host.
// Returns [pos_dim, 2*T + left_context - 1] (ggml ne[0]=pos_dim, ne[1]=seq_len2).
inline std::vector<float> compute_compact_rel_pos(int pos_dim, int T, int left_context) {
    if (pos_dim < 2 || T <= 0 || left_context < 0) {
        throw std::runtime_error("tinyasr: invalid compute_compact_rel_pos arguments");
    }
    const int total = T + left_context;
    const int seq_len2 = 2 * T + left_context - 1;
    // Matches Zipformer2 CompactRelPositionalEncoding:
    // pe covers offsets [-(total - 1), ..., +(total - 1)], and forward slices
    // offsets from -(total - 1) up to +(T - 1), inclusive!
    // Wait: let's check indices:
    // pe_len = 2*total - 1, center = total - 1 (offset 0).
    // start_pos = center - (T + left_context) + 1 = 0  -> offset = -(total - 1)
    // end_pos   = center + T                           -> last index = center + T - 1 -> offset = +(T - 1)
    // Length = T + left_context + T - 1 = 2*T + left_context - 1.
    const double compression_length = std::sqrt((double) pos_dim);
    const double log_cl = std::log(compression_length);
    const double length_scale = (double) pos_dim / (2.0 * 3.14159265358979323846);
    const int half = pos_dim / 2;

    std::vector<float> out((size_t) seq_len2 * (size_t) pos_dim, 0.0f);
    for (int i = 0; i < seq_len2; ++i) {
        const double x = (double) (i - (total - 1));
        const double sign = (x > 0.0) ? 1.0 : ((x < 0.0) ? -1.0 : 0.0);
        const double x_comp = compression_length * sign * (std::log(std::abs(x) + compression_length) - log_cl);
        const double x_atan = std::atan(x_comp / length_scale);
        float * row = out.data() + (size_t) i * (size_t) pos_dim;
        for (int f = 0; f < half; ++f) {
            const double ang = x_atan * (double) (f + 1);
            row[2 * f]     = (float) std::cos(ang);
            row[2 * f + 1] = (float) std::sin(ang);
        }
        row[pos_dim - 1] = 1.0f; // bias channel
    }
    return out;
}

// Compute Zapformer AngularFreqBasis triangular Fourier basis on host.
// Returns [2*num_freqs, 2*T + left_context - 1] (ggml ne[0]=2*num_freqs, ne[1]=seq_len2).
inline std::vector<float> compute_angular_freq_basis(int num_freqs, int T, int left_context,
                                                     double low_freq_factor = 0.001) {
    if (num_freqs < 2 || T <= 0 || left_context < 0) {
        throw std::runtime_error("tinyasr: invalid compute_angular_freq_basis arguments");
    }
    constexpr double PI = 3.14159265358979323846;
    const double log_lo = std::log(low_freq_factor);
    const double log_hi = std::log(1.0 + low_freq_factor);
    std::vector<double> C((size_t) num_freqs);
    for (int f = 0; f < num_freqs; ++f) {
        const double frac = (num_freqs > 1) ? (double) f / (double) (num_freqs - 1) : 0.0;
        C[(size_t) f] = PI * (std::exp(log_lo + frac * (log_hi - log_lo)) - low_freq_factor);
    }
    C[0] = 0.0;

    std::vector<double> W_l((size_t) num_freqs);
    std::vector<double> W_r((size_t) num_freqs);
    for (int f = 0; f < num_freqs; ++f) {
        W_l[(size_t) f] = (f == 0) ? (C[1] - C[0]) : (C[(size_t) f] - C[(size_t) (f - 1)]);
        W_r[(size_t) f] = (f == num_freqs - 1) ? (C[(size_t) (num_freqs - 1)] - C[(size_t) (num_freqs - 2)])
                                               : (C[(size_t) (f + 1)] - C[(size_t) f]);
    }

    const int seq_len2 = 2 * T + left_context - 1;
    const int t_start = -(T + left_context - 1);
    std::vector<float> out((size_t) seq_len2 * (size_t) (2 * num_freqs));

    // Layout per time offset: [re[0..num_freqs-1], im[0..num_freqs-1]] (contiguous cos then sin).
    for (int idx = 0; idx < seq_len2; ++idx) {
        const double t = (double) (t_start + idx);
        float * row = out.data() + (size_t) idx * (size_t) (2 * num_freqs);
        if (t == 0.0) {
            for (int f = 0; f < num_freqs; ++f) {
                row[f] = 1.0f;
                row[num_freqs + f] = 0.0f;
            }
        } else {
            const double t2 = t * t;
            for (int f = 0; f < num_freqs; ++f) {
                const double c = C[(size_t) f];
                const double wl = W_l[(size_t) f];
                const double wr = W_r[(size_t) f];
                const double sf = 0.5 * (wr + wl);
                const double ang = c * t;
                const double ang_r = (c - wr) * t;
                const double ang_l = (c + wl) * t;
                const double re = ((std::cos(ang) - std::cos(ang_r)) / (wr * t2) +
                                   (std::cos(ang) - std::cos(ang_l)) / (wl * t2)) / sf;
                const double im = ((std::sin(ang) - std::sin(ang_r)) / (wr * t2) +
                                   (std::sin(ang) - std::sin(ang_l)) / (wl * t2)) / sf;
                row[f] = (float) re;
                row[num_freqs + f] = (float) im;
            }
        }
    }
    return out;
}

} // namespace parakeet::tinyasr::detail
