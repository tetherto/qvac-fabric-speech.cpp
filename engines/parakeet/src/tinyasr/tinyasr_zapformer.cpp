#include "tinyasr/tinyasr_encoder.h"
#include "tinyasr/tinyasr_ops.h"

#include "backend_util.h"
#include "fit_util.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <utility>

namespace parakeet::tinyasr::detail {
namespace {

[[noreturn]] void fail(const std::string & msg) {
    throw std::runtime_error("tinyasr zapformer: " + msg);
}

struct GraphHostInput {
    ggml_tensor * tensor = nullptr;
    std::vector<float> data;
};

struct GraphHostOutput {
    ggml_tensor * tensor = nullptr;
    std::vector<float> * dst = nullptr;
};

struct ZapScheduler {
    ggml_backend_sched_t sched = nullptr;
    ggml_backend_t cpu_for_threads = nullptr;
    int n_threads = 4;

    ZapScheduler(const TinyAsrModel & model, size_t max_nodes)
        : n_threads(model.n_threads()) {
        ggml_backend_t backends[2] = { model.backend(), nullptr };
        int count = 1;
        if (model.cpu_backend()) {
            backends[count++] = model.cpu_backend();
            cpu_for_threads = model.cpu_backend();
        } else {
            cpu_for_threads = model.backend();
        }
        sched = ggml_backend_sched_new(backends, nullptr, count, max_nodes, false, false);
        if (!sched) fail("failed to initialize ggml backend scheduler");
    }

    ~ZapScheduler() {
        if (sched) ggml_backend_sched_free(sched);
    }

    static void run_with_sched(ggml_backend_sched_t s, ggml_backend_t cpu_threads, int threads,
                               ggml_cgraph * gf, const std::vector<GraphHostInput> & inputs,
                               const std::vector<GraphHostOutput> & outputs) {
        ggml_backend_sched_reset(s);
        if (!ggml_backend_sched_alloc_graph(s, gf)) {
            fail("ggml_backend_sched_alloc_graph failed");
        }
        for (const auto & in : inputs) {
            if (!in.data.empty()) {
                ggml_backend_tensor_set(in.tensor, in.data.data(), 0, in.data.size() * sizeof(float));
            }
        }
        ::parakeet::backend_set_n_threads(cpu_threads, threads);
        if (ggml_backend_sched_graph_compute(s, gf) != GGML_STATUS_SUCCESS) {
            fail("ggml_backend_sched_graph_compute failed");
        }
        for (const auto & out : outputs) {
            const size_t n = (size_t) ggml_nelements(out.tensor);
            out.dst->resize(n);
            if (n > 0) {
                ggml_backend_tensor_get(out.tensor, out.dst->data(), 0, n * sizeof(float));
            }
        }
    }

    void run(ggml_cgraph * gf, const std::vector<GraphHostInput> & inputs,
             const std::vector<GraphHostOutput> & outputs) {
        run_with_sched(sched, cpu_for_threads, n_threads, gf, inputs, outputs);
    }

    EncoderMemory measure(ggml_cgraph * gf, ggml_context * graph_ctx) {
        ::parakeet::backend_set_n_threads(cpu_for_threads, n_threads);
        size_t sizes[2] = { 0, 0 };
        if (!ggml_backend_sched_reserve_size(sched, gf, sizes)) {
            fail("scheduler measurement failed");
        }
        EncoderMemory mem;
        mem.device_bytes = sizes[0];
        mem.host_compute_bytes = sizes[1];
        mem.host_bytes = fitutil::sat_add(
            (uint64_t) ggml_backend_sched_get_host_size(sched),
            fitutil::sat_add((uint64_t) ggml_get_mem_size(graph_ctx), (uint64_t) ggml_context_overhead()));
        mem.cpu_work_bytes = ggml_backend_sched_get_work_size(sched, cpu_for_threads);
        return mem;
    }
};

// Zapformer downsample_by: [C, T] -> [C * ds, T / ds]
// Because ggml layout is [C, T] (channel fastest, then time), reshaping directly
// to [C * ds, T / ds] concatenates consecutive ds frames along channel dim —
// identical to PyTorch (T/ds, ds, B, C) -> (T/ds, B, ds*C)!
ggml_tensor * zap_downsample_by(ggml_context * ctx, ggml_tensor * x, int ds) {
    if (ds == 1) return x;
    const int64_t C = x->ne[0];
    const int64_t T = x->ne[1];
    return ggml_reshape_2d(ctx, x, C * ds, T / ds);
}

// Zapformer upsample_by: [C * ds, T / ds] -> [C, T]
ggml_tensor * zap_upsample_by(ggml_context * ctx, ggml_tensor * x, int ds) {
    if (ds == 1) return x;
    const int64_t C_full = x->ne[0];
    const int64_t T_ds = x->ne[1];
    return ggml_reshape_2d(ctx, x, C_full / ds, T_ds * ds);
}

// Zapformer FeedforwardModule: out_proj(SiLU(in_proj(x)))
ggml_tensor * zap_ffn(ggml_context * ctx, ggml_tensor * x,
                      ggml_tensor * in_w, ggml_tensor * in_b,
                      ggml_tensor * out_w, ggml_tensor * out_b) {
    ggml_tensor * h = linear(ctx, x, in_w, in_b);
    h = ggml_silu(ctx, h);
    return linear(ctx, h, out_w, out_b);
}

// Zapformer causal WeightedMean (offline & streaming).
// x: [C, T], weights: [C]
// Offline: cumsum(x, time) / (1..T) * weights
// Streaming: (cumsum(x, time) + cached_sum) / (cached_frames + 1..T) * weights
ggml_tensor * zap_causal_weighted_mean(ggml_context * ctx, ggml_tensor * x, ggml_tensor * weights,
                                       ggml_tensor * cached_sum_in, // [1, C] or null
                                       int64_t cached_frames,
                                       ggml_tensor ** cached_sum_out, // [1, C] or null
                                       std::vector<GraphHostInput> * host_inputs) {
    const int C = (int) x->ne[0];
    const int T = (int) x->ne[1];

    // Transpose [C, T] -> [T, C] so ggml_cumsum runs along dim0 (time).
    ggml_tensor * xt = ggml_cont(ctx, ggml_transpose(ctx, x)); // [T, C]
    ggml_tensor * cs = ggml_cumsum(ctx, xt);                   // [T, C]
    if (cached_sum_in) {
        cs = ggml_add(ctx, cs, cached_sum_in);                 // broadcast [1, C] over [T, C]
        if (cached_sum_out) {
            *cached_sum_out = ggml_cont(ctx, ggml_view_2d(ctx, cs, 1, C, cs->nb[1],
                                                          (size_t) (T - 1) * ggml_element_size(cs)));
        }
    }

    ggml_tensor * inv_t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, T, 1);
    ggml_set_input(inv_t);
    if (host_inputs) {
        std::vector<float> inv_frames((size_t) T);
        for (int t = 0; t < T; ++t) {
            inv_frames[(size_t) t] = 1.0f / (float) (cached_frames + t + 1);
        }
        host_inputs->push_back({ inv_t, std::move(inv_frames) });
    }

    ggml_tensor * mean_tc = ggml_mul(ctx, cs, inv_t);                  // [T, C]
    ggml_tensor * mean_ct = ggml_cont(ctx, ggml_transpose(ctx, mean_tc)); // [C, T]
    return ggml_mul(ctx, mean_ct, weights);
}

// Zapformer CausalSequenceNorm (offline & streaming).
// x: [C, T]
// Offline: stats = cumsum(mean(x^2)) + ballast; len = ballast_frames + 1..T
// Streaming: stats = cumsum(mean(x^2)) + cached_stats; len = cached_len + 1..T
ggml_tensor * zap_causal_seq_norm(ggml_context * ctx, ggml_tensor * x,
                                  float scale, float offset,
                                  float init_stats, float init_len,
                                  ggml_tensor ** next_stats_out,
                                  std::vector<GraphHostInput> * host_inputs) {
    const int T = (int) x->ne[1];
    ggml_tensor * sq = ggml_sqr(ctx, x);
    ggml_tensor * m = ggml_mean(ctx, sq);               // [1, T]
    ggml_tensor * m1d = ggml_reshape_1d(ctx, m, T);     // [T]
    ggml_tensor * cs = ggml_cumsum(ctx, m1d);           // [T]
    ggml_tensor * stats = ggml_scale_bias(ctx, cs, 1.0f, init_stats); // [T]

    if (next_stats_out) {
        *next_stats_out = ggml_cont(ctx, ggml_view_1d(ctx, stats, 1, (size_t) (T - 1) * ggml_element_size(stats)));
    }

    ggml_tensor * len_t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, T);
    ggml_set_input(len_t);
    if (host_inputs) {
        std::vector<float> lens((size_t) T);
        for (int t = 0; t < T; ++t) {
            lens[(size_t) t] = init_len + (float) (t + 1);
        }
        host_inputs->push_back({ len_t, std::move(lens) });
    }

    ggml_tensor * ratio = ggml_div(ctx, len_t, stats);
    ggml_tensor * scales = ggml_scale_bias(ctx, ggml_sqrt(ctx, ratio), scale, offset); // [T]
    return ggml_mul(ctx, x, ggml_reshape_2d(ctx, scales, 1, T));
}

// Zapformer MultiheadRelPosGatedSelfAttention (offline & streaming)
ggml_tensor * zap_self_attn(ggml_context * ctx, ggml_tensor * x_qkp, ggml_tensor * x_vg,
                            const ZapformerLayerWeights & ly,
                            int num_heads, int q_dim, int v_dim, int p_dim, int num_freqs,
                            ggml_tensor * freq_basis,       // [2*num_freqs, seq_len2]
                            ggml_tensor * attn_mask,        // [k_len, T] or [k_len, 1] or null
                            ggml_tensor * cached_key_in,    // [H*QD, L] or null
                            ggml_tensor * cached_val_in,    // [H*VD, L] or null
                            ggml_tensor * cached_wm_in,     // [1, H*VD] or null
                            int64_t cached_wm_frames,
                            ggml_tensor ** cached_key_out,
                            ggml_tensor ** cached_val_out,
                            ggml_tensor ** cached_wm_out,
                            std::vector<GraphHostInput> * host_inputs) {
    const int T = (int) x_qkp->ne[1];
    const int Q_tot = num_heads * q_dim;
    const int P_tot = num_heads * p_dim;
    const int V_tot = num_heads * v_dim;
    const int L = cached_key_in ? (int) cached_key_in->ne[1] : 0;

    ggml_tensor * qkp_norm = zap_rms_norm(ctx, x_qkp, ly.sa_norm_scale, ly.sa_norm_eps);
    ggml_tensor * qkp = linear(ctx, qkp_norm, ly.sa_qkp_w, ly.sa_qkp_b); // [2*Q_tot + P_tot, T]
    const size_t nb1 = qkp->nb[1];
    const size_t esz = ggml_element_size(qkp);

    ggml_tensor * q = ggml_cont(ctx, ggml_view_2d(ctx, qkp, Q_tot, T, nb1, 0));
    ggml_tensor * k = ggml_scale(ctx, ggml_cont(ctx, ggml_view_2d(ctx, qkp, Q_tot, T, nb1, (size_t) Q_tot * esz)),
                                 1.0f / std::sqrt((float) q_dim));
    ggml_tensor * p = ggml_cont(ctx, ggml_view_2d(ctx, qkp, P_tot, T, nb1, (size_t) (2 * Q_tot) * esz));

    int k_len = T;
    if (cached_key_in) {
        k = ggml_concat(ctx, cached_key_in, k, 1); // [Q_tot, L + T]
        k_len = L + T;
        if (cached_key_out) {
            *cached_key_out = ggml_cont(ctx, ggml_view_2d(ctx, k, Q_tot, L, k->nb[1],
                                                          (size_t) (k_len - L) * k->nb[1]));
        }
    }

    ggml_tensor * qh = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_3d(ctx, q, q_dim, num_heads, T), 0, 2, 1, 3));
    ggml_tensor * kh = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_3d(ctx, k, q_dim, num_heads, k_len), 0, 2, 1, 3));
    ggml_tensor * ph = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_3d(ctx, p, p_dim, num_heads, T), 0, 2, 1, 3));

    ggml_tensor * scores = ggml_mul_mat(ctx, kh, qh); // [k_len, T, H]

    // RelPosScores: weight [2F, PD, H] x basis [2F, seq_len2] -> [PD, seq_len2, H]
    const int seq_len2 = (int) freq_basis->ne[1];
    ggml_tensor * rw2d = ggml_reshape_2d(ctx, ly.sa_rpos_w, 2 * num_freqs, p_dim * num_heads);
    ggml_tensor * rx = ggml_mul_mat(ctx, rw2d, freq_basis); // [PD*H, seq_len2]
    ggml_tensor * rx3 = ggml_reshape_3d(ctx, rx, p_dim, num_heads, seq_len2);
    ggml_tensor * rxh = ggml_cont(ctx, ggml_permute(ctx, rx3, 0, 2, 1, 3)); // [PD, seq_len2, H]
    ggml_tensor * pscores = ggml_mul_mat(ctx, rxh, ph); // [seq_len2, T, H]
    pscores = rel_pos_shift(ctx, pscores, T, L); // [k_len, T, H]

    scores = ggml_add(ctx, scores, pscores);
    ggml_tensor * aw = ggml_soft_max_ext(ctx, scores, attn_mask, 1.0f, 0.0f); // [k_len, T, H]

    // Value & gating
    ggml_tensor * vg = linear(ctx, x_vg, ly.sa_vg_w, ly.sa_vg_b); // [3*V_tot, T]
    const size_t vnb1 = vg->nb[1];
    ggml_tensor * v     = ggml_cont(ctx, ggml_view_2d(ctx, vg, V_tot, T, vnb1, 0));
    ggml_tensor * g_in  = ggml_cont(ctx, ggml_view_2d(ctx, vg, V_tot, T, vnb1, (size_t) V_tot * esz));
    ggml_tensor * g_out = ggml_cont(ctx, ggml_view_2d(ctx, vg, V_tot, T, vnb1, (size_t) (2 * V_tot) * esz));

    v = ggml_mul(ctx, v, ggml_sigmoid(ctx, g_in));

    ggml_tensor * wm = zap_causal_weighted_mean(ctx, v, ly.sa_wm, cached_wm_in, cached_wm_frames,
                                                cached_wm_out, host_inputs);

    ggml_tensor * v_full = v;
    if (cached_val_in) {
        v_full = ggml_concat(ctx, cached_val_in, v, 1); // [V_tot, L + T]
        if (cached_val_out) {
            *cached_val_out = ggml_cont(ctx, ggml_view_2d(ctx, v_full, V_tot, L, v_full->nb[1],
                                                          (size_t) (k_len - L) * v_full->nb[1]));
        }
    }

    ggml_tensor * v3 = ggml_reshape_3d(ctx, v_full, v_dim, num_heads, k_len);
    ggml_tensor * vt = ggml_cont(ctx, ggml_permute(ctx, v3, 1, 2, 0, 3)); // [k_len, VD, H]
    ggml_tensor * av = ggml_mul_mat(ctx, vt, aw); // [VD, T, H]
    av = ggml_cont(ctx, ggml_permute(ctx, av, 0, 2, 1, 3)); // [VD, H, T]
    av = ggml_reshape_2d(ctx, av, V_tot, T);

    av = ggml_add(ctx, av, wm);
    av = ggml_mul(ctx, av, ggml_sigmoid(ctx, g_out));
    return linear(ctx, av, ly.sa_out_w, ly.sa_out_b);
}

// Zapformer causal ConvolutionModule (offline & streaming)
ggml_tensor * zap_conv_module(ggml_context * ctx, ggml_tensor * x,
                              const ZapformerLayerWeights & ly,
                              int dim, int kernel,
                              ggml_tensor * cached_conv_in,   // [kernel-1, dim] or null
                              ggml_tensor * cached_wm_in,     // [1, dim] or null
                              int64_t cached_wm_frames,
                              ggml_tensor ** cached_conv_out,
                              ggml_tensor ** cached_wm_out,
                              ggml_tensor * valid_mask_ct,    // [1, T] (1 valid, 0 padded) or null
                              std::vector<GraphHostInput> * host_inputs) {
    const int T = (int) x->ne[1];
    const int left_pad = kernel - 1;

    // in_proj(3.0 * x) -> x, y
    ggml_tensor * proj = linear(ctx, ggml_scale(ctx, x, 3.0f), ly.conv_in_w, ly.conv_in_b); // [2*dim, T]
    const size_t nb1 = proj->nb[1];
    const size_t esz = ggml_element_size(proj);
    ggml_tensor * xc = ggml_cont(ctx, ggml_view_2d(ctx, proj, dim, T, nb1, 0));
    ggml_tensor * y  = ggml_sigmoid(ctx, ggml_cont(ctx, ggml_view_2d(ctx, proj, dim, T, nb1, (size_t) dim * esz)));

    if (valid_mask_ct) {
        xc = ggml_mul(ctx, xc, valid_mask_ct);
    }

    ggml_tensor * wm = zap_causal_weighted_mean(ctx, xc, ly.conv_wm, cached_wm_in, cached_wm_frames,
                                                cached_wm_out, host_inputs);

    ggml_tensor * xt = ggml_cont(ctx, ggml_transpose(ctx, xc)); // [T, dim]
    ggml_tensor * x_cat = nullptr;
    if (cached_conv_in) {
        x_cat = ggml_concat(ctx, cached_conv_in, xt, 0); // [left_pad + T, dim]
        const int tot = left_pad + T;
        if (cached_conv_out) {
            *cached_conv_out = ggml_cont(ctx, ggml_view_2d(ctx, x_cat, left_pad, dim, x_cat->nb[1],
                                                           (size_t) (tot - left_pad) * ggml_element_size(x_cat)));
        }
    } else {
        x_cat = zero_pad_dim0(ctx, xt, left_pad, 0); // [left_pad + T, dim]
    }

    ggml_tensor * dw = dw_conv1d_planar(ctx, ly.conv_dw_w, nullptr, x_cat, /*pad=*/0); // [T, dim]
    dw = ggml_cont(ctx, ggml_transpose(ctx, dw)); // [dim, T]

    ggml_tensor * out = ggml_mul(ctx, ggml_add(ctx, dw, wm), y);
    out = ggml_silu(ctx, out);
    return linear(ctx, out, ly.conv_out_w, ly.conv_out_b);
}

// Zapformer Conv2dSubsampling (causal ConvNeXt, Swash activation, 0.15x output scale)
ggml_tensor * zap_subsampling(ggml_context * ctx, const TinyAsrModel & model,
                              ggml_tensor * fbank_in, int lang_id,
                              ggml_tensor * cn_cache_in,   // [19, 6, 128, 1] or null (offline)
                              ggml_tensor ** cn_cache_out, // updated [19, 6, 128, 1] or null
                              std::vector<GraphHostInput> * host_inputs) {
    const auto & sub = model.subsampling();

    ggml_tensor * x = conv2d_f32(ctx, sub.conv0_w, sub.conv0_b, fbank_in, /*sw=*/1, /*sh=*/1, /*pw=*/1, /*ph=*/0);
    x = swash(ctx, x);
    x = conv2d_f32(ctx, sub.conv1_w, sub.conv1_b, x, /*sw=*/2, /*sh=*/2, /*pw=*/0, /*ph=*/0);
    x = swash(ctx, x);
    x = conv2d_f32(ctx, sub.conv2_w, sub.conv2_b, x, /*sw=*/2, /*sh=*/1, /*pw=*/0, /*ph=*/0);
    x = swash(ctx, x);
    // x: [W=19, H=T_50, C=128, 1]
    const int W = (int) x->ne[0];
    const int T_50 = (int) x->ne[1];
    const int C = (int) x->ne[2];
    const int left_pad = 6;

    ggml_tensor * bypass = x;
    ggml_tensor * x_cat = nullptr;
    if (cn_cache_in) {
        x_cat = ggml_concat(ctx, cn_cache_in, x, 1); // [19, 6 + T_50, 128, 1]
        if (cn_cache_out) {
            *cn_cache_out = ggml_cont(ctx, ggml_view_4d(ctx, x_cat, W, left_pad, C, 1,
                                                        x_cat->nb[1], x_cat->nb[2], x_cat->nb[3],
                                                        (size_t) T_50 * x_cat->nb[1]));
        }
    } else {
        x_cat = zero_pad_dim1(ctx, x, left_pad, 0); // [19, 6 + T_50, 128, 1]
    }

    ggml_tensor * dw = ggml_conv_2d_dw_direct(ctx, sub.cn_dw_w, x_cat, 1, 1, /*pw=*/3, /*ph=*/0, 1, 1);
    dw = ggml_add(ctx, dw, ggml_reshape_4d(ctx, sub.cn_dw_b, 1, 1, C, 1));

    // Pointwise conv1 -> Swash -> pointwise conv2 + residual
    ggml_tensor * dw_c = ggml_cont(ctx, ggml_permute(ctx, dw, 1, 2, 0, 3)); // [C, W, T_50, 1]
    ggml_tensor * h = linear(ctx, ggml_reshape_2d(ctx, dw_c, C, (int64_t) W * T_50), sub.cn_pw1_w, sub.cn_pw1_b);
    h = swash(ctx, h);
    h = linear(ctx, h, sub.cn_pw2_w, sub.cn_pw2_b);
    h = ggml_reshape_4d(ctx, h, C, W, T_50, 1);

    ggml_tensor * bypass_c = ggml_cont(ctx, ggml_permute(ctx, bypass, 1, 2, 0, 3));
    h = ggml_add(ctx, bypass_c, h);
    ggml_tensor * h_wct = ggml_cont(ctx, ggml_permute(ctx, h, 1, 0, 2, 3)); // [W, C, T_50, 1]
    ggml_tensor * flat = ggml_reshape_2d(ctx, h_wct, (int64_t) W * C, T_50);

    ggml_tensor * out = ggml_scale(ctx, linear(ctx, flat, sub.out_w, sub.out_b), 0.15f);

    const auto & dj = model.dj();
    if (!dj.lang_embed.empty() && lang_id >= 0 && lang_id < dj.lang_embed_rows) {
        const int d0 = dj.lang_embed_dim;
        ggml_tensor * le = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, d0);
        ggml_set_input(le);
        if (host_inputs) {
            const float * row = dj.lang_embed.data() + (size_t) lang_id * (size_t) d0;
            host_inputs->push_back({ le, std::vector<float>(row, row + d0) });
        }
        out = ggml_add(ctx, out, le);
    }
    return out;
}

std::vector<float> make_zap_chunk_attn_mask(int T_s, int chunk_s, int left_chunks, int valid_s) {
    std::vector<float> mask((size_t) T_s * (size_t) T_s, 0.0f);
    for (int t = 0; t < T_s; ++t) {
        const int tc = chunk_s > 0 ? (t / chunk_s) : 0;
        for (int s = 0; s < T_s; ++s) {
            bool masked = (s >= valid_s);
            if (!masked && chunk_s > 0) {
                const int sc = s / chunk_s;
                if (sc > tc || (left_chunks >= 0 && sc < tc - left_chunks)) {
                    masked = true;
                }
            }
            if (masked) {
                mask[(size_t) t * (size_t) T_s + (size_t) s] = -1000.0f;
            }
        }
    }
    return mask;
}

} // namespace

std::vector<float> zapformer_encode_offline(const TinyAsrModel & model,
                                            const float * fbank,
                                            int n_frames,
                                            int lang_id,
                                            int & out_frames,
                                            int chunk_size,
                                            const std::atomic<uint64_t> * cancel_gen,
                                            uint64_t start_gen) {
    out_frames = 0;
    if (!fbank || n_frames < 9) {
        return {};
    }
    if (cancel_gen && cancel_gen->load(std::memory_order_relaxed) != start_gen) return {};

    const auto & cfg = model.config();
    const int orig_T_50 = (n_frames - 7) / 2;
    if (orig_T_50 <= 0) return {};

    const int ds_lcm = cfg.lcm_downsampling_factor();
    const int pad_50 = (ds_lcm > 1) ? ((-orig_T_50 % ds_lcm + ds_lcm) % ds_lcm) : 0;

    const int max_nodes = 16384 + cfg.total_layers() * 640;
    const size_t ctx_bytes = (size_t) max_nodes * ggml_tensor_overhead() + ggml_graph_overhead_custom(max_nodes, false);
    ggml_context * ctx = ggml_init({ ctx_bytes, nullptr, true });
    if (!ctx) fail("graph context allocation failed");

    std::vector<float> result;
    try {
        ggml_cgraph * gf = ggml_new_graph_custom(ctx, max_nodes, false);
        std::vector<GraphHostInput> host_inputs;
        std::vector<GraphHostOutput> host_outputs;

        ggml_tensor * fb_in = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, cfg.n_mels, n_frames, 1, 1);
        ggml_set_input(fb_in);
        host_inputs.push_back({ fb_in, std::vector<float>(fbank, fbank + (size_t) n_frames * (size_t) cfg.n_mels) });

        ggml_tensor * x = zap_subsampling(ctx, model, fb_in, lang_id, nullptr, nullptr, &host_inputs);
        if (pad_50 > 0) {
            x = repeat_last_pad_dim1(ctx, x, pad_50);
        }

        const int left_chunks = (chunk_size > 0) ? std::max(1, cfg.left_context_frames / chunk_size) : -1;

        for (int s = 0; s < cfg.n_stacks; ++s) {
            const int d = cfg.encoder_dim[(size_t) s];
            const int ds = cfg.downsampling_factor[(size_t) s];
            const int nl = cfg.num_encoder_layers[(size_t) s];
            const int H = cfg.num_heads[(size_t) s];
            const int qd = cfg.query_head_dim[(size_t) s];
            const int vd = cfg.value_head_dim[(size_t) s];
            const int pd = cfg.pos_head_dim[(size_t) s];
            const int kernel = cfg.cnn_module_kernel[(size_t) s];
            const auto & st = model.zap_stacks()[(size_t) s];

            x = zap_downsample_by(ctx, x, ds); // [d0*ds, T_s]
            const int T_s = (int) x->ne[1];
            const int chunk_s = (chunk_size > 0) ? (chunk_size / ds) : -1;
            const int valid_s = (orig_T_50 + ds - 1) / ds;

            ggml_tensor * x_orig_fulldim = x;
            ggml_tensor * src = ggml_mul_mat(ctx, st.proj_w, x); // [d, T_s]
            ggml_tensor * src_with_bypass = ggml_scale(ctx, src, st.residual_scales[0]);
            src = ggml_scale(ctx, src, st.input_scale);

            // Shared AngularFreqBasis for this stack: [2*num_freqs, 2*T_s - 1]
            ggml_tensor * basis = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2 * cfg.num_freqs, 2 * T_s - 1);
            ggml_set_input(basis);
            host_inputs.push_back({ basis, compute_angular_freq_basis(cfg.num_freqs, T_s, /*left=*/0) });

            ggml_tensor * attn_mask = nullptr;
            if (chunk_s > 0 || valid_s < T_s) {
                attn_mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, T_s, T_s);
                ggml_set_input(attn_mask);
                host_inputs.push_back({ attn_mask, make_zap_chunk_attn_mask(T_s, chunk_s, left_chunks, valid_s) });
            }

            ggml_tensor * valid_mask_ct = nullptr;
            if (valid_s < T_s) {
                std::vector<float> vm((size_t) T_s, 1.0f);
                for (int i = valid_s; i < T_s; ++i) vm[(size_t) i] = 0.0f;
                valid_mask_ct = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, T_s);
                ggml_set_input(valid_mask_ct);
                host_inputs.push_back({ valid_mask_ct, std::move(vm) });
            }

            for (int l = 0; l < nl; ++l) {
                const auto & ly = st.layers[(size_t) l];
                ggml_tensor * src_orig = src;
                ggml_tensor * src_pre_ff1 = src;

                src = ggml_add(ctx, src, zap_ffn(ctx, src, ly.ff1_in_w, ly.ff1_in_b, ly.ff1_out_w, ly.ff1_out_b));

                src = ggml_add(ctx, src, zap_self_attn(ctx, src_pre_ff1, src, ly, H, qd, vd, pd, cfg.num_freqs,
                                                       basis, attn_mask,
                                                       nullptr, nullptr, nullptr, 0,
                                                       nullptr, nullptr, nullptr, &host_inputs));

                if (ly.has_conv) {
                    src = ggml_add(ctx, src, zap_conv_module(ctx, src, ly, d, kernel,
                                                             nullptr, nullptr, 0,
                                                             nullptr, nullptr, valid_mask_ct, &host_inputs));
                    src = ggml_add(ctx, src, zap_ffn(ctx, src, ly.ff2_in_w, ly.ff2_in_b, ly.ff2_out_w, ly.ff2_out_b));
                }

                // src = src_orig + 0.25 * (src - src_orig)
                src = ggml_add(ctx, src_orig, ggml_scale(ctx, ggml_sub(ctx, src, src_orig), 0.25f));

                const float bf = 100.0f * std::fabs(ly.norm_ballast_frames);
                const float ballast = bf * ly.norm_ballast_rms * ly.norm_ballast_rms;
                src = zap_causal_seq_norm(ctx, src, ly.norm_scale, ly.norm_offset, ballast, bf, nullptr, &host_inputs);
                src = ggml_clamp(ctx, src, -5.0f, 5.0f);

                src_with_bypass = ggml_add(ctx, src_with_bypass, ggml_scale(ctx, src, st.residual_scales[(size_t) (l + 1)]));
            }

            // x = x_orig_fulldim + proj^T(src_with_bypass)
            // proj_w is [full_dim, d] -> transpose is [d, full_dim] -> mul_mat([d, full_dim], [d, T_s]) -> [full_dim, T_s]
            ggml_tensor * proj_t = ggml_cont(ctx, ggml_transpose(ctx, st.proj_w));
            x = ggml_add(ctx, x_orig_fulldim, ggml_mul_mat(ctx, proj_t, src_with_bypass));
            x = zap_upsample_by(ctx, x, ds);
        }

        const int od = cfg.output_downsampling_factor;
        x = zap_downsample_by(ctx, x, od);
        const int target_out = (orig_T_50 + od - 1) / od;
        if ((int) x->ne[1] > target_out) {
            x = ggml_cont(ctx, ggml_view_2d(ctx, x, x->ne[0], target_out, x->nb[1], 0));
        }
        ggml_tensor * out = zap_rms_norm(ctx, x, model.zap_out_norm_scale(), model.zap_out_norm_eps());
        ggml_set_output(out);
        ggml_build_forward_expand(gf, out);

        if (cancel_gen && cancel_gen->load(std::memory_order_relaxed) != start_gen) {
            ggml_free(ctx);
            return {};
        }

        out_frames = target_out;
        host_outputs.push_back({ out, &result });

        ZapScheduler sched(model, (size_t) max_nodes);
        sched.run(gf, host_inputs, host_outputs);
    } catch (...) {
        ggml_free(ctx);
        throw;
    }

    ggml_free(ctx);
    return result;
}

EncoderMemory zapformer_measure_encoder(const TinyAsrModel & model, int n_frames, int chunk_size) {
    const auto & cfg = model.config();
    const int orig_T_50 = (n_frames - 7) / 2;
    if (orig_T_50 <= 0) return {};

    const int ds_lcm = cfg.lcm_downsampling_factor();
    const int pad_50 = (ds_lcm > 1) ? ((-orig_T_50 % ds_lcm + ds_lcm) % ds_lcm) : 0;

    const int max_nodes = 16384 + cfg.total_layers() * 640;
    const size_t ctx_bytes = (size_t) max_nodes * ggml_tensor_overhead() + ggml_graph_overhead_custom(max_nodes, false);
    ggml_context * ctx = ggml_init({ ctx_bytes, nullptr, true });
    if (!ctx) fail("graph context allocation failed");

    EncoderMemory mem;
    try {
        ggml_cgraph * gf = ggml_new_graph_custom(ctx, max_nodes, false);

        ggml_tensor * fb_in = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, cfg.n_mels, n_frames, 1, 1);
        ggml_set_input(fb_in);

        ggml_tensor * x = zap_subsampling(ctx, model, fb_in, 0, nullptr, nullptr, nullptr);
        if (pad_50 > 0) {
            x = repeat_last_pad_dim1(ctx, x, pad_50);
        }

        for (int s = 0; s < cfg.n_stacks; ++s) {
            const int d = cfg.encoder_dim[(size_t) s];
            const int ds = cfg.downsampling_factor[(size_t) s];
            const int nl = cfg.num_encoder_layers[(size_t) s];
            const int H = cfg.num_heads[(size_t) s];
            const int qd = cfg.query_head_dim[(size_t) s];
            const int vd = cfg.value_head_dim[(size_t) s];
            const int pd = cfg.pos_head_dim[(size_t) s];
            const int kernel = cfg.cnn_module_kernel[(size_t) s];
            const auto & st = model.zap_stacks()[(size_t) s];

            x = zap_downsample_by(ctx, x, ds);
            const int T_s = (int) x->ne[1];
            const int chunk_s = (chunk_size > 0) ? (chunk_size / ds) : -1;
            const int valid_s = (orig_T_50 + ds - 1) / ds;

            ggml_tensor * x_orig_fulldim = x;
            ggml_tensor * src = ggml_mul_mat(ctx, st.proj_w, x);
            ggml_tensor * src_with_bypass = ggml_scale(ctx, src, st.residual_scales[0]);
            src = ggml_scale(ctx, src, st.input_scale);

            ggml_tensor * basis = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2 * cfg.num_freqs, 2 * T_s - 1);
            ggml_set_input(basis);

            ggml_tensor * attn_mask = nullptr;
            if (chunk_s > 0 || valid_s < T_s) {
                attn_mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, T_s, T_s);
                ggml_set_input(attn_mask);
            }
            ggml_tensor * valid_mask_ct = nullptr;
            if (valid_s < T_s) {
                valid_mask_ct = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, T_s);
                ggml_set_input(valid_mask_ct);
            }
            for (int l = 0; l < nl; ++l) {
                const auto & ly = st.layers[(size_t) l];
                ggml_tensor * src_orig = src;
                ggml_tensor * src_pre_ff1 = src;
                src = ggml_add(ctx, src, zap_ffn(ctx, src, ly.ff1_in_w, ly.ff1_in_b, ly.ff1_out_w, ly.ff1_out_b));
                src = ggml_add(ctx, src, zap_self_attn(ctx, src_pre_ff1, src, ly, H, qd, vd, pd, cfg.num_freqs,
                                                       basis, attn_mask,
                                                       nullptr, nullptr, nullptr, 0,
                                                       nullptr, nullptr, nullptr, nullptr));
                if (ly.has_conv) {
                    src = ggml_add(ctx, src, zap_conv_module(ctx, src, ly, d, kernel,
                                                             nullptr, nullptr, 0,
                                                             nullptr, nullptr, valid_mask_ct, nullptr));
                    src = ggml_add(ctx, src, zap_ffn(ctx, src, ly.ff2_in_w, ly.ff2_in_b, ly.ff2_out_w, ly.ff2_out_b));
                }
                src = ggml_add(ctx, src_orig, ggml_scale(ctx, ggml_sub(ctx, src, src_orig), 0.25f));
                const float bf = 100.0f * std::fabs(ly.norm_ballast_frames);
                const float ballast = bf * ly.norm_ballast_rms * ly.norm_ballast_rms;
                src = zap_causal_seq_norm(ctx, src, ly.norm_scale, ly.norm_offset, ballast, bf, nullptr, nullptr);
                src = ggml_clamp(ctx, src, -5.0f, 5.0f);
                src_with_bypass = ggml_add(ctx, src_with_bypass, ggml_scale(ctx, src, st.residual_scales[(size_t) (l + 1)]));
            }
            ggml_tensor * proj_t = ggml_cont(ctx, ggml_transpose(ctx, st.proj_w));
            x = ggml_add(ctx, x_orig_fulldim, ggml_mul_mat(ctx, proj_t, src_with_bypass));
            x = zap_upsample_by(ctx, x, ds);
        }

        const int od = cfg.output_downsampling_factor;
        x = zap_downsample_by(ctx, x, od);
        const int target_out = (orig_T_50 + od - 1) / od;
        if ((int) x->ne[1] > target_out) {
            x = ggml_cont(ctx, ggml_view_2d(ctx, x, x->ne[0], target_out, x->nb[1], 0));
        }
        ggml_tensor * out = zap_rms_norm(ctx, x, model.zap_out_norm_scale(), model.zap_out_norm_eps());
        ggml_set_output(out);
        ggml_build_forward_expand(gf, out);

        ZapScheduler sched(model, (size_t) max_nodes);
        mem = sched.measure(gf, ctx);
    } catch (...) {
        ggml_free(ctx);
        throw;
    }

    ggml_free(ctx);
    return mem;
}

namespace {

// Shared Zapformer streaming graph builder used by both `zapformer_encode_chunk`
// and `zapformer_measure_streaming_encoder` (when `state == nullptr`, builds exact
// peak streaming graph shape with zero host-vector materialization).
ggml_tensor * build_zapformer_streaming_graph(ggml_context * ctx,
                                              ggml_cgraph * gf,
                                              const TinyAsrModel & model,
                                              const float * fbank_chunk,
                                              int chunk_fbank_frames,
                                              int valid_50hz_frames,
                                              int lang_id,
                                              const EncoderStreamState * state,
                                              std::vector<float> * next_cn_cache,
                                              std::vector<ZapformerLayerCache> * next_caches,
                                              std::vector<std::vector<float>> * next_norm_stats,
                                              std::vector<GraphHostInput> * host_inputs,
                                              std::vector<GraphHostOutput> * host_outputs) {
    const auto & cfg = model.config();
    const int orig_T_50 = (chunk_fbank_frames - 7) / 2;
    const int ds_lcm = cfg.lcm_downsampling_factor();
    const int pad_50 = (ds_lcm > 1) ? ((-orig_T_50 % ds_lcm + ds_lcm) % ds_lcm) : 0;

    ggml_tensor * fb_in = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, cfg.n_mels, chunk_fbank_frames, 1, 1);
    ggml_set_input(fb_in);
    if (host_inputs && fbank_chunk) {
        host_inputs->push_back({ fb_in, std::vector<float>(fbank_chunk, fbank_chunk + (size_t) chunk_fbank_frames * (size_t) cfg.n_mels) });
    }

    ggml_tensor * cn_in = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 19, 6, 128, 1);
    ggml_set_input(cn_in);
    if (host_inputs && state) {
        host_inputs->push_back({ cn_in, state->convnext_cache });
    }

    ggml_tensor * cn_out = nullptr;
    ggml_tensor * x = zap_subsampling(ctx, model, fb_in, lang_id, cn_in, &cn_out, host_inputs);
    ggml_set_output(cn_out);
    ggml_build_forward_expand(gf, cn_out);
    if (host_outputs && next_cn_cache) {
        host_outputs->push_back({ cn_out, next_cn_cache });
    }

    if (pad_50 > 0) {
        x = repeat_last_pad_dim1(ctx, x, pad_50);
    }

    int layer_idx = 0;
    for (int s = 0; s < cfg.n_stacks; ++s) {
        const int d = cfg.encoder_dim[(size_t) s];
        const int ds = cfg.downsampling_factor[(size_t) s];
        const int nl = cfg.num_encoder_layers[(size_t) s];
        const int H = cfg.num_heads[(size_t) s];
        const int qd = cfg.query_head_dim[(size_t) s];
        const int vd = cfg.value_head_dim[(size_t) s];
        const int pd = cfg.pos_head_dim[(size_t) s];
        const int kernel = cfg.cnn_module_kernel[(size_t) s];
        const int left_s = cfg.left_context_frames / ds;
        const auto & st = model.zap_stacks()[(size_t) s];

        x = zap_downsample_by(ctx, x, ds);
        const int T_s = (int) x->ne[1];
        const int k_len = left_s + T_s;

        ggml_tensor * x_orig_fulldim = x;
        ggml_tensor * src = ggml_mul_mat(ctx, st.proj_w, x);
        ggml_tensor * src_with_bypass = ggml_scale(ctx, src, st.residual_scales[0]);
        src = ggml_scale(ctx, src, st.input_scale);

        ggml_tensor * basis = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2 * cfg.num_freqs, 2 * T_s + left_s - 1);
        ggml_set_input(basis);
        if (host_inputs) {
            host_inputs->push_back({ basis, compute_angular_freq_basis(cfg.num_freqs, T_s, left_s) });
        }

        const int valid_left = state ? std::min(state->processed_50hz_frames / ds, left_s) : left_s;
        const int valid_cur = std::min(T_s, (std::min(valid_50hz_frames, orig_T_50) + ds - 1) / ds);
        ggml_tensor * attn_mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k_len, T_s);
        ggml_set_input(attn_mask);
        if (host_inputs) {
            std::vector<float> kmask((size_t) k_len * (size_t) T_s, 0.0f);
            for (int t = 0; t < T_s; ++t) {
                float * row = kmask.data() + (size_t) t * (size_t) k_len;
                for (int i = 0; i < left_s - valid_left; ++i) row[i] = -1000.0f;
                for (int i = valid_cur; i < T_s; ++i) row[left_s + i] = -1000.0f;
            }
            host_inputs->push_back({ attn_mask, std::move(kmask) });
        }

        bool stack_has_conv = false;
        for (const auto & ly : st.layers) {
            if (ly.has_conv) {
                stack_has_conv = true;
                break;
            }
        }
        ggml_tensor * valid_mask_ct = nullptr;
        if (stack_has_conv && (!state || valid_cur < T_s)) {
            valid_mask_ct = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, T_s);
            ggml_set_input(valid_mask_ct);
            if (host_inputs) {
                std::vector<float> vm((size_t) T_s, 1.0f);
                for (int i = valid_cur; i < T_s; ++i) vm[(size_t) i] = 0.0f;
                host_inputs->push_back({ valid_mask_ct, std::move(vm) });
            }
        }

        for (int l = 0; l < nl; ++l) {
            const auto & ly = st.layers[(size_t) l];
            const int li = layer_idx++;
            const ZapformerLayerCache * lc_in = state ? &state->zap_layers[(size_t) li] : nullptr;
            ZapformerLayerCache * lc_out = next_caches ? &(*next_caches)[(size_t) li] : nullptr;

            ggml_tensor * ck_in   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H * qd, left_s);
            ggml_tensor * cv_in   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H * vd, left_s);
            ggml_tensor * cawm_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, H * vd);
            ggml_set_input(ck_in);
            ggml_set_input(cv_in);
            ggml_set_input(cawm_in);
            if (host_inputs && lc_in) {
                host_inputs->push_back({ ck_in,   lc_in->key });
                host_inputs->push_back({ cv_in,   lc_in->value });
                host_inputs->push_back({ cawm_in, lc_in->attn_wm_sum });
            }

            ggml_tensor * ck_out = nullptr;
            ggml_tensor * cv_out = nullptr;
            ggml_tensor * cawm_out = nullptr;

            ggml_tensor * src_orig = src;
            ggml_tensor * src_pre_ff1 = src;

            src = ggml_add(ctx, src, zap_ffn(ctx, src, ly.ff1_in_w, ly.ff1_in_b, ly.ff1_out_w, ly.ff1_out_b));

            src = ggml_add(ctx, src, zap_self_attn(ctx, src_pre_ff1, src, ly, H, qd, vd, pd, cfg.num_freqs,
                                                   basis, attn_mask,
                                                   ck_in, cv_in, cawm_in, lc_in ? lc_in->attn_wm_frames : 0,
                                                   &ck_out, &cv_out, &cawm_out, host_inputs));

            auto reg_out = [&](ggml_tensor * t, std::vector<float> * dst) {
                ggml_set_output(t);
                ggml_build_forward_expand(gf, t);
                if (host_outputs && dst) host_outputs->push_back({ t, dst });
            };
            reg_out(ck_out,   lc_out ? &lc_out->key : nullptr);
            reg_out(cv_out,   lc_out ? &lc_out->value : nullptr);
            reg_out(cawm_out, lc_out ? &lc_out->attn_wm_sum : nullptr);
            if (lc_out && lc_in) lc_out->attn_wm_frames = lc_in->attn_wm_frames + T_s;

            if (ly.has_conv) {
                const int conv_pad = kernel - 1;
                ggml_tensor * cc_in   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, conv_pad, d);
                ggml_tensor * ccwm_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, d);
                ggml_set_input(cc_in);
                ggml_set_input(ccwm_in);
                if (host_inputs && lc_in) {
                    host_inputs->push_back({ cc_in,   lc_in->conv });
                    host_inputs->push_back({ ccwm_in, lc_in->conv_wm_sum });
                }

                ggml_tensor * cc_out = nullptr;
                ggml_tensor * ccwm_out = nullptr;
                src = ggml_add(ctx, src, zap_conv_module(ctx, src, ly, d, kernel,
                                                         cc_in, ccwm_in, lc_in ? lc_in->conv_wm_frames : 0,
                                                         &cc_out, &ccwm_out, valid_mask_ct, host_inputs));
                reg_out(cc_out,   lc_out ? &lc_out->conv : nullptr);
                reg_out(ccwm_out, lc_out ? &lc_out->conv_wm_sum : nullptr);
                if (lc_out && lc_in) lc_out->conv_wm_frames = lc_in->conv_wm_frames + T_s;

                src = ggml_add(ctx, src, zap_ffn(ctx, src, ly.ff2_in_w, ly.ff2_in_b, ly.ff2_out_w, ly.ff2_out_b));
            } else if (lc_out && lc_in) {
                lc_out->conv_wm_frames = lc_in->conv_wm_frames;
            }

            src = ggml_add(ctx, src_orig, ggml_scale(ctx, ggml_sub(ctx, src, src_orig), 0.25f));

            ggml_tensor * ns_out = nullptr;
            const float cur_ns = lc_in ? lc_in->norm_stats : (100.0f * std::fabs(ly.norm_ballast_frames) * ly.norm_ballast_rms * ly.norm_ballast_rms);
            const float cur_nl = lc_in ? lc_in->norm_len : (100.0f * std::fabs(ly.norm_ballast_frames));
            src = zap_causal_seq_norm(ctx, src, ly.norm_scale, ly.norm_offset,
                                      cur_ns, cur_nl, &ns_out, host_inputs);
            reg_out(ns_out, next_norm_stats ? &(*next_norm_stats)[(size_t) li] : nullptr);
            if (lc_out && lc_in) lc_out->norm_len = lc_in->norm_len + (float) T_s;

            src = ggml_clamp(ctx, src, -5.0f, 5.0f);
            src_with_bypass = ggml_add(ctx, src_with_bypass, ggml_scale(ctx, src, st.residual_scales[(size_t) (l + 1)]));
        }

        ggml_tensor * proj_t = ggml_cont(ctx, ggml_transpose(ctx, st.proj_w));
        x = ggml_add(ctx, x_orig_fulldim, ggml_mul_mat(ctx, proj_t, src_with_bypass));
        x = zap_upsample_by(ctx, x, ds);
    }

    const int od = cfg.output_downsampling_factor;
    x = zap_downsample_by(ctx, x, od);
    const int target_out = (orig_T_50 + od - 1) / od;
    if ((int) x->ne[1] > target_out) {
        x = ggml_cont(ctx, ggml_view_2d(ctx, x, x->ne[0], target_out, x->nb[1], 0));
    }
    ggml_tensor * out = zap_rms_norm(ctx, x, model.zap_out_norm_scale(), model.zap_out_norm_eps());
    ggml_set_output(out);
    ggml_build_forward_expand(gf, out);
    return out;
}

} // namespace

EncoderMemory zapformer_measure_streaming_encoder(const TinyAsrModel & model) {
    const auto & cfg = model.config();
    const int chunk_fbank_frames = 2 * cfg.chunk_frames + 7;
    const int max_nodes = 16384 + cfg.total_layers() * 768;
    const size_t ctx_bytes = (size_t) max_nodes * ggml_tensor_overhead() + ggml_graph_overhead_custom(max_nodes, false);
    ggml_context * ctx = ggml_init({ ctx_bytes, nullptr, true });
    if (!ctx) fail("graph context allocation failed");

    EncoderMemory mem;
    try {
        ggml_cgraph * gf = ggml_new_graph_custom(ctx, max_nodes, false);
        (void) build_zapformer_streaming_graph(
            ctx, gf, model, nullptr, chunk_fbank_frames, cfg.chunk_frames, 0,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
        ZapScheduler sched(model, (size_t) max_nodes);
        mem = sched.measure(gf, ctx);
    } catch (...) {
        ggml_free(ctx);
        throw;
    }

    ggml_free(ctx);
    return mem;
}

std::vector<float> zapformer_encode_chunk(const TinyAsrModel & model,
                                          const float * fbank_chunk,
                                          int chunk_fbank_frames,
                                          int valid_50hz_frames,
                                          int lang_id,
                                          EncoderStreamState & state,
                                          int & out_frames) {
    out_frames = 0;
    const auto & cfg = model.config();
    if (!fbank_chunk || chunk_fbank_frames < 9 || valid_50hz_frames <= 0) {
        return {};
    }
    const int orig_T_50 = (chunk_fbank_frames - 7) / 2;
    if (orig_T_50 <= 0) return {};

    const int max_nodes = 16384 + cfg.total_layers() * 768;
    const size_t ctx_bytes = (size_t) max_nodes * ggml_tensor_overhead() + ggml_graph_overhead_custom(max_nodes, false);
    ggml_context * ctx = ggml_init({ ctx_bytes, nullptr, true });
    if (!ctx) fail("graph context allocation failed");

    std::vector<float> result;
    const int n_layers_total = cfg.total_layers();
    std::vector<float> next_cn_cache;
    std::vector<ZapformerLayerCache> next_caches((size_t) n_layers_total);
    std::vector<std::vector<float>> next_norm_stats((size_t) n_layers_total);

    try {
        ggml_cgraph * gf = ggml_new_graph_custom(ctx, max_nodes, false);
        std::vector<GraphHostInput> host_inputs;
        std::vector<GraphHostOutput> host_outputs;

        ggml_tensor * out = build_zapformer_streaming_graph(
            ctx, gf, model, fbank_chunk, chunk_fbank_frames, valid_50hz_frames, lang_id,
            &state, &next_cn_cache, &next_caches, &next_norm_stats, &host_inputs, &host_outputs);
        host_outputs.push_back({ out, &result });

        ggml_backend_sched_t sched = state.ensure_scheduler(model, (size_t) max_nodes);
        ggml_backend_t cpu_threads = model.cpu_backend() ? model.cpu_backend() : model.backend();
        ZapScheduler::run_with_sched(sched, cpu_threads, model.n_threads(), gf, host_inputs, host_outputs);
    } catch (...) {
        ggml_free(ctx);
        throw;
    }

    ggml_free(ctx);

    for (int i = 0; i < n_layers_total; ++i) {
        if (!next_norm_stats[(size_t) i].empty()) {
            next_caches[(size_t) i].norm_stats = next_norm_stats[(size_t) i][0];
        }
    }
    state.convnext_cache = std::move(next_cn_cache);
    state.zap_layers = std::move(next_caches);
    state.processed_50hz_frames += std::min(valid_50hz_frames, orig_T_50);

    const int od = cfg.output_downsampling_factor;
    const int valid_out = (std::min(valid_50hz_frames, orig_T_50) + od - 1) / od;
    out_frames = valid_out;
    result.resize((size_t) valid_out * (size_t) cfg.encoder_out_dim);
    return result;
}

} // namespace parakeet::tinyasr::detail
