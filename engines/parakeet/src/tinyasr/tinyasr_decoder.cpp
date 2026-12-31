#include "tinyasr/tinyasr_decoder.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <numeric>
#include <unordered_map>

#if defined(__ARM_NEON) && (defined(__aarch64__) || defined(_M_ARM64))
#include <arm_neon.h>
#endif

namespace parakeet::tinyasr::detail {
namespace {

inline float dot_f32(const float * a, const float * b, int n) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    int i = 0;
    for (; i + 3 < n; i += 4) {
        s0 += a[i]     * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
    }
    float s = (s0 + s1) + (s2 + s3);
    for (; i < n; ++i) {
        s += a[i] * b[i];
    }
    return s;
}

// 4-row blocked GEMV y[r] = bias[r] + dot(W[r], x) over contiguous [rows, cols].
// Sharing x loads across 4 rows keeps the inner loop compute-bound with explicit
// NEON FMA on ARM64 (macOS/Linux/iOS/Android) and 4-way unrolling elsewhere.
void matvec_bias_f32(const float * __restrict W, const float * __restrict bias,
                     const float * __restrict x, float * __restrict y,
                     size_t rows, int cols) {
    size_t r = 0;
#if defined(__ARM_NEON) && (defined(__aarch64__) || defined(_M_ARM64))
    for (; r + 3 < rows; r += 4) {
        const float * __restrict w0 = W + (r + 0) * (size_t) cols;
        const float * __restrict w1 = W + (r + 1) * (size_t) cols;
        const float * __restrict w2 = W + (r + 2) * (size_t) cols;
        const float * __restrict w3 = W + (r + 3) * (size_t) cols;
        float32x4_t a0 = vdupq_n_f32(0.0f);
        float32x4_t a1 = vdupq_n_f32(0.0f);
        float32x4_t a2 = vdupq_n_f32(0.0f);
        float32x4_t a3 = vdupq_n_f32(0.0f);
        int k = 0;
        for (; k + 3 < cols; k += 4) {
            const float32x4_t xv = vld1q_f32(x + k);
            a0 = vfmaq_f32(a0, vld1q_f32(w0 + k), xv);
            a1 = vfmaq_f32(a1, vld1q_f32(w1 + k), xv);
            a2 = vfmaq_f32(a2, vld1q_f32(w2 + k), xv);
            a3 = vfmaq_f32(a3, vld1q_f32(w3 + k), xv);
        }
        float s0 = vaddvq_f32(a0);
        float s1 = vaddvq_f32(a1);
        float s2 = vaddvq_f32(a2);
        float s3 = vaddvq_f32(a3);
        for (; k < cols; ++k) {
            const float xk = x[k];
            s0 += w0[k] * xk;
            s1 += w1[k] * xk;
            s2 += w2[k] * xk;
            s3 += w3[k] * xk;
        }
        y[r + 0] = bias[r + 0] + s0;
        y[r + 1] = bias[r + 1] + s1;
        y[r + 2] = bias[r + 2] + s2;
        y[r + 3] = bias[r + 3] + s3;
    }
#else
    for (; r + 3 < rows; r += 4) {
        const float * __restrict w0 = W + (r + 0) * (size_t) cols;
        const float * __restrict w1 = W + (r + 1) * (size_t) cols;
        const float * __restrict w2 = W + (r + 2) * (size_t) cols;
        const float * __restrict w3 = W + (r + 3) * (size_t) cols;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int k = 0; k < cols; ++k) {
            const float xk = x[k];
            a0 += w0[k] * xk;
            a1 += w1[k] * xk;
            a2 += w2[k] * xk;
            a3 += w3[k] * xk;
        }
        y[r + 0] = bias[r + 0] + a0;
        y[r + 1] = bias[r + 1] + a1;
        y[r + 2] = bias[r + 2] + a2;
        y[r + 3] = bias[r + 3] + a3;
    }
#endif
    for (; r < rows; ++r) {
        y[r] = bias[r] + dot_f32(W + r * (size_t) cols, x, cols);
    }
}

inline float sigmoid_f32(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

inline float silu_f32(float x) {
    return x * sigmoid_f32(x);
}

inline float log_add_exp(float a, float b) {
    if (a < b) std::swap(a, b);
    if (b == -std::numeric_limits<float>::infinity()) return a;
    return a + std::log1p(std::exp(b - a));
}

// Extract the two UTF-8 characters of a quote pair string (e.g. "“”", "„”", "「」").
bool split_quote_pair(const std::string & quotes, std::string & open_q, std::string & close_q) {
    if (quotes.empty()) return false;
    auto next_cp = [&](size_t pos) -> size_t {
        if (pos >= quotes.size()) return pos;
        unsigned char c = (unsigned char) quotes[pos];
        if (c < 0x80) return pos + 1;
        if ((c & 0xE0) == 0xC0) return std::min(quotes.size(), pos + 2);
        if ((c & 0xF0) == 0xE0) return std::min(quotes.size(), pos + 3);
        if ((c & 0xF8) == 0xF0) return std::min(quotes.size(), pos + 4);
        return pos + 1;
    };
    const size_t p1 = next_cp(0);
    const size_t p2 = next_cp(p1);
    if (p1 == 0 || p2 <= p1 || p2 != quotes.size()) return false;
    open_q = quotes.substr(0, p1);
    close_q = quotes.substr(p1, p2 - p1);
    return true;
}

} // namespace

void HotwordTrie::build(const ModelConfig & cfg, const std::vector<int32_t> & allowed_ids,
                        const std::vector<std::string> & hotwords, float score_bonus) {
    nodes.clear();
    nodes.push_back(HotwordNode{});
    score = (std::isfinite(score_bonus) && score_bonus > 0.0f) ? score_bonus : 0.0f;
    if (hotwords.empty() || score <= 0.0f) return;

    // Build piece -> all allowed equivalent token IDs (multilingual packs with
    // first_block_all can have identical spellings in block 0 and lang block k).
    std::unordered_map<std::string, std::vector<int32_t>> piece_to_ids;
    size_t max_piece_len = 0;
    piece_to_ids.reserve(allowed_ids.size() * 2);
    for (int32_t tid : allowed_ids) {
        if (tid == cfg.blank_id || tid < 0 || tid >= cfg.vocab_size) continue;
        const std::string & p = cfg.tokens[(size_t) tid];
        if (p.empty() || (tid == 12 && p == "\"")) continue;
        piece_to_ids[p].push_back(tid);
        if (p.size() > max_piece_len) max_piece_len = p.size();
    }
    if (piece_to_ids.empty()) return;

    auto tokenize_greedy = [&](const std::string & sp_str) -> std::vector<const std::vector<int32_t> *> {
        std::vector<const std::vector<int32_t> *> seq;
        size_t pos = 0;
        while (pos < sp_str.size()) {
            const size_t max_l = std::min(max_piece_len, sp_str.size() - pos);
            const std::vector<int32_t> * found = nullptr;
            size_t found_len = 0;
            for (size_t l = max_l; l >= 1; --l) {
                auto it = piece_to_ids.find(sp_str.substr(pos, l));
                if (it != piece_to_ids.end()) {
                    found = &it->second;
                    found_len = l;
                    break;
                }
            }
            if (!found || found->empty()) return {};
            seq.push_back(found);
            pos += found_len;
        }
        return seq;
    };

    auto insert_seq = [&](const std::vector<const std::vector<int32_t> *> & seq) {
        if (seq.empty()) return;
        int cur = 0;
        for (const std::vector<int32_t> * tids : seq) {
            // All equivalent IDs for this spelling share one child state.
            int nxt = -1;
            for (int32_t tid : *tids) {
                for (const auto & kv : nodes[(size_t) cur].next) {
                    if (kv.first == tid) { nxt = kv.second; break; }
                }
                if (nxt >= 0) break;
            }
            if (nxt < 0) {
                nxt = (int) nodes.size();
                nodes.push_back(HotwordNode{});
            }
            for (int32_t tid : *tids) {
                bool exists = false;
                for (const auto & kv : nodes[(size_t) cur].next) {
                    if (kv.first == tid) { exists = true; break; }
                }
                if (!exists) {
                    nodes[(size_t) cur].next.emplace_back(tid, nxt);
                }
            }
            cur = nxt;
        }
        nodes[(size_t) cur].is_end = true;
    };

    auto to_sp = [](const std::string & phrase, bool leading_space) -> std::string {
        std::string out;
        if (leading_space) out += "\xE2\x96\x81";
        bool prev_space = false;
        for (unsigned char c : phrase) {
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
                if (!prev_space && !out.empty()) out += "\xE2\x96\x81";
                prev_space = true;
            } else {
                out.push_back((char) c);
                prev_space = false;
            }
        }
        return out;
    };

    for (const std::string & raw : hotwords) {
        // Trim ASCII whitespace.
        size_t s = 0, e = raw.size();
        while (s < e && std::isspace((unsigned char) raw[s])) ++s;
        while (e > s && std::isspace((unsigned char) raw[e - 1])) --e;
        if (e <= s) continue;
        std::string clean = raw.substr(s, e - s);
        std::string lower = clean;
        std::transform(lower.begin(), lower.end(), lower.begin(),
                       [](unsigned char c) { return (char) std::tolower(c); });

        insert_seq(tokenize_greedy(to_sp(clean, true)));
        insert_seq(tokenize_greedy(to_sp(clean, false)));
        if (lower != clean) {
            insert_seq(tokenize_greedy(to_sp(lower, true)));
            insert_seq(tokenize_greedy(to_sp(lower, false)));
        }
    }
}

int HotwordTrie::step(int state, int32_t token_id, float & pending, float & delta) const noexcept {
    delta = 0.0f;
    if (empty()) return 0;
    auto find_child = [&](int s) -> int {
        for (const auto & kv : nodes[(size_t) s].next) {
            if (kv.first == token_id) return kv.second;
        }
        return -1;
    };
    int nxt = find_child(state);
    if (nxt >= 0) {
        delta = score;
        if (nodes[(size_t) nxt].is_end) {
            pending = 0.0f;
            // Stay on node if longer phrases extend it, else return to root.
            return nodes[(size_t) nxt].next.empty() ? 0 : nxt;
        }
        pending += score;
        return nxt;
    }
    // Failed partial match: cancel uncommitted partial prefix bonus, then retry from root.
    delta = -pending;
    pending = 0.0f;
    if (state != 0) {
        int root_nxt = find_child(0);
        if (root_nxt >= 0) {
            delta += score;
            if (nodes[(size_t) root_nxt].is_end) {
                return nodes[(size_t) root_nxt].next.empty() ? 0 : root_nxt;
            }
            pending = score;
            return root_nxt;
        }
    }
    return 0;
}

float HotwordTrie::preview_delta(int state, int32_t token_id, float pending) const noexcept {
    if (empty()) return 0.0f;
    float tmp_pending = pending;
    float delta = 0.0f;
    (void) step(state, token_id, tmp_pending, delta);
    return delta;
}

float HotwordTrie::lookup_bonus(int state, int32_t token_id) const noexcept {
    if (empty()) return 0.0f;
    for (const auto & kv : nodes[(size_t) state].next) {
        if (kv.first == token_id) return score;
    }
    if (state != 0) {
        for (const auto & kv : nodes[0].next) {
            if (kv.first == token_id) return score;
        }
    }
    return 0.0f;
}

TransducerDecoder::TransducerDecoder(const TinyAsrModel & model, int lang_id, int beam_size, int max_symbols_per_step,
                                     const std::vector<std::string> & hotwords, float hotword_score)
    : model_(model) {
    reset(lang_id, beam_size, max_symbols_per_step, hotwords, hotword_score);
}

void TransducerDecoder::reset(int lang_id, int beam_size, int max_symbols_per_step,
                              const std::vector<std::string> & hotwords, float hotword_score) {
    lang_id_ = lang_id;
    beam_size_ = std::max(1, beam_size);
    max_symbols_per_step_ = std::max(1, max_symbols_per_step);
    allowed_ids_ = model_.allowed_token_ids(lang_id_);
    const int J = model_.config().joiner_dim;
    const auto & dj = model_.dj();
    allowed_w_.resize(allowed_ids_.size() * (size_t) J);
    allowed_b_.resize(allowed_ids_.size());
    for (size_t i = 0; i < allowed_ids_.size(); ++i) {
        const int32_t tid = allowed_ids_[i];
        allowed_b_[i] = dj.join_out_b[(size_t) tid];
        std::memcpy(allowed_w_.data() + i * (size_t) J,
                    dj.join_out_w.data() + (size_t) tid * (size_t) J,
                    (size_t) J * sizeof(float));
    }
    hotwords_.build(model_.config(), allowed_ids_, hotwords, hotword_score);
    global_frame_ = 0;

    hyps_.clear();
    hyps_.resize(1);
    init_hypothesis(hyps_[0]);
}

void TransducerDecoder::init_hypothesis(Hypothesis & hyp) const {
    const auto & cfg = model_.config();
    const auto & dj = model_.dj();
    hyp.tokens.clear();
    hyp.frames.clear();
    hyp.token_log_probs.clear();
    hyp.log_prob = 0.0f;
    hyp.skip_frames = 0;
    hyp.hw_state = 0;
    hyp.hw_pending = 0.0f;

    // Context starts as [-1, ..., -1, blank_id] matching Icefall stateless decoder.
    hyp.ctx.assign((size_t) cfg.context_size, -1);
    hyp.ctx.back() = cfg.blank_id;

    // Optional v7 LSTM initializes by stepping through blank_id (SOS).
    if (dj.lstm_hidden > 0) {
        hyp.lstm_h.assign((size_t) dj.lstm_hidden, 0.0f);
        hyp.lstm_c.assign((size_t) dj.lstm_hidden, 0.0f);
        const float * emb_row = dj.emb.data() + (size_t) cfg.blank_id * (size_t) cfg.decoder_dim;
        const int H = dj.lstm_hidden;
        const int D = cfg.decoder_dim;
        std::vector<float> gates((size_t) (4 * H));
        for (int r = 0; r < 4 * H; ++r) {
            gates[(size_t) r] = dj.lstm_b_ih[(size_t) r] + dj.lstm_b_hh[(size_t) r] +
                                dot_f32(dj.lstm_w_ih.data() + (size_t) r * (size_t) D, emb_row, D);
        }
        for (int i = 0; i < H; ++i) {
            const float ig = sigmoid_f32(gates[(size_t) i]);
            const float fg = sigmoid_f32(gates[(size_t) (H + i)]);
            const float gg = std::tanh(gates[(size_t) (2 * H + i)]);
            const float og = sigmoid_f32(gates[(size_t) (3 * H + i)]);
            const float nc = fg * hyp.lstm_c[(size_t) i] + ig * gg;
            hyp.lstm_c[(size_t) i] = nc;
            hyp.lstm_h[(size_t) i] = og * std::tanh(nc);
        }
    } else {
        hyp.lstm_h.clear();
        hyp.lstm_c.clear();
    }

    compute_decoder_proj(hyp);
}

void TransducerDecoder::compute_decoder_proj(Hypothesis & hyp) const {
    const auto & cfg = model_.config();
    const auto & dj = model_.dj();
    const int D = cfg.decoder_dim;
    const int C = cfg.context_size;

    // Gather context embeddings: emb_ctx[t, d] for t = 0..C-1.
    std::vector<float> emb_ctx((size_t) C * (size_t) D, 0.0f);
    for (int t = 0; t < C; ++t) {
        const int32_t tok = hyp.ctx[(size_t) t];
        if (tok >= 0 && tok < cfg.vocab_size) {
            const float * src = dj.emb.data() + (size_t) tok * (size_t) D;
            std::memcpy(emb_ctx.data() + (size_t) t * (size_t) D, src, (size_t) D * sizeof(float));
        }
    }

    std::vector<float> dec_out((size_t) D, 0.0f);
    if (C == 1) {
        std::memcpy(dec_out.data(), emb_ctx.data(), (size_t) D * sizeof(float));
    } else {
        // Grouped Conv1d: groups = D / 4 (group size 4), kernel = k1, out_t = C - k1 + 1.
        const int k1 = dj.conv_k1;
        const int out_t = C - k1 + 1;
        std::vector<float> h1((size_t) out_t * (size_t) D, 0.0f);
        for (int u = 0; u < out_t; ++u) {
            float * dst_u = h1.data() + (size_t) u * (size_t) D;
            for (int c = 0; c < D; ++c) {
                const int g_base = (c / 4) * 4;
                const float * w_c = dj.conv_w.data() + (size_t) c * 4u * (size_t) k1;
                float acc = 0.0f;
                for (int j = 0; j < 4; ++j) {
                    const float * w_cj = w_c + (size_t) j * (size_t) k1;
                    for (int k = 0; k < k1; ++k) {
                        acc += w_cj[k] * emb_ctx[(size_t) (u + k) * (size_t) D + (size_t) (g_base + j)];
                    }
                }
                dst_u[c] = acc > 0.0f ? acc : 0.0f; // ReLU
            }
        }

        if (dj.conv2_k > 1) {
            // Zapformer gated conv2 branch:
            // h1_aligned = h1[out_t - 1]
            // c2 = conv2_dw(h1)  -> [D]
            // v, g = chunk(conv2_in(c2), 2)
            // dec_out = h1_aligned + c2_gate * conv2_out(v * silu(g))
            const float * h1_last = h1.data() + (size_t) (out_t - 1) * (size_t) D;
            std::vector<float> c2((size_t) D);
            for (int c = 0; c < D; ++c) {
                const float * w = dj.c2_dw_w.data() + (size_t) c * (size_t) dj.conv2_k;
                float acc = dj.c2_dw_b[(size_t) c];
                for (int k = 0; k < dj.conv2_k; ++k) {
                    acc += w[k] * h1[(size_t) k * (size_t) D + (size_t) c];
                }
                c2[(size_t) c] = acc;
            }
            const int half = D / 2;
            std::vector<float> vg((size_t) D);
            for (int r = 0; r < D; ++r) {
                vg[(size_t) r] = dj.c2_in_b[(size_t) r] +
                                 dot_f32(dj.c2_in_w.data() + (size_t) r * (size_t) D, c2.data(), D);
            }
            std::vector<float> gated((size_t) half);
            for (int i = 0; i < half; ++i) {
                gated[(size_t) i] = vg[(size_t) i] * silu_f32(vg[(size_t) (half + i)]);
            }
            for (int r = 0; r < D; ++r) {
                const float proj = dot_f32(dj.c2_out_w.data() + (size_t) r * (size_t) half, gated.data(), half);
                dec_out[(size_t) r] = h1_last[r] + dj.c2_gate * proj;
            }
        } else {
            std::memcpy(dec_out.data(), h1.data(), (size_t) D * sizeof(float));
        }
    }

    // Optional v7 LSTM residual
    if (dj.lstm_hidden > 0) {
        const int H = dj.lstm_hidden;
        for (int r = 0; r < D; ++r) {
            dec_out[(size_t) r] += dj.lstm_gate *
                                   dot_f32(dj.lstm_proj_w.data() + (size_t) r * (size_t) H, hyp.lstm_h.data(), H);
        }
    }

    // Optional per-language decoder embedding
    if (!dj.lang_dec.empty() && lang_id_ >= 0 && lang_id_ < dj.lang_dec_rows) {
        const float * ld = dj.lang_dec.data() + (size_t) lang_id_ * (size_t) D;
        for (int r = 0; r < D; ++r) {
            dec_out[(size_t) r] += ld[r];
        }
    }

    // Joiner decoder projection: dec_proj = join_dec_w @ dec_out + join_dec_b
    const int J = cfg.joiner_dim;
    hyp.dec_proj.resize((size_t) J);
    for (int j = 0; j < J; ++j) {
        hyp.dec_proj[(size_t) j] = dj.join_dec_b[(size_t) j] +
                                   dot_f32(dj.join_dec_w.data() + (size_t) j * (size_t) D, dec_out.data(), D);
    }
}

void TransducerDecoder::advance_hypothesis(Hypothesis & hyp, int32_t token_id, int frame, float tok_log_prob) const {
    const auto & cfg = model_.config();
    const auto & dj = model_.dj();
    hyp.tokens.push_back(token_id);
    hyp.frames.push_back(frame);
    hyp.token_log_probs.push_back(tok_log_prob);

    for (int i = 0; i + 1 < cfg.context_size; ++i) {
        hyp.ctx[(size_t) i] = hyp.ctx[(size_t) (i + 1)];
    }
    hyp.ctx.back() = token_id;

    if (dj.lstm_hidden > 0) {
        const int H = dj.lstm_hidden;
        const int D = cfg.decoder_dim;
        const float * emb_row = dj.emb.data() + (size_t) token_id * (size_t) D;
        std::vector<float> gates((size_t) (4 * H));
        for (int r = 0; r < 4 * H; ++r) {
            gates[(size_t) r] = dj.lstm_b_ih[(size_t) r] + dj.lstm_b_hh[(size_t) r] +
                                dot_f32(dj.lstm_w_ih.data() + (size_t) r * (size_t) D, emb_row, D) +
                                dot_f32(dj.lstm_w_hh.data() + (size_t) r * (size_t) H, hyp.lstm_h.data(), H);
        }
        for (int i = 0; i < H; ++i) {
            const float ig = sigmoid_f32(gates[(size_t) i]);
            const float fg = sigmoid_f32(gates[(size_t) (H + i)]);
            const float gg = std::tanh(gates[(size_t) (2 * H + i)]);
            const float og = sigmoid_f32(gates[(size_t) (3 * H + i)]);
            const float nc = fg * hyp.lstm_c[(size_t) i] + ig * gg;
            hyp.lstm_c[(size_t) i] = nc;
            hyp.lstm_h[(size_t) i] = og * std::tanh(nc);
        }
    }

    compute_decoder_proj(hyp);
}

void TransducerDecoder::project_encoder(const float * enc_out, int n_frames, std::vector<float> & enc_proj) const {
    const auto & cfg = model_.config();
    const auto & dj = model_.dj();
    const int E = cfg.encoder_out_dim;
    const int J = cfg.joiner_dim;
    enc_proj.resize((size_t) n_frames * (size_t) J);
    for (int t = 0; t < n_frames; ++t) {
        const float * x = enc_out + (size_t) t * (size_t) E;
        float * y = enc_proj.data() + (size_t) t * (size_t) J;
        matvec_bias_f32(dj.join_enc_w.data(), dj.join_enc_b.data(), x, y, (size_t) J, E);
    }
}

bool TransducerDecoder::decode_frames(const float * enc_out, int n_frames,
                                      const std::atomic<uint64_t> * cancel_gen,
                                      uint64_t start_gen) {
    if (!enc_out || n_frames <= 0) return true;
    if (cancel_gen && cancel_gen->load(std::memory_order_relaxed) != start_gen) {
        return false;
    }
    std::vector<float> enc_proj;
    project_encoder(enc_out, n_frames, enc_proj);
    if (cancel_gen && cancel_gen->load(std::memory_order_relaxed) != start_gen) {
        return false;
    }
    const bool ok = (beam_size_ <= 1)
        ? decode_greedy(enc_proj, n_frames, cancel_gen, start_gen)
        : decode_beam(enc_proj, n_frames, cancel_gen, start_gen);
    if (ok) {
        global_frame_ += n_frames;
    }
    return ok;
}

bool TransducerDecoder::decode_greedy(const std::vector<float> & enc_proj, int n_frames,
                                      const std::atomic<uint64_t> * cancel_gen, uint64_t start_gen) {
    const auto & cfg = model_.config();
    const auto & dj = model_.dj();
    const int J = cfg.joiner_dim;
    const bool tdt = cfg.is_tdt();
    Hypothesis & hyp = hyps_[0];

    const size_t n_allowed = allowed_ids_.size();
    std::vector<float> h((size_t) J);
    std::vector<float> logits(n_allowed);
    int t = hyp.skip_frames;
    hyp.skip_frames = 0;

    while (t < n_frames) {
        if (cancel_gen && cancel_gen->load(std::memory_order_relaxed) != start_gen) {
            return false;
        }
        const float * ep = enc_proj.data() + (size_t) t * (size_t) J;
        int emitted = 0;
        while (true) {
            if (cancel_gen && cancel_gen->load(std::memory_order_relaxed) != start_gen) {
                return false;
            }
            for (int j = 0; j < J; ++j) {
                h[(size_t) j] = std::tanh(ep[j] + hyp.dec_proj[(size_t) j]);
            }

            // Compute logits over packed allowed vocabulary rows, then argmax with exact hotword delta.
            matvec_bias_f32(allowed_w_.data(), allowed_b_.data(), h.data(), logits.data(), n_allowed, J);
            int32_t best_id = cfg.blank_id;
            size_t best_idx = 0;
            float best_score = -std::numeric_limits<float>::infinity();
            float max_l = -std::numeric_limits<float>::infinity();
            const bool use_hw = !hotwords_.empty();
            for (size_t i = 0; i < n_allowed; ++i) {
                const float v = logits[i];
                if (v > max_l) max_l = v;
                const int32_t tid = allowed_ids_[i];
                const float biased = (use_hw && tid != cfg.blank_id)
                                         ? (v + hotwords_.preview_delta(hyp.hw_state, tid, hyp.hw_pending))
                                         : v;
                if (biased > best_score) {
                    best_score = biased;
                    best_id = tid;
                    best_idx = i;
                }
            }

            auto token_logp = [&]() -> float {
                double sum_exp = 0.0;
                for (size_t i = 0; i < n_allowed; ++i) {
                    sum_exp += std::exp((double) (logits[i] - max_l));
                }
                return logits[best_idx] - (max_l + (float) std::log(sum_exp));
            };

            if (!tdt) {
                if (best_id == cfg.blank_id) {
                    ++t;
                    break;
                }
                const float lp = token_logp();
                float hw_delta = 0.0f;
                if (use_hw) {
                    hyp.hw_state = hotwords_.step(hyp.hw_state, best_id, hyp.hw_pending, hw_delta);
                }
                hyp.log_prob += lp + hw_delta;
                advance_hypothesis(hyp, best_id, global_frame_ + t, lp);
                if (++emitted >= max_symbols_per_step_) {
                    ++t;
                    break;
                }
            } else {
                int best_di = 0;
                float best_dv = -std::numeric_limits<float>::infinity();
                for (int d = 0; d < cfg.num_durations; ++d) {
                    const float dv = dj.join_dur_b[(size_t) d] +
                                     dot_f32(dj.join_dur_w.data() + (size_t) d * (size_t) J, h.data(), J);
                    if (dv > best_dv) {
                        best_dv = dv;
                        best_di = d;
                    }
                }
                const int step = cfg.tdt_durations[(size_t) best_di];
                if (best_id == cfg.blank_id) {
                    t += std::max(1, step);
                    break;
                }
                const float lp = token_logp();
                float hw_delta = 0.0f;
                if (use_hw) {
                    hyp.hw_state = hotwords_.step(hyp.hw_state, best_id, hyp.hw_pending, hw_delta);
                }
                hyp.log_prob += lp + hw_delta;
                advance_hypothesis(hyp, best_id, global_frame_ + t, lp);
                if (step > 0) {
                    t += step;
                    break;
                }
                if (++emitted >= max_symbols_per_step_) {
                    ++t;
                    break;
                }
            }
        }
    }

    if (t > n_frames) {
        hyp.skip_frames = t - n_frames;
    }
    return true;
}

bool TransducerDecoder::decode_beam(const std::vector<float> & enc_proj, int n_frames,
                                    const std::atomic<uint64_t> * cancel_gen, uint64_t start_gen) {
    const auto & cfg = model_.config();
    const auto & dj = model_.dj();
    const int J = cfg.joiner_dim;
    const bool tdt = cfg.is_tdt();
    const int B = beam_size_;
    const size_t n_allowed = allowed_ids_.size();
    const bool use_hw = !hotwords_.empty();

    struct BeamKey {
        std::vector<int32_t> tokens;
        int skip_frames = 0;
        bool operator<(const BeamKey & o) const noexcept {
            if (skip_frames != o.skip_frames) return skip_frames < o.skip_frames;
            return tokens < o.tokens;
        }
    };

    struct TransitionCand {
        size_t hyp_idx = 0;
        int32_t tid = 0;
        float tok_lp = 0.0f;
        float dur_lp = 0.0f;
        float hw_delta = 0.0f;
        float total_score = 0.0f;
        int step = 1; // 0 = stay at frame t (TDT non-blank), >= 1 = advance `step` frames
    };

    std::vector<float> h((size_t) J);
    std::vector<float> logits(n_allowed);
    std::vector<float> dur_logits((size_t) std::max(0, cfg.num_durations));
    std::vector<float> dur_lps((size_t) std::max(0, cfg.num_durations));
    std::vector<size_t> top_idx(n_allowed);

    for (int t = 0; t < n_frames; ++t) {
        if (cancel_gen && cancel_gen->load(std::memory_order_relaxed) != start_gen) {
            return false;
        }
        const float * ep = enc_proj.data() + (size_t) t * (size_t) J;
        std::map<BeamKey, Hypothesis> next_map;

        auto insert_next = [&](Hypothesis && cand) {
            BeamKey key{ cand.tokens, cand.skip_frames };
            auto it = next_map.find(key);
            if (it == next_map.end()) {
                next_map.emplace(std::move(key), std::move(cand));
            } else {
                const float merged = log_add_exp(it->second.log_prob, cand.log_prob);
                if (cand.log_prob > it->second.log_prob) {
                    it->second = std::move(cand);
                }
                it->second.log_prob = merged;
            }
        };

        std::vector<Hypothesis> cur_t;
        cur_t.reserve(hyps_.size());
        for (const Hypothesis & hyp : hyps_) {
            if (hyp.skip_frames > 0) {
                Hypothesis carried = hyp;
                carried.skip_frames -= 1;
                insert_next(std::move(carried));
            } else {
                cur_t.push_back(hyp);
            }
        }

        const int max_steps = tdt ? max_symbols_per_step_ : 1;
        for (int sym_step = 0; sym_step < max_steps && !cur_t.empty(); ++sym_step) {
            if (cancel_gen && cancel_gen->load(std::memory_order_relaxed) != start_gen) {
                return false;
            }
            const bool is_last_step = (sym_step + 1 == max_steps);
            std::vector<TransitionCand> advance_cands;
            std::vector<TransitionCand> same_frame_cands;
            advance_cands.reserve(cur_t.size() * (size_t) B * (tdt ? (size_t) cfg.num_durations : 1u));

            for (size_t hi = 0; hi < cur_t.size(); ++hi) {
                const Hypothesis & hyp = cur_t[hi];
                for (int j = 0; j < J; ++j) {
                    h[(size_t) j] = std::tanh(ep[j] + hyp.dec_proj[(size_t) j]);
                }

                matvec_bias_f32(allowed_w_.data(), allowed_b_.data(), h.data(), logits.data(), n_allowed, J);
                float max_l = -std::numeric_limits<float>::infinity();
                for (size_t i = 0; i < n_allowed; ++i) {
                    if (logits[i] > max_l) max_l = logits[i];
                }
                double sum_exp = 0.0;
                for (size_t i = 0; i < n_allowed; ++i) {
                    sum_exp += std::exp((double) (logits[i] - max_l));
                }
                const float lse = max_l + (float) std::log(sum_exp);

                if (tdt) {
                    float max_d = -std::numeric_limits<float>::infinity();
                    for (int d = 0; d < cfg.num_durations; ++d) {
                        const float dv = dj.join_dur_b[(size_t) d] +
                                         dot_f32(dj.join_dur_w.data() + (size_t) d * (size_t) J, h.data(), J);
                        dur_logits[(size_t) d] = dv;
                        if (dv > max_d) max_d = dv;
                    }
                    double d_sum = 0.0;
                    for (int d = 0; d < cfg.num_durations; ++d) {
                        d_sum += std::exp((double) (dur_logits[(size_t) d] - max_d));
                    }
                    const float d_lse = max_d + (float) std::log(d_sum);
                    for (int d = 0; d < cfg.num_durations; ++d) {
                        dur_lps[(size_t) d] = dur_logits[(size_t) d] - d_lse;
                    }
                }

                // Pick top-B candidate tokens by exact hotword-adjusted score.
                std::iota(top_idx.begin(), top_idx.end(), 0);
                const size_t k = std::min<size_t>((size_t) B, n_allowed);
                auto rank_tok = [&](size_t idx) -> float {
                    const int32_t tid = allowed_ids_[idx];
                    const float delta = (use_hw && tid != cfg.blank_id)
                                            ? hotwords_.preview_delta(hyp.hw_state, tid, hyp.hw_pending)
                                            : 0.0f;
                    return logits[idx] + delta;
                };
                std::partial_sort(top_idx.begin(), top_idx.begin() + (ptrdiff_t) k, top_idx.end(),
                                  [&](size_t a, size_t b) { return rank_tok(a) > rank_tok(b); });

                // Ensure blank_id is always evaluated so the beam always has an advancing transition.
                bool has_blank = false;
                size_t blank_pos = n_allowed;
                for (size_t ci = 0; ci < k; ++ci) {
                    if (allowed_ids_[top_idx[ci]] == cfg.blank_id) { has_blank = true; break; }
                }
                if (!has_blank) {
                    for (size_t i = k; i < n_allowed; ++i) {
                        if (allowed_ids_[top_idx[i]] == cfg.blank_id) { blank_pos = i; break; }
                    }
                }

                auto emit_tok = [&](size_t idx) {
                    const int32_t tid = allowed_ids_[idx];
                    const float tok_lp = logits[idx] - lse;
                    const float hw_delta = (use_hw && tid != cfg.blank_id)
                                               ? hotwords_.preview_delta(hyp.hw_state, tid, hyp.hw_pending)
                                               : 0.0f;
                    if (!tdt) {
                        advance_cands.push_back({ hi, tid, tok_lp, 0.0f, hw_delta,
                                                  hyp.log_prob + tok_lp + hw_delta, 1 });
                        return;
                    }
                    for (int d = 0; d < cfg.num_durations; ++d) {
                        const int step = cfg.tdt_durations[(size_t) d];
                        if (tid == cfg.blank_id && step < 1) continue; // TDT blank must advance >= 1 frame
                        const float dlp = dur_lps[(size_t) d];
                        const float total = hyp.log_prob + tok_lp + dlp + hw_delta;
                        if (step == 0 && !is_last_step) {
                            same_frame_cands.push_back({ hi, tid, tok_lp, dlp, hw_delta, total, 0 });
                        } else {
                            // Guardrail: at max_symbols_per_step, a d==0 non-blank advances 1 frame.
                            advance_cands.push_back({ hi, tid, tok_lp, dlp, hw_delta, total, std::max(1, step) });
                        }
                    }
                };

                for (size_t ci = 0; ci < k; ++ci) emit_tok(top_idx[ci]);
                if (!has_blank && blank_pos < n_allowed) emit_tok(top_idx[blank_pos]);
            }

            // Rank complete transition scores before pruning & running decoder projections.
            auto cmp_cand = [](const TransitionCand & a, const TransitionCand & b) {
                return a.total_score > b.total_score;
            };
            const size_t adv_limit = std::min<size_t>(advance_cands.size(), (size_t) B * 2u);
            if (advance_cands.size() > adv_limit) {
                std::partial_sort(advance_cands.begin(), advance_cands.begin() + (ptrdiff_t) adv_limit,
                                  advance_cands.end(), cmp_cand);
                advance_cands.resize(adv_limit);
            }

            // Track best advancing score so we don't chase wildly uncompetitive d==0 branches.
            float worst_kept_adv = -std::numeric_limits<float>::infinity();
            std::map<std::pair<size_t, int32_t>, Hypothesis> advanced_cache;
            auto make_advanced = [&](size_t hi, int32_t tid, float tok_lp) -> const Hypothesis & {
                auto key = std::make_pair(hi, tid);
                auto it = advanced_cache.find(key);
                if (it != advanced_cache.end()) return it->second;
                Hypothesis cand = cur_t[hi];
                float hw_delta = 0.0f;
                if (use_hw) {
                    cand.hw_state = hotwords_.step(cand.hw_state, tid, cand.hw_pending, hw_delta);
                }
                advance_hypothesis(cand, tid, global_frame_ + t, tok_lp);
                return advanced_cache.emplace(key, std::move(cand)).first->second;
            };

            for (const TransitionCand & tc : advance_cands) {
                Hypothesis cand;
                if (tc.tid == cfg.blank_id) {
                    cand = cur_t[tc.hyp_idx];
                    cand.log_prob = tc.total_score;
                    cand.skip_frames = std::max(0, tc.step - 1);
                } else {
                    cand = make_advanced(tc.hyp_idx, tc.tid, tc.tok_lp);
                    cand.log_prob = tc.total_score;
                    cand.skip_frames = std::max(0, tc.step - 1);
                }
                insert_next(std::move(cand));
            }

            if (!same_frame_cands.empty()) {
                // Only expand d==0 transitions that can still compete with the top-B advancing hypotheses.
                if ((int) next_map.size() >= B) {
                    std::vector<float> scores;
                    scores.reserve(next_map.size());
                    for (const auto & kv : next_map) scores.push_back(kv.second.log_prob);
                    std::nth_element(scores.begin(), scores.begin() + (B - 1), scores.end(), std::greater<float>());
                    worst_kept_adv = scores[(size_t) (B - 1)];
                }
                std::sort(same_frame_cands.begin(), same_frame_cands.end(), cmp_cand);
                std::map<std::vector<int32_t>, Hypothesis> next_same;
                for (const TransitionCand & tc : same_frame_cands) {
                    if (tc.total_score < worst_kept_adv && (int) next_map.size() >= B) break;
                    if ((int) next_same.size() >= B) break;
                    Hypothesis cand = make_advanced(tc.hyp_idx, tc.tid, tc.tok_lp);
                    cand.log_prob = tc.total_score;
                    cand.skip_frames = 0;
                    auto it = next_same.find(cand.tokens);
                    if (it == next_same.end()) {
                        next_same.emplace(cand.tokens, std::move(cand));
                    } else {
                        const float merged = log_add_exp(it->second.log_prob, cand.log_prob);
                        if (cand.log_prob > it->second.log_prob) {
                            it->second = std::move(cand);
                        }
                        it->second.log_prob = merged;
                    }
                }
                cur_t.clear();
                cur_t.reserve(next_same.size());
                for (auto & kv : next_same) cur_t.push_back(std::move(kv.second));
                std::sort(cur_t.begin(), cur_t.end(),
                          [](const Hypothesis & a, const Hypothesis & b) { return a.log_prob > b.log_prob; });
            } else {
                cur_t.clear();
            }
        }

        hyps_.clear();
        hyps_.reserve(next_map.size());
        for (auto & kv : next_map) {
            hyps_.push_back(std::move(kv.second));
        }
        std::sort(hyps_.begin(), hyps_.end(),
                  [](const Hypothesis & a, const Hypothesis & b) { return a.log_prob > b.log_prob; });
        if ((int) hyps_.size() > B) {
            hyps_.resize((size_t) B);
        }
    }
    return true;
}

void TransducerDecoder::extract_result(Result & out, bool finalized) const {
    const auto & cfg = model_.config();
    out.language = cfg.lang_codes[(size_t) lang_id_];
    out.encoder_frames = global_frame_;
    out.tokens.clear();
    out.mean_log_prob = 0.0f;
    if (hyps_.empty()) {
        out.text.clear();
        return;
    }
    const Hypothesis * best_ptr = &hyps_[0];
    if (finalized && !hotwords_.empty() && hyps_.size() > 1) {
        float best_eff = best_ptr->log_prob - best_ptr->hw_pending;
        for (size_t i = 1; i < hyps_.size(); ++i) {
            const float eff = hyps_[i].log_prob - hyps_[i].hw_pending;
            if (eff > best_eff) {
                best_eff = eff;
                best_ptr = &hyps_[i];
            }
        }
    }
    const Hypothesis & best = *best_ptr;
    out.tokens.reserve(best.tokens.size());
    double lp_sum = 0.0;
    int lp_count = 0;
    for (size_t i = 0; i < best.tokens.size(); ++i) {
        const int32_t tid = best.tokens[i];
        const int fr = best.frames[i];
        const float lp = (i < best.token_log_probs.size()) ? best.token_log_probs[i] : 0.0f;
        out.tokens.push_back({ tid, cfg.tokens[(size_t) tid], fr, (double) fr * 0.04, lp });
        // Average over content tokens (exclude <eou> marker id 12).
        if (!(tid == 12 && cfg.tokens[(size_t) tid] == "\"")) {
            lp_sum += (double) lp;
            ++lp_count;
        }
    }
    out.mean_log_prob = (lp_count > 0) ? (float) (lp_sum / (double) lp_count) : 0.0f;
    out.text = format_tokens(cfg, lang_id_, best.tokens);
}

std::string TransducerDecoder::format_tokens(const ModelConfig & cfg, int lang_id, const std::vector<int32_t> & ids) {
    std::string raw;
    std::string open_q, close_q;
    const bool map_quotes = (lang_id >= 0 && lang_id < (int) cfg.langs.size()) &&
                            split_quote_pair(cfg.langs[(size_t) lang_id].quotes, open_q, close_q);

    for (int32_t tid : ids) {
        if (tid < 0 || tid >= cfg.vocab_size || tid == cfg.blank_id) continue;
        const std::string & p = cfg.tokens[(size_t) tid];
        if (p.empty() || p == "<blk>" || p == "<sos/eos>" || p == "<unk>" || p == "<unused>") continue;
        if (p.rfind("<reserved", 0) == 0 || p.rfind("<dup:", 0) == 0) continue;
        // TinyASR v5.6: shared id 12 ("\"" in piece table) is the <eou> marker.
        if (tid == 12 && p == "\"") continue;
        if (map_quotes && p == "\xC2\xAB") { // «
            raw += open_q;
            continue;
        }
        if (map_quotes && p == "\xC2\xBB") { // »
            raw += close_q;
            continue;
        }
        raw += p;
    }

    // Replace SentencePiece U+2581 ("▁", UTF-8 E2 96 81) with ASCII space.
    std::string text;
    text.reserve(raw.size());
    for (size_t i = 0; i < raw.size(); ) {
        if (i + 2 < raw.size() &&
            (unsigned char) raw[i] == 0xE2 &&
            (unsigned char) raw[i + 1] == 0x96 &&
            (unsigned char) raw[i + 2] == 0x81) {
            text.push_back(' ');
            i += 3;
        } else {
            text.push_back(raw[i]);
            ++i;
        }
    }

    // Trim leading/trailing ASCII spaces.
    size_t start = 0;
    while (start < text.size() && text[start] == ' ') ++start;
    size_t end = text.size();
    while (end > start && text[end - 1] == ' ') --end;
    return text.substr(start, end - start);
}

} // namespace parakeet::tinyasr::detail
