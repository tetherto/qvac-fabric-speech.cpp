#pragma once

// Synthetic mini-GGUF builders for model-free unit & GPU tests covering both
// TinyASR architectures:
//   - Zipformer2 (2 stacks, ds=[1,2], RNN-T + optional LSTM + lang_embed/lang_dec)
//   - Zapformer  (2 stacks, ds=[1,2], TDT + Conv2 + stack with cnn_kernel=0)

#include "ggml.h"
#include "gguf.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace tinyasr_fixtures {

struct SynthTensor {
    std::string name;
    std::vector<int64_t> ne;
    std::vector<float> data;
};

inline std::vector<float> deterministic_values(size_t n, uint32_t seed, float scale = 0.08f) {
    std::vector<float> v(n);
    uint64_t state = 0x9E3779B97F4A7C15ULL ^ (uint64_t) seed * 0xBF58476D1CE4E5B9ULL;
    for (size_t i = 0; i < n; ++i) {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        const double u = (double) ((state >> 11) & ((1ULL << 53) - 1)) / (double) (1ULL << 53);
        v[i] = (float) ((2.0 * u - 1.0) * (double) scale);
    }
    return v;
}

inline void write_gguf_file(const std::string & path,
                            gguf_context * gf,
                            const std::vector<SynthTensor> & tensors) {
    const size_t n_tensors = tensors.size();
    size_t mem = n_tensors * ggml_tensor_overhead() + 4096;
    for (const auto & st : tensors) {
        mem += st.data.size() * sizeof(float) + 256;
    }
    ggml_context * ctx = ggml_init({ mem, nullptr, false });
    if (!ctx) {
        throw std::runtime_error("tinyasr fixture: ggml_init failed");
    }
    for (const auto & st : tensors) {
        ggml_tensor * t = nullptr;
        switch (st.ne.size()) {
            case 1: t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, st.ne[0]); break;
            case 2: t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, st.ne[0], st.ne[1]); break;
            case 3: t = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, st.ne[0], st.ne[1], st.ne[2]); break;
            case 4: t = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, st.ne[0], st.ne[1], st.ne[2], st.ne[3]); break;
            default:
                ggml_free(ctx);
                throw std::runtime_error("tinyasr fixture: unsupported rank");
        }
        ggml_set_name(t, st.name.c_str());
        if ((size_t) ggml_nelements(t) != st.data.size()) {
            ggml_free(ctx);
            throw std::runtime_error("tinyasr fixture: element count mismatch for " + st.name);
        }
        std::memcpy(t->data, st.data.data(), st.data.size() * sizeof(float));
        gguf_add_tensor(gf, t);
    }
    const bool ok = gguf_write_to_file(gf, path.c_str(), false);
    ggml_free(ctx);
    if (!ok) {
        throw std::runtime_error("tinyasr fixture: failed to write " + path);
    }
}

inline std::vector<std::string> make_synth_tokens(int shared, int lang_size, int n_langs) {
    std::vector<std::string> toks;
    const std::vector<std::string> special = {
        "<blk>", "<sos/eos>", "<unk>", "\xE2\x96\x81",
        ",", ".", "?", "!", ":", "\xE2\x80\xA6", "\xE2\x80\x94", "-", "\"",
        "\xC2\xAB", "\xC2\xBB", "%"
    };
    for (int i = 0; i < shared; ++i) {
        if (i < (int) special.size()) {
            toks.push_back(special[(size_t) i]);
        } else {
            toks.push_back("<reserved" + std::to_string(i) + ">");
        }
    }
    for (int l = 0; l < n_langs; ++l) {
        for (int i = 0; i < lang_size; ++i) {
            if (l == 0) {
                toks.push_back(i == 0 ? "\xE2\x96\x81" "hello" : (i == 1 ? "\xE2\x96\x81" "world" : "e" + std::to_string(i)));
            } else {
                toks.push_back(i == 0 ? "\xE2\x96\x81" "ciao" : (i == 1 ? "\xE2\x96\x81\xD2\x91" : "x" + std::to_string(i)));
            }
        }
    }
    return toks;
}

inline void write_synth_zipformer(const std::string & path, bool with_lstm = true) {
    const int n_stacks = 2;
    const std::vector<int32_t> num_layers = { 1, 1 };
    const std::vector<int32_t> ds_factors = { 1, 2 };
    const std::vector<int32_t> enc_dims   = { 16, 32 };
    const std::vector<int32_t> ff_dims    = { 32, 48 };
    const std::vector<int32_t> num_heads  = { 2, 2 };
    const std::vector<int32_t> q_dims     = { 8, 8 };
    const std::vector<int32_t> v_dims     = { 8, 8 };
    const std::vector<int32_t> p_dims     = { 4, 4 };
    const std::vector<int32_t> kernels    = { 5, 5 };

    const int pos_dim = 16;
    const int chunk = 8;
    const int left_ctx = 16;
    const int dec_dim = 16;
    const int join_dim = 16;
    const int enc_out_dim = 32;
    const int context = 2;
    const int lstm_h = with_lstm ? 12 : 0;
    const int shared = 16;
    const int lang_size = 16;
    const int n_langs = 2;
    const int vocab = shared + n_langs * lang_size;

    auto toks = make_synth_tokens(shared, lang_size, n_langs);

    gguf_context * gf = gguf_init_empty();
    gguf_set_val_str(gf, "general.architecture", "tinyasr");
    gguf_set_val_str(gf, "general.name", "synth-zipformer");
    gguf_set_val_str(gf, "tinyasr.arch", "zipformer");
    gguf_set_val_u32(gf, "tinyasr.sample_rate", 16000);
    gguf_set_val_u32(gf, "tinyasr.n_mels", 80);
    gguf_set_val_u32(gf, "tinyasr.n_stacks", n_stacks);
    gguf_set_val_u32(gf, "tinyasr.output_downsampling_factor", 2);
    gguf_set_val_u32(gf, "tinyasr.chunk_frames", chunk);
    gguf_set_val_u32(gf, "tinyasr.left_context_frames", left_ctx);
    gguf_set_val_u32(gf, "tinyasr.pos_dim", pos_dim);
    gguf_set_val_u32(gf, "tinyasr.num_freqs", 0);

    gguf_set_arr_data(gf, "tinyasr.num_encoder_layers", GGUF_TYPE_INT32, num_layers.data(), n_stacks);
    gguf_set_arr_data(gf, "tinyasr.downsampling_factor", GGUF_TYPE_INT32, ds_factors.data(), n_stacks);
    gguf_set_arr_data(gf, "tinyasr.encoder_dim", GGUF_TYPE_INT32, enc_dims.data(), n_stacks);
    gguf_set_arr_data(gf, "tinyasr.feedforward_dim", GGUF_TYPE_INT32, ff_dims.data(), n_stacks);
    gguf_set_arr_data(gf, "tinyasr.num_heads", GGUF_TYPE_INT32, num_heads.data(), n_stacks);
    gguf_set_arr_data(gf, "tinyasr.query_head_dim", GGUF_TYPE_INT32, q_dims.data(), n_stacks);
    gguf_set_arr_data(gf, "tinyasr.value_head_dim", GGUF_TYPE_INT32, v_dims.data(), n_stacks);
    gguf_set_arr_data(gf, "tinyasr.pos_head_dim", GGUF_TYPE_INT32, p_dims.data(), n_stacks);
    gguf_set_arr_data(gf, "tinyasr.cnn_module_kernel", GGUF_TYPE_INT32, kernels.data(), n_stacks);

    gguf_set_val_u32(gf, "tinyasr.vocab_size", vocab);
    gguf_set_val_u32(gf, "tinyasr.blank_id", 0);
    gguf_set_val_u32(gf, "tinyasr.decoder_dim", dec_dim);
    gguf_set_val_u32(gf, "tinyasr.joiner_dim", join_dim);
    gguf_set_val_u32(gf, "tinyasr.encoder_out_dim", enc_out_dim);
    gguf_set_val_u32(gf, "tinyasr.context_size", context);
    gguf_set_val_u32(gf, "tinyasr.dec_conv2_k", 0);
    gguf_set_val_u32(gf, "tinyasr.dec_lstm_hidden", lstm_h);
    gguf_set_val_u32(gf, "tinyasr.num_durations", 0);

    gguf_set_val_u32(gf, "tinyasr.n_langs", n_langs);
    gguf_set_val_u32(gf, "tinyasr.shared_vocab", shared);
    gguf_set_val_u32(gf, "tinyasr.lang_vocab_size", lang_size);
    gguf_set_val_bool(gf, "tinyasr.first_block_all", false);

    const char * langs_c[] = { "en", "it" };
    const char * own_c[]   = { "", "\xD2\x91" };
    const char * fs_c[]    = { ".", "." };
    const char * q_c[]     = { "\xE2\x80\x9C\xE2\x80\x9D", "" };
    const char * empty_c[] = { "", "" };
    gguf_set_arr_str(gf, "tinyasr.langs", langs_c, n_langs);
    gguf_set_arr_str(gf, "tinyasr.lang_own", own_c, n_langs);
    gguf_set_arr_str(gf, "tinyasr.lang_full_stop", fs_c, n_langs);
    gguf_set_arr_str(gf, "tinyasr.lang_quotes", q_c, n_langs);
    gguf_set_arr_str(gf, "tinyasr.lang_units", empty_c, n_langs);
    gguf_set_arr_str(gf, "tinyasr.lang_ends", empty_c, n_langs);
    gguf_set_arr_str(gf, "tinyasr.lang_trim", empty_c, n_langs);

    std::vector<const char *> tok_ptrs;
    tok_ptrs.reserve(toks.size());
    for (const auto & s : toks) tok_ptrs.push_back(s.c_str());
    gguf_set_arr_str(gf, "tokenizer.ggml.tokens", tok_ptrs.data(), tok_ptrs.size());

    std::vector<SynthTensor> ts;
    uint32_t seed = 100;
    auto add = [&](const std::string & name, std::vector<int64_t> ne, float scale = 0.08f) {
        size_t n = 1;
        for (int64_t d : ne) n *= (size_t) d;
        ts.push_back({ name, std::move(ne), deterministic_values(n, seed++, scale) });
    };
    auto add_const = [&](const std::string & name, std::vector<int64_t> ne, float val) {
        size_t n = 1;
        for (int64_t d : ne) n *= (size_t) d;
        ts.push_back({ name, std::move(ne), std::vector<float>(n, val) });
    };

    // Subsampling (c1=8, c2=32, c3=128 to keep ConvNeXt cache [19,3,128])
    add("enc_emb.conv0.weight", { 3, 3, 1, 8 });
    add("enc_emb.conv0.bias",   { 8 });
    add("enc_emb.conv1.weight", { 3, 3, 8, 32 });
    add("enc_emb.conv1.bias",   { 32 });
    add("enc_emb.conv2.weight", { 3, 3, 32, 128 });
    add("enc_emb.conv2.bias",   { 128 });
    add("enc_emb.cn.dw.weight", { 7, 7, 1, 128 });
    add("enc_emb.cn.dw.bias",   { 128 });
    add("enc_emb.cn.pw1.weight",{ 128, 384 });
    add("enc_emb.cn.pw1.bias",  { 384 });
    add("enc_emb.cn.pw2.weight",{ 384, 128 });
    add("enc_emb.cn.pw2.bias",  { 128 });
    add("enc_emb.out.weight",   { 19 * 128, enc_dims[0] }, 0.02f);
    add("enc_emb.out.bias",     { enc_dims[0] });
    add("enc_emb.norm.bias",    { enc_dims[0] }, 0.01f);
    add_const("enc_emb.norm.log_scale", { 1 }, 0.0f);

    for (int s = 0; s < n_stacks; ++s) {
        const int d = enc_dims[(size_t) s];
        const int ds = ds_factors[(size_t) s];
        const int nl = num_layers[(size_t) s];
        const int H = num_heads[(size_t) s];
        const int qd = q_dims[(size_t) s];
        const int vd = v_dims[(size_t) s];
        const int pd = p_dims[(size_t) s];
        const int ff = ff_dims[(size_t) s];
        const int k = kernels[(size_t) s];
        const int kh = (k + 1) / 2;
        const int na_h = (3 * d) / 4;

        if (ds > 1) {
            add("enc.s" + std::to_string(s) + ".ds.bias", { ds });
            add_const("enc.s" + std::to_string(s) + ".comb.scale", { d }, 0.5f);
        }
        for (int l = 0; l < nl; ++l) {
            const std::string p = "enc.s" + std::to_string(s) + ".l" + std::to_string(l);
            const int aw_out = (2 * qd + pd) * H;
            add(p + ".aw.in.weight",  { d, aw_out });
            add(p + ".aw.in.bias",    { aw_out });
            add(p + ".aw.pos.weight", { pos_dim, H * pd });

            for (int si : { 1, 2 }) {
                const std::string sp = p + ".sa" + std::to_string(si);
                add(sp + ".in.weight",  { d, H * vd });
                add(sp + ".in.bias",    { H * vd });
                add(sp + ".out.weight", { H * vd, d });
                add(sp + ".out.bias",   { d });
            }

            add(p + ".na.in.weight",  { d, 3 * na_h });
            add(p + ".na.in.bias",    { 3 * na_h });
            add(p + ".na.out.weight", { na_h, d });
            add(p + ".na.out.bias",   { d });

            const int ff_sizes[3] = { (ff * 3) / 4, ff, (ff * 5) / 4 };
            for (int fi = 0; fi < 3; ++fi) {
                const std::string fp = p + ".ff" + std::to_string(fi + 1);
                add(fp + ".in.weight",  { d, ff_sizes[fi] });
                add(fp + ".in.bias",    { ff_sizes[fi] });
                add(fp + ".out.weight", { ff_sizes[fi], d });
                add(fp + ".out.bias",   { d });
            }

            for (int ci : { 1, 2 }) {
                const std::string cp = p + ".c" + std::to_string(ci);
                add(cp + ".in.weight",   { d, 2 * d });
                add(cp + ".in.bias",     { 2 * d });
                add(cp + ".dw_c.weight", { kh, 1, d });
                add(cp + ".dw_c.bias",   { d });
                add(cp + ".dw_k.weight", { k, 1, d });
                add(cp + ".dw_k.bias",   { d });
                add(cp + ".dw_s",        { k, d, 2 }, 0.05f);
                add(cp + ".out.weight",  { d, d });
                add(cp + ".out.bias",    { d });
            }

            add(p + ".norm.bias", { d }, 0.01f);
            add_const(p + ".norm.log_scale", { 1 }, 0.0f);
            add_const(p + ".byp_mid", { d }, 0.5f);
            add_const(p + ".byp",     { d }, 0.5f);
        }
    }
    add("enc.out_ds.bias", { 2 });

    add("lang_embed.weight", { enc_dims[0], n_langs });
    add("lang_dec.weight",   { dec_dim, n_langs });

    add("dec.emb.weight",  { dec_dim, vocab });
    add("dec.conv.weight", { context, 4, dec_dim });
    if (with_lstm) {
        add("dec.lstm.w_ih",        { dec_dim, 4 * lstm_h });
        add("dec.lstm.w_hh",        { lstm_h, 4 * lstm_h });
        add("dec.lstm.b_ih",        { 4 * lstm_h });
        add("dec.lstm.b_hh",        { 4 * lstm_h });
        add("dec.lstm.proj.weight", { lstm_h, dec_dim });
        add_const("dec.lstm.gate",  { 1 }, 0.25f);
    }

    add("join.enc.weight", { enc_out_dim, join_dim });
    add("join.enc.bias",   { join_dim });
    add("join.dec.weight", { dec_dim, join_dim });
    add("join.dec.bias",   { join_dim });
    add("join.out.weight", { join_dim, vocab });
    add("join.out.bias",   { vocab });

    write_gguf_file(path, gf, ts);
    gguf_free(gf);
}

inline void write_synth_zapformer(const std::string & path) {
    const int n_stacks = 2;
    const std::vector<int32_t> num_layers = { 1, 1 };
    const std::vector<int32_t> ds_factors = { 1, 2 };
    const std::vector<int32_t> enc_dims   = { 16, 32 };
    const std::vector<int32_t> ff_dims    = { 32, 64 };
    const std::vector<int32_t> num_heads  = { 2, 2 };
    const std::vector<int32_t> q_dims     = { 8, 8 };
    const std::vector<int32_t> v_dims     = { 8, 8 };
    const std::vector<int32_t> p_dims     = { 4, 4 };
    // Stack 0 has conv (k=5); stack 1 has no conv/ff2 (k=0), mirroring real Zapformer stack 2!
    const std::vector<int32_t> kernels    = { 5, 0 };
    const std::vector<int32_t> durs       = { 0, 1, 2, 3, 4 };

    const int num_freqs = 16;
    const int chunk = 8;
    const int left_ctx = 16;
    const int dec_dim = 16;
    const int join_dim = 16;
    const int enc_out_dim = 32; // d0 * out_ds = 16 * 2
    const int context = 4;
    const int dec_conv2_k = 3;
    const int k1 = context - dec_conv2_k + 1; // 2
    const int shared = 16;
    const int lang_size = 16;
    const int n_langs = 2;
    const int vocab = shared + n_langs * lang_size;

    auto toks = make_synth_tokens(shared, lang_size, n_langs);

    gguf_context * gf = gguf_init_empty();
    gguf_set_val_str(gf, "general.architecture", "tinyasr");
    gguf_set_val_str(gf, "general.name", "synth-zapformer");
    gguf_set_val_str(gf, "tinyasr.arch", "zapformer");
    gguf_set_val_u32(gf, "tinyasr.sample_rate", 16000);
    gguf_set_val_u32(gf, "tinyasr.n_mels", 80);
    gguf_set_val_u32(gf, "tinyasr.n_stacks", n_stacks);
    gguf_set_val_u32(gf, "tinyasr.output_downsampling_factor", 2);
    gguf_set_val_u32(gf, "tinyasr.chunk_frames", chunk);
    gguf_set_val_u32(gf, "tinyasr.left_context_frames", left_ctx);
    gguf_set_val_u32(gf, "tinyasr.pos_dim", 0);
    gguf_set_val_u32(gf, "tinyasr.num_freqs", num_freqs);

    gguf_set_arr_data(gf, "tinyasr.num_encoder_layers", GGUF_TYPE_INT32, num_layers.data(), n_stacks);
    gguf_set_arr_data(gf, "tinyasr.downsampling_factor", GGUF_TYPE_INT32, ds_factors.data(), n_stacks);
    gguf_set_arr_data(gf, "tinyasr.encoder_dim", GGUF_TYPE_INT32, enc_dims.data(), n_stacks);
    gguf_set_arr_data(gf, "tinyasr.feedforward_dim", GGUF_TYPE_INT32, ff_dims.data(), n_stacks);
    gguf_set_arr_data(gf, "tinyasr.num_heads", GGUF_TYPE_INT32, num_heads.data(), n_stacks);
    gguf_set_arr_data(gf, "tinyasr.query_head_dim", GGUF_TYPE_INT32, q_dims.data(), n_stacks);
    gguf_set_arr_data(gf, "tinyasr.value_head_dim", GGUF_TYPE_INT32, v_dims.data(), n_stacks);
    gguf_set_arr_data(gf, "tinyasr.pos_head_dim", GGUF_TYPE_INT32, p_dims.data(), n_stacks);
    gguf_set_arr_data(gf, "tinyasr.cnn_module_kernel", GGUF_TYPE_INT32, kernels.data(), n_stacks);

    gguf_set_val_u32(gf, "tinyasr.vocab_size", vocab);
    gguf_set_val_u32(gf, "tinyasr.blank_id", 0);
    gguf_set_val_u32(gf, "tinyasr.decoder_dim", dec_dim);
    gguf_set_val_u32(gf, "tinyasr.joiner_dim", join_dim);
    gguf_set_val_u32(gf, "tinyasr.encoder_out_dim", enc_out_dim);
    gguf_set_val_u32(gf, "tinyasr.context_size", context);
    gguf_set_val_u32(gf, "tinyasr.dec_conv2_k", dec_conv2_k);
    gguf_set_val_u32(gf, "tinyasr.dec_lstm_hidden", 0);
    gguf_set_val_u32(gf, "tinyasr.num_durations", (uint32_t) durs.size());
    gguf_set_arr_data(gf, "tinyasr.tdt_durations", GGUF_TYPE_INT32, durs.data(), durs.size());

    gguf_set_val_u32(gf, "tinyasr.n_langs", n_langs);
    gguf_set_val_u32(gf, "tinyasr.shared_vocab", shared);
    gguf_set_val_u32(gf, "tinyasr.lang_vocab_size", lang_size);
    gguf_set_val_bool(gf, "tinyasr.first_block_all", true);

    const char * langs_c[] = { "ja", "ja-Kana" };
    const char * empty_c[] = { "", "" };
    const char * fs_c[]    = { ".", "." };
    gguf_set_arr_str(gf, "tinyasr.langs", langs_c, n_langs);
    gguf_set_arr_str(gf, "tinyasr.lang_own", empty_c, n_langs);
    gguf_set_arr_str(gf, "tinyasr.lang_full_stop", fs_c, n_langs);
    gguf_set_arr_str(gf, "tinyasr.lang_quotes", empty_c, n_langs);
    gguf_set_arr_str(gf, "tinyasr.lang_units", empty_c, n_langs);
    gguf_set_arr_str(gf, "tinyasr.lang_ends", empty_c, n_langs);
    gguf_set_arr_str(gf, "tinyasr.lang_trim", empty_c, n_langs);

    std::vector<const char *> tok_ptrs;
    tok_ptrs.reserve(toks.size());
    for (const auto & s : toks) tok_ptrs.push_back(s.c_str());
    gguf_set_arr_str(gf, "tokenizer.ggml.tokens", tok_ptrs.data(), tok_ptrs.size());

    std::vector<SynthTensor> ts;
    uint32_t seed = 500;
    auto add = [&](const std::string & name, std::vector<int64_t> ne, float scale = 0.08f) {
        size_t n = 1;
        for (int64_t d : ne) n *= (size_t) d;
        ts.push_back({ name, std::move(ne), deterministic_values(n, seed++, scale) });
    };
    auto add_const = [&](const std::string & name, std::vector<int64_t> ne, float val) {
        size_t n = 1;
        for (int64_t d : ne) n *= (size_t) d;
        ts.push_back({ name, std::move(ne), std::vector<float>(n, val) });
    };

    // Subsampling (c1=16, c2=64, c3=128)
    add("enc_emb.conv0.weight", { 3, 3, 1, 16 });
    add("enc_emb.conv0.bias",   { 16 });
    add("enc_emb.conv1.weight", { 3, 3, 16, 64 });
    add("enc_emb.conv1.bias",   { 64 });
    add("enc_emb.conv2.weight", { 3, 3, 64, 128 });
    add("enc_emb.conv2.bias",   { 128 });
    add("enc_emb.cn.dw.weight", { 7, 7, 1, 128 });
    add("enc_emb.cn.dw.bias",   { 128 });
    add("enc_emb.cn.pw1.weight",{ 128, 384 });
    add("enc_emb.cn.pw1.bias",  { 384 });
    add("enc_emb.cn.pw2.weight",{ 384, 128 });
    add("enc_emb.cn.pw2.bias",  { 128 });
    add("enc_emb.out.weight",   { 19 * 128, enc_dims[0] }, 0.02f);
    add("enc_emb.out.bias",     { enc_dims[0] });

    for (int s = 0; s < n_stacks; ++s) {
        const int d = enc_dims[(size_t) s];
        const int ds = ds_factors[(size_t) s];
        const int full_d = enc_dims[0] * ds;
        const int nl = num_layers[(size_t) s];
        const int H = num_heads[(size_t) s];
        const int qd = q_dims[(size_t) s];
        const int vd = v_dims[(size_t) s];
        const int pd = p_dims[(size_t) s];
        const int ff = ff_dims[(size_t) s];
        const int k = kernels[(size_t) s];

        const std::string sp = "enc.s" + std::to_string(s);
        add(sp + ".proj.weight", { full_d, d }, 0.1f);
        ts.push_back({ sp + ".res_scales", { nl + 1 }, { -0.8f, 0.7f } });
        add_const(sp + ".in_scale", { 1 }, 1.0f);

        for (int l = 0; l < nl; ++l) {
            const std::string p = sp + ".l" + std::to_string(l);
            add(p + ".ff1.in.weight",  { d, ff });
            add(p + ".ff1.in.bias",    { ff });
            add(p + ".ff1.out.weight", { ff, d });
            add(p + ".ff1.out.bias",   { d });

            add_const(p + ".sa.norm.scale", { 1 }, 0.5f);
            add_const(p + ".sa.norm.eps",   { 1 }, 0.1f);
            const int qkp_out = (2 * qd + pd) * H;
            add(p + ".sa.qkp.weight",  { d, qkp_out });
            add(p + ".sa.qkp.bias",    { qkp_out });
            add(p + ".sa.rpos.weight", { 2 * num_freqs, pd, H }, 0.04f);
            add(p + ".sa.vg.weight",   { d, 3 * H * vd });
            add(p + ".sa.vg.bias",     { 3 * H * vd });
            add(p + ".sa.wm",          { H * vd }, 0.1f);
            add(p + ".sa.out.weight",  { H * vd, d });
            add(p + ".sa.out.bias",    { d });

            if (k > 0) {
                add(p + ".conv.in.weight",  { d, 2 * d });
                add(p + ".conv.in.bias",    { 2 * d });
                add(p + ".conv.dw.weight",  { k, 1, d });
                add(p + ".conv.wm",         { d }, 0.1f);
                add(p + ".conv.out.weight", { d, d });
                add(p + ".conv.out.bias",   { d });

                add(p + ".ff2.in.weight",   { d, ff });
                add(p + ".ff2.in.bias",     { ff });
                add(p + ".ff2.out.weight",  { ff, d });
                add(p + ".ff2.out.bias",    { d });
            }

            add_const(p + ".norm.scale",  { 1 }, 0.5f);
            add_const(p + ".norm.offset", { 1 }, 0.01f);
            add_const(p + ".norm.b_rms",  { 1 }, 0.1f);
            add_const(p + ".norm.b_frm",  { 1 }, 0.05f);
        }
    }

    add_const("enc.out_norm.scale", { 1 }, 0.5f);
    add_const("enc.out_norm.eps",   { 1 }, 0.1f);

    add("lang_embed.weight", { enc_dims[0], n_langs });
    add("lang_dec.weight",   { dec_dim, n_langs });

    add("dec.emb.weight",    { dec_dim, vocab });
    add("dec.conv.weight",   { k1, 4, dec_dim });
    add("dec.c2.dw.weight",  { dec_conv2_k, 1, dec_dim });
    add("dec.c2.dw.bias",    { dec_dim });
    add("dec.c2.in.weight",  { dec_dim, dec_dim });
    add("dec.c2.in.bias",    { dec_dim });
    add("dec.c2.out.weight", { dec_dim / 2, dec_dim });
    add_const("dec.c2.gate", { 1 }, 0.3f);

    add("join.enc.weight", { enc_out_dim, join_dim });
    add("join.enc.bias",   { join_dim });
    add("join.dec.weight", { dec_dim, join_dim });
    add("join.dec.bias",   { join_dim });
    add("join.out.weight", { join_dim, vocab });
    add("join.out.bias",   { vocab });
    add("join.dur.weight", { join_dim, (int64_t) durs.size() });
    add("join.dur.bias",   { (int64_t) durs.size() });

    write_gguf_file(path, gf, ts);
    gguf_free(gf);
}

} // namespace tinyasr_fixtures
