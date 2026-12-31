#include "tinyasr_fixtures.h"

#include "parakeet/tinyasr.h"
#include "tinyasr/tinyasr_cli.h"
#include "tinyasr/tinyasr_coreml_mil.h"
#include "tinyasr/tinyasr_decoder.h"
#include "tinyasr/tinyasr_encoder.h"
#include "tinyasr/tinyasr_fbank.h"
#include "tinyasr/tinyasr_model.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using namespace parakeet::tinyasr;
using namespace parakeet::tinyasr::detail;

namespace {

void require(bool cond, const std::string & msg) {
    if (!cond) {
        throw std::runtime_error("FAIL: " + msg);
    }
}

std::vector<float> make_test_pcm(size_t n_samples) {
    std::vector<float> pcm(n_samples);
    for (size_t i = 0; i < n_samples; ++i) {
        const float t = (float) i / 16000.0f;
        pcm[i] = 0.25f * std::sin(2.0f * 3.14159265f * 440.0f * t) +
                 0.12f * std::sin(2.0f * 3.14159265f * 1320.0f * t);
    }
    return pcm;
}

void test_fbank_batch_vs_stream() {
    FbankExtractor fb;
    const auto pcm = make_test_pcm(16000 + 373); // non-multiple of frame shift
    int n_batch = 0;
    const auto batch = fb.compute(pcm.data(), pcm.size(), n_batch);
    require(n_batch == (int) ((pcm.size() + 80) / 160), "fbank batch frame count");
    require((int) batch.size() == n_batch * 80, "fbank batch vector size");
    for (float v : batch) require(std::isfinite(v), "fbank non-finite value");

    // Stream in irregular chunks (77, 211, 509, 1000 samples...)
    FbankStream st(fb);
    std::vector<float> streamed;
    const size_t steps[] = { 77, 50, 211, 509, 13, 1024, 3333 };
    size_t pos = 0;
    int s_idx = 0;
    int n_stream = 0;
    while (pos < pcm.size()) {
        const size_t step = std::min(steps[s_idx % 7], pcm.size() - pos);
        n_stream += st.push(pcm.data() + pos, step, streamed);
        pos += step;
        ++s_idx;
    }
    n_stream += st.flush(streamed);
    require(n_stream == n_batch, "fbank stream frame count mismatch");
    float max_diff = 0.0f;
    for (size_t i = 0; i < batch.size(); ++i) {
        max_diff = std::max(max_diff, std::fabs(batch[i] - streamed[i]));
    }
    std::printf("[fbank] batch vs stream (%d frames): max_diff=%g\n", n_batch, max_diff);
    require(max_diff < 1e-5f, "fbank stream vs batch divergence");
}

void test_zipformer_unit_and_streaming(const std::string & path) {
    TinyAsrModel model(path, /*use_gpu=*/false, /*n_threads=*/2, "cpu");
    require(model.config().arch == Arch::Zipformer, "zipformer arch");
    require(!model.config().is_tdt(), "zipformer rnnt");
    require(model.config().dec_lstm_hidden == 12, "zipformer lstm hidden");
    require(model.resolve_language("") == 0, "default lang 0");
    require(model.resolve_language("en") == 0, "lang en");
    require(model.resolve_language("IT") == 1, "case-insensitive lang it");
    require(model.resolve_language("1") == 1, "numeric lang index");

    bool threw = false;
    try { model.resolve_language("xx"); } catch (const std::exception &) { threw = true; }
    require(threw, "unknown language should throw");

    // Verify language vocabulary masking (first_block_all=false, own="ґ" on lang 1).
    const auto allowed_en = model.allowed_token_ids(0);
    const auto allowed_it = model.allowed_token_ids(1);
    // Token 17 is "▁world" (en block), token 33 is "▁ґ" (it block with own char).
    require(std::find(allowed_en.begin(), allowed_en.end(), 0) != allowed_en.end(), "en allows blank");
    require(std::find(allowed_en.begin(), allowed_en.end(), 1) == allowed_en.end(), "en forbids <sos/eos>");
    require(std::find(allowed_en.begin(), allowed_en.end(), 16) != allowed_en.end(), "en allows block 0");
    require(std::find(allowed_en.begin(), allowed_en.end(), 32) == allowed_en.end(), "en forbids block 1");
    require(std::find(allowed_it.begin(), allowed_it.end(), 33) != allowed_it.end(), "it allows own char token");
    require(std::find(allowed_it.begin(), allowed_it.end(), 16) == allowed_it.end(), "it forbids block 0 when first_block_all=false");

    // Verify text formatting (SentencePiece ▁, <eou> id 12 stripped, quotes mapped).
    const std::string formatted = TransducerDecoder::format_tokens(model.config(), 0, { 13, 18, 17, 14, 12 });
    require(formatted == "\xE2\x80\x9C" "e2 world" "\xE2\x80\x9D",
            "format_tokens mismatch: got '" + formatted + "'");

    // Verify Zipformer offline vs streaming chunked equivalence on synthetic fbank.
    // Note: Zipformer offline ConvNeXt pads 3 zeros on left and 3 on right, while
    // streaming uses 3 real right-lookahead frames per chunk. So on a single chunk
    // followed by 3 zero right-lookahead frames (or exact multi-chunk where we
    // compare against offline chunked attention/conv on the interior), let's verify
    // both finite determinism AND streaming equivalence with chunk_size = 8!
    const int chunk = model.config().chunk_frames; // 8
    const int n_chunks = 3;
    const int total_50hz = n_chunks * chunk;       // 24
    const int total_fbank = 2 * (total_50hz + 3) + 7; // 61 frames (gives 24 + 3 ConvNeXt lookahead)
    std::vector<float> fbank((size_t) total_fbank * 80u);
    for (size_t i = 0; i < fbank.size(); ++i) {
        fbank[i] = std::sin((float) i * 0.17f) * 0.5f;
    }

    // Run streaming chunks of size (2*chunk + 13) with stride 2*chunk.
    EncoderStreamState st;
    st.init(model);
    std::vector<float> stream_cat;
    const int need = 2 * chunk + 13;
    const int stride = 2 * chunk;
    int total_out_stream = 0;
    for (int c = 0; c < n_chunks; ++c) {
        int out_f = 0;
        auto y = zipformer_encode_chunk(model, fbank.data() + (size_t) (c * stride) * 80u,
                                        need, chunk, /*lang_id=*/1, st, out_f);
        require(out_f == chunk / 2, "zipformer stream chunk out_frames");
        stream_cat.insert(stream_cat.end(), y.begin(), y.end());
        total_out_stream += out_f;
    }

    // Offline chunked over the exact same 24 + 3 frames: first 24 50Hz frames (= 12 25Hz frames)
    // match streaming identically because ConvNeXt sees the exact same 3 right frames from fbank!
    int out_off = 0;
    auto off = zipformer_encode_offline(model, fbank.data(), total_fbank, /*lang_id=*/1, out_off, chunk);
    require(out_off >= total_out_stream, "zipformer offline out_frames");
    float max_diff = 0.0f;
    for (size_t i = 0; i < stream_cat.size(); ++i) {
        require(std::isfinite(stream_cat[i]) && std::isfinite(off[i]), "zipformer non-finite output");
        max_diff = std::max(max_diff, std::fabs(stream_cat[i] - off[i]));
    }
    std::printf("[zipformer] streaming vs chunked-offline (%d frames): max_diff=%g\n", total_out_stream, max_diff);
    require(max_diff < 1e-4f, "zipformer streaming vs chunked-offline mismatch");

    // End-to-end Engine + Stream API (greedy + beam + reset).
    Options opts;
    opts.model_path = path;
    opts.backend = "cpu";
    opts.n_threads = 2;
    Engine eng(opts);
    require(eng.arch() == Arch::Zipformer, "engine arch");
    require(!eng.is_tdt(), "engine rnnt");
    require(eng.languages().size() == 2, "engine languages");

    const auto pcm = make_test_pcm(16000);
    TranscribeRequest req_g;
    req_g.language = "en";
    req_g.beam_size = 1;
    const Result r1 = eng.transcribe(pcm.data(), pcm.size(), 16000, req_g);
    const Result r2 = eng.transcribe(pcm.data(), pcm.size(), 16000, req_g);
    require(r1.encoder_frames > 0 && r1.text == r2.text, "zipformer offline determinism");

    TranscribeRequest req_b = req_g;
    req_b.beam_size = 4;
    const Result rb = eng.transcribe(pcm.data(), pcm.size(), 16000, req_b);
    require(rb.encoder_frames == r1.encoder_frames, "zipformer beam frames");

    auto stream = eng.create_stream(req_g);
    stream->accept_waveform(pcm.data(), 6400, 16000);
    const Result p1 = stream->partial();
    require(p1.language == "en", "stream partial lang");
    stream->accept_waveform(pcm.data() + 6400, pcm.size() - 6400, 16000);
    const Result sf = stream->finalize(0.32f);
    require(sf.encoder_frames > 0, "zipformer stream finalize frames");

    TranscribeRequest req_it;
    req_it.language = "it";
    stream->reset(req_it);
    stream->accept_waveform(pcm.data(), pcm.size(), 16000);
    const Result sf_it = stream->finalize(0.16f);
    require(sf_it.language == "it" && sf_it.encoder_frames > 0, "zipformer stream reset lang");
}

void test_zapformer_unit_and_streaming(const std::string & path) {
    TinyAsrModel model(path, /*use_gpu=*/false, /*n_threads=*/2, "cpu");
    require(model.config().arch == Arch::Zapformer, "zapformer arch");
    require(model.config().is_tdt(), "zapformer tdt");
    require(model.config().dec_conv2_k == 3, "zapformer conv2_k");
    require(model.resolve_language("ja-Kana") == 1, "zapformer lang ja-Kana");

    // Verify exact mathematical equivalence between Zapformer streaming_forward
    // and chunked offline forward (including causal ConvNeXt, CausalSequenceNorm,
    // causal WeightedMean, RelPosScores, conv stack 0 + no-conv stack 1!).
    const int chunk = model.config().chunk_frames; // 8
    const int n_chunks = 3;
    const int total_50hz = n_chunks * chunk;       // 24
    const int total_fbank = 2 * total_50hz + 7;    // 55
    std::vector<float> fbank((size_t) total_fbank * 80u);
    for (size_t i = 0; i < fbank.size(); ++i) {
        fbank[i] = std::cos((float) i * 0.13f) * 0.5f;
    }

    int out_off = 0;
    auto off = zapformer_encode_offline(model, fbank.data(), total_fbank, /*lang_id=*/0, out_off, chunk);
    require(out_off == total_50hz / 2, "zapformer offline out_frames");

    EncoderStreamState st;
    st.init(model);
    std::vector<float> stream_cat;
    const int need = 2 * chunk + 7;
    const int stride = 2 * chunk;
    int total_out_stream = 0;
    for (int c = 0; c < n_chunks; ++c) {
        int out_f = 0;
        auto y = zapformer_encode_chunk(model, fbank.data() + (size_t) (c * stride) * 80u,
                                        need, chunk, /*lang_id=*/0, st, out_f);
        require(out_f == chunk / 2, "zapformer stream chunk out_frames");
        stream_cat.insert(stream_cat.end(), y.begin(), y.end());
        total_out_stream += out_f;
    }
    require(total_out_stream == out_off && stream_cat.size() == off.size(), "zapformer stream vs offline size");

    float max_diff = 0.0f;
    for (size_t i = 0; i < off.size(); ++i) {
        require(std::isfinite(stream_cat[i]) && std::isfinite(off[i]), "zapformer non-finite output");
        max_diff = std::max(max_diff, std::fabs(stream_cat[i] - off[i]));
    }
    std::printf("[zapformer] streaming vs chunked-offline (%d frames): max_diff=%g\n", out_off, max_diff);
    require(max_diff < 1e-4f, "zapformer streaming vs chunked-offline mismatch");

    // End-to-end Engine + Stream API (TDT greedy + beam + streaming_chunks).
    Options opts;
    opts.model_path = path;
    opts.backend = "cpu";
    opts.n_threads = 2;
    Engine eng(opts);
    require(eng.arch() == Arch::Zapformer, "zapformer engine arch");
    require(eng.is_tdt(), "zapformer engine tdt");

    const auto pcm = make_test_pcm(16000);
    TranscribeRequest req;
    req.language = "ja";
    req.beam_size = 1;
    const Result r1 = eng.transcribe(pcm.data(), pcm.size(), 16000, req);
    const Result r2 = eng.transcribe(pcm.data(), pcm.size(), 16000, req);
    require(r1.encoder_frames > 0 && r1.text == r2.text, "zapformer offline determinism");

    req.beam_size = 4;
    const Result rb = eng.transcribe(pcm.data(), pcm.size(), 16000, req);
    require(rb.encoder_frames == r1.encoder_frames, "zapformer beam frames");

    req.streaming_chunks = true;
    const Result rs = eng.transcribe(pcm.data(), pcm.size(), 16000, req);
    require(rs.encoder_frames > 0, "zapformer streaming_chunks frames");
}

void test_hotwords_logprobs_and_hardening(const std::string & zip_path) {
    Options opts;
    opts.model_path = zip_path;
    opts.backend = "cpu";
    opts.n_threads = 2;
    Engine eng(opts);

    const auto pcm = make_test_pcm(16000);

    // Per-token log_prob and mean_log_prob must be finite and <= 0.
    TranscribeRequest req;
    req.language = "en";
    req.beam_size = 2;
    const Result r = eng.transcribe(pcm.data(), pcm.size(), 16000, req);
    require(std::isfinite(r.mean_log_prob) && r.mean_log_prob <= 0.0f, "mean_log_prob finite <= 0");
    for (const auto & tk : r.tokens) {
        require(std::isfinite(tk.log_prob) && tk.log_prob <= 0.0f, "token log_prob finite <= 0");
    }

    // Hotwords context biasing should accept phrases and remain finite & deterministic.
    TranscribeRequest hw_req = req;
    hw_req.hotwords = { "hello", "world", "e2" };
    hw_req.hotword_score = 2.0f;
    const Result r_hw1 = eng.transcribe(pcm.data(), pcm.size(), 16000, hw_req);
    const Result r_hw2 = eng.transcribe(pcm.data(), pcm.size(), 16000, hw_req);
    require(r_hw1.text == r_hw2.text, "hotword decoding determinism");
    require(std::isfinite(r_hw1.mean_log_prob), "hotword mean_log_prob finite");

    // HotwordTrie unit behavior: advancing, committing, and backing off uncommitted partial bonus.
    TinyAsrModel model(zip_path, false, 2, "cpu");
    HotwordTrie trie;
    const auto allowed = model.allowed_token_ids(0);
    trie.build(model.config(), allowed, { "hello world" }, 1.5f);
    require(!trie.empty(), "hotword trie built");
    float pending = 0.0f, delta = 0.0f;
    const int s1 = trie.step(0, 16, pending, delta); // "▁hello"
    require(s1 > 0 && std::fabs(delta - 1.5f) < 1e-6f && std::fabs(pending - 1.5f) < 1e-6f, "trie prefix advance");
    // Unmatched next token backs off pending bonus to 0.
    const int s_fail = trie.step(s1, 18, pending, delta);
    require(s_fail == 0 && std::fabs(delta - (-1.5f)) < 1e-6f && pending == 0.0f, "trie prefix backoff");
    // Complete phrase commits bonus without leaving pending balance.
    const int s1b = trie.step(0, 16, pending, delta);
    (void) trie.step(s1b, 17, pending, delta); // "▁world"
    require(std::fabs(delta - 1.5f) < 1e-6f && pending == 0.0f, "trie phrase commit");

    // Stream reset() produces identical results on reused stream.
    auto stream = eng.create_stream(req);
    stream->accept_waveform(pcm.data(), pcm.size(), 16000);
    const Result s_first = stream->finalize();
    stream->reset(req);
    stream->accept_waveform(pcm.data(), pcm.size(), 16000);
    const Result s_second = stream->finalize();
    require(s_first.text == s_second.text && s_first.encoder_frames == s_second.encoder_frames,
            "stream reset determinism");

    // Reject NaN and Inf PCM in both offline and streaming paths.
    auto expect_throw = [](auto && fn, const std::string & msg) {
        bool threw = false;
        try { fn(); } catch (const std::exception &) { threw = true; }
        require(threw, msg);
    };
    std::vector<float> nan_pcm = pcm;
    nan_pcm[100] = std::numeric_limits<float>::quiet_NaN();
    expect_throw([&]() { (void) eng.transcribe(nan_pcm.data(), nan_pcm.size(), 16000, req); }, "reject NaN offline");
    expect_throw([&]() { stream->accept_waveform(nan_pcm.data(), nan_pcm.size(), 16000); }, "reject NaN stream");

    std::vector<float> inf_pcm = pcm;
    inf_pcm[200] = std::numeric_limits<float>::infinity();
    expect_throw([&]() { (void) eng.transcribe(inf_pcm.data(), inf_pcm.size(), 16000, req); }, "reject Inf offline");

    // Reject invalid request parameters.
    TranscribeRequest bad_beam = req; bad_beam.beam_size = 0;
    expect_throw([&]() { (void) eng.transcribe(pcm.data(), pcm.size(), 16000, bad_beam); }, "reject beam_size=0");
    TranscribeRequest bad_score = req; bad_score.hotword_score = -1.0f;
    expect_throw([&]() { (void) eng.transcribe(pcm.data(), pcm.size(), 16000, bad_score); }, "reject negative hotword_score");
    expect_throw([&]() { (void) eng.transcribe(pcm.data(), pcm.size(), 8000, req); }, "reject wrong sample_rate");
}

void test_error_handling_and_cli(const std::string & tmp_dir) {
    // Reject non-existent model and malformed GGUF.
    bool threw = false;
    try {
        Options opts;
        opts.model_path = tmp_dir + "/does-not-exist.gguf";
        Engine eng(opts);
    } catch (const std::exception &) { threw = true; }
    require(threw, "missing model path should throw");

    const std::string bad_path = tmp_dir + "/bad.gguf";
    {
        std::ofstream f(bad_path, std::ios::binary);
        f << "not a gguf";
    }
    threw = false;
    try {
        Options opts;
        opts.model_path = bad_path;
        Engine eng(opts);
    } catch (const std::exception &) { threw = true; }
    require(threw, "malformed GGUF should throw");

    // CLI argument parsing
    const char * argv[] = {
        "tinyasr", "--model", "m.gguf", "--audio", "a.wav",
        "--lang", "it", "--beam", "4", "--hotwords", "QVAC,Tether", "--hotword-score", "2.0",
        "--stream", "--stream-chunk-ms", "320", "--threads", "2", "--backend", "cpu"
    };
    cli::CliArgs args;
    require(cli::parse_args((int) (sizeof(argv) / sizeof(argv[0])), argv, args), "cli parse_args");
    require(args.options.model_path == "m.gguf", "cli model_path");
    require(args.audio_path == "a.wav", "cli audio_path");
    require(args.request.language == "it", "cli lang");
    require(args.request.beam_size == 4, "cli beam");
    require(args.request.hotwords.size() == 2 && args.request.hotwords[0] == "QVAC" && args.request.hotwords[1] == "Tether", "cli hotwords");
    require(std::fabs(args.request.hotword_score - 2.0f) < 1e-6f, "cli hotword_score");
    require(args.stream && args.stream_chunk_ms == 320, "cli stream");
    require(args.options.n_threads == 2, "cli threads");
    require(args.options.backend == "cpu", "cli backend");

    // Strict CLI parser must reject malformed/overflow numeric flags instead of coercing to 0.
    auto expect_cli_throw = [](std::vector<const char *> bad_argv, const std::string & msg) {
        bool ok_threw = false;
        try {
            cli::CliArgs a;
            (void) cli::parse_args((int) bad_argv.size(), bad_argv.data(), a);
        } catch (const std::exception &) {
            ok_threw = true;
        }
        require(ok_threw, msg);
    };
    expect_cli_throw({ "tinyasr", "--model", "m.gguf", "--audio", "a.wav", "--stream-chunk-ms", "134218" },
                     "reject oversized --stream-chunk-ms");
    expect_cli_throw({ "tinyasr", "--model", "m.gguf", "--audio", "a.wav", "--stream-chunk-ms", "5" },
                     "reject too-small --stream-chunk-ms");
    expect_cli_throw({ "tinyasr", "--model", "m.gguf", "--audio", "a.wav", "--beam", "abc" },
                     "reject non-numeric --beam");
    expect_cli_throw({ "tinyasr", "--model", "m.gguf", "--audio", "a.wav", "--beam", "0" },
                     "reject zero --beam");
    expect_cli_throw({ "tinyasr", "--model", "m.gguf", "--audio", "a.wav", "--hotword-score", "nan" },
                     "reject NaN --hotword-score");
    expect_cli_throw({ "tinyasr", "--model", "m.gguf", "--audio", "a.wav", "--hotword-score", "-1.0" },
                     "reject negative --hotword-score");
    expect_cli_throw({ "tinyasr", "--model", "m.gguf", "--audio", "a.wav", "--threads", "0" },
                     "reject zero --threads");
}

void test_stream_lifetime_lifecycle_and_remainders(const std::string & zip_path, const std::string & zap_path) {
    // 1. Stream outliving its Engine (shared ownership of Engine::Impl).
    for (const std::string & path : { zip_path, zap_path }) {
        std::unique_ptr<Stream> orphan;
        {
            Options opts;
            opts.model_path = path;
            opts.backend = "cpu";
            opts.n_threads = 2;
            Engine eng(opts);
            orphan = eng.create_stream();
        }
        const auto pcm = make_test_pcm(8000);
        orphan->accept_waveform(pcm.data(), pcm.size(), 16000);
        const Result r1 = orphan->finalize(0.0f);
        require(r1.encoder_frames > 0, "orphan stream finalize after Engine destroyed");

        // Repeated finalize() returns cached result without double-flushing or throwing.
        const Result r2 = orphan->finalize(0.0f);
        require(r2.text == r1.text && r2.encoder_frames == r1.encoder_frames, "repeated finalize cached");

        // accept_waveform() after finalize() must throw until reset().
        bool threw = false;
        try { orphan->accept_waveform(pcm.data(), 320, 16000); } catch (const std::exception &) { threw = true; }
        require(threw, "accept_waveform after finalize must throw");

        // Invalid tail_silence_s must throw.
        orphan->reset();
        orphan->accept_waveform(pcm.data(), 3200, 16000);
        for (float bad_tail : { -0.1f, std::numeric_limits<float>::quiet_NaN(),
                                std::numeric_limits<float>::infinity(), 31.0f }) {
            bool bad_threw = false;
            try { (void) orphan->finalize(bad_tail); } catch (const std::exception &) { bad_threw = true; }
            require(bad_threw, "invalid tail_silence_s must throw");
        }
    }

    // 2. Exhaustive final fbank remainder sweep with tail_silence_s = 0.0f for BOTH
    //    Zipformer and Zapformer — specifically covers the 8-frame Zapformer OOB case
    //    (80 ms = 1280 samples) and Zipformer multi-chunk tail drain boundaries!
    for (const auto & [label, path] : std::vector<std::pair<std::string, std::string>>{
             { "zipformer", zip_path }, { "zapformer", zap_path } }) {
        Options opts;
        opts.model_path = path;
        opts.backend = "cpu";
        opts.n_threads = 2;
        Engine eng(opts);
        auto stream = eng.create_stream();
        // Sweep 1..60 fbank frames (160..9600 samples), covering <9, 8, 9, need-1, need, need+1..2*need.
        for (int n_fb = 1; n_fb <= 60; ++n_fb) {
            const auto pcm = make_test_pcm(static_cast<size_t>(n_fb) * 160u);
            stream->reset();
            stream->accept_waveform(pcm.data(), pcm.size(), 16000);
            const Result r = stream->finalize(0.0f);
            if (n_fb >= 9) {
                require(r.encoder_frames > 0, label + ": expected encoder_frames > 0 at n_fb=" + std::to_string(n_fb));
            }
            require(std::isfinite(r.mean_log_prob), label + ": finite mean_log_prob at n_fb=" + std::to_string(n_fb));
        }
    }
    std::printf("[stream] lifetime, lifecycle, and 1..60 fbank remainder sweep PASSED\n");
}

void test_malformed_ggufs(const std::string & valid_zip_path, const std::string & valid_zap_path,
                          const std::string & tmp_dir) {
    auto clone_and_mutate = [&](const std::string & src, const std::string & name,
                                auto && mutate_kv, auto && mutate_tensor) {
        ggml_context * src_ctx = nullptr;
        gguf_context * src_gf = gguf_init_from_file(src.c_str(), { false, &src_ctx });
        require(src_gf && src_ctx, "open fixture for mutation");

        gguf_context * dst_gf = gguf_init_empty();
        gguf_set_kv(dst_gf, src_gf);
        mutate_kv(dst_gf);

        std::vector<tinyasr_fixtures::SynthTensor> tensors;
        const int64_t nt = gguf_get_n_tensors(src_gf);
        for (int64_t i = 0; i < nt; ++i) {
            const char * tname = gguf_get_tensor_name(src_gf, i);
            ggml_tensor * t = ggml_get_tensor(src_ctx, tname);
            tinyasr_fixtures::SynthTensor st;
            st.name = tname;
            const int nd = ggml_n_dims(t);
            for (int d = 0; d < nd; ++d) st.ne.push_back(t->ne[d]);
            st.data.resize(static_cast<size_t>(ggml_nelements(t)));
            std::memcpy(st.data.data(), t->data, st.data.size() * sizeof(float));
            mutate_tensor(st);
            tensors.push_back(std::move(st));
        }
        const std::string out_path = tmp_dir + "/" + name;
        tinyasr_fixtures::write_gguf_file(out_path, dst_gf, tensors);
        gguf_free(dst_gf);
        gguf_free(src_gf);
        ggml_free(src_ctx);

        for (bool meta_only : { false, true }) {
            bool threw = false;
            try {
                TinyAsrModel bad(out_path, false, 1, "cpu", meta_only);
            } catch (const std::exception &) {
                threw = true;
            }
            require(threw, "malformed GGUF '" + name + "' (meta_only=" + std::to_string(meta_only) + ") must throw");
        }
    };

    auto noop_t = [](tinyasr_fixtures::SynthTensor &) {};
    auto noop_kv = [](gguf_context *) {};

    // 1. String array stored in integer array key (previously triggered ggml abort/UB).
    clone_and_mutate(valid_zip_path, "bad-str-array.gguf",
        [](gguf_context * gf) {
            const char * bad[] = { "16", "32" };
            gguf_set_arr_str(gf, "tinyasr.encoder_dim", bad, 2);
        }, noop_t);

    // 2. Short tinyasr.langs array (< n_langs).
    clone_and_mutate(valid_zip_path, "bad-short-langs.gguf",
        [](gguf_context * gf) {
            const char * one[] = { "en" };
            gguf_set_arr_str(gf, "tinyasr.langs", one, 1);
        }, noop_t);

    // 3. Zipformer pos_dim = 0.
    clone_and_mutate(valid_zip_path, "bad-pos-dim.gguf",
        [](gguf_context * gf) { gguf_set_val_u32(gf, "tinyasr.pos_dim", 0); }, noop_t);

    // 4. Zapformer num_freqs = 1 (< 2).
    clone_and_mutate(valid_zap_path, "bad-num-freqs.gguf",
        [](gguf_context * gf) { gguf_set_val_u32(gf, "tinyasr.num_freqs", 1); }, noop_t);

    // 5. Mismatched join.out.weight rows (< vocab_size).
    clone_and_mutate(valid_zip_path, "bad-join-out-shape.gguf", noop_kv,
        [](tinyasr_fixtures::SynthTensor & st) {
            if (st.name == "join.out.weight") {
                st.ne = { 16, 8 };
                st.data.assign(16 * 8, 0.0f);
            }
        });

    // 6. decoder_dim not divisible by 4 when context_size > 1.
    clone_and_mutate(valid_zip_path, "bad-dec-dim.gguf",
        [](gguf_context * gf) { gguf_set_val_u32(gf, "tinyasr.decoder_dim", 14); }, noop_t);

    // 7. Short tdt_durations (< num_durations).
    clone_and_mutate(valid_zap_path, "bad-tdt-durs.gguf",
        [](gguf_context * gf) {
            const int32_t d[] = { 0, 1 };
            gguf_set_arr_data(gf, "tinyasr.tdt_durations", GGUF_TYPE_INT32, d, 2);
        }, noop_t);

    // 8. Truncated valid GGUF (tensor data extends past EOF).
    {
        std::ifstream in(valid_zip_path, std::ios::binary);
        std::string bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        require(bytes.size() > 1024, "fixture size");
        bytes.resize(bytes.size() - 512);
        const std::string trunc_path = tmp_dir + "/bad-truncated.gguf";
        std::ofstream out(trunc_path, std::ios::binary);
        out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
        out.close();
        bool threw = false;
        try {
            TinyAsrModel bad(trunc_path, false, 1, "cpu", false);
        } catch (const std::exception &) {
            threw = true;
        }
        require(threw, "truncated GGUF must throw");
    }

    std::printf("[validation] 8 malformed GGUF cases rejected cleanly\n");
}

void test_tdt_beam_exact_and_multilingual_hotwords(const std::string & valid_zap_path,
                                                   const std::string & tmp_dir) {
    // Helper: clone synthetic Zapformer GGUF with custom joiner/decoder weights and tokens.
    auto write_custom_zap = [&](const std::string & out_path,
                                auto && mutate_kv,
                                auto && mutate_tensor) {
        ggml_context * src_ctx = nullptr;
        gguf_context * src_gf = gguf_init_from_file(valid_zap_path.c_str(), { false, &src_ctx });
        require(src_gf && src_ctx, "open zap fixture");
        gguf_context * dst_gf = gguf_init_empty();
        gguf_set_kv(dst_gf, src_gf);
        mutate_kv(dst_gf);

        std::vector<tinyasr_fixtures::SynthTensor> tensors;
        const int64_t nt = gguf_get_n_tensors(src_gf);
        for (int64_t i = 0; i < nt; ++i) {
            const char * tname = gguf_get_tensor_name(src_gf, i);
            ggml_tensor * t = ggml_get_tensor(src_ctx, tname);
            tinyasr_fixtures::SynthTensor st;
            st.name = tname;
            const int nd = ggml_n_dims(t);
            for (int d = 0; d < nd; ++d) st.ne.push_back(t->ne[d]);
            st.data.resize(static_cast<size_t>(ggml_nelements(t)));
            std::memcpy(st.data.data(), t->data, st.data.size() * sizeof(float));
            mutate_tensor(st);
            tensors.push_back(std::move(st));
        }
        tinyasr_fixtures::write_gguf_file(out_path, dst_gf, tensors);
        gguf_free(dst_gf);
        gguf_free(src_gf);
        ggml_free(src_ctx);
    };

    // 1. TDT beam test A: competing skip_frames (d=1 vs d=2) must NOT be merged prematurely
    //    even though both share identical token sequence {16}, AND honest duration scoring
    //    must let the d=2 branch skip a high-entropy trap frame at t=1 and beat d=1!
    {
        const std::string p = tmp_dir + "/tdt-skip-beam.gguf";
        write_custom_zap(p, [](gguf_context *) {}, [](tinyasr_fixtures::SynthTensor & st) {
            if (st.name == "dec.emb.weight" || st.name == "dec.conv.weight" ||
                st.name == "dec.c2.dw.weight" || st.name == "dec.c2.dw.bias" ||
                st.name == "dec.c2.in.weight" || st.name == "dec.c2.in.bias" ||
                st.name == "dec.c2.out.weight" || st.name == "lang_dec.weight" ||
                st.name == "join.dec.weight" || st.name == "join.dec.bias" ||
                st.name == "join.enc.bias" || st.name == "join.out.bias" ||
                st.name == "join.dur.bias") {
                std::fill(st.data.begin(), st.data.end(), 0.0f);
            } else if (st.name == "join.enc.weight") {
                // ne = {32, 16}: pass through enc_out[0..1] -> join[0..1]
                std::fill(st.data.begin(), st.data.end(), 0.0f);
                st.data[0 * 32 + 0] = 1.0f;
                st.data[1 * 32 + 1] = 1.0f;
            } else if (st.name == "join.out.weight") {
                // ne = {16, vocab=48}:
                // - h[0] > 0 (frame 0): strongly prefer token 16 ("▁hello")
                // - h[1] > 0 (frame 1 trap): near-uniform high-entropy logits where token 17 ("▁world")
                //   barely edges out blank (+0.1 vs 0.0 -> log_p ~ -3.4), so greedy emits token 17 at t=1
                //   while beam=4's d=2 (skip=1) branch skips frame 1 at zero cost and emits only token 16!
                std::fill(st.data.begin(), st.data.end(), 0.0f);
                st.data[16 * 16 + 0] = 12.0f;
                st.data[17 * 16 + 1] = 0.1f;
            } else if (st.name == "join.dur.weight") {
                // ne = {16, 5}: when h[0] > 0, d=1 gets +10.1 and d=2 gets +10.0 (nearly tied!).
                // When h[1] > 0 (frame 1 trap), d=1 barely edges out d=0 (+0.05 vs 0.0 -> log_p ~ -1.57)
                // so greedy emits token 17 once and advances instead of looping at d=0.
                std::fill(st.data.begin(), st.data.end(), 0.0f);
                st.data[1 * 16 + 0] = 10.1f;
                st.data[2 * 16 + 0] = 10.0f;
                st.data[1 * 16 + 1] = 0.05f;
            }
        });
        TinyAsrModel model(p, false, 1, "cpu");
        // Two encoder frames (T=2, D=32): frame 0 activates h[0]~1; frame 1 activates h[1]~1 (trap).
        std::vector<float> enc(2 * 32, 0.0f);
        enc[0 * 32 + 0] = 5.0f;
        enc[1 * 32 + 1] = 5.0f;

        // Beam=1 (greedy) commits to d=1 at t=0, lands on trap frame t=1, and emits token 17.
        TransducerDecoder dec_g(model, 0, /*beam=*/1, /*max_sym=*/4);
        require(dec_g.decode_frames(enc.data(), 2), "greedy decode");
        Result rg;
        dec_g.extract_result(rg, true);

        // Beam=4 keeps both (tokens={16}, skip=0) and (tokens={16}, skip=1) after t=0,
        // so the skip=1 branch skips trap frame t=1 and wins with ONLY token 16!
        TransducerDecoder dec_b(model, 0, /*beam=*/4, /*max_sym=*/4);
        require(dec_b.decode_frames(enc.data(), 2), "beam decode");
        Result rb;
        dec_b.extract_result(rb, true);

        require(rg.tokens.size() == 2 && rg.tokens[0].id == 16 && rg.tokens[1].id == 17,
                "greedy d=1 should fall into trap frame t=1 and emit token 17");
        require(rb.tokens.size() == 1 && rb.tokens[0].id == 16 && rb.tokens[0].frame == 0,
                "TDT beam must keep d=2 branch and skip trap frame t=1");
    }

    // 2. TDT beam test B: blank CANNOT receive d=0 score while advancing by d=1.
    //    Set blank tok_logit=+1.0, token 16 tok_logit=0.0, d=0 dur_logit=+12.0, d=1 dur_logit=-4.0.
    //    Valid blank must use d=1 (score ~ -16.0), whereas token 16 can use d=0 (score ~ -1.3)
    //    or d=1. So on frame 0 with max_sym=2, token 16 MUST emit at d=0!
    {
        const std::string p = tmp_dir + "/tdt-blank-dur-honesty.gguf";
        write_custom_zap(p, [](gguf_context *) {}, [](tinyasr_fixtures::SynthTensor & st) {
            if (st.name.rfind("dec.", 0) == 0 || st.name == "lang_dec.weight" ||
                st.name.rfind("join.", 0) == 0) {
                std::fill(st.data.begin(), st.data.end(), 0.0f);
            }
            if (st.name == "join.out.bias") {
                for (float & v : st.data) v = -20.0f;
                st.data[0] = 1.0f;   // blank slightly preferred in token logits alone
                st.data[16] = 0.0f;  // token 16 ("▁hello")
            } else if (st.name == "join.dur.bias") {
                st.data = { 12.0f, -4.0f, -20.0f, -20.0f, -20.0f };
            }
        });
        TinyAsrModel model(p, false, 1, "cpu");
        std::vector<float> enc(1 * 32, 0.0f);
        TransducerDecoder dec(model, 0, /*beam=*/4, /*max_sym=*/2);
        require(dec.decode_frames(enc.data(), 1), "tdt blank honesty decode");
        Result r;
        dec.extract_result(r, true);
        // Token 16 at d=0 (twice up to max_sym=2) beats blank at d=1 (~-16) by >10 nats!
        require(r.tokens.size() == 2 && r.tokens[0].id == 16 && r.tokens[1].id == 16 &&
                r.tokens[0].frame == 0 && r.tokens[1].frame == 0,
                "TDT beam must score blank with d>=1 and expand non-blank d=0 on same frame");
    }

    // 3. Multilingual duplicate-piece hotwords + incomplete prefix rollback on finalize() vs partial().
    {
        const std::string p = tmp_dir + "/tdt-multilang-hw.gguf";
        write_custom_zap(p,
            [](gguf_context * gf) {
                // Put "▁ciao" (same spelling) in BOTH block 0 (id 18) and lang 1 block (id 32)!
                auto toks = tinyasr_fixtures::make_synth_tokens(16, 16, 2);
                toks[18] = "\xE2\x96\x81" "ciao"; // duplicate piece in block 0
                toks[32] = "\xE2\x96\x81" "ciao"; // identical piece in lang 1 block
                std::vector<const char *> ptrs;
                for (const auto & s : toks) ptrs.push_back(s.c_str());
                gguf_set_arr_str(gf, "tokenizer.ggml.tokens", ptrs.data(), ptrs.size());
            },
            [](tinyasr_fixtures::SynthTensor & st) {
                if (st.name.rfind("dec.", 0) == 0 || st.name == "lang_dec.weight" ||
                    st.name.rfind("join.", 0) == 0) {
                    std::fill(st.data.begin(), st.data.end(), 0.0f);
                }
                if (st.name == "join.out.bias") {
                    for (float & v : st.data) v = -20.0f;
                    st.data[0]  = 0.2f;  // blank slightly ahead of token 16 without hotword
                    st.data[16] = 0.0f;  // "▁hello" (incomplete prefix of "hello world")
                } else if (st.name == "join.dur.bias") {
                    st.data = { -20.0f, 10.0f, -20.0f, -20.0f, -20.0f };
                }
            });
        TinyAsrModel model(p, false, 1, "cpu");
        // lang 1 has first_block_all=true -> BOTH id 18 and id 32 are allowed!
        const auto allowed = model.allowed_token_ids(1);
        HotwordTrie trie;
        trie.build(model.config(), allowed, { "ciao" }, 2.0f);
        float p0 = 0.0f, d0 = 0.0f;
        (void) trie.step(0, 18, p0, d0);
        float p1 = 0.0f, d1 = 0.0f;
        (void) trie.step(0, 32, p1, d1);
        require(std::fabs(d0 - 2.0f) < 1e-6f && std::fabs(d1 - 2.0f) < 1e-6f,
                "multilingual HotwordTrie must boost ALL equivalent allowed token IDs");

        // Incomplete hotword prefix "hello" (from "hello world"):
        // On partial(), provisional bonus (+3.0) lifts "▁hello" above blank;
        // on finalize(), uncommitted hw_pending is stripped so blank wins!
        std::vector<float> enc(1 * 32, 0.0f);
        TransducerDecoder dec(model, 0, /*beam=*/4, /*max_sym=*/2, { "hello world" }, 3.0f);
        require(dec.decode_frames(enc.data(), 1), "hw prefix decode");
        Result r_partial, r_final;
        dec.extract_result(r_partial, /*finalized=*/false);
        dec.extract_result(r_final, /*finalized=*/true);
        require(r_partial.tokens.size() == 1 && r_partial.tokens[0].id == 16,
                "partial() should keep provisional hotword prefix");
        require(r_final.tokens.empty(),
                "finalize() must strip uncommitted partial hotword bonus");
    }

    std::printf("[decoder] exact TDT beam + multilingual hotwords + prefix rollback PASSED\n");
}

void test_cancellation_and_fp16_rounding(const std::string & zip_path) {
    // 1. IEEE-754 f32 -> f16 subnormal RNE rounding & NaN rejection.
    const float kSubMin = std::ldexp(1.0f, -24); // smallest positive f16 subnormal (0x0001)
    require(tinyasr_f32_to_f16(0.0f) == 0x0000, "f16 +0");
    require(tinyasr_f32_to_f16(0.5f * kSubMin) == 0x0000, "f16 0.5*submin ties to even (0)");
    require(tinyasr_f32_to_f16(1.25f * kSubMin) == 0x0001, "f16 1.25*submin rounds to 0x0001");
    require(tinyasr_f32_to_f16(1.5f * kSubMin) == 0x0002, "f16 1.5*submin ties to even (2)");
    require(tinyasr_f32_to_f16(2.5f * kSubMin) == 0x0002, "f16 2.5*submin ties to even (2)");
    require(tinyasr_f32_to_f16(3.5f * kSubMin) == 0x0004, "f16 3.5*submin ties to even (4)");
    require(tinyasr_f32_to_f16(-1.25f * kSubMin) == 0x8001, "f16 -1.25*submin");
    require(tinyasr_f32_to_f16(100000.0f) == 0x7BFF, "f16 overflow clamps to +65504");
    bool nan_threw = false;
    try { (void) tinyasr_f32_to_f16(std::numeric_limits<float>::quiet_NaN(), /*reject_nan=*/true); }
    catch (const std::exception &) { nan_threw = true; }
    require(nan_threw, "f16 reject_nan must throw on NaN");

    // 2. Decoder cancellation polling.
    TinyAsrModel model(zip_path, false, 1, "cpu");
    TransducerDecoder dec(model, 0, 2, 4);
    std::vector<float> enc(4 * model.config().encoder_out_dim, 0.0f);
    std::atomic<uint64_t> cancel_gen{ 1 };
    require(!dec.decode_frames(enc.data(), 4, &cancel_gen, 0), "decoder cancel_gen polling");
    std::printf("[fp16+cancel] IEEE-754 subnormal RNE + cancellation PASSED\n");
}

} // namespace

int main() {
    try {
        namespace fs = std::filesystem;
        const fs::path tmp = fs::temp_directory_path() / "parakeet-test-tinyasr";
        fs::create_directories(tmp);
        const std::string zip_path = (tmp / "synth-zipformer.gguf").string();
        const std::string zap_path = (tmp / "synth-zapformer.gguf").string();

        tinyasr_fixtures::write_synth_zipformer(zip_path, /*with_lstm=*/true);
        tinyasr_fixtures::write_synth_zapformer(zap_path);

        test_fbank_batch_vs_stream();
        test_zipformer_unit_and_streaming(zip_path);
        test_zapformer_unit_and_streaming(zap_path);
        test_hotwords_logprobs_and_hardening(zip_path);
        test_error_handling_and_cli(tmp.string());
        test_stream_lifetime_lifecycle_and_remainders(zip_path, zap_path);
        test_malformed_ggufs(zip_path, zap_path, tmp.string());
        test_tdt_beam_exact_and_multilingual_hotwords(zap_path, tmp.string());
        test_cancellation_and_fp16_rounding(zip_path);

        fs::remove_all(tmp);
        std::printf("test-tinyasr: ALL PASSED\n");
        return 0;
    } catch (const std::exception & err) {
        std::fprintf(stderr, "test-tinyasr FAILED: %s\n", err.what());
        return 1;
    }
}
