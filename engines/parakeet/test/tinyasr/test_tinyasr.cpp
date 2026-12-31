#include "tinyasr_fixtures.h"

#include "parakeet/tinyasr.h"
#include "tinyasr/tinyasr_cli.h"
#include "tinyasr/tinyasr_decoder.h"
#include "tinyasr/tinyasr_encoder.h"
#include "tinyasr/tinyasr_fbank.h"
#include "tinyasr/tinyasr_model.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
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
        "--stream", "--threads", "2", "--backend", "cpu"
    };
    cli::CliArgs args;
    require(cli::parse_args((int) (sizeof(argv) / sizeof(argv[0])), argv, args), "cli parse_args");
    require(args.options.model_path == "m.gguf", "cli model_path");
    require(args.audio_path == "a.wav", "cli audio_path");
    require(args.request.language == "it", "cli lang");
    require(args.request.beam_size == 4, "cli beam");
    require(args.request.hotwords.size() == 2 && args.request.hotwords[0] == "QVAC" && args.request.hotwords[1] == "Tether", "cli hotwords");
    require(std::fabs(args.request.hotword_score - 2.0f) < 1e-6f, "cli hotword_score");
    require(args.stream, "cli stream");
    require(args.options.n_threads == 2, "cli threads");
    require(args.options.backend == "cpu", "cli backend");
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

        fs::remove_all(tmp);
        std::printf("test-tinyasr: ALL PASSED\n");
        return 0;
    } catch (const std::exception & err) {
        std::fprintf(stderr, "test-tinyasr FAILED: %s\n", err.what());
        return 1;
    }
}
