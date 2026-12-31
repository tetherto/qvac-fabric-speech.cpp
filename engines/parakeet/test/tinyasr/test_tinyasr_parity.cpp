// Real-model PyTorch numerical parity test for TinyASR (Zipformer & Zapformer).
// Skips cleanly (exit 77) unless TINYASR_PARITY_MODEL and TINYASR_PARITY_REF_DIR
// are set, where TINYASR_PARITY_REF_DIR contains:
//   - fbank.f32        (raw float32 [T_fbank, 80] from Lhotse/PyTorch)
//   - encoder_out.f32  (raw float32 [T_enc, D_enc] from Apache-2.0 PyTorch model)
//   - meta.txt         (line1: T_fbank, line2: T_enc, line3: D_enc, line4: lang_id, line5: chunk_size)
//   - wav.wav          (optional 16 kHz mono WAV to also verify Fbank & transcript)

#include "mel_preprocess.h"
#include "parakeet/tinyasr.h"
#include "tinyasr/tinyasr_decoder.h"
#include "tinyasr/tinyasr_encoder.h"
#include "tinyasr/tinyasr_fbank.h"
#include "tinyasr/tinyasr_model.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace parakeet::tinyasr;
using namespace parakeet::tinyasr::detail;

namespace {

std::vector<float> read_f32_file(const std::string & path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("cannot open " + path);
    const std::streamsize sz = f.tellg();
    if (sz < 0 || (sz % static_cast<std::streamsize>(sizeof(float))) != 0) {
        throw std::runtime_error("invalid f32 byte size in " + path);
    }
    f.seekg(0);
    std::vector<float> v(static_cast<size_t>(sz) / sizeof(float));
    if (sz > 0 && !f.read(reinterpret_cast<char *>(v.data()), sz)) {
        throw std::runtime_error("short read on " + path);
    }
    for (size_t i = 0; i < v.size(); ++i) {
        if (!std::isfinite(v[i])) {
            throw std::runtime_error("non-finite reference value in " + path + " at index " + std::to_string(i));
        }
    }
    return v;
}

void report_and_check(const char * label, const std::vector<float> & ref, const std::vector<float> & got,
                      double min_cos, double max_rel_l2) {
    if (ref.size() != got.size() || ref.empty()) {
        throw std::runtime_error(std::string(label) + ": size mismatch ref=" +
                                 std::to_string(ref.size()) + " got=" + std::to_string(got.size()));
    }
    double dot = 0.0, nr = 0.0, ng = 0.0, sq_err = 0.0;
    float worst = 0.0f;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(ref[i]) || !std::isfinite(got[i])) {
            throw std::runtime_error(std::string(label) + ": non-finite value at index " + std::to_string(i));
        }
        const double d = (double) got[i] - (double) ref[i];
        dot += (double) got[i] * (double) ref[i];
        nr  += (double) ref[i] * (double) ref[i];
        ng  += (double) got[i] * (double) got[i];
        sq_err += d * d;
        worst = std::max(worst, (float) std::fabs(d));
    }
    const double cos = dot / std::sqrt(std::max(nr * ng, 1e-30));
    const double rel = std::sqrt(sq_err / std::max(nr, 1e-30));
    std::printf("[parity] %s: n=%zu cos=%.7f rel_l2=%.6g max_abs=%.6g\n",
                label, ref.size(), cos, rel, worst);
    if (!std::isfinite(cos) || !std::isfinite(rel) || cos < min_cos || rel > max_rel_l2) {
        throw std::runtime_error(std::string(label) + ": parity gate failed");
    }
}

} // namespace

int main(int argc, char ** argv) {
    const char * model_env = std::getenv("TINYASR_PARITY_MODEL");
    const char * ref_env = std::getenv("TINYASR_PARITY_REF_DIR");
    const char * backend_env = std::getenv("TINYASR_PARITY_BACKEND");

    std::string model_path = model_env ? model_env : "";
    std::string ref_dir = ref_env ? ref_env : "";
    std::string backend = backend_env ? backend_env : "cpu";
    if (argc >= 3) {
        model_path = argv[1];
        ref_dir = argv[2];
    }
    if (argc >= 4) {
        backend = argv[3];
    }

    if (model_path.empty() || ref_dir.empty()) {
        std::printf("SKIP: TINYASR_PARITY_MODEL / TINYASR_PARITY_REF_DIR not set\n");
        return 77;
    }

    try {
        std::ifstream mf(ref_dir + "/meta.txt");
        if (!mf) throw std::runtime_error("missing meta.txt in " + ref_dir);
        int t_fbank = 0, t_enc = 0, d_enc = 0, lang_id = 0, chunk_size = -1;
        if (!(mf >> t_fbank >> t_enc >> d_enc >> lang_id >> chunk_size) ||
            t_fbank <= 0 || t_enc <= 0 || d_enc <= 0 || lang_id < 0) {
            throw std::runtime_error("malformed meta.txt in " + ref_dir);
        }

        const auto ref_fbank = read_f32_file(ref_dir + "/fbank.f32");
        const auto ref_enc   = read_f32_file(ref_dir + "/encoder_out.f32");
        if (ref_fbank.size() != static_cast<size_t>(t_fbank) * 80u) {
            throw std::runtime_error("fbank.f32 element count does not match meta.txt");
        }
        if (ref_enc.size() != static_cast<size_t>(t_enc) * static_cast<size_t>(d_enc)) {
            throw std::runtime_error("encoder_out.f32 element count does not match meta.txt");
        }

        TinyAsrModel model(model_path, false, 4, backend);
        if (d_enc != model.config().encoder_out_dim) {
            throw std::runtime_error("meta.txt d_enc does not match model encoder_out_dim");
        }
        std::printf("[parity] model=%s arch=%s backend=%s lang_id=%d chunk_size=%d\n",
                    model.config().name.c_str(),
                    model.config().arch == Arch::Zipformer ? "zipformer" : "zapformer",
                    model.backend_name(), lang_id, chunk_size);

        // Optional WAV -> Fbank parity check
        const std::string wav_path = ref_dir + "/wav.wav";
        if (std::filesystem::exists(wav_path)) {
            std::vector<float> pcm;
            int sr = 0;
            if (parakeet::load_wav_mono_f32(wav_path, pcm, sr) != 0) {
                throw std::runtime_error("cannot read " + wav_path);
            }
            FbankExtractor fb(sr, 80);
            int got_frames = 0;
            const auto got_fbank = fb.compute(pcm.data(), pcm.size(), got_frames);
            if (got_frames != t_fbank) {
                throw std::runtime_error("fbank frames mismatch");
            }
            report_and_check("fbank", ref_fbank, got_fbank, 0.99999, 1e-3);
        }

        // Encoder numerical parity against PyTorch reference
        int got_enc_frames = 0;
        std::vector<float> got_enc;
        if (model.config().arch == Arch::Zipformer) {
            got_enc = zipformer_encode_offline(model, ref_fbank.data(), t_fbank, lang_id, got_enc_frames, chunk_size);
        } else {
            got_enc = zapformer_encode_offline(model, ref_fbank.data(), t_fbank, lang_id, got_enc_frames, chunk_size);
        }
        if (got_enc_frames != t_enc) {
            throw std::runtime_error("encoder frames mismatch: got=" + std::to_string(got_enc_frames) +
                                     " ref=" + std::to_string(t_enc));
        }
        report_and_check("encoder_out", ref_enc, got_enc, 0.9999, 5e-3);

        // Decode transcript from encoder output and print it
        TransducerDecoder dec(model, lang_id, /*beam=*/1, /*max_sym=*/10);
        dec.decode_frames(got_enc.data(), got_enc_frames);
        Result res;
        dec.extract_result(res);
        std::printf("[parity] decoded text: %s\n", res.text.c_str());

        const std::string ref_txt_path = ref_dir + "/transcript.txt";
        if (std::filesystem::exists(ref_txt_path)) {
            std::ifstream tf(ref_txt_path);
            std::string ref_txt;
            std::getline(tf, ref_txt);
            std::printf("[parity] ref text:     %s\n", ref_txt.c_str());
            if (res.text != ref_txt) {
                throw std::runtime_error("transcript mismatch vs PyTorch reference");
            }
        }

        std::printf("test-tinyasr-parity: PASSED\n");
        return 0;
    } catch (const std::exception & err) {
        std::fprintf(stderr, "test-tinyasr-parity FAILED: %s\n", err.what());
        return 1;
    }
}
