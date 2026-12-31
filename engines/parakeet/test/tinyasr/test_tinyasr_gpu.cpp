#include "tinyasr_fixtures.h"

#include "tinyasr/tinyasr_encoder.h"
#include "tinyasr/tinyasr_model.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

using namespace parakeet::tinyasr;
using namespace parakeet::tinyasr::detail;

namespace {

void require(bool cond, const std::string & msg) {
    if (!cond) throw std::runtime_error(msg);
}

void compare_vectors(const char * label, const std::vector<float> & cpu, const std::vector<float> & gpu) {
    require(!cpu.empty() && cpu.size() == gpu.size(), std::string(label) + ": size mismatch");
    double dot = 0.0, nc = 0.0, ng = 0.0;
    float max_abs = 0.0f;
    for (size_t i = 0; i < cpu.size(); ++i) {
        require(std::isfinite(cpu[i]) && std::isfinite(gpu[i]), std::string(label) + ": non-finite value");
        dot += (double) cpu[i] * (double) gpu[i];
        nc  += (double) cpu[i] * (double) cpu[i];
        ng  += (double) gpu[i] * (double) gpu[i];
        max_abs = std::max(max_abs, std::fabs(cpu[i] - gpu[i]));
    }
    const double cos = dot / std::sqrt(std::max(nc * ng, 1e-30));
    std::printf("  %s: max_abs=%g cos=%.7f\n", label, max_abs, cos);
    require(cos > 0.9995 && max_abs < 5e-3f, std::string(label) + ": CPU vs GPU divergence");
}

void check_model_gpu_parity(const char * tag, const std::string & path, const std::string & backend) {
    TinyAsrModel cpu(path, false, 2, "cpu");
    TinyAsrModel gpu(path, false, 2, backend);
    std::printf("[%s] CPU=%s vs GPU=%s\n", tag, cpu.backend_name(), gpu.backend_name());

    const int chunk = cpu.config().chunk_frames;
    const bool is_zip = cpu.config().arch == Arch::Zipformer;
    const int n_fbank = is_zip ? (2 * (2 * chunk + 3) + 7) : (2 * (2 * chunk) + 7);
    std::vector<float> fbank((size_t) n_fbank * 80u);
    for (size_t i = 0; i < fbank.size(); ++i) {
        fbank[i] = std::sin((float) i * 0.21f) * 0.5f;
    }

    // 1. Offline parity
    int out_c = 0, out_g = 0;
    std::vector<float> yc, yg;
    if (is_zip) {
        yc = zipformer_encode_offline(cpu, fbank.data(), n_fbank, 0, out_c);
        yg = zipformer_encode_offline(gpu, fbank.data(), n_fbank, 0, out_g);
    } else {
        yc = zapformer_encode_offline(cpu, fbank.data(), n_fbank, 0, out_c);
        yg = zapformer_encode_offline(gpu, fbank.data(), n_fbank, 0, out_g);
    }
    require(out_c == out_g && out_c > 0, std::string(tag) + ": offline frame count mismatch");
    compare_vectors((std::string(tag) + " offline").c_str(), yc, yg);

    // 2. Streaming chunk parity (2 consecutive chunks)
    EncoderStreamState sc, sg;
    sc.init(cpu);
    sg.init(gpu);
    const int need = is_zip ? (2 * chunk + 13) : (2 * chunk + 7);
    const int stride = 2 * chunk;
    for (int c = 0; c < 2; ++c) {
        int fc = 0, fg = 0;
        const float * ptr = fbank.data() + (size_t) (c * stride) * 80u;
        if (is_zip) {
            yc = zipformer_encode_chunk(cpu, ptr, need, chunk, 0, sc, fc);
            yg = zipformer_encode_chunk(gpu, ptr, need, chunk, 0, sg, fg);
        } else {
            yc = zapformer_encode_chunk(cpu, ptr, need, chunk, 0, sc, fc);
            yg = zapformer_encode_chunk(gpu, ptr, need, chunk, 0, sg, fg);
        }
        require(fc == fg && fc > 0, std::string(tag) + ": streaming frame count mismatch");
        compare_vectors((std::string(tag) + " stream chunk " + std::to_string(c)).c_str(), yc, yg);
    }
}

} // namespace

int main(int argc, char ** argv) {
    const std::string backend = (argc > 1) ? argv[1] : "metal";
    try {
        namespace fs = std::filesystem;
        const fs::path tmp = fs::temp_directory_path() / ("parakeet-test-tinyasr-gpu-" + backend);
        fs::create_directories(tmp);
        const std::string zip_path = (tmp / "synth-zipformer.gguf").string();
        const std::string zap_path = (tmp / "synth-zapformer.gguf").string();

        tinyasr_fixtures::write_synth_zipformer(zip_path, /*with_lstm=*/true);
        tinyasr_fixtures::write_synth_zapformer(zap_path);

        check_model_gpu_parity("zipformer", zip_path, backend);
        check_model_gpu_parity("zapformer", zap_path, backend);

        fs::remove_all(tmp);
        std::printf("test-tinyasr-gpu (%s): ALL PASSED\n", backend.c_str());
        return 0;
    } catch (const std::exception & err) {
        std::fprintf(stderr, "test-tinyasr-gpu (%s) FAILED: %s\n", backend.c_str(), err.what());
        return 1;
    }
}
