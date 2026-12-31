#pragma once

// Portable on-device Core ML MLProgram (CoreML6 / specVersion 7) + MILBlob v2
// generator for TinyASR streaming encoders (both Zipformer2 and Zapformer).
//
// Emits a complete `.mlpackage` directory directly from any loaded TinyAsrModel
// (any stack topology, channel count, chunk size, or language pack) using a
// pure ANE-native 4D channel-first [1, C, 1, T] FP16 layout with zero Python,
// coremltools, or protobuf runtime dependencies.

#include "tinyasr/tinyasr_model.h"

#include <cstdint>
#include <string>

namespace parakeet::tinyasr::detail {

// Bump whenever the emitted MIL graph structure or I/O contract changes so
// cached `.mlmodelc` bundles rebuild cleanly.
constexpr int TINYASR_COREML_SCHEMA_VERSION = 2;

// Exact IEEE-754 float32 <-> float16 round-to-nearest-even conversion
// (finite values clamped to +-65504; optional NaN rejection for weight export).
uint16_t tinyasr_f32_to_f16(float value, bool reject_nan = false);
float tinyasr_f16_to_f32(uint16_t h) noexcept;

using CoremlCancelFn = bool (*)(void * ctx);

struct CoremlPackageInfo {
    Arch arch = Arch::Zipformer;
    int chunk_fbank_frames = 0;
    int chunk_50hz_frames = 0;
    int out_frames = 0;
    int encoder_out_dim = 0;
    int n_mels = 0;
    int n_stacks = 0;
    int d0 = 0;
    int cn_pad_h = 0;
    uint64_t weight_bytes = 0;
    uint64_t model_proto_bytes = 0;
};

// Emit `<package_dir>/Manifest.json`, `<package_dir>/Data/com.apple.CoreML/model.mlmodel`,
// and `<package_dir>/Data/com.apple.CoreML/weights/weight.bin` for `model`'s
// streaming chunk encoder. Throws std::runtime_error on failure.
CoremlPackageInfo generate_tinyasr_coreml_mlpackage(const TinyAsrModel & model,
                                                    const std::string & package_dir,
                                                    CoremlCancelFn cancel_fn = nullptr,
                                                    void * cancel_ctx = nullptr);

// Compute a deterministic 64-hex SHA-256 digest identifying the model topology,
// full GGUF file content, and schema version for persistent `.mlmodelc` caching.
std::string tinyasr_coreml_cache_key(const TinyAsrModel & model,
                                     const std::string & model_path);

} // namespace parakeet::tinyasr::detail
