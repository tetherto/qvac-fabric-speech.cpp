#pragma once

// Apple Core ML (Neural Engine) streaming encoder backend for TinyASR
// (both Zipformer2 and Zapformer). Compiled on Apple when PARAKEET_COREML=ON.

#include "tinyasr/tinyasr_model.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace parakeet::tinyasr::detail {

struct CoremlPlanStats {
    bool available = false;
    int ane_ops = 0;
    int gpu_ops = 0;
    int cpu_ops = 0;
    int other_ops = 0;
    std::string non_ane_ops;
};

class TinyAsrCoremlState {
public:
    virtual ~TinyAsrCoremlState() = default;
    virtual void reset(const TinyAsrModel & model) = 0;
};

class TinyAsrCoremlEncoder {
public:
    virtual ~TinyAsrCoremlEncoder() = default;

    // True when a valid pre-compiled `.mlmodelc` bundle for `model` already sits
    // in the cache directory (warm load takes ~80 ms).
    static bool has_cached_bundle(const TinyAsrModel & model,
                                  const std::string & model_path,
                                  const std::string & cache_dir);

    // Create (loading from persistent `.mlmodelc` cache or compiling on-device).
    // Returns nullptr and writes `err_out` if Core ML is unavailable or fails.
    static std::unique_ptr<TinyAsrCoremlEncoder> create(const TinyAsrModel & model,
                                                        const std::string & model_path,
                                                        const std::string & cache_dir,
                                                        std::string * err_out = nullptr);

    virtual std::unique_ptr<TinyAsrCoremlState> create_state(const TinyAsrModel & model) const = 0;

    // Run one fixed-size streaming chunk on Apple Core ML / Neural Engine.
    // `fbank_chunk` has shape [chunk_fbank_frames, n_mels] row-major F32.
    // Returns row-major [out_frames, encoder_out_dim] F32.
    virtual std::vector<float> encode_chunk(const TinyAsrModel & model,
                                            const float * fbank_chunk,
                                            int chunk_fbank_frames,
                                            int valid_50hz_frames,
                                            int lang_id,
                                            TinyAsrCoremlState & state,
                                            int & out_frames) const = 0;

    virtual const char * backend_label() const noexcept = 0;
    virtual const std::string & compiled_path() const noexcept = 0;
    virtual double compile_ms() const noexcept = 0;
    virtual double load_ms() const noexcept = 0;
    virtual bool cache_hit() const noexcept = 0;
    virtual CoremlPlanStats inspect_compute_plan() const = 0;
};

} // namespace parakeet::tinyasr::detail
