#pragma once

// Apple Core ML (Neural Engine) streaming encoder backend for TinyASR
// (both Zipformer2 and Zapformer). Compiled on Apple when PARAKEET_COREML=ON.

#include "tinyasr/tinyasr_model.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace parakeet::tinyasr::detail {

enum class CoremlUnits {
    all,
    cpu_and_ane,
    cpu_and_gpu,
    cpu_only,
};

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

    // Resolve the deterministic on-disk `.mlmodelc` cache path for `model`.
    static std::string resolve_cached_bundle(const TinyAsrModel & model,
                                             const std::string & model_path,
                                             const std::string & cache_dir);

    // True when `bundle_path` looks like a complete compiled `.mlmodelc` directory.
    static bool is_valid_compiled_bundle(const std::string & bundle_path);

    // True when a valid pre-compiled `.mlmodelc` bundle for `model` already sits
    // in the cache directory (warm load takes ~60-80 ms).
    static bool has_cached_bundle(const TinyAsrModel & model,
                                  const std::string & model_path,
                                  const std::string & cache_dir);

    // Atomically move an unusable/corrupt compiled bundle to a sibling quarantine
    // path so readers holding an open bundle are never disrupted.
    static void quarantine_bundle(const std::string & bundle_path);

    // Ensure a compiled `.mlmodelc` exists in `cache_dir` (generating and
    // compiling on-device via CoreML.framework on a cache miss). Uses a per-key
    // flock and atomic first-writer-wins publication. Returns the compiled bundle
    // path on success, or an empty string with `err_out` / `would_block_out` set.
    static std::string prepare_compiled_bundle(const TinyAsrModel & model,
                                               const std::string & model_path,
                                               const std::string & cache_dir,
                                               bool * cache_hit_out = nullptr,
                                               double * compile_ms_out = nullptr,
                                               std::string * err_out = nullptr,
                                               bool * would_block_out = nullptr,
                                               bool * deterministic_err_out = nullptr,
                                               void (*on_compile_start)(void *) = nullptr,
                                               bool (*abandoned_fn)(void *) = nullptr,
                                               void * cb_ctx = nullptr);

    // Load a compiled `.mlmodelc` bundle with explicit compute units (never
    // reads environment variables) and optional geometry validation
    // (`{arch, chunk_frames, n_mels, encoder_out_dim}`).
    static std::unique_ptr<TinyAsrCoremlEncoder> load_compiled_bundle(const std::string & bundle_path,
                                                                      CoremlUnits units,
                                                                      bool cache_hit = true,
                                                                      double compile_ms = 0.0,
                                                                      std::string * err_out = nullptr,
                                                                      const std::vector<int64_t> & expected_geometry = {});

    // Convenience helper: prepare (or hit cache) and load with units resolved
    // from PARAKEET_COREML_COMPUTE_UNITS (default cpu_and_ane).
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
