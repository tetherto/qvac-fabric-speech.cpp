#pragma once

#include "parakeet/fit.h"
#include "parakeet/tinyasr.h"

namespace parakeet::tinyasr {

// Metadata-only memory-fit preflight for TinyASR (Zipformer2 & Zapformer) GGUF
// checkpoints. Opens the GGUF without reading weight data, measures backend
// weight storage, encoder compute graph, streaming caches, host decoder/joiner
// buffers, Fbank buffers, and CPU execution scratch, and compares the total
// against available device memory.
//
// An active Core ML backend request ("coreml" / "ane" / "npu" /
// "neural_engine") returns FitStatus::Error with reason
// "coreml-memory-estimate-unavailable" unless disabled via
// PARAKEET_COREML_DISABLE.
PARAKEET_API FitResult fit_params(const Options & options, const TranscribeRequest & request,
                                  double audio_seconds, uint64_t margin_bytes);

} // namespace parakeet::tinyasr
