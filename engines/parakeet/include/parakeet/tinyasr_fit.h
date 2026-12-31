#pragma once

#include "parakeet/fit.h"
#include "parakeet/tinyasr.h"

namespace parakeet::tinyasr {

// Metadata-only memory-fit preflight for TinyASR (Zipformer2 & Zapformer) GGUF
// checkpoints. Opens the GGUF without reading weight data, measures backend
// weight storage, encoder compute graph, streaming caches, host decoder/joiner
// buffers, Fbank buffers, and CPU execution scratch, and compares the total
// against available device memory.
PARAKEET_API FitResult fit_params(const Options & options, const TranscribeRequest & request,
                                  double audio_seconds, uint64_t margin_bytes);

} // namespace parakeet::tinyasr
