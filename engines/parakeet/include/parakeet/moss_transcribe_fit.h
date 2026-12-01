#pragma once

#include "parakeet/fit.h"
#include "parakeet/moss_transcribe.h"

namespace parakeet::moss {

// FitResult::coreml charges the encoder sidecar the engine would use: an
// adjacent bundle or the generated encoder (see parakeet/fit.h).

PARAKEET_API FitResult fit_params(const TranscribeOptions & options, const TranscribeRequest & request,
                                 double audio_seconds, uint64_t margin_bytes);

}
