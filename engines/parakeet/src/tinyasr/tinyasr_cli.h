#pragma once

#include "parakeet/tinyasr.h"

#include <string>

namespace parakeet::tinyasr::cli {

struct CliArgs {
    Options options;
    TranscribeRequest request;
    std::string audio_path;
    std::string out_path;
    bool stream = false;
    int stream_chunk_ms = 320;
    bool print_tokens = false;
};

void print_usage();
bool parse_args(int argc, const char * const * argv, CliArgs & args);
int run(const CliArgs & args);

} // namespace parakeet::tinyasr::cli
