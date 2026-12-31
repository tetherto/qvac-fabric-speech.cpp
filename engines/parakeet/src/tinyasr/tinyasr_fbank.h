#pragma once

// Exact Lhotse / Kaldi 80-bin log-mel filterbank frontend used by TinyASR
// (16 kHz, 25 ms Povey window, 10 ms hop, 512-pt RFFT, preemph 0.97,
// DC removal, low_freq 20 Hz, high_freq 7600 Hz, snip_edges=false).

#include <cstddef>
#include <vector>

namespace parakeet::tinyasr::detail {

constexpr int FBANK_SAMPLE_RATE = 16000;
constexpr int FBANK_FRAME_LENGTH = 400;
constexpr int FBANK_FRAME_SHIFT = 160;
constexpr int FBANK_N_FFT = 512;
constexpr int FBANK_N_MELS = 80;

class FbankExtractor {
public:
    FbankExtractor(int sample_rate = FBANK_SAMPLE_RATE,
                   int n_mels = FBANK_N_MELS,
                   float low_freq = 20.0f,
                   float high_freq = -400.0f);

    // Offline batch extraction matching Lhotse Fbank (snip_edges=false).
    // Returns row-major [n_frames, n_mels].
    std::vector<float> compute(const float * pcm, size_t n_samples, int & out_frames) const;

    // Extract a single 400-sample frame into out_mel[n_mels].
    void compute_frame(const float * frame400, float * out_mel) const;

    int n_mels() const noexcept { return n_mels_; }
    int sample_rate() const noexcept { return sample_rate_; }

private:
    int sample_rate_;
    int n_mels_;
    std::vector<float> povey_window_;
    // Sparse triangular mel filterbank: for each bin m, [start, end) and weights.
    struct MelBin {
        int start = 0;
        std::vector<float> weights;
    };
    std::vector<MelBin> mel_bins_;
};

// Streaming incremental extractor matching Lhotse Wav2Win.online_inference
// (snip_edges=false: left reflection pad on first chunk, remainder carry-over).
class FbankStream {
public:
    explicit FbankStream(const FbankExtractor & extractor);

    void reset();

    // Push PCM samples and append newly completed frames [n_new, n_mels] into out_frames.
    // Returns number of newly appended frames.
    int push(const float * pcm, size_t n_samples, std::vector<float> & out_frames);

    // Flush trailing frames using reflection right-padding (matching offline snip_edges=false).
    int flush(std::vector<float> & out_frames);

private:
    const FbankExtractor & extractor_;
    bool started_ = false;
    std::vector<float> buf_;
    std::vector<float> tail_hist_;
    size_t total_samples_ = 0;
    int emitted_frames_ = 0;
};

} // namespace parakeet::tinyasr::detail
