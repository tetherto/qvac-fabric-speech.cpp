#include "tinyasr/tinyasr_fbank.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace parakeet::tinyasr::detail {
namespace {

constexpr double PI = 3.14159265358979323846;
constexpr float PREEMPH = 0.97f;

double lin2mel(double f) {
    return 1127.0 * std::log(1.0 + f / 700.0);
}

// In-place radix-2 Cooley-Tukey FFT for N = 512 (power of two) in double precision
// to match PyTorch/PocketFFT rfft accuracy on low-energy log-mel bins.
void fft_radix2(double * re, double * im, int n) {
    int j = 0;
    for (int i = 1; i < n; ++i) {
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) {
            j ^= bit;
        }
        j ^= bit;
        if (i < j) {
            std::swap(re[i], re[j]);
            std::swap(im[i], im[j]);
        }
    }
    for (int len = 2; len <= n; len <<= 1) {
        const double ang = -2.0 * PI / (double) len;
        const double wlen_re = std::cos(ang);
        const double wlen_im = std::sin(ang);
        const int half = len >> 1;
        for (int i = 0; i < n; i += len) {
            double w_re = 1.0;
            double w_im = 0.0;
            for (int k = 0; k < half; ++k) {
                const double u_re = re[i + k];
                const double u_im = im[i + k];
                const double v_re = re[i + k + half] * w_re - im[i + k + half] * w_im;
                const double v_im = re[i + k + half] * w_im + im[i + k + half] * w_re;
                re[i + k]        = u_re + v_re;
                im[i + k]        = u_im + v_im;
                re[i + k + half] = u_re - v_re;
                im[i + k + half] = u_im - v_im;
                const double next_re = w_re * wlen_re - w_im * wlen_im;
                w_im = w_re * wlen_im + w_im * wlen_re;
                w_re = next_re;
            }
        }
    }
}

} // namespace

FbankExtractor::FbankExtractor(int sample_rate, int n_mels, float low_freq, float high_freq)
    : sample_rate_(sample_rate), n_mels_(n_mels) {
    if (sample_rate <= 0 || n_mels <= 3) {
        throw std::runtime_error("tinyasr fbank: invalid sample_rate or n_mels");
    }

    // Povey window: hann(N, periodic=False)^0.85
    povey_window_.resize(FBANK_FRAME_LENGTH);
    for (int i = 0; i < FBANK_FRAME_LENGTH; ++i) {
        const double h = 0.5 - 0.5 * std::cos(2.0 * PI * (double) i / (double) (FBANK_FRAME_LENGTH - 1));
        povey_window_[i] = (float) std::pow(std::max(0.0, h), 0.85);
    }

    // Torchaudio / Kaldi compatible triangular mel filterbank (matches lhotse get_mel_banks).
    const double nyquist = 0.5 * (double) sample_rate;
    double hi = (double) high_freq;
    if (hi <= 0.0) {
        hi += nyquist;
    }
    const double fft_bin_width = (double) sample_rate / (double) FBANK_N_FFT;
    const int num_fft_bins = FBANK_N_FFT / 2; // 256; bin 256 (Nyquist) is zero-padded
    const double mel_low = lin2mel((double) low_freq);
    const double mel_high = lin2mel(hi);
    const double mel_delta = (mel_high - mel_low) / (double) (n_mels + 1);

    mel_bins_.resize((size_t) n_mels);
    for (int m = 0; m < n_mels; ++m) {
        const double left_mel   = mel_low + (double) m * mel_delta;
        const double center_mel = mel_low + (double) (m + 1) * mel_delta;
        const double right_mel  = mel_low + (double) (m + 2) * mel_delta;

        int first = -1;
        int last = -1;
        std::vector<float> tmp((size_t) num_fft_bins, 0.0f);
        for (int b = 0; b < num_fft_bins; ++b) {
            const double mel = lin2mel(fft_bin_width * (double) b);
            const double up   = (mel - left_mel) / (center_mel - left_mel);
            const double down = (right_mel - mel) / (right_mel - center_mel);
            const double w = std::max(0.0, std::min(up, down));
            if (w > 0.0) {
                if (first < 0) first = b;
                last = b;
                tmp[(size_t) b] = (float) w;
            }
        }
        if (first >= 0) {
            mel_bins_[(size_t) m].start = first;
            mel_bins_[(size_t) m].weights.assign(tmp.begin() + first, tmp.begin() + last + 1);
        }
    }
}

void FbankExtractor::compute_frame(const float * frame400, float * out_mel) const {
    float buf[FBANK_FRAME_LENGTH];

    // 1. Remove per-frame DC offset
    double sum = 0.0;
    for (int i = 0; i < FBANK_FRAME_LENGTH; ++i) {
        sum += frame400[i];
    }
    const float mean = (float) (sum / (double) FBANK_FRAME_LENGTH);
    for (int i = 0; i < FBANK_FRAME_LENGTH; ++i) {
        buf[i] = frame400[i] - mean;
    }

    // 2. Pre-emphasis (replicate index 0 for x[-1]) + Povey window + zero-pad to 512
    double re[FBANK_N_FFT];
    double im[FBANK_N_FFT];
    re[0] = (double) ((buf[0] - PREEMPH * buf[0]) * povey_window_[0]);
    im[0] = 0.0;
    for (int i = 1; i < FBANK_FRAME_LENGTH; ++i) {
        re[i] = (double) ((buf[i] - PREEMPH * buf[i - 1]) * povey_window_[i]);
        im[i] = 0.0;
    }
    for (int i = FBANK_FRAME_LENGTH; i < FBANK_N_FFT; ++i) {
        re[i] = 0.0;
        im[i] = 0.0;
    }

    // 3. 512-pt FFT -> power spectrum (first 256 bins; Nyquist bin 256 has weight 0)
    fft_radix2(re, im, FBANK_N_FFT);

    float pow_spec[FBANK_N_FFT / 2];
    for (int b = 0; b < FBANK_N_FFT / 2; ++b) {
        pow_spec[b] = (float) (re[b] * re[b] + im[b] * im[b]);
    }

    // 4. Triangular mel projection + log(max(energy, FLT_EPSILON))
    const float eps = std::numeric_limits<float>::epsilon();
    for (int m = 0; m < n_mels_; ++m) {
        const MelBin & bin = mel_bins_[(size_t) m];
        float acc = 0.0f;
        const int start = bin.start;
        const size_t len = bin.weights.size();
        for (size_t k = 0; k < len; ++k) {
            acc += pow_spec[start + (int) k] * bin.weights[k];
        }
        out_mel[m] = std::log(std::max(acc, eps));
    }
}

std::vector<float> FbankExtractor::compute(const float * pcm, size_t n_samples, int & out_frames) const {
    out_frames = 0;
    if (!pcm || n_samples == 0) {
        return {};
    }

    // Exact match to lhotse _get_strided_batch(..., snip_edges=False).
    const int n_frames = (int) ((n_samples + (size_t) (FBANK_FRAME_SHIFT / 2)) / (size_t) FBANK_FRAME_SHIFT);
    if (n_frames <= 0) {
        return {};
    }
    const int new_num_samples = (n_frames - 1) * FBANK_FRAME_SHIFT + FBANK_FRAME_LENGTH;
    const int npad = new_num_samples - (int) n_samples;
    const int npad_left = (FBANK_FRAME_LENGTH - FBANK_FRAME_SHIFT) / 2; // 120
    const int npad_right = npad - npad_left;

    std::vector<float> padded;
    padded.reserve((size_t) new_num_samples);

    // pad_left = flip(waveform[:npad_left])
    const int left_avail = std::min<int>(npad_left, (int) n_samples);
    for (int i = left_avail - 1; i >= 0; --i) {
        padded.push_back(pcm[i]);
    }
    // If n_samples < npad_left, pad remaining left slots with zeros.
    for (int i = left_avail; i < npad_left; ++i) {
        padded.insert(padded.begin(), 0.0f);
    }

    padded.insert(padded.end(), pcm, pcm + n_samples);

    if (npad_right > 0) {
        const int right_avail = std::min<int>(npad_right, (int) n_samples);
        for (int i = 0; i < right_avail; ++i) {
            padded.push_back(pcm[n_samples - 1 - (size_t) i]);
        }
        for (int i = right_avail; i < npad_right; ++i) {
            padded.push_back(0.0f);
        }
    }

    std::vector<float> feats((size_t) n_frames * (size_t) n_mels_);
    for (int f = 0; f < n_frames; ++f) {
        compute_frame(padded.data() + (size_t) f * (size_t) FBANK_FRAME_SHIFT,
                      feats.data() + (size_t) f * (size_t) n_mels_);
    }
    out_frames = n_frames;
    return feats;
}

FbankStream::FbankStream(const FbankExtractor & extractor) : extractor_(extractor) {}

void FbankStream::reset() {
    started_ = false;
    buf_.clear();
    tail_hist_.clear();
    total_samples_ = 0;
    emitted_frames_ = 0;
}

int FbankStream::push(const float * pcm, size_t n_samples, std::vector<float> & out_frames) {
    if (!pcm || n_samples == 0) {
        return 0;
    }

    constexpr int npad_left = (FBANK_FRAME_LENGTH - FBANK_FRAME_SHIFT) / 2; // 120

    if (!started_) {
        // Wait until we have at least npad_left samples to reflect accurately, or
        // buffer them until available (flush handles very short clips).
        buf_.insert(buf_.end(), pcm, pcm + n_samples);
        total_samples_ += n_samples;
        if (buf_.size() < (size_t) npad_left) {
            tail_hist_ = buf_;
            return 0;
        }
        std::vector<float> prefixed;
        prefixed.reserve((size_t) npad_left + buf_.size());
        for (int i = npad_left - 1; i >= 0; --i) {
            prefixed.push_back(buf_[(size_t) i]);
        }
        prefixed.insert(prefixed.end(), buf_.begin(), buf_.end());
        buf_.swap(prefixed);
        started_ = true;
    } else {
        buf_.insert(buf_.end(), pcm, pcm + n_samples);
        total_samples_ += n_samples;
    }

    // Track last FBANK_FRAME_LENGTH samples of raw PCM for right-reflection on flush().
    if (n_samples >= (size_t) FBANK_FRAME_LENGTH) {
        tail_hist_.assign(pcm + (n_samples - (size_t) FBANK_FRAME_LENGTH), pcm + n_samples);
    } else {
        tail_hist_.insert(tail_hist_.end(), pcm, pcm + n_samples);
        if (tail_hist_.size() > (size_t) FBANK_FRAME_LENGTH) {
            tail_hist_.erase(tail_hist_.begin(),
                             tail_hist_.begin() + (ptrdiff_t) (tail_hist_.size() - (size_t) FBANK_FRAME_LENGTH));
        }
    }

    if (buf_.size() < (size_t) FBANK_FRAME_LENGTH) {
        return 0;
    }

    const int window_rem = FBANK_FRAME_LENGTH - FBANK_FRAME_SHIFT; // 240
    const int n_new = (int) ((buf_.size() - (size_t) window_rem) / (size_t) FBANK_FRAME_SHIFT);
    if (n_new <= 0) {
        return 0;
    }

    const size_t base = out_frames.size();
    out_frames.resize(base + (size_t) n_new * (size_t) extractor_.n_mels());
    for (int f = 0; f < n_new; ++f) {
        extractor_.compute_frame(buf_.data() + (size_t) f * (size_t) FBANK_FRAME_SHIFT,
                                 out_frames.data() + base + (size_t) f * (size_t) extractor_.n_mels());
    }

    const size_t consumed = (size_t) n_new * (size_t) FBANK_FRAME_SHIFT;
    buf_.erase(buf_.begin(), buf_.begin() + (ptrdiff_t) consumed);
    emitted_frames_ += n_new;
    return n_new;
}

int FbankStream::flush(std::vector<float> & out_frames) {
    if (total_samples_ == 0) {
        return 0;
    }
    const int target_frames = (int) ((total_samples_ + (size_t) (FBANK_FRAME_SHIFT / 2)) / (size_t) FBANK_FRAME_SHIFT);
    const int remaining = target_frames - emitted_frames_;
    if (remaining <= 0) {
        return 0;
    }

    constexpr int npad_left = (FBANK_FRAME_LENGTH - FBANK_FRAME_SHIFT) / 2; // 120
    if (!started_) {
        // Very short clip (< 120 samples): reflect whatever we have.
        std::vector<float> prefixed;
        prefixed.reserve((size_t) npad_left + buf_.size());
        const int left_avail = std::min<int>(npad_left, (int) buf_.size());
        for (int i = left_avail; i < npad_left; ++i) {
            prefixed.push_back(0.0f);
        }
        for (int i = left_avail - 1; i >= 0; --i) {
            prefixed.push_back(buf_[(size_t) i]);
        }
        prefixed.insert(prefixed.end(), buf_.begin(), buf_.end());
        buf_.swap(prefixed);
        started_ = true;
    }

    const size_t needed_buf = (size_t) (remaining - 1) * (size_t) FBANK_FRAME_SHIFT + (size_t) FBANK_FRAME_LENGTH;
    if (buf_.size() < needed_buf) {
        const size_t pad_right = needed_buf - buf_.size();
        for (size_t i = 0; i < pad_right; ++i) {
            if (i < tail_hist_.size()) {
                buf_.push_back(tail_hist_[tail_hist_.size() - 1 - i]);
            } else {
                buf_.push_back(0.0f);
            }
        }
    }

    const size_t base = out_frames.size();
    out_frames.resize(base + (size_t) remaining * (size_t) extractor_.n_mels());
    for (int f = 0; f < remaining; ++f) {
        extractor_.compute_frame(buf_.data() + (size_t) f * (size_t) FBANK_FRAME_SHIFT,
                                 out_frames.data() + base + (size_t) f * (size_t) extractor_.n_mels());
    }
    emitted_frames_ += remaining;
    buf_.clear();
    return remaining;
}

} // namespace parakeet::tinyasr::detail
