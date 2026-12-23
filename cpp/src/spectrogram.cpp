#include "spectrogram.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <stdexcept>

std::vector<float> SpectrogramFromFile::make(const std::vector<float>&) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) throw std::runtime_error("cannot open spectrogram file: " + path);
  std::vector<float> out(N_MELS * N_FRAMES);
  if (f.tellg() != std::streamoff(out.size() * sizeof(float)))
    throw std::runtime_error("spectrogram file is not " + std::to_string(N_MELS) + " x " +
                             std::to_string(N_FRAMES) + " float32: " + path);
  f.seekg(0);
  f.read(reinterpret_cast<char*>(out.data()), out.size() * sizeof(float));
  return out;
}

// ---- TEMPORARY STAND-IN (open question #1), see spectrogram.h ----

namespace {
constexpr int N_FFT = 400, HOP = 160, N_BINS = N_FFT / 2 + 1, PAD = N_FFT / 2;
constexpr int HALF = N_FFT / 2, QUARTER = N_FFT / 4, N_EVEN = HALF / 2 + 1;   // even bins: 0, 2, ..., 200

// re and im of one group of bins (all even or all odd) += c * cos row, s * sin row.
inline void add_row(float* __restrict re, float* __restrict im, const float* cs, const float* sn, float c, float s, int bins) {
  for (int k = 0; k < bins; ++k) re[k] += c * cs[k], im[k] += s * sn[k];
}
const double PI = std::acos(-1.0);
double hz_to_mel(double f) { return 2595.0 * std::log10(1.0 + f / 700.0); }
double mel_to_hz(double m) { return 700.0 * (std::pow(10.0, m / 2595.0) - 1.0); }
}  // namespace

TemporaryLogMel::TemporaryLogMel()
    : hann_(N_FFT), cos_(N_BINS * (QUARTER + 1)), sin_(N_BINS * (QUARTER + 1)), mel_(N_MELS * N_BINS),
      mel_from_(N_MELS, N_BINS), mel_to_(N_MELS, 0) {
  for (int n = 0; n < N_FFT; ++n) hann_[n] = float(0.5 - 0.5 * std::cos(2 * PI * n / N_FFT));
  // shortcut: a DFT with tables (400 is not a power of 2), folded by symmetry to a quarter of the work: about
  // 6 M multiply-adds per update. Swap for an FFT if time per update gets tight.
  for (int k = 0; k < N_BINS; ++k)
    for (int n = 0; n <= QUARTER; ++n) {
      double a = 2 * PI * double((k * n) % N_FFT) / N_FFT;
      int at = n * N_BINS + (k % 2 ? N_EVEN + k / 2 : k / 2);   // [n][even bins, then odd bins]
      cos_[at] = float(std::cos(a));               // [n][k], so the inner loop runs over bins
      sin_[at] = float(std::sin(a));
    }
  // Triangle filters, as torchaudio.functional.melscale_fbanks (htk scale, norm None).
  std::vector<double> f_pts(N_MELS + 2);
  double m_max = hz_to_mel(SAMPLE_RATE / 2.0);
  for (int i = 0; i < N_MELS + 2; ++i) f_pts[i] = mel_to_hz(m_max * i / (N_MELS + 1));
  for (int b = 0; b < N_BINS; ++b) {
    double f = double(SAMPLE_RATE / 2) * b / (N_BINS - 1);
    for (int m = 0; m < N_MELS; ++m) {
      double down = (f - f_pts[m]) / (f_pts[m + 1] - f_pts[m]);
      double up = (f_pts[m + 2] - f) / (f_pts[m + 2] - f_pts[m + 1]);
      mel_[m * N_BINS + b] = std::max(0.0, std::min(down, up));
      if (mel_[m * N_BINS + b] > 0) mel_from_[m] = std::min(mel_from_[m], b), mel_to_[m] = b + 1;
    }
  }
}

std::vector<float> TemporaryLogMel::make(const std::vector<float>& x) {
  if (x.size() != WINDOW_SAMPLES) throw std::runtime_error("spectrogram needs exactly 1.5 s");
  // Centre: reflect-pad N_FFT/2 on each side (torch "reflect" leaves out the edge sample).
  std::vector<float> p(WINDOW_SAMPLES + 2 * PAD);
  for (int i = 0; i < PAD; ++i) {
    p[i] = x[PAD - i];
    p[PAD + WINDOW_SAMPLES + i] = x[WINDOW_SAMPLES - 2 - i];
  }
  std::copy(x.begin(), x.end(), p.begin() + PAD);

  std::vector<double> out(N_MELS * N_FRAMES);
  std::vector<float> frame(N_FFT);
  std::vector<float> re(N_BINS), im(N_BINS);
  std::vector<double> power(N_BINS);
  for (int t = 0; t < N_FRAMES; ++t) {
    for (int n = 0; n < N_FFT; ++n) frame[n] = p[t * HOP + n] * hann_[n];
    std::fill(re.begin(), re.end(), 0.f);
    std::fill(im.begin(), im.end(), 0.f);
    // Samples n and 400 - n share a cosine and have opposite sines: fold them into p (sum) and m (difference).
    // Then n and 200 - n share both up to a sign that depends only on whether the bin is even or odd.
    for (int n = 0; n <= QUARTER; ++n) {       // inner loop over bins: no sum to reorder, so it vectorizes
      const int r = HALF - n;
      const float p1 = n ? frame[n] + frame[N_FFT - n] : frame[0], m1 = n ? frame[n] - frame[N_FFT - n] : 0.f;
      const float p2 = n ? frame[r] + frame[N_FFT - r] : frame[HALF], m2 = n ? frame[r] - frame[N_FFT - r] : 0.f;
      const float *c = &cos_[n * N_BINS], *s = &sin_[n * N_BINS];
      if (n == QUARTER) {                      // the middle sample pairs with itself
        add_row(&re[0], &im[0], c, s, p1, m1, N_BINS);
        break;
      }
      add_row(&re[0], &im[0], c, s, p1 + p2, m1 - m2, N_EVEN);
      add_row(&re[N_EVEN], &im[N_EVEN], c + N_EVEN, s + N_EVEN, p1 - p2, m1 + m2, N_BINS - N_EVEN);
    }
    for (int k = 0; k < N_BINS; ++k) {
      const int at = k % 2 ? N_EVEN + k / 2 : k / 2;
      power[k] = double(re[at]) * re[at] + double(im[at]) * im[at];
    }
    for (int m = 0; m < N_MELS; ++m) {
      double e = 0;                            // only the bins under this triangle; the rest are 0
      for (int k = mel_from_[m]; k < mel_to_[m]; ++k) e += mel_[m * N_BINS + k] * power[k];
      out[m * N_FRAMES + t] = std::log(e + 1e-6);
    }
  }
  // Mean 0, spread 1 over the whole picture (torch .std() divides by N - 1).
  double mean = 0, var = 0;
  for (double v : out) mean += v;
  mean /= out.size();
  for (double v : out) var += (v - mean) * (v - mean);
  double sd = std::sqrt(var / (out.size() - 1)) + 1e-5;
  std::vector<float> res(out.size());
  for (size_t i = 0; i < out.size(); ++i) res[i] = float((out[i] - mean) / sd);
  return res;
}
