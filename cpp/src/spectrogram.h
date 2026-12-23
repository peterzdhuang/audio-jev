// 1.5 s window -> spectrogram. Who makes it in C++ is open question #1 (written by hand,
// inside the ONNX file, or a library), so the rest of the program only sees this interface.
#pragma once
#include <string>
#include <vector>

constexpr int SAMPLE_RATE = 16000;
constexpr int WINDOW_SAMPLES = 24000;  // 1.5 s           (train/model.py WINDOW_SAMPLES)
constexpr int N_MELS = 80;             // pitch bands     (train/model.py N_MELS)
constexpr int N_FRAMES = 151;          // moments, 10 ms apart, for 1.5 s

struct Spectrogram {
  virtual ~Spectrogram() = default;
  // window: WINDOW_SAMPLES samples, 16 kHz mono, -1..1.
  // Returns N_MELS x N_FRAMES floats, band-major, ready for the sound encoder.
  virtual std::vector<float> make(const std::vector<float>& window) = 0;
};

// shortcut: ignores the sound and reads a spectrogram Python already made
// (cpp/tools/check.py writes them: raw little-endian float32, N_MELS x N_FRAMES).
// Used to check everything after the spectrogram against Python.
struct SpectrogramFromFile : Spectrogram {
  std::string path;
  explicit SpectrogramFromFile(std::string p) : path(std::move(p)) {}
  std::vector<float> make(const std::vector<float>&) override;
};

// TEMPORARY STAND-IN until open question #1 is decided. Not a decision.
// A hand-written copy of train/model.py Spectrogram (torchaudio MelSpectrogram defaults:
// n_fft 400, hop 160, periodic Hann, centre with reflect padding, power 2, 80 HTK mel bands
// 0-8000 Hz, no filter norm; then log(x + 1e-6), then mean 0 / spread 1 over the whole picture).
// It exists only so the live program can run on the mic. If train/ changes its spectrogram,
// this copy must change too; cpp/tools/check.py measures the gap to Python.
struct TemporaryLogMel : Spectrogram {
  TemporaryLogMel();
  std::vector<float> make(const std::vector<float>& window) override;

 private:
  std::vector<float> hann_, cos_, sin_;  // [400], [101 x 201], [101 x 201]
  std::vector<double> mel_;              // [80 x 201]
  std::vector<int> mel_from_, mel_to_;   // [80] the bins under each triangle
};
