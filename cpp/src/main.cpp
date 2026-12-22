// One clip in, confidences out.
//
//   audio_decider [--spec file.f32 | --dump-spectrogram out.f32] <models_dir> <cmudict.dict> <clip.wav> <option>...
//
// models_dir holds sound_encoder.onnx, word_encoder.onnx, none_score.onnx and scale.txt.
// Spectrogram: TemporaryLogMel (stand-in until open question #1), or --spec: one Python made.
// --dump-spectrogram also writes the spectrogram it used (for cpp/tools/check.py).
// Prints one JSON object: a confidence for every option, then `none`. Bad input: "error: ..." on stderr, exit 1.

#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "miniaudio.h"
#include "model.h"
#include "spectrogram.h"

constexpr ma_uint64 MAX_CLIP = 2 * SAMPLE_RATE;  // rule 4: clips up to 2 s

// Rule 4 and 6: read a WAV clip as 16 kHz mono floats; clear error on bad input.
std::vector<float> read_clip(const std::string& path) {
  ma_decoder_config cfg = ma_decoder_config_init(ma_format_f32, 1, SAMPLE_RATE);
  ma_decoder dec;
  if (ma_decoder_init_file(path.c_str(), &cfg, &dec) != MA_SUCCESS)
    throw std::runtime_error("broken or unreadable WAV file: " + path);
  ma_uint64 frames = 0;
  ma_result r = ma_decoder_get_length_in_pcm_frames(&dec, &frames);
  std::vector<float> clip;
  if (r == MA_SUCCESS && frames > 0 && frames <= MAX_CLIP) {
    clip.resize(frames);
    ma_uint64 got = 0;
    r = ma_decoder_read_pcm_frames(&dec, clip.data(), frames, &got);
    clip.resize(got);
    if (r == MA_AT_END) r = MA_SUCCESS;
  }
  ma_decoder_uninit(&dec);
  if (r != MA_SUCCESS) throw std::runtime_error("broken WAV file: " + path);
  if (frames > MAX_CLIP)
    throw std::runtime_error("clip too long: " + std::to_string(double(frames) / SAMPLE_RATE) + " s, at most 2 s");
  if (clip.empty()) throw std::runtime_error("no sound data in " + path);
  return clip;
}

// The clip in the middle of the 1.5 s window, as train.py center().
std::vector<float> place_in_window(const std::vector<float>& clip) {
  if (clip.size() > WINDOW_SAMPLES)
    throw std::runtime_error("clips over 1.5 s wait on issue #9 question 1 (use --spec for now)");
  std::vector<float> w(WINDOW_SAMPLES, 0.f);
  std::copy(clip.begin(), clip.end(), w.begin() + (WINDOW_SAMPLES - clip.size()) / 2);
  return w;
}

int main(int argc, char** argv) {
  std::string spec_file, dump;
  std::vector<std::string> args;
  for (int i = 1; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--spec") && i + 1 < argc) spec_file = argv[++i];
    else if (!std::strcmp(argv[i], "--dump-spectrogram") && i + 1 < argc) dump = argv[++i];
    else args.push_back(argv[i]);
  }
  if (args.size() < 3) {
    std::fprintf(stderr, "usage: %s [--spec file.f32 | --dump-spectrogram out.f32] "
                         "<models_dir> <cmudict.dict> <clip.wav> <option>...\n", argv[0]);
    return 2;
  }
  try {
    std::vector<std::string> options;
    for (size_t i = 3; i < args.size(); ++i) options.push_back(normalize(args[i]));
    check_options(options);
    Model model(args[0], args[1]);
    OptionVectors option_vectors = model.encode_options(options);
    std::vector<float> clip = read_clip(args[2]);

    std::vector<float> spec;
    if (!spec_file.empty()) spec = SpectrogramFromFile(spec_file).make(clip);
    else spec = TemporaryLogMel().make(place_in_window(clip));
    if (!dump.empty())
      std::ofstream(dump, std::ios::binary).write(reinterpret_cast<char*>(spec.data()), spec.size() * sizeof(float));

    std::vector<double> conf = model.confidences(spec, option_vectors);
    std::printf("{");
    for (size_t i = 0; i < options.size(); ++i)
      std::printf("%s\"%s\": %.6f", i ? ", " : "", options[i].c_str(), conf[i]);
    std::printf(", \"none\": %.6f}\n", conf.back());
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
  }
  return 1;
}
