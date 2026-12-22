// The model as C++ runs it: options -> sounds dictionary -> word encoder (once per option list),
// then spectrogram -> sound encoder -> match -> confidences (each update).
//
// Thread safety: one Model is shared by all threads. After construction nothing in it changes:
// the dictionary and scale are read-only, and ONNX Runtime allows Session::Run from many
// threads at once on one session. All per-call state (tensors, results) is local to the call.
#pragma once
#include <onnxruntime_cxx_api.h>

#include <string>
#include <unordered_map>
#include <vector>

// Rule 5: capitals and dashes don't matter.
std::string normalize(const std::string& word);

// Option vectors: one per pronunciation. option[p] = which option pronunciation p belongs to.
struct OptionVectors {
  std::vector<float> vectors;  // [pronunciations x 128]
  std::vector<int> option;     // [pronunciations]
  size_t count = 0;            // number of options
};

// Rules 2 and 6: at least 2 options, none twice. Options must be normalized first.
// Throws std::invalid_argument.
void check_options(const std::vector<std::string>& options);

class Model {
 public:
  // models_dir holds sound_encoder.onnx, word_encoder.onnx, none_score.onnx and scale.txt.
  // The temperature is already folded into scale.txt and none_score.onnx (train/export.py).
  // threads: ONNX Runtime threads per call (0 = its default, all cores). A server that already
  // runs many calls side by side passes 1, so the calls don't fight over cores.
  Model(const std::string& models_dir, const std::string& dict_path, int threads = 0);

  // Normalized, checked options -> a vector for every pronunciation of every option.
  // Rule 6: a word missing from the dictionary throws std::invalid_argument.
  OptionVectors encode_options(const std::vector<std::string>& options);

  // spectrogram: N_MELS x N_FRAMES. Returns one confidence per option, then `none` last; they add to 1.
  // An option's score is its best pronunciation (as train/words.py WordTable.word_scores).
  std::vector<double> confidences(std::vector<float>& spectrogram, const OptionVectors& options);

 private:
  Ort::Env env_;
  Ort::SessionOptions opts_;
  Ort::Session sound_, word_, none_;
  double scale_;
  std::unordered_map<std::string, std::vector<std::vector<std::string>>> dict_;  // word -> pronunciations
};
