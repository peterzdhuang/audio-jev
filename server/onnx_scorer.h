// The real scorer: cpp/ Model (ONNX Runtime) + TemporaryLogMel.
//
// Thread safety: the server calls prepare() and score() from many threads at once on ONE
// OnnxScorer. That is safe because nothing shared changes after construction:
//   - one Model = one ONNX session per encoder, shared; ONNX Runtime allows concurrent Run().
//     Each Run gets 1 thread (Model threads = 1): the server's own threads give the parallelism.
//   - TemporaryLogMel only reads its tables; its buffers are local to each call.
//   - each stream's option vectors live in its own PreparedOptions, read-only after prepare().
#pragma once

#include <stdexcept>
#include <string>
#include <vector>

#include "model.h"        // cpp/src
#include "scorer.h"
#include "spectrogram.h"  // cpp/src

class OnnxScorer : public Scorer {
  struct Opts : PreparedOptions {
    std::vector<std::string> names;  // as the client typed them
    OptionVectors vectors;           // from the word encoder, every pronunciation
  };

 public:
  OnnxScorer(const std::string& models_dir, const std::string& dict) : model_(models_dir, dict, 1) {}

  std::shared_ptr<const PreparedOptions> prepare(const std::vector<std::string>& options) override {
    if (options.size() > 20) throw std::invalid_argument("need 2 to 20 options");  // rule 2 (proposed)
    std::vector<std::string> keys;
    for (const auto& w : options) keys.push_back(normalize(w));  // rule 5
    check_options(keys);                                          // rules 2, 6
    auto o = std::make_shared<Opts>();
    o->names = options;
    o->vectors = model_.encode_options(keys);                     // rule 6: missing word
    return o;
  }

  std::vector<Confidences> score(const std::vector<Job>& jobs) override {
    std::vector<Confidences> out;
    for (const auto& job : jobs) {
      const auto& o = *static_cast<const Opts*>(job.options);
      std::vector<float> spec = spectrogram_.make(std::vector<float>(job.audio, job.audio + kWindowSamples));
      std::vector<double> conf = model_.confidences(spec, o.vectors);
      Confidences c;
      for (size_t i = 0; i < o.names.size(); ++i) c.emplace_back(o.names[i], float(conf[i]));
      c.emplace_back("none", float(conf.back()));
      out.push_back(std::move(c));
    }
    return out;
  }

 private:
  Model model_;
  TemporaryLogMel spectrogram_;  // TEMPORARY STAND-IN until open question #1 (see cpp/src/spectrogram.h)
};
