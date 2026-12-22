// The one place the server talks to a model.
//
// Grouping is open question #2. The interface already takes a list of jobs,
// so a grouping method can hand it many streams at once later. Today the
// server always passes exactly one job (no grouping).
#pragma once

#include <memory>
#include <string>
#include <utility>
#include <vector>

constexpr int kSampleRate = 16000;
constexpr int kWindowSamples = kSampleRate * 3 / 2;  // 1.5 s = 24,000 samples

// What the scorer keeps for one stream's option list (e.g. option vectors).
struct PreparedOptions {
  virtual ~PreparedOptions() = default;
};

struct Job {
  const float* audio;              // kWindowSamples samples, oldest first, in [-1, 1]
  const PreparedOptions* options;  // from prepare()
};

// One confidence per option, in the client's order, then "none". Sums to 1.
using Confidences = std::vector<std::pair<std::string, float>>;

class Scorer {
 public:
  virtual ~Scorer() = default;
  // Called once per stream when the client sends its options.
  // Throws std::invalid_argument with a clear message on bad options (rule 6).
  virtual std::shared_ptr<const PreparedOptions> prepare(const std::vector<std::string>& options) = 0;
  // Returns one result per job, same order. Called from several threads at once.
  virtual std::vector<Confidences> score(const std::vector<Job>& jobs) = 0;
};
