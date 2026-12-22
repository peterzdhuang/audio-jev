// The one seam between the live loop and whatever decides the word.
#pragma once

#include <string>
#include <vector>

#include "model.h"        // cpp/src: dictionary, word encoder, sound encoder, match
#include "spectrogram.h"  // cpp/src

struct Scorer {
    virtual ~Scorer() = default;
    // samples: the last 1.5 s of mono 16 kHz audio (24,000 floats, -1..1).
    // Returns options.size() + 1 confidences that add up to 1; the last one is `none`.
    virtual std::vector<float> score(const std::vector<float>& samples,
                                     const std::vector<std::string>& options) = 0;
};

// The real path from cpp/: spectrogram -> sound encoder ONNX -> match -> confidences.
// The options are looked up and encoded once, here; score() must get the same options.
struct OnnxScorer : Scorer {
    Model model;
    OptionVectors option_vectors;
    TemporaryLogMel spectrogram;  // TEMPORARY STAND-IN until open question #1 (see cpp/src/spectrogram.h)

    OnnxScorer(const std::string& models_dir, const std::string& dict,
               const std::vector<std::string>& options)
        : model(models_dir, dict), option_vectors(model.encode_options(options)) {}

    std::vector<float> score(const std::vector<float>& samples,
                             const std::vector<std::string>&) override {
        std::vector<float> spec = spectrogram.make(samples);
        std::vector<double> conf = model.confidences(spec, option_vectors);
        return std::vector<float>(conf.begin(), conf.end());  // options, then `none`
    }
};
