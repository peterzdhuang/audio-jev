#include "model.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <sstream>
#include <stdexcept>

#include "spectrogram.h"

namespace {
constexpr int EMBED = 128;

// The 39 CMU speech sounds, in the order of train/model.py PHONES. Id = index + 1, 0 = padding.
const char* PHONES[] = {"AA", "AE", "AH", "AO", "AW", "AY", "B",  "CH", "D",  "DH",
                        "EH", "ER", "EY", "F",  "G",  "HH", "IH", "IY", "JH", "K",
                        "L",  "M",  "N",  "NG", "OW", "OY", "P",  "R",  "S",  "SH",
                        "T",  "TH", "UH", "UW", "V",  "W",  "Y",  "Z",  "ZH"};

// Sounds dictionary: every pronunciation of each word, stress digits dropped, no repeats
// (same rules as train/words.py load_prons; `wifi(2)` is a second pronunciation of `wifi`).
std::unordered_map<std::string, std::vector<std::vector<std::string>>> load_dict(const std::string& path) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("cannot open sounds dictionary: " + path);
  std::unordered_map<std::string, std::vector<std::vector<std::string>>> d;
  std::string line;
  while (std::getline(f, line)) {
    std::istringstream in(line.substr(0, line.find('#')));
    std::string word, phone;
    if (!(in >> word)) continue;
    word = word.substr(0, word.find('('));
    std::vector<std::string> sounds;
    while (in >> phone) {
      while (!phone.empty() && std::isdigit((unsigned char)phone.back())) phone.pop_back();
      sounds.push_back(phone);
    }
    auto& prons = d[word];
    if (std::find(prons.begin(), prons.end(), sounds) == prons.end()) prons.push_back(sounds);
  }
  return d;
}

double read_scale(const std::string& path) {
  std::ifstream f(path);
  double s;
  if (!(f >> s)) throw std::runtime_error("cannot read " + path);
  return s;
}

Ort::SessionOptions session_options(int threads) {
  Ort::SessionOptions o;
  if (threads > 0) o.SetIntraOpNumThreads(threads);
  return o;
}

// Runs a one-output ONNX model (inputs in the model's own order); returns the output as floats.
std::vector<float> run(Ort::Session& s, const Ort::Value* inputs, size_t n_inputs = 1) {
  Ort::AllocatorWithDefaultOptions alloc;
  std::vector<Ort::AllocatedStringPtr> names;
  std::vector<const char*> in_names;
  for (size_t i = 0; i < n_inputs; ++i) {
    names.push_back(s.GetInputNameAllocated(i, alloc));
    in_names.push_back(names.back().get());
  }
  auto out_name = s.GetOutputNameAllocated(0, alloc);
  const char* out_names[] = {out_name.get()};
  auto out = s.Run(Ort::RunOptions{}, in_names.data(), inputs, n_inputs, out_names, 1);
  auto n = out[0].GetTensorTypeAndShapeInfo().GetElementCount();
  const float* p = out[0].GetTensorData<float>();
  return std::vector<float>(p, p + n);
}
std::string joined(const std::vector<std::string>& sounds) {
  std::string out;
  for (const auto& p : sounds) out += (out.empty() ? "" : " ") + p;
  return out;
}
}  // namespace

std::string normalize(const std::string& s) {
  std::string out;
  for (unsigned char c : s)
    if (c != '-') out += char(std::tolower(c));
  return out;
}

void check_options(const std::vector<std::string>& options) {
  if (options.size() < 2)
    throw std::invalid_argument("too few options: " + std::to_string(options.size()) + ", need at least 2");
  for (size_t i = 0; i < options.size(); ++i)
    for (size_t j = 0; j < i; ++j)
      if (options[i] == options[j]) throw std::invalid_argument("the same option twice: " + options[i]);
}

Model::Model(const std::string& models, const std::string& dict_path, int threads)
    : env_(ORT_LOGGING_LEVEL_WARNING, "audio_decider"),
      opts_(session_options(threads)),
      sound_(env_, (models + "/sound_encoder.onnx").c_str(), opts_),
      word_(env_, (models + "/word_encoder.onnx").c_str(), opts_),
      none_(env_, (models + "/none_score.onnx").c_str(), opts_),
      scale_(read_scale(models + "/scale.txt")),
      dict_(load_dict(dict_path)) {
  if (none_.GetInputCount() == 1) return;  // `none` looks at the sound alone: no bank needed
  std::ifstream sounds(models + "/bank_sounds.txt"), vectors(models + "/bank.f32", std::ios::binary);
  std::string line;
  while (std::getline(sounds, line)) bank_row_.emplace(line, int(bank_row_.size()));
  bank_.resize(bank_row_.size() * EMBED);
  if (bank_.empty() || !vectors.read(reinterpret_cast<char*>(bank_.data()), bank_.size() * sizeof(float)) ||
      vectors.peek() != EOF)
    throw std::runtime_error("missing or broken word bank (bank_sounds.txt, bank.f32) in " + models);
}

// Cosine of the best bank pronunciation that no option has: does an unlisted word fit better?
float Model::best_unlisted(const std::vector<float>& sound, const OptionVectors& words) const {
  float best = -1.f;
  auto skip = words.bank_rows.begin();
  for (int row = 0; row < int(bank_.size() / EMBED); ++row) {
    if (skip != words.bank_rows.end() && *skip == row) {
      ++skip;
      continue;
    }
    const float* v = &bank_[size_t(row) * EMBED];
    float lane[8] = {};  // 8 running sums, so the compiler can use the CPU's wide registers
    for (int k = 0; k < EMBED; k += 8)
      for (int j = 0; j < 8; ++j) lane[j] += sound[k + j] * v[k + j];
    float dot = 0;
    for (float l : lane) dot += l;
    best = std::max(best, dot);
  }
  return best;
}

OptionVectors Model::encode_options(const std::vector<std::string>& options) {
  OptionVectors out;
  out.count = options.size();
  std::vector<std::vector<int64_t>> sounds;
  for (size_t o = 0; o < options.size(); ++o) {
    auto it = dict_.find(options[o]);
    if (it == dict_.end()) throw std::invalid_argument("word missing from the sounds dictionary: " + options[o]);
    for (const auto& pron : it->second) {
      std::vector<int64_t> ids;
      for (const auto& p : pron) {
        auto k = std::find(std::begin(PHONES), std::end(PHONES), p);
        if (k == std::end(PHONES)) throw std::invalid_argument("unknown speech sound '" + p + "' for " + options[o]);
        ids.push_back(k - std::begin(PHONES) + 1);
      }
      sounds.push_back(ids);
      if (auto row = bank_row_.find(joined(pron)); row != bank_row_.end()) out.bank_rows.push_back(row->second);
      out.option.push_back(int(o));
    }
  }
  std::sort(out.bank_rows.begin(), out.bank_rows.end());
  out.bank_rows.erase(std::unique(out.bank_rows.begin(), out.bank_rows.end()), out.bank_rows.end());
  // All options in one batch, padded with 0 to the longest (as train/model.py phones_to_ids).
  size_t longest = 0;
  for (auto& s : sounds) longest = std::max(longest, s.size());
  std::vector<int64_t> ids(sounds.size() * longest, 0);
  for (size_t i = 0; i < sounds.size(); ++i) std::copy(sounds[i].begin(), sounds[i].end(), &ids[i * longest]);
  int64_t shape[] = {int64_t(sounds.size()), int64_t(longest)};
  auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  auto t = Ort::Value::CreateTensor<int64_t>(mem, ids.data(), ids.size(), shape, 2);
  out.vectors = run(word_, &t);
  return out;
}

std::vector<double> Model::confidences(std::vector<float>& spec, const OptionVectors& words) {
  // Sound encoder: [1, 1, 80, 151] -> [1, 128].
  int64_t shape[] = {1, 1, N_MELS, N_FRAMES};
  auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  auto t = Ort::Value::CreateTensor<float>(mem, spec.data(), spec.size(), shape, 4);
  std::vector<float> sound = run(sound_, &t);

  // Match: cosine (both vectors have length 1), best pronunciation per option, x scale.
  std::vector<double> score(words.count + 1, -INFINITY);
  std::vector<float> cosine(words.count, -1.f);
  for (size_t p = 0; p < words.option.size(); ++p) {
    double dot = 0;
    for (int k = 0; k < EMBED; ++k) dot += double(sound[k]) * words.vectors[p * EMBED + k];
    double& s = score[words.option[p]];
    s = std::max(s, dot * scale_);
    cosine[words.option[p]] = std::max(cosine[words.option[p]], float(dot));
  }
  // `none` last: its own small part. It sees the sound vector [1, 128] and, in newer models, also the
  // options' cosines [1, options] and the best unlisted word's cosine [1]. -> [1, 1].
  int64_t vshape[] = {1, EMBED}, cshape[] = {1, int64_t(words.count)}, bshape[] = {1};
  float unlisted = bank_.empty() ? 0.f : best_unlisted(sound, words);
  Ort::Value in[] = {Ort::Value::CreateTensor<float>(mem, sound.data(), sound.size(), vshape, 2),
                     Ort::Value::CreateTensor<float>(mem, cosine.data(), cosine.size(), cshape, 2),
                     Ort::Value::CreateTensor<float>(mem, &unlisted, 1, bshape, 1)};
  score.back() = run(none_, in, none_.GetInputCount())[0];

  double top = *std::max_element(score.begin(), score.end()), sum = 0;
  for (auto& s : score) sum += (s = std::exp(s - top));
  for (auto& s : score) s /= sum;
  return score;
}
