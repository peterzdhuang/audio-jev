// Live view: mic (or a WAV played at real speed) -> 1.5 s rolling buffer ->
// scorer about 10 times a second -> a terminal bar for each option plus `none`.
//
//   live [--wav clip.wav] [--seconds N] [--models DIR] [--dict cmudict.dict] option1 option2 [...]
//
// --models: sound_encoder.onnx, word_encoder.onnx, scale.txt (default: cpp/models, set at build time).
// --dict:   the CMU Pronouncing Dictionary (default: audio-decider-data/raw/cmudict/cmudict.dict).
#define MINIAUDIO_IMPLEMENTATION
#include "third_party/miniaudio.h"

#include "scorer.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

using Clock = std::chrono::steady_clock;

constexpr int kRate = 16000;
constexpr size_t kWindow = kRate * 3 / 2;  // 1.5 s = 24,000 samples
constexpr auto kTick = std::chrono::milliseconds(100);

// Keeps the newest kWindow samples. Written by the audio thread, read by the loop.
// shortcut: a mutex inside the audio callback; it is held for microseconds.
// Swap for a lock-free ring if capture ever glitches.
struct Ring {
    std::vector<float> buf = std::vector<float>(kWindow, 0.f);
    size_t head = 0;        // next write position
    size_t written = 0;     // total samples ever written
    bool any_nonzero = false;
    std::mutex m;

    void push(const float* x, size_t n) {
        std::lock_guard<std::mutex> lock(m);
        for (size_t i = 0; i < n; ++i) {
            buf[head] = x[i];
            if (x[i] != 0.f) any_nonzero = true;
            head = (head + 1) % kWindow;
        }
        written += n;
    }
    // Oldest first.
    void last(std::vector<float>& out) {
        std::lock_guard<std::mutex> lock(m);
        out.resize(kWindow);
        std::copy(buf.begin() + head, buf.end(), out.begin());
        std::copy(buf.begin(), buf.begin() + head, out.begin() + (kWindow - head));
    }
};

static std::atomic<bool> g_stop{false};
static void on_sigint(int) { g_stop = true; }

static void on_audio(ma_device* dev, void*, const void* in, ma_uint32 frames) {
    static_cast<Ring*>(dev->pUserData)->push(static_cast<const float*>(in), frames);
}

static void draw(const std::vector<std::string>& names, const std::vector<float>& conf,
                 bool first, const char* status) {
    size_t width = 0;
    for (auto& n : names) width = std::max(width, n.size());
    if (!first) std::printf("\x1b[%zuA", names.size() + 1);  // move back up and redraw
    size_t top = std::max_element(conf.begin(), conf.end()) - conf.begin();
    for (size_t i = 0; i < names.size(); ++i) {
        int full = int(conf[i] * 30 + 0.5f);
        std::string bar;
        for (int k = 0; k < 30; ++k) bar += k < full ? "\u2588" : "\u2591";
        std::printf("\x1b[2K%c %-*s %s %3d%%\n", i == top ? '>' : ' ', int(width),
                    names[i].c_str(), bar.c_str(), int(conf[i] * 100 + 0.5f));
    }
    std::printf("\x1b[2K%s\n", status);
    std::fflush(stdout);
}

static double pct(std::vector<double> v, double p) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    return v[std::min(v.size() - 1, size_t(p * v.size()))];
}

int main(int argc, char** argv) {
    std::string wav, models = AUDIO_DECIDER_MODELS, dict = AUDIO_DECIDER_DICT;
    double seconds = 0;  // 0 = run until Ctrl-C
    std::vector<std::string> options;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--wav") && i + 1 < argc) wav = argv[++i];
        else if (!std::strcmp(argv[i], "--seconds") && i + 1 < argc) seconds = std::atof(argv[++i]);
        else if (!std::strcmp(argv[i], "--models") && i + 1 < argc) models = argv[++i];
        else if (!std::strcmp(argv[i], "--dict") && i + 1 < argc) dict = argv[++i];
        else options.push_back(normalize(argv[i]));
    }
    // Spec rules 2 and 6: 2 to 20 options, no repeats. The dictionary check is in OnnxScorer.
    if (options.size() < 2 || options.size() > 20) {
        std::fprintf(stderr, "usage: live [--wav clip.wav] [--seconds N] option1 option2 [...]\n"
                             "error: need 2 to 20 options, got %zu\n", options.size());
        return 2;
    }
    if (std::set<std::string>(options.begin(), options.end()).size() != options.size()) {
        std::fprintf(stderr, "error: the same option is given twice\n");
        return 2;
    }

    // Options set once: dictionary lookup and word encoder (rule 6: missing word -> clear error).
    std::unique_ptr<Scorer> scorer;
    try {
        scorer = std::make_unique<OnnxScorer>(models, dict, options);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }

    Ring ring;
    std::signal(SIGINT, on_sigint);

    ma_device device;
    std::thread feeder;
    if (wav.empty()) {
        ma_device_config cfg = ma_device_config_init(ma_device_type_capture);
        cfg.capture.format = ma_format_f32;
        cfg.capture.channels = 1;
        cfg.sampleRate = kRate;  // miniaudio converts from the mic's own rate
        cfg.dataCallback = on_audio;
        cfg.pUserData = &ring;
        if (ma_device_init(nullptr, &cfg, &device) != MA_SUCCESS ||
            ma_device_start(&device) != MA_SUCCESS) {
            std::fprintf(stderr, "error: could not open the mic\n");
            return 1;
        }
    } else {
        // Rule 4: a WAV clip up to 2 s, fed through the same buffer at real speed.
        ma_decoder_config dcfg = ma_decoder_config_init(ma_format_f32, 1, kRate);
        ma_decoder dec;
        if (ma_decoder_init_file(wav.c_str(), &dcfg, &dec) != MA_SUCCESS) {
            std::fprintf(stderr, "error: cannot read %s\n", wav.c_str());
            return 1;
        }
        std::vector<float> clip(kRate * 2 + 1);
        ma_uint64 got = 0;
        ma_decoder_read_pcm_frames(&dec, clip.data(), clip.size(), &got);
        ma_decoder_uninit(&dec);
        if (got == 0) { std::fprintf(stderr, "error: %s has no sound data\n", wav.c_str()); return 1; }
        if (got > ma_uint64(kRate * 2)) { std::fprintf(stderr, "error: clip is longer than 2 s\n"); return 1; }
        clip.resize(got);
        clip.resize(got + kWindow, 0.f);  // then 1.5 s of silence so the bars fall back
        feeder = std::thread([&ring, clip] {
            auto t = Clock::now();
            for (size_t i = 0; i < clip.size() && !g_stop; i += 160) {  // 10 ms chunks
                ring.push(clip.data() + i, std::min<size_t>(160, clip.size() - i));
                t += std::chrono::milliseconds(10);
                std::this_thread::sleep_until(t);
            }
        });
        if (seconds == 0) seconds = double(clip.size()) / kRate + 0.2;
    }

    std::vector<std::string> names = options;
    names.push_back("none");

    std::vector<float> window;
    std::vector<double> cost_ms, gap_ms;
    auto start = Clock::now(), next = start, prev = start;
    bool first = true, warned = false;
    char status[200] = "starting";
    while (!g_stop) {
        auto t0 = Clock::now();
        if (!first) gap_ms.push_back(std::chrono::duration<double, std::milli>(t0 - prev).count());
        prev = t0;

        ring.last(window);
        std::vector<float> conf = scorer->score(window, options);
        draw(names, conf, first, status);
        first = false;

        double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        cost_ms.push_back(ms);
        double elapsed = std::chrono::duration<double>(Clock::now() - start).count();
        std::snprintf(status, sizeof status, "[TemporaryLogMel] update %.2f ms  |  %.1f updates/s",
                      ms, gap_ms.empty() ? 0 : 1000.0 / gap_ms.back());
        if (wav.empty() && !warned && elapsed > 1.5) {
            std::lock_guard<std::mutex> lock(ring.m);
            if (!ring.any_nonzero) {
                std::fprintf(stderr, "\nwarning: the mic gives only silence. Check System Settings > "
                                     "Privacy & Security > Microphone for this terminal.\n\n");
                first = true;
            }
            warned = true;
        }
        if (seconds > 0 && elapsed >= seconds) break;
        next += kTick;
        std::this_thread::sleep_until(next);
    }

    g_stop = true;
    if (feeder.joinable()) feeder.join();
    if (wav.empty()) ma_device_uninit(&device);

    double run = std::chrono::duration<double>(Clock::now() - start).count();
    std::printf("\nupdates %zu in %.2f s = %.2f/s\n", cost_ms.size(), run, cost_ms.size() / run);
    std::printf("time per update (score + draw) ms: median %.3f  p95 %.3f  max %.3f\n",
                pct(cost_ms, .5), pct(cost_ms, .95), pct(cost_ms, 1.0));
    std::printf("gap between updates ms: median %.2f  p95 %.2f  max %.2f\n",
                pct(gap_ms, .5), pct(gap_ms, .95), pct(gap_ms, 1.0));
    return 0;
}
