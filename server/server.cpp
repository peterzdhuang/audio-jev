// Audio Decider server (issue #11). Scores with the real cpp/ model (OnnxScorer).
//
//   ws://127.0.0.1:<port>/       live streams (see reports/step6-skeleton.md for the messages)
//   http://127.0.0.1:<port>/stats live numbers (rule 19)
//   http://127.0.0.1:<port>/      the test page (web/index.html, web/worklet.js)
//
// No grouping (open question #2): every stream is scored on its own, through
// the Scorer interface, which already takes a list of jobs.
#include "onnx_scorer.h"
#include "scorer.h"

#include <boost/asio.hpp>
#include <boost/beast.hpp>
#include <boost/json.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <sstream>
#include <iostream>
#include <mutex>
#include <optional>
#include <string>
#include <thread>

namespace net = boost::asio;
namespace beast = boost::beast;
namespace http = beast::http;
namespace websocket = beast::websocket;
namespace json = boost::json;
using tcp = net::ip::tcp;
using Clock = std::chrono::steady_clock;

constexpr auto kUpdateEvery = std::chrono::milliseconds(100);  // about 10 a second (rule 3, proposed)

// Guards for public use. The page sends 100 ms of audio (3,200 bytes) at a time.
constexpr size_t kMaxMessageBytes = 64 * 1024;
// Token bucket: refills `rate` per second, holds at most `burst`. take() false = too fast.
class Bucket {
 public:
  Bucket(double rate, double burst) : rate_(rate), burst_(burst), level_(burst) {}
  bool take(double n) {
    auto now = Clock::now();
    level_ = std::min(burst_, level_ + rate_ * std::chrono::duration<double>(now - last_).count());
    last_ = now;
    if (level_ < n) return false;
    level_ -= n;
    return true;
  }

 private:
  double rate_, burst_, level_;
  Clock::time_point last_ = Clock::now();
};

// ---------- live numbers (rule 19) ----------
class Stats {
 public:
  explicit Stats(int max_streams) : max_streams_(max_streams) {}

  // Takes a stream slot if one is free. False means "busy" (rule 18).
  bool try_open() {
    int n = open_.load();
    while (n < max_streams_)
      if (open_.compare_exchange_weak(n, n + 1)) return true;
    busy_++;
    return false;
  }
  void close() { open_--; }
  void error() { errors_++; }

  void add_update(double update_ms, double score_ms) {
    auto now = Clock::now();
    std::lock_guard lock(m_);
    recent_.push_back({now, update_ms, score_ms});
    while (!recent_.empty() && now - recent_.front().when > std::chrono::seconds(10)) recent_.pop_front();
  }

  json::object snapshot() {
    auto now = Clock::now();
    std::vector<double> upd, sc;
    int last_second = 0;
    {
      std::lock_guard lock(m_);
      for (const auto& r : recent_) {
        upd.push_back(r.update_ms);
        sc.push_back(r.score_ms);
        if (now - r.when <= std::chrono::seconds(1)) last_second++;
      }
    }
    return {
        {"streams_open", open_.load()},
        {"max_streams", max_streams_},
        {"group_size", 1},  // no grouping yet (open question #2)
        {"updates_per_s", last_second},
        {"update_ms_last_10s", spread(upd)},  // from when the update was due until its result is ready
        {"score_ms_last_10s", spread(sc)},    // the scorer call alone
        {"errors", errors_.load()},
        {"busy_rejected", busy_.load()},
    };
  }

 private:
  static json::object spread(std::vector<double> v) {
    if (v.empty()) return {{"count", 0}};
    std::sort(v.begin(), v.end());
    auto at = [&](double q) { return v[std::min(v.size() - 1, size_t(q * v.size()))]; };
    return {{"count", v.size()}, {"p50", at(0.5)}, {"p95", at(0.95)}, {"max", v.back()}};
  }

  struct Rec {
    Clock::time_point when;
    double update_ms, score_ms;
  };
  const int max_streams_;
  std::atomic<int> open_{0};
  std::atomic<uint64_t> errors_{0}, busy_{0};
  std::mutex m_;
  std::deque<Rec> recent_;
};

// ---------- one live stream ----------
class StreamSession : public std::enable_shared_from_this<StreamSession> {
 public:
  StreamSession(tcp::socket s, Scorer& scorer, Stats& stats)
      : ws_(std::move(s)), timer_(ws_.get_executor()), ring_(kWindowSamples, 0.f), scorer_(scorer), stats_(stats) {}
  ~StreamSession() {
    if (counted_) stats_.close();
  }

  void run(http::request<http::string_body> req) {
    beast::get_lowest_layer(ws_).expires_never();
    ws_.set_option(websocket::stream_base::timeout::suggested(beast::role_type::server));
    ws_.read_message_max(kMaxMessageBytes);
    ws_.async_accept(req, beast::bind_front_handler(&StreamSession::on_accept, shared_from_this()));
  }

 private:
  void on_accept(beast::error_code ec) {
    if (ec) return stats_.error();
    if (!stats_.try_open()) {  // rule 18: over the limit -> "busy" right away, then close
      close_after_write_ = true;
      return send(R"({"error":"busy"})");
    }
    counted_ = true;
    read();
  }

  void read() { ws_.async_read(buf_, beast::bind_front_handler(&StreamSession::on_read, shared_from_this())); }

  void on_read(beast::error_code ec, std::size_t) {
    if (ec) {
      if (ec != websocket::error::closed && ec != net::error::eof && ec != net::error::operation_aborted)
        stats_.error();
      closed_ = true;  // a timer that already fired must not start another update
      timer_.cancel();
      return;
    }
    std::string err;
    bool too_fast = ws_.got_text() ? !option_sets_.take(1) : !audio_samples_.take(buf_.size() / 2.0);
    if (too_fast)
      err = ws_.got_text() ? "too many option changes; slow down" : "audio faster than real time; slow down";
    else if (ws_.got_text())
      err = set_options(beast::buffers_to_string(buf_.data()));
    else
      err = add_audio();
    buf_.consume(buf_.size());
    if (!err.empty()) {  // rule 6: a clear error, never a guess
      stats_.error();
      json::object o{{"error", err}};
      if (too_fast) {  // a public server ends a flooding connection
        closed_ = true;
        timer_.cancel();
        close_after_write_ = true;
        close_reason_ = websocket::close_reason(websocket::close_code::policy_error, "too fast");
      }
      send(json::serialize(o));
    }
    if (!too_fast) read();
  }

  // Text message: {"options": ["wifi", "billing", "phone"]}. Sending it again replaces the list.
  std::string set_options(const std::string& text) {
    try {
      auto v = json::parse(text);
      std::vector<std::string> opts;
      for (const auto& o : v.at("options").as_array()) opts.emplace_back(o.as_string());
      options_ = scorer_.prepare(opts);
    } catch (const std::invalid_argument& e) {
      return e.what();
    } catch (const std::exception&) {
      return R"(expected {"options": ["word", ...]})";
    }
    if (!started_) {
      started_ = true;
      next_due_ = Clock::now() + kUpdateEvery;
      tick();
    }
    return {};
  }

  // Binary message: 16 kHz mono sound, 16-bit signed little-endian samples, any length.
  std::string add_audio() {
    auto bytes = beast::buffers_to_string(buf_.data());
    if (bytes.size() % 2) return "audio must be 16-bit samples (even byte count)";
    for (size_t i = 0; i < bytes.size(); i += 2) {
      int16_t s = int16_t(uint8_t(bytes[i]) | (uint8_t(bytes[i + 1]) << 8));
      ring_[head_] = s / 32768.f;
      head_ = (head_ + 1) % kWindowSamples;
    }
    return {};
  }

  void tick() {
    timer_.expires_at(next_due_);
    timer_.async_wait([self = shared_from_this()](beast::error_code ec) {
      if (!ec && !self->closed_) self->update();
    });
  }

  void update() {
    auto due = next_due_;
    std::vector<float> window(kWindowSamples);  // oldest first; zeros until 1.5 s has arrived
    std::copy(ring_.begin() + head_, ring_.end(), window.begin());
    std::copy(ring_.begin(), ring_.begin() + head_, window.begin() + (kWindowSamples - head_));

    auto t0 = Clock::now();
    auto result = scorer_.score({Job{window.data(), options_.get()}});  // group of one
    auto t1 = Clock::now();
    stats_.add_update(std::chrono::duration<double, std::milli>(t1 - due).count(),
                      std::chrono::duration<double, std::milli>(t1 - t0).count());

    json::object conf;
    for (const auto& [name, p] : result[0]) conf[name] = p;
    json::object msg{{"confidences", conf}};
    send(json::serialize(msg));

    // If we fell behind, skip missed updates instead of piling them up.
    next_due_ = std::max(next_due_ + kUpdateEvery, Clock::now());
    tick();
  }

  // Only one write at a time. A newer result replaces one still waiting: old confidences are stale.
  void send(std::string s) {
    if (writing_) {
      pending_ = std::move(s);
      return;
    }
    writing_ = true;
    out_ = std::move(s);
    ws_.text(true);
    ws_.async_write(net::buffer(out_), beast::bind_front_handler(&StreamSession::on_write, shared_from_this()));
  }

  void on_write(beast::error_code ec, std::size_t) {
    writing_ = false;
    if (ec) return;
    if (pending_) {
      auto s = std::move(*pending_);
      pending_.reset();
      return send(std::move(s));
    }
    if (close_after_write_)
      ws_.async_close(close_reason_,
                      [self = shared_from_this()](beast::error_code) {});
  }

  websocket::stream<beast::tcp_stream> ws_;
  net::steady_timer timer_;
  beast::flat_buffer buf_;
  std::vector<float> ring_;
  size_t head_ = 0;
  std::shared_ptr<const PreparedOptions> options_;
  Clock::time_point next_due_;
  bool started_ = false, counted_ = false, closed_ = false, writing_ = false, close_after_write_ = false;
  std::string out_;
  std::optional<std::string> pending_;
  websocket::close_reason close_reason_{websocket::close_code::try_again_later, "busy"};
  // Up to 2x real time, 3 s burst (network jitter can bunch chunks up).
  Bucket audio_samples_{2.0 * kSampleRate, 3.0 * kSampleRate};
  // Each change runs the word encoder: 2 a second, 5 in a burst.
  Bucket option_sets_{2.0, 5.0};
  Scorer& scorer_;
  Stats& stats_;
};

// ---------- first request: WebSocket upgrade or GET /stats ----------
class HttpSession : public std::enable_shared_from_this<HttpSession> {
 public:
  HttpSession(tcp::socket s, Scorer& scorer, Stats& stats) : stream_(std::move(s)), scorer_(scorer), stats_(stats) {}

  void run() {
    stream_.expires_after(std::chrono::seconds(30));
    http::async_read(stream_, buf_, req_, beast::bind_front_handler(&HttpSession::on_read, shared_from_this()));
  }

 private:
  void on_read(beast::error_code ec, std::size_t) {
    if (ec) return;
    if (websocket::is_upgrade(req_)) {
      std::make_shared<StreamSession>(stream_.release_socket(), scorer_, stats_)->run(std::move(req_));
      return;
    }
    res_.version(req_.version());
    res_.keep_alive(false);
    if (req_.method() == http::verb::get && req_.target() == "/stats") {
      res_.result(http::status::ok);
      res_.set(http::field::content_type, "application/json");
      res_.body() = json::serialize(stats_.snapshot()) + "\n";
    } else if (auto page = web_file(req_.target()); req_.method() == http::verb::get && page) {
      res_.result(http::status::ok);
      res_.set(http::field::content_type, page->second);
      res_.body() = page->first;
    } else {
      res_.result(http::status::not_found);
      res_.body() = "not found\n";
    }
    res_.prepare_payload();
    http::async_write(stream_, res_, [self = shared_from_this()](beast::error_code, std::size_t) {
      self->stream_.socket().shutdown(tcp::socket::shutdown_send);
    });
  }

  // The test page: only these two files, read from web/ on each request. -> {body, content type}.
  static std::optional<std::pair<std::string, std::string>> web_file(beast::string_view target) {
    std::string name, type;
    if (target == "/") name = "index.html", type = "text/html; charset=utf-8";
    else if (target == "/worklet.js") name = "worklet.js", type = "text/javascript";
    else return std::nullopt;
    std::ifstream f(std::string(AUDIO_DECIDER_WEB) + "/" + name, std::ios::binary);
    if (!f) return std::nullopt;
    std::ostringstream body;
    body << f.rdbuf();
    return std::make_pair(body.str(), type);
  }

  beast::tcp_stream stream_;
  beast::flat_buffer buf_;
  http::request<http::string_body> req_;
  http::response<http::string_body> res_;
  Scorer& scorer_;
  Stats& stats_;
};

void accept_loop(tcp::acceptor& acc, net::io_context& ioc, Scorer& scorer, Stats& stats) {
  acc.async_accept(net::make_strand(ioc), [&](beast::error_code ec, tcp::socket s) {
    if (!ec) std::make_shared<HttpSession>(std::move(s), scorer, stats)->run();
    accept_loop(acc, ioc, scorer, stats);
  });
}

int main(int argc, char** argv) {
  int port = 8765, max_streams = -1;
  std::string host = "127.0.0.1";  // a container passes --host 0.0.0.0
  std::string models = AUDIO_DECIDER_MODELS, dict = AUDIO_DECIDER_DICT;
  int threads = std::max(1u, std::thread::hardware_concurrency());
  for (int i = 1; i + 1 < argc; i += 2) {
    std::string a = argv[i];
    if (a == "--host") host = argv[i + 1];
    else if (a == "--port") port = std::atoi(argv[i + 1]);
    else if (a == "--max-streams") max_streams = std::atoi(argv[i + 1]);
    else if (a == "--threads") threads = std::atoi(argv[i + 1]);
    else if (a == "--models") models = argv[i + 1];
    else if (a == "--dict") dict = argv[i + 1];
  }
  if (max_streams < 1 || threads < 1) {
    // The stream limit has no default on purpose: the spec says measure first (#11 question 1).
    std::cerr << "usage: server --max-streams N [--host 127.0.0.1] [--port 8765] [--threads " << threads
              << "] [--models DIR] [--dict cmudict.dict]\n";
    return 2;
  }

  std::unique_ptr<OnnxScorer> owned;  // one, shared by all threads (see onnx_scorer.h)
  try {
    owned = std::make_unique<OnnxScorer>(models, dict);
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
  OnnxScorer& scorer = *owned;
  Stats stats(max_streams);
  net::io_context ioc(threads);
  tcp::acceptor acc(ioc, {net::ip::make_address(host), static_cast<unsigned short>(port)});
  accept_loop(acc, ioc, scorer, stats);

  net::signal_set signals(ioc, SIGINT, SIGTERM);
  signals.async_wait([&](beast::error_code, int) { ioc.stop(); });

  std::cerr << "page: http://" << host << ":" << port << "/\n";
  std::cerr << "listening on " << host << ":" << port << " max_streams=" << max_streams << " threads=" << threads
            << " scorer=onnx models=" << models << "\n";
  std::vector<std::thread> pool;
  for (int i = 1; i < threads; ++i) pool.emplace_back([&] { ioc.run(); });
  ioc.run();
  for (auto& t : pool) t.join();
}
