// Tiny load client: opens N live streams, each plays a WAV file in a loop at
// real-time speed (100 ms chunks), and prints timings. Then prints /stats.
//
//   load_client --wav clip.wav [--streams 10] [--seconds 10] [--port 8765] [--options wifi,billing,phone]
#include <boost/asio.hpp>
#include <boost/beast.hpp>
#include <boost/json.hpp>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <deque>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace net = boost::asio;
namespace beast = boost::beast;
namespace http = beast::http;
namespace websocket = beast::websocket;
namespace json = boost::json;
using tcp = net::ip::tcp;
using Clock = std::chrono::steady_clock;

constexpr int kChunkSamples = 1600;  // 100 ms of 16 kHz sound

// shortcut: reads only 16 kHz mono 16-bit PCM WAV; use miniaudio (spec's pick) if other files are needed.
std::vector<int16_t> read_wav(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  std::string d((std::istreambuf_iterator<char>(f)), {});
  if (d.size() < 12 || d.compare(0, 4, "RIFF") || d.compare(8, 4, "WAVE")) throw std::runtime_error("not a WAV file");
  auto u16 = [&](size_t p) { return uint16_t(uint8_t(d[p]) | uint8_t(d[p + 1]) << 8); };
  auto u32 = [&](size_t p) { return uint32_t(u16(p) | u16(p + 2) << 16); };
  bool fmt_ok = false;
  for (size_t p = 12; p + 8 <= d.size();) {
    std::string id = d.substr(p, 4);
    size_t n = u32(p + 4);
    if (id == "fmt ")
      fmt_ok = u16(p + 8) == 1 && u16(p + 10) == 1 && u32(p + 12) == 16000 && u16(p + 22) == 16;
    if (id == "data") {
      if (!fmt_ok) throw std::runtime_error("need 16 kHz mono 16-bit PCM");
      n = std::min(n, d.size() - p - 8);
      std::vector<int16_t> s(n / 2);
      std::memcpy(s.data(), d.data() + p + 8, s.size() * 2);  // little-endian host (Mac)
      return s;
    }
    p += 8 + n + (n & 1);
  }
  throw std::runtime_error("no data chunk");
}

struct Result {
  bool busy = false, failed = false;
  double connect_ms = -1, busy_ms = -1;  // from start of connect
  std::vector<double> gaps_ms;           // time between confidence messages
  int updates = 0;
  std::string error;
};

class Client : public std::enable_shared_from_this<Client> {
 public:
  Client(net::io_context& ioc, int port, const std::vector<int16_t>& wav, std::string opts, Result& r,
         Clock::time_point stop_at)
      : ws_(net::make_strand(ioc)), timer_(ws_.get_executor()), port_(port), wav_(wav), opts_(std::move(opts)),
        r_(r), stop_at_(stop_at) {}

  void start() {
    t0_ = Clock::now();
    beast::get_lowest_layer(ws_).async_connect(
        tcp::endpoint(net::ip::make_address("127.0.0.1"), port_), [self = shared_from_this()](beast::error_code ec) {
          if (ec) return self->fail(ec);
          self->ws_.async_handshake("127.0.0.1", "/", [self](beast::error_code ec) {
            if (ec) return self->fail(ec);
            self->r_.connect_ms = ms(Clock::now() - self->t0_);
            self->queue(true, self->opts_);
            self->read();
            self->send_chunk();
          });
        });
  }

 private:
  static double ms(Clock::duration d) { return std::chrono::duration<double, std::milli>(d).count(); }
  void fail(beast::error_code ec) {
    r_.failed = true;
    r_.error = ec.message();
  }

  void read() {
    ws_.async_read(buf_, [self = shared_from_this()](beast::error_code ec, std::size_t) {
      if (ec) {
        self->timer_.cancel();
        return;
      }
      auto now = Clock::now();
      auto v = json::parse(beast::buffers_to_string(self->buf_.data()));
      self->buf_.consume(self->buf_.size());
      auto& o = v.as_object();
      if (o.contains("error")) {
        if (o.at("error") == "busy") {
          self->r_.busy = true;
          self->r_.busy_ms = ms(now - self->t0_);
        } else {
          self->r_.error = json::serialize(o);
        }
      } else {
        if (self->r_.updates++) self->r_.gaps_ms.push_back(ms(now - self->last_));
        self->last_ = now;
      }
      self->read();
    });
  }

  void send_chunk() {
    if (r_.busy) return;
    if (Clock::now() >= stop_at_) {
      closing_ = true;
      if (q_.empty()) close();  // else write() closes once the queue drains
      return;
    }
    std::string bytes(kChunkSamples * 2, '\0');
    for (int i = 0; i < kChunkSamples; ++i) {
      int16_t s = wav_[pos_];
      pos_ = (pos_ + 1) % wav_.size();
      std::memcpy(&bytes[i * 2], &s, 2);
    }
    queue(false, std::move(bytes));
    timer_.expires_at(t0_ + std::chrono::milliseconds(100) * ++chunks_);
    timer_.async_wait([self = shared_from_this()](beast::error_code ec) {
      if (!ec) self->send_chunk();
    });
  }

  void queue(bool text, std::string s) {
    q_.push_back({text, std::move(s)});
    if (q_.size() == 1) write();
  }
  void write() {
    ws_.text(q_.front().first);
    ws_.async_write(net::buffer(q_.front().second), [self = shared_from_this()](beast::error_code ec, std::size_t) {
      if (ec) return;
      self->q_.pop_front();
      if (!self->q_.empty()) self->write();
      else if (self->closing_) self->close();
    });
  }
  void close() { ws_.async_close(websocket::close_code::normal, [self = shared_from_this()](beast::error_code) {}); }

  websocket::stream<beast::tcp_stream> ws_;
  net::steady_timer timer_;
  beast::flat_buffer buf_;
  int port_;
  const std::vector<int16_t>& wav_;
  std::string opts_;
  Result& r_;
  Clock::time_point stop_at_, t0_, last_;
  size_t pos_ = 0;
  long chunks_ = 0;
  bool closing_ = false;
  std::deque<std::pair<bool, std::string>> q_;
};

std::string spread(std::vector<double> v) {
  if (v.empty()) return "n/a";
  std::sort(v.begin(), v.end());
  auto at = [&](double q) { return v[std::min(v.size() - 1, size_t(q * v.size()))]; };
  std::ostringstream o;
  o.precision(1);
  o << std::fixed << "p50 " << at(0.5) << "  p95 " << at(0.95) << "  max " << v.back();
  return o.str();
}

std::string get_stats(int port) {
  net::io_context ioc;
  beast::tcp_stream s(ioc);
  s.connect(tcp::endpoint(net::ip::make_address("127.0.0.1"), port));
  http::request<http::empty_body> req{http::verb::get, "/stats", 11};
  req.set(http::field::host, "127.0.0.1");
  http::write(s, req);
  beast::flat_buffer b;
  http::response<http::string_body> res;
  http::read(s, b, res);
  return res.body();
}

int main(int argc, char** argv) {
  int streams = 10, seconds = 10, port = 8765;
  std::string wav_path, options = "wifi,billing,phone";
  for (int i = 1; i + 1 < argc; i += 2) {
    std::string a = argv[i];
    if (a == "--streams") streams = std::atoi(argv[i + 1]);
    else if (a == "--seconds") seconds = std::atoi(argv[i + 1]);
    else if (a == "--port") port = std::atoi(argv[i + 1]);
    else if (a == "--wav") wav_path = argv[i + 1];
    else if (a == "--options") options = argv[i + 1];
  }
  if (wav_path.empty()) {
    std::cerr << "usage: load_client --wav clip.wav [--streams 10] [--seconds 10] [--port 8765] [--options a,b,c]\n";
    return 2;
  }
  auto wav = read_wav(wav_path);
  json::array opts;
  std::stringstream ss(options);
  for (std::string w; std::getline(ss, w, ',');) opts.push_back(json::string(w));
  std::string opts_msg = json::serialize(json::object{{"options", opts}});

  net::io_context ioc;
  std::vector<Result> results(streams);
  auto stop_at = Clock::now() + std::chrono::seconds(seconds);
  for (int i = 0; i < streams; ++i) std::make_shared<Client>(ioc, port, wav, opts_msg, results[i], stop_at)->start();
  // Read /stats just before the streams stop, while they are all still open.
  std::string stats;
  net::steady_timer stats_timer(ioc, stop_at - std::chrono::milliseconds(500));
  stats_timer.async_wait([&](beast::error_code) { stats = get_stats(port); });
  ioc.run();

  int ok = 0, busy = 0, failed = 0;
  std::vector<double> connect, busy_ms, gaps, rates;
  for (auto& r : results) {
    if (r.failed) failed++;
    else if (r.busy) busy++, busy_ms.push_back(r.busy_ms);
    else {
      ok++;
      connect.push_back(r.connect_ms);
      rates.push_back(r.updates / double(seconds));
      gaps.insert(gaps.end(), r.gaps_ms.begin(), r.gaps_ms.end());
    }
    if (!r.error.empty()) std::cerr << "error: " << r.error << "\n";
  }
  std::cout << "streams asked " << streams << "  served " << ok << "  busy " << busy << "  failed " << failed << "\n"
            << "connect ms          " << spread(connect) << "\n"
            << "busy reply ms       " << spread(busy_ms) << "\n"
            << "updates/s per stream " << spread(rates) << "\n"
            << "gap between updates ms " << spread(gaps) << "\n"
            << "server /stats (0.5 s before end): " << stats;
}
