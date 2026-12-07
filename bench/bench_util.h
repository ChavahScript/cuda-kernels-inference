// Shared benchmark helpers: SPEC 6 (method) and SPEC 10 (result files).
// Timing: CUDA events around one call, warm-up, median of N, optional L2 flush.
#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#define CK_CUDA_CHECK(call)                                                            \
  do {                                                                                 \
    cudaError_t err_ = (call);                                                         \
    if (err_ != cudaSuccess) {                                                         \
      std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err_)); \
      std::exit(1);                                                                    \
    }                                                                                  \
  } while (0)

struct TimingStats {
  double median_ms = 0, p10_ms = 0, p25_ms = 0, p75_ms = 0, p90_ms = 0;
  int iters = 0;
};

// Order statistics of the call times (SPEC 6, TESTING T7.5): percentile q is the element at
// index floor(q * (n - 1) + 0.5) of the sorted times. Takes the times in any order.
inline TimingStats stats_of(std::vector<double> ms) {
  TimingStats st;
  if (ms.empty()) return st;
  std::sort(ms.begin(), ms.end());
  const size_t last = ms.size() - 1;
  auto pick = [&](double q) { return ms[static_cast<size_t>(q * static_cast<double>(last) + 0.5)]; };
  st.median_ms = pick(0.5);
  st.p10_ms = pick(0.1);
  st.p25_ms = pick(0.25);
  st.p75_ms = pick(0.75);
  st.p90_ms = pick(0.9);
  st.iters = static_cast<int>(ms.size());
  return st;
}

// Writes 128 MiB on the stream so the L2 cache does not hold the next kernel's input.
class L2Flusher {
 public:
  L2Flusher() { CK_CUDA_CHECK(cudaMalloc(&buf_, kBytes)); }
  ~L2Flusher() { cudaFree(buf_); }
  void flush(cudaStream_t s) { CK_CUDA_CHECK(cudaMemsetAsync(buf_, 0, kBytes, s)); }

 private:
  static constexpr size_t kBytes = size_t(128) << 20;
  void* buf_ = nullptr;
};

// Times `launch()` (which enqueues the kernel on `s`): `warmup` untimed calls, then `iters`
// timed calls, one event pair each. If `flusher` is not null, the L2 is flushed before
// every timed call, outside the event pair.
template <typename Launch>
TimingStats time_kernel(Launch launch, cudaStream_t s, int warmup, int iters,
                        L2Flusher* flusher) {
  for (int i = 0; i < warmup; ++i) launch();
  CK_CUDA_CHECK(cudaStreamSynchronize(s));

  std::vector<cudaEvent_t> start(iters), stop(iters);
  for (int i = 0; i < iters; ++i) {
    CK_CUDA_CHECK(cudaEventCreate(&start[i]));
    CK_CUDA_CHECK(cudaEventCreate(&stop[i]));
  }
  for (int i = 0; i < iters; ++i) {
    if (flusher != nullptr) flusher->flush(s);
    CK_CUDA_CHECK(cudaEventRecord(start[i], s));
    launch();
    CK_CUDA_CHECK(cudaEventRecord(stop[i], s));
  }
  CK_CUDA_CHECK(cudaStreamSynchronize(s));

  std::vector<double> ms(iters);
  for (int i = 0; i < iters; ++i) {
    float t = 0;
    CK_CUDA_CHECK(cudaEventElapsedTime(&t, start[i], stop[i]));
    ms[i] = t;
    cudaEventDestroy(start[i]);
    cudaEventDestroy(stop[i]);
  }
  return stats_of(std::move(ms));
}

// Returns the value after `--out` on the command line, or exits with a usage message.
inline std::string out_path(int argc, char** argv) {
  for (int i = 1; i + 1 < argc; ++i)
    if (std::strcmp(argv[i], "--out") == 0) return argv[i + 1];
  std::fprintf(stderr, "usage: %s --out results/<name>.json\n", argv[0]);
  std::exit(2);
}

inline size_t l2_cache_bytes() {
  int bytes = 0;
  CK_CUDA_CHECK(cudaDeviceGetAttribute(&bytes, cudaDevAttrL2CacheSize, 0));
  return static_cast<size_t>(bytes);
}

// GB/s (1 GB = 1e9 bytes) and TFLOP/s of one call that took `ms` milliseconds.
inline double gbps_of(double bytes, double ms) { return bytes / (ms * 1e-3) / 1e9; }
inline double tflops_of(double flops, double ms) { return flops / (ms * 1e-3) / 1e12; }

// Output of a shell command without the trailing newline ("" if it cannot run).
inline std::string shell_output(const char* command) {
  std::string out;
  FILE* pipe = popen(command, "r");
  if (pipe == nullptr) return out;
  char buf[256];
  while (std::fgets(buf, sizeof buf, pipe) != nullptr) out += buf;
  pclose(pipe);
  while (!out.empty() && (out.back() == '\n' || out.back() == '\r')) out.pop_back();
  return out;
}

inline std::string json_escape(const std::string& s) {
  std::string out;
  for (char c : s) {
    if (c == '"' || c == '\\') out += '\\';
    out += c;
  }
  return out;
}

inline constexpr const char* kClockQuery =
    "nvidia-smi --query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw --format=csv,noheader";

// Time (microseconds since the driver loaded) the clocks were held down by the SW power cap,
// SW thermal, HW thermal and HW power brake, in that order (SPEC 6). Read before and after a
// run: the growth is the time the card was throttled during it.
inline constexpr const char* kClockEventQuery =
    "nvidia-smi --query-gpu=clocks_event_reasons_counters.sw_power_cap,"
    "clocks_event_reasons_counters.sw_thermal_slowdown,"
    "clocks_event_reasons_counters.hw_thermal_slowdown,"
    "clocks_event_reasons_counters.hw_power_brake_slowdown --format=csv,noheader";

// One result row of SPEC 10. Fields that do not apply stay NAN (numbers), -1 (causal) or "".
struct Row {
  std::string kernel, version, dtype, shape;
  int causal = -1;
  TimingStats t;
  bool l2_flushed = false;
  bool checked = false;
  bool output_fits_l2 = false;  // memory-bound rows: the output is smaller than the L2 cache
  double gbps = NAN, pct_copy = NAN, pct_read = NAN, tflops = NAN, pct_cublas = NAN;
};

// Collects rows and writes the JSON file of SPEC 10: a `meta` object (command, git commit
// from CK_GIT, date, GPU, driver, CUDA version, L2 size, clocks and clock-event counters before
// and after) and `rows`. "Before" is read when the object is created, "after" when write() runs.
class ResultFile {
 public:
  ResultFile(int argc, char** argv) : path_(out_path(argc, argv)) {
    for (int i = 0; i < argc; ++i) command_ += (i ? " " : "") + std::string(argv[i]);
    clocks_before_ = shell_output(kClockQuery);
    clock_events_before_ = shell_output(kClockEventQuery);
  }
  void add(const Row& row) { rows_.push_back(row); }
  void add_meta(const std::string& name, double value) { extra_.emplace_back(name, value); }
  const std::string& path() const { return path_; }
  // Directory of the output file with a trailing slash ("" if there is none).
  std::string dir() const {
    const size_t slash = path_.rfind('/');
    return slash == std::string::npos ? "" : path_.substr(0, slash + 1);
  }

  void write() const {
    cudaDeviceProp prop;
    CK_CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    const char* git = std::getenv("CK_GIT");
    char date[32];
    const std::time_t now = std::time(nullptr);
    std::strftime(date, sizeof date, "%Y-%m-%dT%H:%M:%SZ", std::gmtime(&now));
    std::ostringstream o;
    o << "{\n  \"meta\": {\n";
    o << "    \"command\": \"" << json_escape(command_) << "\",\n";
    o << "    \"git\": \"" << (git != nullptr ? git : "unknown") << "\",\n";
    o << "    \"date\": \"" << date << "\",\n";
    o << "    \"gpu\": \"" << prop.name << "\",\n";
    o << "    \"driver\": \""
      << shell_output("nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -n 1")
      << "\",\n";
    o << "    \"cuda\": \"" << __CUDACC_VER_MAJOR__ << "." << __CUDACC_VER_MINOR__ << "."
      << __CUDACC_VER_BUILD__ << "\",\n";
    o << "    \"l2_cache_bytes\": " << prop.l2CacheSize << ",\n";
    o << "    \"clocks_before\": \"" << json_escape(clocks_before_) << "\",\n";
    o << "    \"clocks_after\": \"" << json_escape(shell_output(kClockQuery)) << "\",\n";
    o << "    \"clock_events_before\": \"" << json_escape(clock_events_before_) << "\",\n";
    o << "    \"clock_events_after\": \"" << json_escape(shell_output(kClockEventQuery)) << "\"";
    for (const auto& [name, value] : extra_) {
      char num[64];
      std::snprintf(num, sizeof num, "%.6g", value);
      o << ",\n    \"" << name << "\": " << num;
    }
    o << "\n  },\n  \"rows\": [\n";
    for (size_t i = 0; i < rows_.size(); ++i) o << "    " << row_json(rows_[i]) << (i + 1 < rows_.size() ? ",\n" : "\n");
    o << "  ]\n}\n";
    std::ofstream file(path_);
    file << o.str();
    if (!file) {
      std::fprintf(stderr, "cannot write %s (does the directory exist?)\n", path_.c_str());
      std::exit(1);
    }
    std::printf("wrote %s (%zu rows)\n", path_.c_str(), rows_.size());
  }

 private:
  static std::string row_json(const Row& r) {
    char buf[512];
    std::string s = "{\"kernel\": \"" + r.kernel + "\"";
    if (!r.version.empty()) s += ", \"version\": \"" + r.version + "\"";
    if (!r.dtype.empty()) s += ", \"dtype\": \"" + r.dtype + "\"";
    s += ", \"shape\": \"" + r.shape + "\"";
    if (r.causal >= 0) s += ", \"causal\": " + std::to_string(r.causal);
    std::snprintf(buf, sizeof buf,
                  ", \"median_ms\": %.6f, \"p10_ms\": %.6f, \"p25_ms\": %.6f, \"p75_ms\": %.6f, "
                  "\"p90_ms\": %.6f, \"iters\": %d, \"l2_flushed\": %s, \"checked\": %s",
                  r.t.median_ms, r.t.p10_ms, r.t.p25_ms, r.t.p75_ms, r.t.p90_ms, r.t.iters,
                  r.l2_flushed ? "true" : "false", r.checked ? "true" : "false");
    s += buf;
    if (r.output_fits_l2) s += ", \"output_fits_l2\": true";
    auto num = [&](const char* key, double v, const char* fmt) {
      if (std::isnan(v)) return;
      std::snprintf(buf, sizeof buf, fmt, key, v);
      s += buf;
    };
    num("gbps", r.gbps, ", \"%s\": %.3f");
    num("pct_copy", r.pct_copy, ", \"%s\": %.2f");
    num("pct_read", r.pct_read, ", \"%s\": %.2f");
    num("tflops", r.tflops, ", \"%s\": %.4f");
    num("pct_cublas", r.pct_cublas, ", \"%s\": %.2f");
    return s + "}";
  }

  std::string path_, command_, clocks_before_, clock_events_before_;
  std::vector<Row> rows_;
  std::vector<std::pair<std::string, double>> extra_;
};

// The bandwidth (GB/s at 1 GiB) of `kernel` ("copy_kernel" or "read_kernel") in bandwidth.json
// in `dir`: the 100 % of SPEC 1-3 (SPEC 6: same results directory). Exits with a message if the
// row is not there yet.
inline double bandwidth_gbps(const std::string& dir, const char* kernel) {
  std::ifstream file(dir + "bandwidth.json");
  std::string line;
  while (std::getline(file, line)) {
    if (line.find(std::string("\"") + kernel + "\"") == std::string::npos ||
        line.find("\"1GiB\"") == std::string::npos)
      continue;
    const size_t at = line.find("\"gbps\": ");
    if (at != std::string::npos) return std::atof(line.c_str() + at + 8);
  }
  std::fprintf(stderr, "%sbandwidth.json has no %s 1GiB row: run bench_bandwidth first\n",
               dir.c_str(), kernel);
  std::exit(1);
}
inline double copy_bandwidth_gbps(const std::string& dir) { return bandwidth_gbps(dir, "copy_kernel"); }

// Up to `count` distinct row indices of [0, rows): the first, the last, then spread evenly.
inline std::vector<int> sample_rows(int rows, int count) {
  std::vector<int> picks;
  for (int i = 0; i < count; ++i) {
    const int r = static_cast<int>((static_cast<long long>(rows) - 1) * i / std::max(count - 1, 1));
    if (picks.empty() || picks.back() != r) picks.push_back(r);
  }
  return picks;
}
