// Shared benchmark helpers: SPEC 6 (method) and SPEC 10 (result files).
// Timing: CUDA events around one call, warm-up, median of N, optional L2 flush.
#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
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
  double median_ms = 0, p10_ms = 0, p90_ms = 0;
  int iters = 0;
};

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
  std::sort(ms.begin(), ms.end());
  auto pick = [&](double q) { return ms[static_cast<size_t>(q * (iters - 1) + 0.5)]; };
  TimingStats st;
  st.median_ms = pick(0.5);
  st.p10_ms = pick(0.1);
  st.p90_ms = pick(0.9);
  st.iters = iters;
  return st;
}

// Returns the value after `--out` on the command line, or exits with a usage message.
inline std::string out_path(int argc, char** argv) {
  for (int i = 1; i + 1 < argc; ++i)
    if (std::strcmp(argv[i], "--out") == 0) return argv[i + 1];
  std::fprintf(stderr, "usage: %s --out results/<name>.json\n", argv[0]);
  std::exit(2);
}
