// Host-side helpers shared by the CUDA tests and the benchmark mains: device buffers, a seeded
// generator, fp16 conversion, fp64 answer keys (docs/SPEC.md sections 1-5) and a comparison
// that prints one line per failing check instead of one per element.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "check.h"

// Device memory that frees itself.
template <typename T>
class DevBuf {
 public:
  explicit DevBuf(size_t count) : count_(count) {
    CK_TEST_CUDA(cudaMalloc(reinterpret_cast<void**>(&ptr_), std::max<size_t>(count, 1) * sizeof(T)));
  }
  ~DevBuf() { cudaFree(ptr_); }
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;
  T* get() const { return ptr_; }
  size_t count() const { return count_; }
  void upload(const std::vector<T>& host) {
    CK_TEST_CUDA(cudaMemcpy(ptr_, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice));
  }
  std::vector<T> download() const {
    std::vector<T> host(count_);
    CK_TEST_CUDA(cudaMemcpy(host.data(), ptr_, count_ * sizeof(T), cudaMemcpyDeviceToHost));
    return host;
  }

 private:
  T* ptr_ = nullptr;
  size_t count_;
};

// Seeded generator. Test Tn.m uses seed 1000*n + m (docs/TESTING.md).
class Rng {
 public:
  explicit Rng(uint64_t seed) : gen_(seed) {}
  double uniform(double lo, double hi) { return std::uniform_real_distribution<double>(lo, hi)(gen_); }
  double normal(double mean = 0.0, double sd = 1.0) {
    return std::normal_distribution<double>(mean, sd)(gen_);
  }
  uint64_t below(uint64_t n) { return gen_() % n; }

 private:
  std::mt19937_64 gen_;
};

inline float h2f(__half h) { return __half2float(h); }
inline __half f2h(float f) { return __float2half_rn(f); }

inline std::vector<double> to_double(const std::vector<float>& v) {
  return std::vector<double>(v.begin(), v.end());
}
inline std::vector<double> to_double(const std::vector<__half>& v) {
  std::vector<double> out(v.size());
  for (size_t i = 0; i < v.size(); ++i) out[i] = h2f(v[i]);
  return out;
}

// Checks |got - ref| <= atol + rtol * |ref| for every element (NaN or inf in `got` fails).
// One failure line per call: how many elements are bad, the first one, the largest error.
inline void check_close(const char* what, const std::vector<double>& got,
                        const std::vector<double>& ref, double atol, double rtol) {
  size_t bad = 0, first = 0;
  double worst = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    const double err = std::fabs(got[i] - ref[i]);
    if (!(err <= atol + rtol * std::fabs(ref[i]))) {
      if (bad++ == 0) first = i;
      worst = std::max(worst, std::isnan(err) ? INFINITY : err);
    }
  }
  CK_EXPECT(bad == 0, "%s: %zu of %zu elements out of tolerance (atol %g, rtol %g); first at %zu: "
            "got %.9g, expected %.9g; largest error %g",
            what, bad, ref.size(), atol, rtol, first, bad ? got[first] : 0.0,
            bad ? ref[first] : 0.0, worst);
}

// --- Answer keys (fp64, from the same inputs the kernel received) ---------------------------

// SPEC 2: softmax of every row.
inline std::vector<double> softmax_ref(const std::vector<double>& x, int rows, int cols) {
  std::vector<double> y(x.size());
  for (int r = 0; r < rows; ++r) {
    const double* xr = &x[static_cast<size_t>(r) * cols];
    double* yr = &y[static_cast<size_t>(r) * cols];
    double m = -INFINITY;
    for (int c = 0; c < cols; ++c) m = std::max(m, xr[c]);
    double sum = 0.0;
    for (int c = 0; c < cols; ++c) sum += std::exp(xr[c] - m);
    for (int c = 0; c < cols; ++c) yr[c] = std::exp(xr[c] - m) / sum;
  }
  return y;
}

// SPEC 3: LayerNorm of every row, two passes.
inline std::vector<double> layernorm_ref(const std::vector<double>& x, const std::vector<double>& gamma,
                                         const std::vector<double>& beta, int rows, int cols,
                                         double eps) {
  std::vector<double> y(x.size());
  for (int r = 0; r < rows; ++r) {
    const double* xr = &x[static_cast<size_t>(r) * cols];
    double mean = 0.0;
    for (int c = 0; c < cols; ++c) mean += xr[c];
    mean /= cols;
    double var = 0.0;
    for (int c = 0; c < cols; ++c) var += (xr[c] - mean) * (xr[c] - mean);
    var /= cols;
    const double inv = 1.0 / std::sqrt(var + eps);
    for (int c = 0; c < cols; ++c)
      y[static_cast<size_t>(r) * cols + c] = (xr[c] - mean) * inv * gamma[c] + beta[c];
  }
  return y;
}

// SPEC 5: one output row (query i of head bh) of softmax(scale * Q K^T + mask) V, in fp64.
inline void attention_row_ref(const std::vector<__half>& q, const std::vector<__half>& k,
                              const std::vector<__half>& v, int bh, int i, int S, bool causal,
                              double* out64) {
  const size_t base = static_cast<size_t>(bh) * S * 64;
  const int j_end = causal ? i + 1 : S;
  std::vector<double> score(j_end);
  double m = -INFINITY;
  for (int j = 0; j < j_end; ++j) {
    double dot = 0.0;
    for (int d = 0; d < 64; ++d)
      dot += static_cast<double>(h2f(q[base + static_cast<size_t>(i) * 64 + d])) *
             h2f(k[base + static_cast<size_t>(j) * 64 + d]);
    score[j] = dot * 0.125;
    m = std::max(m, score[j]);
  }
  double denom = 0.0;
  for (int j = 0; j < j_end; ++j) {
    score[j] = std::exp(score[j] - m);
    denom += score[j];
  }
  for (int d = 0; d < 64; ++d) {
    double acc = 0.0;
    for (int j = 0; j < j_end; ++j) acc += score[j] * h2f(v[base + static_cast<size_t>(j) * 64 + d]);
    out64[d] = acc / denom;
  }
}
