// Tests of TESTING 4 (T4.0-T4.4, T4.7), from docs/SPEC.md section 4 and docs/TESTING.md only.
// (T4.5 is a profiling check, T4.6 the Python test tests/py/test_gemm.py.)
// Seeds: 1000*n + m for test Tn.m. Every kernel version 1-4 runs every check.
#include <cublas_v2.h>

#include <vector>

#include "check.h"
#include "ck.h"
#include "gemm_ref.cuh"
#include "ref.h"

namespace {

struct Shape {
  int M, N, K;
};
const Shape kShapes[] = {{1, 1, 1},       {16, 16, 16},     {17, 33, 65},    {64, 64, 8},
                         {127, 129, 255}, {256, 256, 256},  {513, 257, 1023}, {1000, 1000, 1000},
                         {1, 4096, 4096}, {4096, 1, 64},    {2048, 2048, 2048}};
const int kVersions[] = {CK_GEMM_NAIVE, CK_GEMM_SMEM_TILED, CK_GEMM_REG_BLOCKED,
                         CK_GEMM_TENSOR_CORE};
const char* const kVersionNames[] = {"", "v1 naive", "v2 smem_tiled", "v3 reg_blocked",
                                     "v4 tensor_core"};

bool in_small_mode(const Shape& s) {
  return !ck_small_mode() || (s.M <= 257 && s.N <= 257 && s.K <= 257);
}

// Row-major fp64 product, and sum_k |a||b|, of fp16 inputs. B is read transposed for speed.
void gemm_ref(const std::vector<__half>& A, const std::vector<__half>& B, const Shape& s,
              std::vector<double>* ref, std::vector<double>* abs_ref) {
  std::vector<double> a = to_double(A), bt(static_cast<size_t>(s.N) * s.K);
  for (int k = 0; k < s.K; ++k)
    for (int j = 0; j < s.N; ++j) bt[static_cast<size_t>(j) * s.K + k] = h2f(B[static_cast<size_t>(k) * s.N + j]);
  ref->assign(static_cast<size_t>(s.M) * s.N, 0.0);
  if (abs_ref != nullptr) abs_ref->assign(ref->size(), 0.0);
  for (int i = 0; i < s.M; ++i)
    for (int j = 0; j < s.N; ++j) {
      double sum = 0.0, abs_sum = 0.0;
      const double* ai = &a[static_cast<size_t>(i) * s.K];
      const double* bj = &bt[static_cast<size_t>(j) * s.K];
      for (int k = 0; k < s.K; ++k) {
        sum += ai[k] * bj[k];
        abs_sum += std::fabs(ai[k] * bj[k]);
      }
      (*ref)[static_cast<size_t>(i) * s.N + j] = sum;
      if (abs_ref != nullptr) (*abs_ref)[static_cast<size_t>(i) * s.N + j] = abs_sum;
    }
}

std::vector<__half> small_int_matrix(size_t n, Rng& rng) {
  std::vector<__half> m(n);
  for (auto& v : m) v = f2h(static_cast<float>(static_cast<int>(rng.below(5)) - 2));  // {-2..2}
  return m;
}
std::vector<__half> uniform_matrix(size_t n, Rng& rng) {
  std::vector<__half> m(n);
  for (auto& v : m) v = f2h(static_cast<float>(rng.uniform(-1.0, 1.0)));
  return m;
}

// Runs one version and returns C (host), or sets *status.
std::vector<float> run_version(int version, const DevBuf<__half>& dA, const DevBuf<__half>& dB,
                               const Shape& s, int* status) {
  DevBuf<float> dC(static_cast<size_t>(s.M) * s.N);
  *status = ck_gemm_f16f32(version, dA.get(), dB.get(), dC.get(), s.M, s.N, s.K, nullptr);
  CK_TEST_CUDA(cudaDeviceSynchronize());
  return dC.download();
}

// T4.0: the cuBLAS call of SPEC 4 against the fp64 key, so a wrong call cannot become the key.
void test_cublas_key(cublasHandle_t handle) {
  Rng rng(4000);
  for (const Shape s : {Shape{17, 33, 65}, Shape{127, 129, 255}, Shape{256, 256, 256}}) {
    const auto A = uniform_matrix(static_cast<size_t>(s.M) * s.K, rng);
    const auto B = uniform_matrix(static_cast<size_t>(s.K) * s.N, rng);
    std::vector<double> ref, abs_ref;
    gemm_ref(A, B, s, &ref, &abs_ref);
    DevBuf<__half> dA(A.size()), dB(B.size());
    DevBuf<float> dC(ref.size());
    dA.upload(A);
    dB.upload(B);
    cublas_gemm_f16f32(handle, dA.get(), dB.get(), dC.get(), s.M, s.N, s.K);
    CK_TEST_CUDA(cudaDeviceSynchronize());
    const auto got = to_double(dC.download());
    const double gamma = 2.0 * s.K / 4194304.0;
    size_t bad = 0;
    for (size_t i = 0; i < ref.size(); ++i) bad += !(std::fabs(got[i] - ref[i]) <= gamma * abs_ref[i]);
    CK_EXPECT(bad == 0, "cuBLAS key %dx%dx%d: %zu elements outside the bound", s.M, s.N, s.K, bad);
  }
}

// T4.1: small integers, exact equality with the fp64 key, K <= 1024.
void test_small_int() {
  Rng rng(4001);
  for (const Shape& s : kShapes) {
    if (s.K > 1024 || !in_small_mode(s)) continue;
    const auto A = small_int_matrix(static_cast<size_t>(s.M) * s.K, rng);
    const auto B = small_int_matrix(static_cast<size_t>(s.K) * s.N, rng);
    std::vector<double> ref;
    gemm_ref(A, B, s, &ref, nullptr);
    DevBuf<__half> dA(A.size()), dB(B.size());
    dA.upload(A);
    dB.upload(B);
    for (int v : kVersions) {
      int st = 0;
      const auto C = run_version(v, dA, dB, s, &st);
      size_t bad = 0, first = 0;
      for (size_t i = 0; i < ref.size(); ++i)
        if (static_cast<double>(C[i]) != ref[i] && bad++ == 0) first = i;
      CK_EXPECT(st == CK_OK && bad == 0,
                "small_int %s %dx%dx%d: status %d, %zu elements differ (first %zu: got %g, expected %g)",
                kVersionNames[v], s.M, s.N, s.K, st, bad, first, bad ? C[first] : 0.0f,
                bad ? ref[first] : 0.0);
    }
  }
}

// T4.2: uniform against the fp64 key, |C - ref| <= 2*K*2^-22 * sum|a||b|, shapes up to 1000^3.
void test_uniform_fp64() {
  Rng rng(4002);
  for (const Shape& s : kShapes) {
    if (static_cast<double>(s.M) * s.N * s.K > 1e9 || !in_small_mode(s)) continue;
    const auto A = uniform_matrix(static_cast<size_t>(s.M) * s.K, rng);
    const auto B = uniform_matrix(static_cast<size_t>(s.K) * s.N, rng);
    std::vector<double> ref, abs_ref;
    gemm_ref(A, B, s, &ref, &abs_ref);
    DevBuf<__half> dA(A.size()), dB(B.size());
    dA.upload(A);
    dB.upload(B);
    const double gamma = 2.0 * s.K / 4194304.0;
    for (int v : kVersions) {
      int st = 0;
      const auto C = run_version(v, dA, dB, s, &st);
      size_t bad = 0, first = 0;
      for (size_t i = 0; i < ref.size(); ++i)
        if (!(std::fabs(C[i] - ref[i]) <= gamma * abs_ref[i]) && bad++ == 0) first = i;
      CK_EXPECT(st == CK_OK && bad == 0,
                "uniform %s %dx%dx%d: status %d, %zu elements outside the bound (first %zu: got %g, expected %g)",
                kVersionNames[v], s.M, s.N, s.K, st, bad, first, bad ? C[first] : 0.0f,
                bad ? ref[first] : 0.0);
    }
  }
}

// T4.3: uniform against cuBLAS on the larger shapes; the bound is cuBLAS on |A| and |B|.
void test_uniform_cublas(cublasHandle_t handle) {
  Rng rng(4003);
  for (const Shape s : {Shape{2048, 2048, 2048}, Shape{1, 4096, 4096}, Shape{4096, 1, 64}}) {
    if (!in_small_mode(s)) continue;
    const auto A = uniform_matrix(static_cast<size_t>(s.M) * s.K, rng);
    const auto B = uniform_matrix(static_cast<size_t>(s.K) * s.N, rng);
    DevBuf<__half> dA(A.size()), dB(B.size());
    DevBuf<float> ref(static_cast<size_t>(s.M) * s.N);
    dA.upload(A);
    dB.upload(B);
    cublas_gemm_f16f32(handle, dA.get(), dB.get(), ref.get(), s.M, s.N, s.K);
    CK_TEST_CUDA(cudaDeviceSynchronize());
    const GemmBound bound(handle, dA.get(), dB.get(), s.M, s.N, s.K);
    const std::vector<float> ref_host = ref.download();
    double ref_max = 0.0;
    for (float r : ref_host) ref_max = std::max(ref_max, static_cast<double>(std::fabs(r)));
    for (int v : kVersions) {
      DevBuf<float> dC(ref.count());
      const int st = ck_gemm_f16f32(v, dA.get(), dB.get(), dC.get(), s.M, s.N, s.K, nullptr);
      CK_TEST_CUDA(cudaDeviceSynchronize());
      const auto bad = bound.violations(dC.get(), ref.get());
      const auto C = dC.download();
      double max_diff = 0.0;
      for (size_t i = 0; i < C.size(); ++i)
        max_diff = std::max(max_diff, static_cast<double>(std::fabs(C[i] - ref_host[i])));
      std::printf("T4.3 %s %dx%dx%d: max|C - C_cublas| / max|C_cublas| = %.3g\n", kVersionNames[v],
                  s.M, s.N, s.K, max_diff / ref_max);
      CK_EXPECT(st == CK_OK && bad == 0, "uniform vs cuBLAS %s %dx%dx%d: status %d, %llu elements outside the bound",
                kVersionNames[v], s.M, s.N, s.K, st, bad);
    }
  }
}

// T4.4: no writes outside C: 4 KiB guard bands of 0xFF bytes (a NaN pattern) stay untouched.
void test_guards() {
  const Shape s{17, 33, 65};
  Rng rng(4004);
  const auto A = uniform_matrix(static_cast<size_t>(s.M) * s.K, rng);
  const auto B = uniform_matrix(static_cast<size_t>(s.K) * s.N, rng);
  DevBuf<__half> dA(A.size()), dB(B.size());
  dA.upload(A);
  dB.upload(B);
  const size_t guard = 4096 / sizeof(float), body = static_cast<size_t>(s.M) * s.N;
  for (int v : kVersions) {
    DevBuf<float> buf(guard + body + guard);
    CK_TEST_CUDA(cudaMemset(buf.get(), 0xFF, buf.count() * sizeof(float)));
    const int st = ck_gemm_f16f32(v, dA.get(), dB.get(), buf.get() + guard, s.M, s.N, s.K, nullptr);
    CK_TEST_CUDA(cudaDeviceSynchronize());
    const auto all = buf.download();
    size_t touched = 0;
    for (size_t i = 0; i < guard; ++i) {
      uint32_t lo, hi;
      std::memcpy(&lo, &all[i], 4);
      std::memcpy(&hi, &all[guard + body + i], 4);
      touched += (lo != 0xFFFFFFFFu) + (hi != 0xFFFFFFFFu);
    }
    CK_EXPECT(st == CK_OK && touched == 0, "guards %s: status %d, %zu guard words changed",
              kVersionNames[v], st, touched);
  }
}

// T4.7: bad arguments.
void test_bad_arguments() {
  DevBuf<__half> a(64), b(64);
  DevBuf<float> c(64);
  const int st[] = {
      ck_gemm_f16f32(0, a.get(), b.get(), c.get(), 4, 4, 4, nullptr),
      ck_gemm_f16f32(5, a.get(), b.get(), c.get(), 4, 4, 4, nullptr),
      ck_gemm_f16f32(-1, a.get(), b.get(), c.get(), 4, 4, 4, nullptr),
      ck_gemm_f16f32(CK_GEMM_TENSOR_CORE, a.get(), b.get(), c.get(), 0, 4, 4, nullptr),
      ck_gemm_f16f32(CK_GEMM_NAIVE, a.get(), b.get(), c.get(), 4, 0, 4, nullptr),
      ck_gemm_f16f32(CK_GEMM_SMEM_TILED, a.get(), b.get(), c.get(), 4, 4, 0, nullptr),
      ck_gemm_f16f32(CK_GEMM_REG_BLOCKED, a.get(), b.get(), c.get(), 16385, 4, 4, nullptr),
      ck_gemm_f16f32(CK_GEMM_NAIVE, nullptr, b.get(), c.get(), 4, 4, 4, nullptr),
      ck_gemm_f16f32(CK_GEMM_NAIVE, a.get(), nullptr, c.get(), 4, 4, 4, nullptr),
      ck_gemm_f16f32(CK_GEMM_NAIVE, a.get(), b.get(), nullptr, 4, 4, 4, nullptr),
  };
  for (size_t i = 0; i < sizeof st / sizeof st[0]; ++i)
    CK_EXPECT(st[i] == CK_ERR_INVALID, "bad-argument case %zu returned %d", i, st[i]);
}

}  // namespace

int main() {
  ck_require_gpu();
  cublasHandle_t handle;
  CK_CUBLAS_CHECK(cublasCreate(&handle));
  test_cublas_key(handle);
  test_small_int();
  test_uniform_fp64();
  test_uniform_cublas(handle);
  test_guards();
  test_bad_arguments();
  cublasDestroy(handle);
  return ck_test_result();
}
