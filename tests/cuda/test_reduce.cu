// Tests of TESTING 1 (T1.1-T1.6), from docs/SPEC.md section 1 and docs/TESTING.md only.
// (T1.7 is the Python test tests/py/test_reduce.py.) Seeds: 1000*n + m for test Tn.m.
#include <cstdint>
#include <vector>

#include "check.h"
#include "ck.h"
#include "ref.h"

namespace {

const int64_t kSizes[] = {0,    1,    2,    31,    32,      33,        255,         256,
                          257,  1000, 1023, 1024,  1025,    65537,     1000003,     (1LL << 24) + 3};

// Runs ck_reduce_sum_f32 on `x` (host data) and returns out[0].
float run_reduce(const std::vector<float>& x, int* status = nullptr) {
  const int64_t n = static_cast<int64_t>(x.size());
  DevBuf<float> dx(x.size()), out(1);
  if (n > 0) dx.upload(x);
  const size_t ws_bytes = ck_reduce_sum_f32_workspace_bytes(n);
  DevBuf<unsigned char> ws(ws_bytes);
  const int st = ck_reduce_sum_f32(dx.get(), n, out.get(), ws.get(), ws_bytes, nullptr);
  if (status != nullptr) *status = st;
  CK_TEST_CUDA(cudaDeviceSynchronize());
  return out.download()[0];
}

// T1.1: all ones. Every partial sum is an integer <= 2^24, so the result is exact.
void test_ones() {
  for (int64_t n : kSizes) {
    if (ck_small_mode() && n > 257) continue;
    const float got = run_reduce(std::vector<float>(static_cast<size_t>(n), 1.0f));
    if (n <= (1LL << 24))
      CK_EXPECT(got == static_cast<float>(n), "ones n=%lld: got %.9g", static_cast<long long>(n), got);
    else
      CK_EXPECT(std::fabs(static_cast<double>(got) - static_cast<double>(n)) <= 4.0,
                "ones n=%lld: got %.9g", static_cast<long long>(n), got);
  }
}

// T1.2: x[i] = i mod 7, sizes <= 2^22: the sum is below 2^24, so every order is exact.
void test_ints() {
  for (int64_t n : kSizes) {
    if (n > (1LL << 22) || (ck_small_mode() && n > 257)) continue;
    std::vector<float> x(static_cast<size_t>(n));
    int64_t ref = 0;
    for (int64_t i = 0; i < n; ++i) {
      x[static_cast<size_t>(i)] = static_cast<float>(i % 7);
      ref += i % 7;
    }
    const float got = run_reduce(x);
    CK_EXPECT(got == static_cast<float>(ref), "ints n=%lld: got %.9g expected %lld",
              static_cast<long long>(n), got, static_cast<long long>(ref));
  }
}

// T1.3: uniform [-1, 1), |out - ref| <= 1e-5 * sum|x| + 1e-30 against the fp64 sum.
void test_uniform() {
  Rng rng(1003);
  for (int64_t n : kSizes) {
    if (ck_small_mode() && n > 257) continue;
    std::vector<float> x(static_cast<size_t>(n));
    double ref = 0.0, abs_sum = 0.0;
    for (auto& v : x) {
      v = static_cast<float>(rng.uniform(-1.0, 1.0));
      ref += v;
      abs_sum += std::fabs(v);
    }
    const float got = run_reduce(x);
    CK_EXPECT(std::fabs(got - ref) <= 1e-5 * abs_sum + 1e-30,
              "uniform n=%lld: got %.9g expected %.9g (sum|x| = %g)", static_cast<long long>(n),
              got, ref, abs_sum);
  }
}

// T1.4: n = 0 writes 0.0f (the output is first filled with another value).
void test_empty() {
  DevBuf<float> out(1);
  out.upload({123.0f});
  const int st = ck_reduce_sum_f32(nullptr, 0, out.get(), nullptr, 0, nullptr);
  CK_TEST_CUDA(cudaDeviceSynchronize());
  CK_EXPECT(st == CK_OK, "n=0 returned %d", st);
  CK_EXPECT(out.download()[0] == 0.0f, "n=0 wrote %g", out.download()[0]);
}

// T1.5: five calls on the same input give the same bits.
void test_determinism() {
  Rng rng(1005);
  std::vector<float> x(1000003);
  for (auto& v : x) v = static_cast<float>(rng.uniform(-1.0, 1.0));
  const float first = run_reduce(x);
  for (int call = 1; call < 5; ++call) {
    const float again = run_reduce(x);
    CK_EXPECT(std::memcmp(&first, &again, sizeof(float)) == 0,
              "call %d: %.9g differs from %.9g", call, again, first);
  }
}

// T1.6: null pointers and n < 0 are rejected and nothing is written.
void test_bad_arguments() {
  const float sentinel = 777.0f;
  DevBuf<float> x(16), out(1);
  DevBuf<unsigned char> ws(ck_reduce_sum_f32_workspace_bytes(16));
  const size_t ws_bytes = ck_reduce_sum_f32_workspace_bytes(16);
  out.upload({sentinel});
  struct Case {
    const char* name;
    const float* x;
    int64_t n;
    float* out;
    void* ws;
    size_t ws_bytes;
  } cases[] = {
      {"null x", nullptr, 16, out.get(), ws.get(), ws_bytes},
      {"null out", x.get(), 16, nullptr, ws.get(), ws_bytes},
      {"n < 0", x.get(), -1, out.get(), ws.get(), ws_bytes},
      {"null workspace", x.get(), 16, out.get(), nullptr, ws_bytes},
      {"workspace too small", x.get(), 16, out.get(), ws.get(), ws_bytes - 1},
  };
  for (const Case& c : cases) {
    const int st = ck_reduce_sum_f32(c.x, c.n, c.out, c.ws, c.ws_bytes, nullptr);
    CK_TEST_CUDA(cudaDeviceSynchronize());
    CK_EXPECT(st == CK_ERR_INVALID, "%s: returned %d", c.name, st);
    CK_EXPECT(out.download()[0] == sentinel, "%s: wrote to out", c.name);
  }
}

}  // namespace

int main() {
  ck_require_gpu();
  test_ones();
  test_ints();
  test_uniform();
  test_empty();
  test_determinism();
  test_bad_arguments();
  return ck_test_result();
}
