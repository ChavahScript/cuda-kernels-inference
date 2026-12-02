// Tests of TESTING 2 (T2.1-T2.4, T2.6), from docs/SPEC.md section 2 and docs/TESTING.md only.
// (T2.5 is the Python test tests/py/test_softmax.py.) Seeds: 1000*n + m for test Tn.m.
#include <vector>

#include "check.h"
#include "ck.h"
#include "ref.h"

namespace {

struct Shape {
  int rows, cols;
};
const Shape kShapes[] = {{1, 1},     {1, 7},       {3, 1000},  {5, 1023},  {128, 1024},
                         {64, 4097}, {1, 32768},   {2, 65536}, {4096, 128}, {333, 333}};

enum class Kind { Normal, Large, Masked };
const char* kind_name(Kind k) {
  return k == Kind::Normal ? "normal" : k == Kind::Large ? "large" : "masked";
}

// Inputs of SPEC 2, generated in the final dtype (fp32 values; for fp16 the caller rounds).
std::vector<float> make_input(Kind kind, bool fp16, int rows, int cols, Rng& rng) {
  std::vector<float> x(static_cast<size_t>(rows) * cols);
  for (auto& v : x) v = static_cast<float>(rng.normal());
  for (int r = 0; r < rows; ++r) {
    float* xr = &x[static_cast<size_t>(r) * cols];
    if (kind == Kind::Large) {
      if (fp16) {  // N(0,1) * 8e3, clipped to +-6e4
        for (int c = 0; c < cols; ++c) xr[c] = std::min(6e4f, std::max(-6e4f, xr[c] * 8e3f));
      } else {  // N(0,1) + 1e4 on one random column
        xr[rng.below(cols)] += 1e4f;
      }
    } else if (kind == Kind::Masked) {
      int finite = 0;
      for (int c = 0; c < cols; ++c) {
        if (rng.below(2) == 0) xr[c] = -INFINITY;
        else ++finite;
      }
      if (finite == 0) xr[rng.below(cols)] = static_cast<float>(rng.normal());  // never a whole row
    }
  }
  return x;
}

template <typename T>
std::vector<T> convert(const std::vector<float>& x);
template <>
std::vector<float> convert<float>(const std::vector<float>& x) { return x; }
template <>
std::vector<__half> convert<__half>(const std::vector<float>& x) {
  std::vector<__half> out(x.size());
  for (size_t i = 0; i < x.size(); ++i) out[i] = f2h(x[i]);
  return out;
}

// One (shape, kind) case for dtype T: compare against the fp64 key and check row sums.
template <typename T>
void check_case(Kind kind, const Shape& s, Rng& rng) {
  constexpr bool kHalf = sizeof(T) == 2;
  const std::vector<float> raw = make_input(kind, kHalf, s.rows, s.cols, rng);
  const std::vector<T> x = convert<T>(raw);
  const std::vector<double> xd = to_double(x);  // the key sees exactly what the kernel sees
  const std::vector<double> ref = softmax_ref(xd, s.rows, s.cols);

  DevBuf<T> dx(x.size()), dy(x.size());
  dx.upload(x);
  int st;
  if constexpr (kHalf) st = ck_softmax_rows_f16(dx.get(), dy.get(), s.rows, s.cols, nullptr);
  else st = ck_softmax_rows_f32(dx.get(), dy.get(), s.rows, s.cols, nullptr);
  CK_TEST_CUDA(cudaDeviceSynchronize());
  char what[96];
  std::snprintf(what, sizeof what, "softmax %s %s %dx%d", kHalf ? "f16" : "f32", kind_name(kind),
                s.rows, s.cols);
  CK_EXPECT(st == CK_OK, "%s: returned %d", what, st);
  const std::vector<double> got = to_double(dy.download());

  check_close(what, got, ref, kHalf ? 1e-4 : 1e-6, kHalf ? 2e-3 : 1e-5);
  const double sum_tol = kHalf ? s.cols * (1.0 / 2048.0) + 1e-3 : 1e-5;
  for (int r = 0; r < s.rows; ++r) {
    double sum = 0.0;
    for (int c = 0; c < s.cols; ++c) {
      const size_t i = static_cast<size_t>(r) * s.cols + c;
      sum += got[i];
      if (kind == Kind::Masked && std::isinf(xd[i]))
        CK_EXPECT(got[i] == 0.0, "%s: masked entry (%d,%d) is %g, not 0", what, r, c, got[i]);
    }
    CK_EXPECT(std::fabs(sum - 1.0) <= sum_tol, "%s: row %d sums to %.9g", what, r, sum);
  }
}

template <typename T>
void test_family() {
  Rng rng(sizeof(T) == 2 ? 2004 : 2001);  // T2.4 (fp16) and T2.1-T2.3 (fp32)
  for (const Shape& s : kShapes) {
    if (ck_small_mode() && (s.rows > 257 || s.cols > 257)) continue;
    check_case<T>(Kind::Normal, s, rng);
    check_case<T>(Kind::Large, s, rng);
    if (s.cols >= 2 || sizeof(T) == 2) check_case<T>(Kind::Masked, s, rng);
  }
}

// T2.6: bad arguments.
void test_bad_arguments() {
  DevBuf<float> a(16), b(16);
  const int st[] = {
      ck_softmax_rows_f32(a.get(), b.get(), 0, 4, nullptr),
      ck_softmax_rows_f32(a.get(), b.get(), 4, 0, nullptr),
      ck_softmax_rows_f32(a.get(), b.get(), 1, 65537, nullptr),
      ck_softmax_rows_f32(a.get(), b.get(), (1 << 20) + 1, 4, nullptr),
      ck_softmax_rows_f32(nullptr, b.get(), 4, 4, nullptr),
      ck_softmax_rows_f32(a.get(), nullptr, 4, 4, nullptr),
      ck_softmax_rows_f32(a.get(), a.get(), 4, 4, nullptr),
      ck_softmax_rows_f16(a.get(), b.get(), 0, 4, nullptr),
      ck_softmax_rows_f16(a.get(), b.get(), 1, 65537, nullptr),
      ck_softmax_rows_f16(nullptr, b.get(), 4, 4, nullptr),
  };
  for (size_t i = 0; i < sizeof st / sizeof st[0]; ++i)
    CK_EXPECT(st[i] == CK_ERR_INVALID, "bad-argument case %zu returned %d", i, st[i]);
}

}  // namespace

int main() {
  ck_require_gpu();
  test_family<float>();
  test_family<__half>();
  test_bad_arguments();
  return ck_test_result();
}
