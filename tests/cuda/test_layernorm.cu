// Tests of TESTING 3 (T3.1-T3.4, T3.6), from docs/SPEC.md section 3 and docs/TESTING.md only.
// (T3.5 is the Python test tests/py/test_layernorm.py.) Seeds: 1000*n + m for test Tn.m.
#include <vector>

#include "check.h"
#include "ck.h"
#include "ref.h"

namespace {

struct Shape {
  int rows, cols;
};
const Shape kShapes[] = {{1, 1},   {1, 7},       {3, 1000}, {5, 1023},   {128, 768},
                         {64, 4097}, {2, 65536}, {4096, 128}, {333, 333}};
constexpr float kEps = 1e-5f;

enum class Kind { Normal, Offset, Constant };
const char* kind_name(Kind k) {
  return k == Kind::Normal ? "normal" : k == Kind::Offset ? "offset" : "constant";
}

template <typename T>
T make(float v);
template <>
float make<float>(float v) { return v; }
template <>
__half make<__half>(float v) { return f2h(v); }

template <typename T>
void check_case(Kind kind, const Shape& s, Rng& rng) {
  constexpr bool kHalf = sizeof(T) == 2;
  const size_t n = static_cast<size_t>(s.rows) * s.cols;
  std::vector<T> x(n), gamma(s.cols), beta(s.cols);
  const double offset = kind == Kind::Offset ? (kHalf ? 100.0 : 1000.0) : 0.0;
  for (auto& v : x)
    v = make<T>(kind == Kind::Constant ? 0.5f : static_cast<float>(offset + rng.normal()));
  for (auto& v : gamma) v = make<T>(static_cast<float>(rng.normal(1.0, 0.1)));
  for (auto& v : beta) v = make<T>(static_cast<float>(rng.normal(0.0, 0.1)));

  const std::vector<double> xd = to_double(x), gd = to_double(gamma), bd = to_double(beta);
  const std::vector<double> ref = layernorm_ref(xd, gd, bd, s.rows, s.cols, kEps);

  DevBuf<T> dx(n), dg(s.cols), db(s.cols), dy(n);
  dx.upload(x);
  dg.upload(gamma);
  db.upload(beta);
  int st;
  if constexpr (kHalf)
    st = ck_layernorm_f16(dx.get(), dg.get(), db.get(), dy.get(), s.rows, s.cols, kEps, nullptr);
  else
    st = ck_layernorm_f32(dx.get(), dg.get(), db.get(), dy.get(), s.rows, s.cols, kEps, nullptr);
  CK_TEST_CUDA(cudaDeviceSynchronize());

  char what[96];
  std::snprintf(what, sizeof what, "layernorm %s %s %dx%d", kHalf ? "f16" : "f32", kind_name(kind),
                s.rows, s.cols);
  CK_EXPECT(st == CK_OK, "%s: returned %d", what, st);
  const std::vector<double> got = to_double(dy.download());

  if (kind == Kind::Constant) {
    // sigma^2 = 0, mean = 0.5 exactly, so y == beta exactly (SPEC 3).
    size_t bad = 0;
    for (size_t i = 0; i < n; ++i) bad += got[i] != bd[i % s.cols];
    CK_EXPECT(bad == 0, "%s: %zu elements differ from beta", what, bad);
  } else if (kHalf) {
    check_close(what, got, ref, 2e-3, 2e-3);
  } else if (kind == Kind::Normal) {
    check_close(what, got, ref, 1e-4, 1e-4);
  } else {
    check_close(what, got, ref, 5e-3, 1e-3);
  }
}

template <typename T>
void test_family() {
  constexpr bool kHalf = sizeof(T) == 2;
  Rng rng(kHalf ? 3004 : 3001);  // T3.4 (fp16), T3.1-T3.3 (fp32)
  for (const Shape& s : kShapes) {
    if (ck_small_mode() && (s.rows > 257 || s.cols > 257)) continue;
    check_case<T>(Kind::Normal, s, rng);
    if (kHalf || s.cols >= 2) check_case<T>(Kind::Offset, s, rng);
  }
  // T3.3: constant rows on 1x7 and 64x4097.
  check_case<T>(Kind::Constant, {1, 7}, rng);
  if (!ck_small_mode()) check_case<T>(Kind::Constant, {64, 4097}, rng);
}

// T3.6: bad arguments.
void test_bad_arguments() {
  DevBuf<float> x(16), g(4), b(4), y(16);
  const int st[] = {
      ck_layernorm_f32(x.get(), g.get(), b.get(), y.get(), 4, 4, 0.0f, nullptr),
      ck_layernorm_f32(x.get(), g.get(), b.get(), y.get(), 4, 4, -1e-5f, nullptr),
      ck_layernorm_f32(x.get(), g.get(), b.get(), y.get(), 4, 0, kEps, nullptr),
      ck_layernorm_f32(x.get(), g.get(), b.get(), y.get(), 0, 4, kEps, nullptr),
      ck_layernorm_f32(x.get(), g.get(), b.get(), y.get(), 1, 65537, kEps, nullptr),
      ck_layernorm_f32(nullptr, g.get(), b.get(), y.get(), 4, 4, kEps, nullptr),
      ck_layernorm_f32(x.get(), nullptr, b.get(), y.get(), 4, 4, kEps, nullptr),
      ck_layernorm_f16(x.get(), g.get(), b.get(), y.get(), 4, 4, 0.0f, nullptr),
      ck_layernorm_f16(x.get(), g.get(), b.get(), y.get(), 4, 0, kEps, nullptr),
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
