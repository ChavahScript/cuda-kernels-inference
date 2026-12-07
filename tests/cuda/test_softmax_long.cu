// Tests of TESTING 12 (T12.1-T12.7, T12.9): the long-row softmax of docs/SPEC.md section 14, from
// SPEC and TESTING only. (T12.8 is the Python test tests/py/test_softmax_long.py.)
// Seeds: 1000*n + m for test Tn.m. The output is filled with NaN bytes before every call, so an
// element the kernel does not write fails the comparison.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

#include "check.h"
#include "ck.h"
#include "ref.h"

namespace {

constexpr int kChunk = 4096;  // SPEC 14: columns per block

struct Shape {
  int rows, cols;
};
// SPEC 14 test shapes.
const std::vector<Shape> kShapes = {{1, 1},      {1, 7},       {3, 1000},   {2, 4095},  {2, 4096},
                                    {2, 4097},   {3, 12289},   {4096, 128}, {2, 32768}, {1, 65537},
                                    {5, 100003}, {7, 1048577}, {1, 4194305}};
// TESTING 6, small mode (sanitizers): a row still spans several chunks, and 7x1048577 several
// row groups.
const std::vector<Shape> kSmallShapes = {{1, 1},    {1, 7},     {3, 1000},
                                         {2, 4097}, {3, 12289}, {7, 1048577}};

const std::vector<Shape>& test_shapes() { return ck_small_mode() ? kSmallShapes : kShapes; }

enum class Kind { Normal, Large, Offset, Masked };
const char* kind_name(Kind k) {
  switch (k) {
    case Kind::Normal: return "normal";
    case Kind::Large: return "large";
    case Kind::Offset: return "offset";
    case Kind::Masked: return "masked";
  }
  return "?";
}

// Inputs of SPEC 14 as fp32 values (for fp16 the caller rounds them once, to the values the
// kernel and the key both see).
std::vector<float> make_input(Kind kind, bool fp16, int rows, int cols, Rng& rng) {
  std::vector<float> x(static_cast<size_t>(rows) * cols);
  for (auto& v : x) v = static_cast<float>(rng.normal());
  const int chunks = (cols + kChunk - 1) / kChunk;
  for (int r = 0; r < rows; ++r) {
    float* xr = &x[static_cast<size_t>(r) * cols];
    if (kind == Kind::Large) {
      if (fp16) {  // N(0,1) * 8e3, clipped to +-6e4
        for (int c = 0; c < cols; ++c) xr[c] = std::min(6e4f, std::max(-6e4f, xr[c] * 8e3f));
      } else {  // N(0,1) + 1e4 on one random column
        xr[rng.below(cols)] += 1e4f;
      }
    } else if (kind == Kind::Offset) {  // the whole row far above 0 (even rows) or below (odd)
      const float shift = (r % 2 == 0 ? 1.0f : -1.0f) * (fp16 ? 3e4f : 1e4f);
      const float scale = fp16 ? 1e3f : 1.0f;
      for (int c = 0; c < cols; ++c) xr[c] = xr[c] * scale + shift;
    } else if (kind == Kind::Masked) {
      for (int c = 0; c < cols; ++c)
        if (rng.below(2) == 0) xr[c] = -INFINITY;
      if (chunks >= 3) {  // whole chunks of -inf: the first and the last
        for (int c = 0; c < kChunk; ++c) xr[c] = -INFINITY;
        for (int c = (chunks - 1) * kChunk; c < cols; ++c) xr[c] = -INFINITY;
      }
      int finite = 0;
      for (int c = 0; c < cols; ++c) finite += std::isinf(xr[c]) ? 0 : 1;
      if (finite == 0) {  // never a whole row: one finite entry outside the masked chunks
        const int c = chunks >= 3 ? kChunk + static_cast<int>(rng.below((chunks - 2) * kChunk))
                                  : static_cast<int>(rng.below(cols));
        xr[c] = static_cast<float>(rng.normal());
      }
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

template <typename T>
int call(const T* x, T* y, int rows, int cols, void* ws, size_t ws_bytes) {
  if constexpr (sizeof(T) == 2) return ck_softmax_long_f16(x, y, rows, cols, ws, ws_bytes, nullptr);
  else return ck_softmax_long_f32(x, y, rows, cols, ws, ws_bytes, nullptr);
}

// One call on x (rows x cols) with the workspace size the API asks for; returns y.
template <typename T>
std::vector<T> run(const std::vector<T>& x, int rows, int cols, int* status) {
  DevBuf<T> dx(x.size()), dy(x.size());
  dx.upload(x);
  CK_TEST_CUDA(cudaMemset(dy.get(), 0xFF, x.size() * sizeof(T)));  // NaN in fp32 and fp16
  const size_t ws_bytes = ck_softmax_long_workspace_bytes(rows, cols);
  DevBuf<unsigned char> ws(ws_bytes);
  *status = call<T>(dx.get(), dy.get(), rows, cols, ws.get(), ws_bytes);
  CK_TEST_CUDA(cudaDeviceSynchronize());
  return dy.download();
}

// T12.1-T12.4: one (shape, input) case against the fp64 key, with row sums and masked entries.
template <typename T>
void check_case(Kind kind, const Shape& s, Rng& rng) {
  constexpr bool kHalf = sizeof(T) == 2;
  const std::vector<T> x = convert<T>(make_input(kind, kHalf, s.rows, s.cols, rng));
  const std::vector<double> xd = to_double(x);  // the key sees exactly what the kernel sees
  const std::vector<double> ref = softmax_ref(xd, s.rows, s.cols);
  int st = 0;
  const std::vector<double> got = to_double(run<T>(x, s.rows, s.cols, &st));
  char what[96];
  std::snprintf(what, sizeof what, "softmax_long %s %s %dx%d", kHalf ? "f16" : "f32",
                kind_name(kind), s.rows, s.cols);
  CK_EXPECT(st == CK_OK, "%s: returned %d", what, st);

  // SPEC 14 tolerances: fp32 atol 1e-30, rtol 1e-5; fp16 atol 2^-24, rtol 2e-3.
  check_close(what, got, ref, kHalf ? std::ldexp(1.0, -24) : 1e-30, kHalf ? 2e-3 : 1e-5);

  // Row sums: fp32 within 1e-5 of 1; fp16 within 2^-11 + cols * 2^-25 + 1e-5.
  const double sum_tol =
      kHalf ? std::ldexp(1.0, -11) + s.cols * std::ldexp(1.0, -25) + 1e-5 : 1e-5;
  int bad_rows = 0, first_row = 0;
  double first_sum = 0.0;
  size_t bad_masked = 0, first_masked = 0;
  for (int r = 0; r < s.rows; ++r) {
    double sum = 0.0;
    for (int c = 0; c < s.cols; ++c) {
      const size_t i = static_cast<size_t>(r) * s.cols + c;
      sum += got[i];
      if (kind == Kind::Masked && std::isinf(xd[i]) && got[i] != 0.0 && bad_masked++ == 0)
        first_masked = i;
    }
    if (!(std::fabs(sum - 1.0) <= sum_tol) && bad_rows++ == 0) {
      first_row = r;
      first_sum = sum;
    }
  }
  CK_EXPECT(bad_rows == 0, "%s: %d of %d rows do not sum to 1 within %g; first: row %d, %.9g",
            what, bad_rows, s.rows, sum_tol, first_row, first_sum);
  CK_EXPECT(bad_masked == 0, "%s: %zu masked entries are not 0; first at %zu: %g", what,
            bad_masked, first_masked, bad_masked ? got[first_masked] : 0.0);
}

template <typename T>
void test_family() {
  Rng rng(sizeof(T) == 2 ? 12004 : 12001);  // T12.4 (fp16) and T12.1-T12.3 (fp32)
  for (const Shape& s : test_shapes()) {
    check_case<T>(Kind::Normal, s, rng);
    check_case<T>(Kind::Large, s, rng);
    check_case<T>(Kind::Offset, s, rng);
    if (s.cols >= 2) check_case<T>(Kind::Masked, s, rng);
  }
}

double value_of(float v) { return v; }
double value_of(__half v) { return h2f(v); }

template <typename T>
T from_float(float v);
template <>
float from_float<float>(float v) { return v; }
template <>
__half from_float<__half>(float v) { return f2h(v); }

// T12.5: every entry 0.5 and cols = 2^k: every output exactly 2^-k (SPEC 14, `constant`).
template <typename T>
void check_constant(int rows, int log2_cols) {
  const int cols = 1 << log2_cols;
  const std::vector<T> x(static_cast<size_t>(rows) * cols, from_float<T>(0.5f));
  int st = 0;
  const std::vector<T> y = run<T>(x, rows, cols, &st);
  const double expected = std::ldexp(1.0, -log2_cols);
  size_t bad = 0, first = 0;
  for (size_t i = 0; i < y.size(); ++i)
    if (value_of(y[i]) != expected && bad++ == 0) first = i;
  CK_EXPECT(st == CK_OK && bad == 0,
            "softmax_long %s constant %dx%d: returned %d; %zu of %zu outputs are not exactly "
            "2^-%d; first at %zu: %.9g",
            sizeof(T) == 2 ? "f16" : "f32", rows, cols, st, bad, y.size(), log2_cols, first,
            bad ? value_of(y[first]) : 0.0);
}

// T12.6: three calls on the same input give the same bits.
void check_determinism() {
  Rng rng(12006);
  const Shape s{7, 1048577};
  std::vector<float> x(static_cast<size_t>(s.rows) * s.cols);
  for (auto& v : x) v = static_cast<float>(rng.normal());
  DevBuf<float> dx(x.size()), dy(x.size());
  dx.upload(x);
  const size_t ws_bytes = ck_softmax_long_workspace_bytes(s.rows, s.cols);
  DevBuf<unsigned char> ws(ws_bytes);
  std::vector<float> first;
  for (int i = 0; i < 3; ++i) {
    CK_TEST_CUDA(cudaMemset(dy.get(), 0xFF, x.size() * sizeof(float)));
    const int st = ck_softmax_long_f32(dx.get(), dy.get(), s.rows, s.cols, ws.get(), ws_bytes,
                                       nullptr);
    CK_TEST_CUDA(cudaDeviceSynchronize());
    CK_EXPECT(st == CK_OK, "determinism call %d returned %d", i, st);
    const std::vector<float> y = dy.download();
    if (i == 0) first = y;
    else
      CK_EXPECT(std::memcmp(first.data(), y.data(), y.size() * sizeof(float)) == 0,
                "softmax_long f32 7x1048577: call %d differs from call 0", i);
  }
}

// T12.7: no write outside y. 4 KiB guard bands before and after y keep their 0xFF bytes.
template <typename T>
void check_guards(const Shape& s, Rng& rng) {
  const size_t n = static_cast<size_t>(s.rows) * s.cols;
  const size_t guard = 4096 / sizeof(T);
  const std::vector<T> x = convert<T>(make_input(Kind::Normal, sizeof(T) == 2, s.rows, s.cols, rng));
  DevBuf<T> dx(n), dy(n + 2 * guard);
  dx.upload(x);
  CK_TEST_CUDA(cudaMemset(dy.get(), 0xFF, (n + 2 * guard) * sizeof(T)));
  const size_t ws_bytes = ck_softmax_long_workspace_bytes(s.rows, s.cols);
  DevBuf<unsigned char> ws(ws_bytes);
  const int st = call<T>(dx.get(), dy.get() + guard, s.rows, s.cols, ws.get(), ws_bytes);
  CK_TEST_CUDA(cudaDeviceSynchronize());
  const std::vector<T> all = dy.download();
  const unsigned char* bytes = reinterpret_cast<const unsigned char*>(all.data());
  const size_t guard_bytes = guard * sizeof(T), y_bytes = n * sizeof(T);
  size_t changed = 0;
  for (size_t b = 0; b < guard_bytes; ++b) changed += bytes[b] != 0xFF;
  for (size_t b = guard_bytes + y_bytes; b < 2 * guard_bytes + y_bytes; ++b)
    changed += bytes[b] != 0xFF;
  CK_EXPECT(st == CK_OK && changed == 0,
            "softmax_long %s %dx%d: returned %d; %zu guard bytes changed",
            sizeof(T) == 2 ? "f16" : "f32", s.rows, s.cols, st, changed);
}

// T12.9: bad arguments.
void test_bad_arguments() {
  CK_EXPECT(ck_softmax_long_workspace_bytes(0, 4) == 0, "workspace bytes for rows = 0");
  CK_EXPECT(ck_softmax_long_workspace_bytes(4, (1 << 24) + 1) == 0, "workspace bytes for cols 2^24+1");
  DevBuf<float> a(16), b(16);
  const size_t need = ck_softmax_long_workspace_bytes(4, 4);
  CK_EXPECT(need >= 1, "a 4x4 call needs a workspace, got %zu bytes", need);
  DevBuf<unsigned char> ws(need + 64);
  void* w = ws.get();
  const int st[] = {
      ck_softmax_long_f32(a.get(), b.get(), 0, 4, w, need, nullptr),
      ck_softmax_long_f32(a.get(), b.get(), 4, 0, w, need, nullptr),
      ck_softmax_long_f32(a.get(), b.get(), (1 << 20) + 1, 4, w, need + 64, nullptr),
      ck_softmax_long_f32(a.get(), b.get(), 1, (1 << 24) + 1, w, need + 64, nullptr),
      ck_softmax_long_f32(nullptr, b.get(), 4, 4, w, need, nullptr),
      ck_softmax_long_f32(a.get(), nullptr, 4, 4, w, need, nullptr),
      ck_softmax_long_f32(a.get(), a.get(), 4, 4, w, need, nullptr),
      ck_softmax_long_f32(a.get(), b.get(), 4, 4, nullptr, need, nullptr),
      ck_softmax_long_f32(a.get(), b.get(), 4, 4, w, need - 1, nullptr),
      ck_softmax_long_f16(a.get(), b.get(), 0, 4, w, need, nullptr),
      ck_softmax_long_f16(a.get(), b.get(), 1, (1 << 24) + 1, w, need + 64, nullptr),
      ck_softmax_long_f16(nullptr, b.get(), 4, 4, w, need, nullptr),
      ck_softmax_long_f16(a.get(), a.get(), 4, 4, w, need, nullptr),
      ck_softmax_long_f16(a.get(), b.get(), 4, 4, nullptr, need, nullptr),
      ck_softmax_long_f16(a.get(), b.get(), 4, 4, w, need - 1, nullptr),
  };
  for (size_t i = 0; i < sizeof st / sizeof st[0]; ++i)
    CK_EXPECT(st[i] == CK_ERR_INVALID, "bad-argument case %zu returned %d", i, st[i]);
}

}  // namespace

int main() {
  ck_require_gpu();
  test_family<float>();   // T12.1-T12.3
  test_family<__half>();  // T12.4
  check_constant<float>(2, 12);  // T12.5
  check_constant<__half>(2, 12);
  if (!ck_small_mode()) {
    check_constant<float>(1, 24);
    check_constant<__half>(1, 24);
  }
  check_determinism();  // T12.6
  Rng rng(12007);       // T12.7
  for (const Shape s : {Shape{2, 4097}, Shape{3, 12289}}) {
    check_guards<float>(s, rng);
    check_guards<__half>(s, rng);
  }
  test_bad_arguments();  // T12.9
  return ck_test_result();
}
