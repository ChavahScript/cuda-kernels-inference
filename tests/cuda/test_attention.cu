// Tests of TESTING 5 (T5.1-T5.4, T5.6), from docs/SPEC.md section 5 and docs/TESTING.md only.
// (T5.5 is the Python test tests/py/test_attention.py; T5.7 is recorded by bench_attention.)
// Seeds: 1000*n + m for test Tn.m. Every check runs for the naive and the fused version.
#include <vector>

#include "check.h"
#include "ck.h"
#include "ref.h"

namespace {

struct Shape {
  int B, H, S;
};
const Shape kShapes[] = {{1, 1, 1},   {1, 1, 2},    {1, 2, 17},   {2, 4, 128},
                         {1, 3, 200}, {1, 1, 257},  {2, 8, 1000}, {1, 2, 2048}};

bool in_small_mode(const Shape& s) { return !ck_small_mode() || s.S <= 257; }

struct Inputs {
  std::vector<__half> q, k, v;
};

// `sd` = 1 for the `normal` class, 3 for `peaked` (SPEC 5).
Inputs make_inputs(const Shape& s, double sd, Rng& rng) {
  const size_t n = static_cast<size_t>(s.B) * s.H * s.S * 64;
  Inputs in{std::vector<__half>(n), std::vector<__half>(n), std::vector<__half>(n)};
  for (auto& x : in.q) x = f2h(static_cast<float>(rng.normal(0.0, sd)));
  for (auto& x : in.k) x = f2h(static_cast<float>(rng.normal(0.0, sd)));
  for (auto& x : in.v) x = f2h(static_cast<float>(rng.normal()));
  return in;
}

// Runs the naive (fused = false) or fused kernel; returns the output and the status.
std::vector<__half> run(const Inputs& in, const Shape& s, bool causal, bool fused, int* status) {
  const size_t n = in.q.size();
  DevBuf<__half> q(n), k(n), v(n), o(n);
  q.upload(in.q);
  k.upload(in.k);
  v.upload(in.v);
  if (fused) {
    *status = ck_attention_fused_f16(q.get(), k.get(), v.get(), o.get(), s.B, s.H, s.S, causal, nullptr);
  } else {
    DevBuf<float> ws(ck_attention_naive_workspace_bytes(s.B, s.H, s.S) / sizeof(float));
    *status = ck_attention_naive_f16(q.get(), k.get(), v.get(), o.get(), s.B, s.H, s.S, causal,
                                     ws.get(), nullptr);
  }
  CK_TEST_CUDA(cudaDeviceSynchronize());
  return o.download();
}

const char* name_of(bool fused) { return fused ? "fused" : "naive"; }

// fp64 host key of the whole output.
std::vector<double> reference(const Inputs& in, const Shape& s, bool causal) {
  std::vector<double> ref(in.q.size());
  for (int bh = 0; bh < s.B * s.H; ++bh)
    for (int i = 0; i < s.S; ++i)
      attention_row_ref(in.q, in.k, in.v, bh, i, s.S, causal,
                        &ref[(static_cast<size_t>(bh) * s.S + i) * 64]);
  return ref;
}

// T5.1 (normal) and T5.2 (peaked): against the fp64 key for B*H*S^2 <= 2^22; atol = rtol = 3e-3.
void test_against_key(double sd, uint64_t seed, const char* cls) {
  Rng rng(seed);
  for (const Shape& s : kShapes) {
    if (!in_small_mode(s) || static_cast<int64_t>(s.B) * s.H * s.S * s.S > (1 << 22)) continue;
    const Inputs in = make_inputs(s, sd, rng);
    for (int causal = 0; causal <= 1; ++causal) {
      const std::vector<double> ref = reference(in, s, causal);
      for (bool fused : {false, true}) {
        int st = 0;
        const auto out = run(in, s, causal, fused, &st);
        char what[96];
        std::snprintf(what, sizeof what, "attention %s %s (%d,%d,%d) causal %d", name_of(fused), cls,
                      s.B, s.H, s.S, causal);
        CK_EXPECT(st == CK_OK, "%s: returned %d", what, st);
        check_close(what, to_double(out), ref, 3e-3, 3e-3);
      }
    }
  }
}

// T5.3: with causal = 1, row 0 of every head equals V[b, h, 0, :] exactly (bitwise fp16).
void test_causal_row0() {
  Rng rng(5003);
  for (const Shape& s : kShapes) {
    if (!in_small_mode(s)) continue;
    const Inputs in = make_inputs(s, 1.0, rng);
    for (bool fused : {false, true}) {
      int st = 0;
      const auto out = run(in, s, true, fused, &st);
      size_t bad = 0;
      for (int bh = 0; bh < s.B * s.H; ++bh)
        for (int d = 0; d < 64; ++d) {
          const size_t i = static_cast<size_t>(bh) * s.S * 64 + d;
          uint16_t a, b;
          std::memcpy(&a, &out[i], 2);
          std::memcpy(&b, &in.v[i], 2);
          bad += a != b;
        }
      CK_EXPECT(st == CK_OK && bad == 0, "causal row 0 %s (%d,%d,%d): status %d, %zu values differ",
                name_of(fused), s.B, s.H, s.S, st, bad);
    }
  }
}

// T5.4: naive and fused agree on the larger shapes (where the host key is too slow).
void test_naive_fused_agree() {
  Rng rng(5004);
  for (const Shape s : {Shape{2, 8, 1000}, Shape{1, 2, 2048}}) {
    if (!in_small_mode(s)) continue;
    const Inputs in = make_inputs(s, 1.0, rng);
    for (int causal = 0; causal <= 1; ++causal) {
      int st1 = 0, st2 = 0;
      const auto naive = run(in, s, causal, false, &st1);
      const auto fused = run(in, s, causal, true, &st2);
      char what[96];
      std::snprintf(what, sizeof what, "naive vs fused (%d,%d,%d) causal %d", s.B, s.H, s.S, causal);
      CK_EXPECT(st1 == CK_OK && st2 == CK_OK, "%s: statuses %d %d", what, st1, st2);
      check_close(what, to_double(fused), to_double(naive), 3e-3, 3e-3);
    }
  }
}

// T5.6: arguments outside the limits. The C API has no head-dimension argument (D is 64, see
// SPEC 5), so the checks are the other limits: S = 0, B or H = 0, B*H > 1024, S > 8192, a
// causal flag other than 0 and 1, null pointers.
void test_bad_arguments() {
  DevBuf<__half> q(64), k(64), v(64), o(64);
  DevBuf<float> ws(64);
  struct Case {
    const char* name;
    int B, H, S, causal;
    bool null_q;
  } cases[] = {
      {"S = 0", 1, 1, 0, 0, false},       {"B = 0", 0, 1, 4, 0, false},
      {"H = 0", 1, 0, 4, 0, false},       {"B*H = 1025", 1025, 1, 4, 0, false},
      {"S = 8193", 1, 1, 8193, 0, false}, {"causal = 2", 1, 1, 4, 2, false},
      {"null q", 1, 1, 4, 0, true},
  };
  for (const Case& c : cases) {
    const void* qp = c.null_q ? nullptr : q.get();
    const int fused = ck_attention_fused_f16(qp, k.get(), v.get(), o.get(), c.B, c.H, c.S, c.causal, nullptr);
    const int naive = ck_attention_naive_f16(qp, k.get(), v.get(), o.get(), c.B, c.H, c.S, c.causal,
                                             ws.get(), nullptr);
    CK_EXPECT(fused == CK_ERR_INVALID, "fused, %s: returned %d", c.name, fused);
    CK_EXPECT(naive == CK_ERR_INVALID, "naive, %s: returned %d", c.name, naive);
  }
  const int no_ws = ck_attention_naive_f16(q.get(), k.get(), v.get(), o.get(), 1, 1, 4, 0, nullptr, nullptr);
  CK_EXPECT(no_ws == CK_ERR_INVALID, "naive without workspace: returned %d", no_ws);
}

}  // namespace

int main() {
  ck_require_gpu();
  test_against_key(1.0, 5001, "normal");
  test_against_key(3.0, 5002, "peaked");
  test_causal_row0();
  test_naive_fused_agree();
  test_bad_arguments();
  return ck_test_result();
}
