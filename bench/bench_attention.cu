// SPEC 5: attention, naive and fused, B = 4, H = 16, D = 64, S in {512, 1024, 2048, 4096},
// causal in {0, 1}. TFLOP/s with 4*B*H*S^2*D FLOPs (2* for causal), the FlashAttention
// convention. No L2 flush. Also records T5.7 (causal fused time over non-causal fused time).
//   flock /tmp/gpu-timing.lock build/bench/bench_attention --out results/attention.json
#include <cstdio>
#include <vector>

#include "bench_util.h"
#include "ck.h"
#include "ref.h"

namespace {

constexpr int kBatch = 4, kHeads = 16, kD = 64;

// Checks 16 sampled output rows (batch-head and query chosen from a fixed seed, plus the first
// and last query row) against the fp64 key; SPEC 5 tolerance 3e-3 + 3e-3 |ref|.
bool check_output(const std::vector<__half>& out, const std::vector<__half>& q,
                  const std::vector<__half>& k, const std::vector<__half>& v, int bh_count, int S,
                  bool causal, const char* name) {
  const int before = ck_failures();
  Rng rng(1500 + S + causal);
  for (int t = 0; t < 16; ++t) {
    const int bh = static_cast<int>(rng.below(bh_count));
    const int i = t == 0 ? 0 : t == 1 ? S - 1 : static_cast<int>(rng.below(S));
    std::vector<double> ref(kD), got(kD);
    attention_row_ref(q, k, v, bh, i, S, causal, ref.data());
    for (int d = 0; d < kD; ++d) got[d] = h2f(out[(static_cast<size_t>(bh) * S + i) * kD + d]);
    char what[96];
    std::snprintf(what, sizeof what, "attention %s S=%d causal %d (bh %d, row %d)", name, S, causal, bh, i);
    check_close(what, got, ref, 3e-3, 3e-3);
  }
  return ck_failures() == before;
}

struct Inputs {
  std::vector<__half> q, k, v;
};

Inputs make_inputs(int batch, int heads, int S, uint64_t seed) {
  const size_t n = static_cast<size_t>(batch) * heads * S * kD;
  Rng rng(seed);
  Inputs in{std::vector<__half>(n), std::vector<__half>(n), std::vector<__half>(n)};
  for (auto& x : in.q) x = f2h(static_cast<float>(rng.normal()));
  for (auto& x : in.k) x = f2h(static_cast<float>(rng.normal()));
  for (auto& x : in.v) x = f2h(static_cast<float>(rng.normal()));
  return in;
}

double flops_of(int batch, int heads, int S, int causal) {
  return (causal ? 2.0 : 4.0) * batch * heads * static_cast<double>(S) * S * kD;
}

}  // namespace

int main(int argc, char** argv) {
  ResultFile results(argc, argv);
  cudaStream_t s = nullptr;
  int exit_code = 0;
  double fused_ms[2][5] = {};  // [causal][index of S], filled for S = 512 .. 4096

  int s_index = 0;
  for (const int S : {512, 1024, 2048, 4096}) {
    const Inputs in = make_inputs(kBatch, kHeads, S, 1500 + S);
    const int bh = kBatch * kHeads;
    DevBuf<__half> q(in.q.size()), k(in.q.size()), v(in.q.size()), o(in.q.size());
    q.upload(in.q);
    k.upload(in.k);
    v.upload(in.v);
    DevBuf<float> ws(ck_attention_naive_workspace_bytes(kBatch, kHeads, S) / sizeof(float));

    for (int causal = 0; causal <= 1; ++causal) {
      for (const bool fused : {false, true}) {
        auto launch = [&] {
          if (fused)
            ck_attention_fused_f16(q.get(), k.get(), v.get(), o.get(), kBatch, kHeads, S, causal, s);
          else
            ck_attention_naive_f16(q.get(), k.get(), v.get(), o.get(), kBatch, kHeads, S, causal,
                                   ws.get(), s);
        };
        CK_CUDA_CHECK(cudaMemset(o.get(), 0xFF, o.count() * sizeof(__half)));
        launch();
        CK_CUDA_CHECK(cudaDeviceSynchronize());
        const bool ok = check_output(o.download(), in.q, in.k, in.v, bh, S, causal, fused ? "fused" : "naive");

        Row row;
        row.kernel = "attention";
        row.version = fused ? "fused" : "naive";
        row.dtype = "f16";
        row.shape = std::to_string(kBatch) + "x" + std::to_string(kHeads) + "x" + std::to_string(S) +
                    "x" + std::to_string(kD);
        row.causal = causal;
        row.checked = ok;
        const bool slow = !fused && S == 4096;  // SPEC 6: N = 10 for naive at S = 4096
        row.t = time_kernel(launch, s, 10, slow ? 10 : 50, nullptr);
        row.tflops = tflops_of(flops_of(kBatch, kHeads, S, causal), row.t.median_ms);
        if (fused) fused_ms[causal][s_index] = row.t.median_ms;
        std::printf("attention %-5s S=%-4d causal %d: %7.3f TFLOP/s (median %.3f ms, checked %d)\n",
                    row.version.c_str(), S, causal, row.tflops, row.t.median_ms, ok);
        if (!ok) exit_code = 1;
        results.add(row);
      }
    }
    ++s_index;
  }

  // T5.7: do the causal tiles above the diagonal get skipped? Fused causal / non-causal time.
  // At B=4, H=16, S=2048 (index 2) there are 2048 blocks, enough to fill the GPU.
  const double ratio_big = fused_ms[1][2] / fused_ms[0][2];
  // And on the single head (1,1,2048) of TESTING T5.7 (32 blocks, fewer than the SMs).
  double ratio_single = NAN;
  {
    const Inputs in = make_inputs(1, 1, 2048, 1507);
    DevBuf<__half> q(in.q.size()), k(in.q.size()), v(in.q.size()), o(in.q.size());
    q.upload(in.q);
    k.upload(in.k);
    v.upload(in.v);
    double ms[2];
    for (int causal = 0; causal <= 1; ++causal) {
      auto launch = [&] { ck_attention_fused_f16(q.get(), k.get(), v.get(), o.get(), 1, 1, 2048, causal, s); };
      ms[causal] = time_kernel(launch, s, 10, 50, nullptr).median_ms;
    }
    ratio_single = ms[1] / ms[0];
  }
  results.add_meta("t57_fused_causal_over_noncausal_b4h16s2048", ratio_big);
  results.add_meta("t57_fused_causal_over_noncausal_b1h1s2048", ratio_single);
  std::printf("T5.7: fused causal / non-causal = %.3f at (4,16,2048), %.3f at (1,1,2048)\n", ratio_big,
              ratio_single);
  results.write();
  return exit_code;
}
