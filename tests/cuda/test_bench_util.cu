// TESTING T7.5: the order statistics of the benchmark timer (SPEC 6), from SPEC 6 only.
// stats_of() reports, for q = 0.1, 0.25, 0.5, 0.75 and 0.9, the element at index
// floor(q * (N - 1) + 0.5) of the sorted call times, whatever order the times arrive in.
// Host code only: this test needs no GPU. Seed 7005 (T7.5).
#include <algorithm>
#include <random>
#include <vector>

#include "bench_util.h"
#include "check.h"

namespace {

// The times 1, 2, ..., n ms in a shuffled order, so element k of the sorted list is k + 1.
std::vector<double> shuffled_times(int n) {
  std::vector<double> ms;
  for (int i = 1; i <= n; ++i) ms.push_back(i);
  std::mt19937_64 rng(7005);
  std::shuffle(ms.begin(), ms.end(), rng);
  return ms;
}

// N = 50, the SPEC 6 count: indices 5, 12, 25, 37, 44 (q * 49 = 4.9, 12.25, 24.5, 36.75, 44.1).
void test_fifty_calls() {
  const TimingStats st = stats_of(shuffled_times(50));
  CK_EXPECT(st.iters == 50, "iters %d", st.iters);
  CK_EXPECT(st.p10_ms == 6.0, "p10 %g", st.p10_ms);
  CK_EXPECT(st.p25_ms == 13.0, "p25 %g", st.p25_ms);
  CK_EXPECT(st.median_ms == 26.0, "median %g", st.median_ms);
  CK_EXPECT(st.p75_ms == 38.0, "p75 %g", st.p75_ms);
  CK_EXPECT(st.p90_ms == 45.0, "p90 %g", st.p90_ms);
}

// N = 10, the count for GEMM v1 at 4096 and naive attention at S = 4096: indices 1, 2, 5, 7, 8
// (q * 9 = 0.9, 2.25, 4.5, 6.75, 8.1).
void test_ten_calls() {
  const TimingStats st = stats_of(shuffled_times(10));
  CK_EXPECT(st.iters == 10, "iters %d", st.iters);
  CK_EXPECT(st.p10_ms == 2.0, "p10 %g", st.p10_ms);
  CK_EXPECT(st.p25_ms == 3.0, "p25 %g", st.p25_ms);
  CK_EXPECT(st.median_ms == 6.0, "median %g", st.median_ms);
  CK_EXPECT(st.p75_ms == 8.0, "p75 %g", st.p75_ms);
  CK_EXPECT(st.p90_ms == 9.0, "p90 %g", st.p90_ms);
}

// One call: every statistic is that call.
void test_one_call() {
  const TimingStats st = stats_of({2.5});
  CK_EXPECT(st.iters == 1, "iters %d", st.iters);
  CK_EXPECT(st.p10_ms == 2.5 && st.p25_ms == 2.5 && st.median_ms == 2.5 && st.p75_ms == 2.5 &&
                st.p90_ms == 2.5,
            "p10 %g p25 %g median %g p75 %g p90 %g", st.p10_ms, st.p25_ms, st.median_ms, st.p75_ms,
            st.p90_ms);
}

}  // namespace

int main() {
  test_fifty_calls();
  test_ten_calls();
  test_one_call();
  return ck_test_result();
}
