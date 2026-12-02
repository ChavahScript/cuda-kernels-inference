// SPEC 7: memory bandwidth of this GPU. For 64 MiB, 256 MiB and 1 GiB: (a) cudaMemcpyAsync
// device to device, (b) a float4 grid-stride copy kernel, (c) a float4 grid-stride read kernel.
// GB/s counts read + write (2*bytes) for (a) and (b), read only (1*bytes) for (c). The copy
// kernel at 1 GiB is the 100 % of the memory-bound kernels (SPEC 2, 3); the read kernel is the
// ceiling of the read-only reduction (SPEC 1, T7.2).
//   flock /tmp/gpu-timing.lock build/bench/bench_bandwidth --out results/bandwidth.json
#include <cstdint>
#include <cstdio>

#include "bench_util.h"
#include "ck.h"
#include "ref.h"

namespace {

constexpr int kBlockThreads = 256;
constexpr int kBlocksPerSm = 8;
constexpr uint32_t kPatternByte = 0x3C;

// The copy kernel: each thread moves 16 bytes per iteration, grid-stride.
__global__ void copy_kernel(const float4* in, float4* out, size_t n4) {
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n4; i += stride)
    out[i] = in[i];
}

// The read kernel: each thread sums what it loads and writes one partial sum at the end, so
// the compiler cannot drop the loads and the write traffic is negligible (one float per thread).
__global__ void read_kernel(const float4* in, float* partial, size_t n4) {
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  float sum = 0.0f;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n4; i += stride) {
    const float4 v = in[i];
    sum += (v.x + v.y) + (v.z + v.w);
  }
  partial[static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x] = sum;
}

// Counts the 32-bit words of `data` that are not `expected`.
__global__ void count_not_equal(const uint32_t* data, size_t words, uint32_t expected,
                                unsigned long long* count) {
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < words; i += stride)
    if (data[i] != expected) atomicAdd(count, 1ULL);
}

}  // namespace

int main(int argc, char** argv) {
  ResultFile results(argc, argv);
  int sms = 0;
  CK_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
  const int blocks = sms * kBlocksPerSm;
  cudaStream_t s = nullptr;
  L2Flusher flusher;
  unsigned long long* d_count = nullptr;
  CK_CUDA_CHECK(cudaMalloc(&d_count, sizeof(*d_count)));

  const struct {
    const char* name;
    size_t bytes;
  } sizes[] = {{"64MiB", size_t(64) << 20}, {"256MiB", size_t(256) << 20}, {"1GiB", size_t(1) << 30}};

  DevBuf<float> partial(static_cast<size_t>(blocks) * kBlockThreads);
  float pattern_value;  // the float whose bytes are all kPatternByte
  {
    const uint32_t bits = 0x3C3C3C3Cu;
    std::memcpy(&pattern_value, &bits, sizeof bits);
  }
  double memcpy_1gib = 0, copy_1gib = 0, read_1gib = 0;
  for (const auto& size : sizes) {
    void *src = nullptr, *dst = nullptr;
    CK_CUDA_CHECK(cudaMalloc(&src, size.bytes));
    CK_CUDA_CHECK(cudaMalloc(&dst, size.bytes));
    CK_CUDA_CHECK(cudaMemset(src, kPatternByte, size.bytes));
    const size_t n4 = size.bytes / sizeof(float4);

    enum class Kind { Memcpy, Copy, Read };
    struct Variant {
      const char* kernel;
      Kind kind;
    };
    for (const Variant v : {Variant{"memcpy", Kind::Memcpy}, Variant{"copy_kernel", Kind::Copy},
                            Variant{"read_kernel", Kind::Read}}) {
      auto launch = [&] {
        if (v.kind == Kind::Copy)
          copy_kernel<<<blocks, kBlockThreads, 0, s>>>(static_cast<const float4*>(src),
                                                       static_cast<float4*>(dst), n4);
        else if (v.kind == Kind::Read)
          read_kernel<<<blocks, kBlockThreads, 0, s>>>(static_cast<const float4*>(src),
                                                       partial.get(), n4);
        else
          CK_CUDA_CHECK(cudaMemcpyAsync(dst, src, size.bytes, cudaMemcpyDeviceToDevice, s));
      };
      // Check once (T7.3). Copies: from a zeroed destination, every word must arrive. Read:
      // the sum of the per-thread sums must equal (number of floats) * (pattern value).
      CK_CUDA_CHECK(cudaMemset(dst, 0, size.bytes));
      CK_CUDA_CHECK(cudaMemset(d_count, 0, sizeof(*d_count)));
      launch();
      CK_CUDA_CHECK(cudaDeviceSynchronize());
      unsigned long long wrong = 0;
      bool ok = true;
      if (v.kind == Kind::Read) {
        double total = 0.0;
        for (float p : partial.download()) total += p;
        const double expected = static_cast<double>(size.bytes / 4) * pattern_value;
        ok = std::fabs(total - expected) <= 1e-3 * expected;
      } else {
        count_not_equal<<<blocks, kBlockThreads>>>(static_cast<const uint32_t*>(dst),
                                                   size.bytes / 4, 0x3C3C3C3Cu, d_count);
        CK_CUDA_CHECK(cudaMemcpy(&wrong, d_count, sizeof(wrong), cudaMemcpyDeviceToHost));
        ok = wrong == 0;
      }

      Row row;
      row.kernel = v.kernel;
      row.shape = size.name;
      row.t = time_kernel(launch, s, 10, 50, &flusher);
      row.l2_flushed = true;
      row.checked = ok;
      row.gbps = gbps_of((v.kind == Kind::Read ? 1.0 : 2.0) * size.bytes, row.t.median_ms);
      std::printf("%-12s %-7s %8.1f GB/s  (median %.3f ms, checked %d)\n", v.kernel, size.name,
                  row.gbps, row.t.median_ms, ok);
      if (size.bytes == (size_t(1) << 30)) {
        (v.kind == Kind::Copy ? copy_1gib : v.kind == Kind::Read ? read_1gib : memcpy_1gib) = row.gbps;
      }
      results.add(row);
    }
    CK_CUDA_CHECK(cudaFree(src));
    CK_CUDA_CHECK(cudaFree(dst));
  }

  // T7.1: the copy kernel must be within 20 % of cudaMemcpy at 1 GiB, or it is the wrong 100 %.
  const double ratio = copy_1gib / memcpy_1gib;
  results.add_meta("copy_kernel_over_memcpy_1GiB", ratio);
  results.add_meta("read_kernel_over_copy_kernel_1GiB", read_1gib / copy_1gib);
  results.write();
  CK_CUDA_CHECK(cudaFree(d_count));
  if (ratio < 0.8 || ratio > 1.2) {
    std::fprintf(stderr, "T7.1 FAILED: copy kernel / memcpy at 1 GiB = %.3f, outside 0.8..1.2\n", ratio);
    return 3;
  }
  std::printf("T7.1 ok: copy kernel / memcpy at 1 GiB = %.3f\n", ratio);
  return 0;
}
