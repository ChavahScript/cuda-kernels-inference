// SPEC 7: copy bandwidth of this GPU. For 64 MiB, 256 MiB and 1 GiB: (a) cudaMemcpyAsync
// device to device, (b) a float4 grid-stride copy kernel. GB/s counts read + write (2*bytes).
// The copy kernel at 1 GiB is the 100 % of the memory-bound kernels (SPEC 1-3).
//   flock /tmp/gpu-timing.lock build/bench/bench_bandwidth --out results/bandwidth.json
#include <cstdint>
#include <cstdio>

#include "bench_util.h"
#include "ck.h"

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

  double memcpy_1gib = 0, copy_1gib = 0;
  for (const auto& size : sizes) {
    void *src = nullptr, *dst = nullptr;
    CK_CUDA_CHECK(cudaMalloc(&src, size.bytes));
    CK_CUDA_CHECK(cudaMalloc(&dst, size.bytes));
    CK_CUDA_CHECK(cudaMemset(src, kPatternByte, size.bytes));
    const size_t n4 = size.bytes / sizeof(float4);

    struct Variant {
      const char* kernel;
      bool use_kernel;
    };
    for (const Variant v : {Variant{"memcpy", false}, Variant{"copy_kernel", true}}) {
      auto launch = [&] {
        if (v.use_kernel)
          copy_kernel<<<blocks, kBlockThreads, 0, s>>>(static_cast<const float4*>(src),
                                                       static_cast<float4*>(dst), n4);
        else
          CK_CUDA_CHECK(cudaMemcpyAsync(dst, src, size.bytes, cudaMemcpyDeviceToDevice, s));
      };
      // Check once, from a zeroed destination, that every byte arrived (T7.3).
      CK_CUDA_CHECK(cudaMemset(dst, 0, size.bytes));
      CK_CUDA_CHECK(cudaMemset(d_count, 0, sizeof(*d_count)));
      launch();
      count_not_equal<<<blocks, kBlockThreads>>>(static_cast<const uint32_t*>(dst),
                                                 size.bytes / 4, 0x3C3C3C3Cu, d_count);
      unsigned long long wrong = 0;
      CK_CUDA_CHECK(cudaMemcpy(&wrong, d_count, sizeof(wrong), cudaMemcpyDeviceToHost));

      Row row;
      row.kernel = v.kernel;
      row.shape = size.name;
      row.t = time_kernel(launch, s, 10, 50, &flusher);
      row.l2_flushed = true;
      row.checked = wrong == 0;
      row.gbps = gbps_of(2.0 * size.bytes, row.t.median_ms);
      std::printf("%-12s %-7s %8.1f GB/s  (median %.3f ms, %llu wrong words)\n", v.kernel, size.name,
                  row.gbps, row.t.median_ms, wrong);
      if (size.bytes == (size_t(1) << 30)) (v.use_kernel ? copy_1gib : memcpy_1gib) = row.gbps;
      results.add(row);
    }
    CK_CUDA_CHECK(cudaFree(src));
    CK_CUDA_CHECK(cudaFree(dst));
  }

  // T7.1: the copy kernel must be within 20 % of cudaMemcpy at 1 GiB, or it is the wrong 100 %.
  const double ratio = copy_1gib / memcpy_1gib;
  results.add_meta("copy_kernel_over_memcpy_1GiB", ratio);
  results.write();
  CK_CUDA_CHECK(cudaFree(d_count));
  if (ratio < 0.8 || ratio > 1.2) {
    std::fprintf(stderr, "T7.1 FAILED: copy kernel / memcpy at 1 GiB = %.3f, outside 0.8..1.2\n", ratio);
    return 3;
  }
  std::printf("T7.1 ok: copy kernel / memcpy at 1 GiB = %.3f\n", ratio);
  return 0;
}
