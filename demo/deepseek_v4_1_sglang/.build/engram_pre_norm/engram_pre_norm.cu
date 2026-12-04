
#include <cuda_runtime.h>
#include <cuda_bf16.h>

template <int HC, int H, int NT>
__global__ __launch_bounds__(NT) void engram_pre_norm_kernel(
    const __nv_bfloat16 *__restrict__ R,
    const float *__restrict__ pre,
    const float *__restrict__ gamma,
    __nv_bfloat16 *__restrict__ x,
    float eps) {
  static_assert(H % NT == 0, "H must divide the block");
  constexpr int NV = H / NT;
  __shared__ __nv_bfloat16 sy[H];
  __shared__ float sred[NT / 32];
  int const tid = threadIdx.x;
#if __CUDA_ARCH__ >= 900
  cudaGridDependencySynchronize();
#endif
  float ss = 0.f;
#pragma unroll
  for (int j = 0; j < NV; ++j) {
    int const i = tid + NT * j;
    float y = 0.f;
#pragma unroll
    for (int k = 0; k < HC; ++k) y += pre[k] * __bfloat162float(R[(size_t)k * H + i]);
    __nv_bfloat16 const b = __float2bfloat16(y);   // the bf16 round trip the chain does explicitly
    sy[i] = b;
    float const f = __bfloat162float(b);
    ss += f * f;
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
  if ((tid & 31) == 0) sred[tid >> 5] = ss;
  __syncthreads();
  if (tid < 32) {
    float v = (tid < NT / 32) ? sred[tid] : 0.f;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    if (tid == 0) sred[0] = v;
  }
  __syncthreads();
  float const rn = rsqrtf(sred[0] / (float)H + eps);
#pragma unroll
  for (int j = 0; j < NV; ++j) {
    int const i = tid + NT * j;
    x[i] = __float2bfloat16(__bfloat162float(sy[i]) * rn * gamma[i]);
  }
#if __CUDA_ARCH__ >= 900
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

extern "C" void engram_pre_norm_launch(const void *R, const float *pre, const float *gamma, void *x, float eps,
                                       cudaStream_t stream) {
  constexpr int HC = 4, H = 5120, NT = 1024;
  engram_pre_norm_kernel<HC, H, NT><<<1, NT, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16 *>(R), pre, gamma, reinterpret_cast<__nv_bfloat16 *>(x), eps);
}
