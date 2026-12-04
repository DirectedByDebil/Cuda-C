#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <omp.h>

template<typename VEC> struct Traits;

#define MAKE_TRAITS(VEC, SCALAR, EPS_VAL, DT_VAL, NAME)  \
template<> struct Traits<VEC> {                          \
    using S = SCALAR;                                    \
    static constexpr S EPS = EPS_VAL;                    \
    static constexpr S DT  = DT_VAL;                     \
    static const char* name() { return NAME; }           \
};

MAKE_TRAITS(float3,  float,  1e-4f, 0.01f, "float3")
MAKE_TRAITS(float4,  float,  1e-4f, 0.01f, "float4")
MAKE_TRAITS(double3, double, 1e-4,  0.01,  "double3")
MAKE_TRAITS(double4, double, 1e-4,  0.01,  "double4")

#define CUDA_CHECK(expr)                                                        \
    do {                                                                        \
        cudaError_t _e = (expr);                                                \
        if (_e != cudaSuccess) {                                                \
            fprintf(stderr, "[CUDA ERROR] %s:%d  %s  ->  %s\n",                 \
                    __FILE__, __LINE__, #expr, cudaGetErrorString(_e));         \
            exit(EXIT_FAILURE);                                                 \
        }                                                                       \
    } while (0)


__device__ __forceinline__ float  my_rsqrt(float  x) { return rsqrtf(x); }
__device__ __forceinline__ double my_rsqrt(double x) { return rsqrt(x);  }

template<typename VEC> __device__ __forceinline__ VEC vec_zero();
template<> __device__ __forceinline__ float3  vec_zero<float3>()  { return make_float3 (0.f,0.f,0.f);      }
template<> __device__ __forceinline__ float4  vec_zero<float4>()  { return make_float4 (0.f,0.f,0.f,0.f); }
template<> __device__ __forceinline__ double3 vec_zero<double3>() { return make_double3(0.0,0.0,0.0);       }
template<> __device__ __forceinline__ double4 vec_zero<double4>() { return make_double4(0.0,0.0,0.0,0.0); }


template<typename VEC>
__global__ void integrate_bodies_strip(
    VEC* __restrict__       newPos,
    VEC* __restrict__       newVel,
    const VEC* __restrict__ oldPos,
    const VEC* __restrict__ oldVel,
    int N, int first, int last, typename Traits<VEC>::S dt)
{
    using S = typename Traits<VEC>::S;
    const S EPS2 = Traits<VEC>::EPS * Traits<VEC>::EPS;

    int local = blockIdx.x * blockDim.x + threadIdx.x;
    int idx = first + local;
    if (idx >= last) return;

    VEC pos = oldPos[idx];
    VEC f   = vec_zero<VEC>();

    for (int i = 0; i < N; i++) {
        VEC pi = oldPos[i];
        S dx = pi.x - pos.x;
        S dy = pi.y - pos.y;
        S dz = pi.z - pos.z;

        S dist2 = dx*dx + dy*dy + dz*dz + EPS2;
        S inv   = my_rsqrt(dist2);
        S s     = inv * inv * inv;

        f.x += dx * s;
        f.y += dy * s;
        f.z += dz * s;
    }

    VEC vel = oldVel[idx];
    vel.x += f.x * dt;  vel.y += f.y * dt;  vel.z += f.z * dt;
    pos.x += vel.x * dt; pos.y += vel.y * dt; pos.z += vel.z * dt;

    newPos[idx] = pos;
    newVel[idx] = vel;
}


template<typename VEC>
struct NBodyDataMulti
{
    int N;
    int nGPU;
    size_t full_bytes;
    bool peerEnabled;

    int*      deviceId;
    VEC**     dev_pos;
    VEC**     dev_vel;

    VEC*      host_pos;
    VEC*      host_vel;
    VEC*      pinned_pos;
    VEC*      pinned_vel;

    cudaEvent_t start, stop;
    cudaEvent_t kernelStart, kernelStop;
};


static bool p2p_available(int nGPU)
{
    for (int s = 0; s < nGPU; s++) {
        for (int t = 0; t < nGPU; t++) {
            if (s == t) continue;
            int can = 0;
            cudaError_t e = cudaDeviceCanAccessPeer(&can, s, t);
            if (e != cudaSuccess || !can) return false;
        }
    }
    return true;
}


template<typename VEC>
static void nbody_multi_init(NBodyDataMulti<VEC>* d, int N, int nGPU,
                             const int* deviceId, bool useDirect)
{
    using S = typename Traits<VEC>::S;
    memset(d, 0, sizeof(*d));
    d->nGPU = 0;

    int actualCount = 0;
    CUDA_CHECK(cudaGetDeviceCount(&actualCount));
    if (nGPU > actualCount) {
        fprintf(stderr, "nbody_multi: requested %d GPU, only %d available\n",
                nGPU, actualCount);
        return;
    }
    for (int k = 0; k < nGPU; k++) {
        if (deviceId[k] < 0 || deviceId[k] >= actualCount) {
            fprintf(stderr, "nbody_multi: invalid deviceId[%d]=%d\n", k, deviceId[k]);
            return;
        }
    }
    if (N <= 0) {
        fprintf(stderr, "nbody_multi: N must be > 0\n");
        return;
    }

    d->N          = N;
    d->nGPU       = nGPU;
    d->full_bytes = (size_t)N * sizeof(VEC);
    d->peerEnabled = false;

    if (useDirect && nGPU > 1) {
        if (!p2p_available(nGPU)) {
            fprintf(stderr, "nbody_multi: direct requested, but P2P not available\n");
            return;
        }
        for (int s = 0; s < nGPU; s++) {
            CUDA_CHECK(cudaSetDevice(deviceId[s]));
            for (int t = 0; t < nGPU; t++) {
                if (s == t) continue;
                cudaError_t e = cudaDeviceEnablePeerAccess(deviceId[t], 0);
                if (e == cudaErrorPeerAccessAlreadyEnabled) {
                    cudaGetLastError();
                } else if (e != cudaSuccess) {
                    fprintf(stderr, "nbody_multi: peer enable %d->%d: %s\n",
                            deviceId[s], deviceId[t], cudaGetErrorString(e));
                    return;
                }
            }
        }
        d->peerEnabled = true;
    }

    srand(42);
    d->host_pos = (VEC*)malloc(2 * (size_t)N * sizeof(VEC));
    d->host_vel = (VEC*)malloc(2 * (size_t)N * sizeof(VEC));
    if (!d->host_pos || !d->host_vel) {
        fprintf(stderr, "nbody_multi: OOM on host\n");
        d->nGPU = 0;
        return;
    }
    for (int i = 0; i < N; i++) {
        d->host_pos[i].x = (S)rand() / RAND_MAX - (S)0.5;
        d->host_pos[i].y = (S)rand() / RAND_MAX - (S)0.5;
        d->host_pos[i].z = (S)rand() / RAND_MAX - (S)0.5;
        d->host_vel[i].x = (S)rand() / RAND_MAX - (S)0.5;
        d->host_vel[i].y = (S)rand() / RAND_MAX - (S)0.5;
        d->host_vel[i].z = (S)rand() / RAND_MAX - (S)0.5;
    }
    memcpy(d->host_pos + N, d->host_pos, (size_t)N * sizeof(VEC));
    memcpy(d->host_vel + N, d->host_vel, (size_t)N * sizeof(VEC));

    CUDA_CHECK(cudaMallocHost((void**)&d->pinned_pos, (size_t)N * sizeof(VEC)));
    CUDA_CHECK(cudaMallocHost((void**)&d->pinned_vel, (size_t)N * sizeof(VEC)));

    d->deviceId = new int[nGPU];
    d->dev_pos  = new VEC*[2 * nGPU];
    d->dev_vel  = new VEC*[2 * nGPU];

    for (int k = 0; k < nGPU; k++) {
        d->deviceId[k] = deviceId[k];
        CUDA_CHECK(cudaSetDevice(deviceId[k]));
        for (int b = 0; b < 2; b++) {
            CUDA_CHECK(cudaMalloc((void**)&d->dev_pos[k * 2 + b], d->full_bytes));
            CUDA_CHECK(cudaMalloc((void**)&d->dev_vel[k * 2 + b], d->full_bytes));
        }
    }

    for (int k = 0; k < nGPU; k++) {
        CUDA_CHECK(cudaSetDevice(deviceId[k]));
        CUDA_CHECK(cudaMemcpy(d->dev_pos[k * 2 + 0], d->host_pos,
                              d->full_bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d->dev_vel[k * 2 + 0], d->host_vel,
                              d->full_bytes, cudaMemcpyHostToDevice));
    }

    CUDA_CHECK(cudaSetDevice(d->deviceId[0]));
    CUDA_CHECK(cudaEventCreate(&d->start));
    CUDA_CHECK(cudaEventCreate(&d->stop));
    CUDA_CHECK(cudaEventCreate(&d->kernelStart));
    CUDA_CHECK(cudaEventCreate(&d->kernelStop));
}


template<typename VEC>
static void nbody_multi_free(NBodyDataMulti<VEC>* d)
{
    if (d->nGPU <= 0) return;
    for (int k = 0; k < d->nGPU; k++) {
        CUDA_CHECK(cudaSetDevice(d->deviceId[k]));
        for (int b = 0; b < 2; b++) {
            cudaFree(d->dev_pos[k * 2 + b]);
            cudaFree(d->dev_vel[k * 2 + b]);
        }
    }
    if (d->peerEnabled) {
        for (int s = 0; s < d->nGPU; s++) {
            CUDA_CHECK(cudaSetDevice(d->deviceId[s]));
            for (int t = 0; t < d->nGPU; t++) {
                if (s == t) continue;
                cudaDeviceDisablePeerAccess(d->deviceId[t]);
            }
        }
    }
    CUDA_CHECK(cudaSetDevice(d->deviceId[0]));
    cudaEventDestroy(d->start);
    cudaEventDestroy(d->stop);
    cudaEventDestroy(d->kernelStart);
    cudaEventDestroy(d->kernelStop);
    cudaFreeHost(d->pinned_pos);
    cudaFreeHost(d->pinned_vel);
    free(d->host_pos);
    free(d->host_vel);
    delete[] d->deviceId;
    delete[] d->dev_pos;
    delete[] d->dev_vel;
}


template<typename VEC>
static void nbody_multi_run_frame(NBodyDataMulti<VEC>* d, int cur)
{
    const int N    = d->N;
    const int nGPU = d->nGPU;
    const int BS   = 256;

    #pragma omp parallel for schedule(static, 1) num_threads(nGPU)
    for (int k = 0; k < nGPU; k++) {
        cudaSetDevice(d->deviceId[k]);
        int first = (N * k) / nGPU;
        int last  = (N * (k + 1)) / nGPU;
        if (last > N) last = N;
        int count = last - first;
        if (count <= 0) continue;
        int grid = (count + BS - 1) / BS;
        integrate_bodies_strip<VEC><<<grid, BS>>>(
            d->dev_pos[k * 2 + (cur ^ 1)], d->dev_vel[k * 2 + (cur ^ 1)],
            d->dev_pos[k * 2 + cur],       d->dev_vel[k * 2 + cur],
            N, first, last, Traits<VEC>::DT);
    }

    for (int k = 0; k < nGPU; k++) {
        CUDA_CHECK(cudaSetDevice(d->deviceId[k]));
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaGetLastError());
    }
    CUDA_CHECK(cudaSetDevice(d->deviceId[0]));
}


template<typename VEC>
static void nbody_multi_gather_host(NBodyDataMulti<VEC>* d, int cur)
{
    const int N    = d->N;
    const int nGPU = d->nGPU;
    const int src  = cur ^ 1;

    #pragma omp parallel for schedule(static, 1) num_threads(nGPU)
    for (int k = 0; k < nGPU; k++) {
        cudaSetDevice(d->deviceId[k]);
        int first = (N * k) / nGPU;
        int last  = (N * (k + 1)) / nGPU;
        if (last > N) last = N;
        int count = last - first;
        if (count <= 0) continue;
        size_t bytes = (size_t)count * sizeof(VEC);
        cudaMemcpy(d->pinned_pos + first, d->dev_pos[k * 2 + src] + first,
                   bytes, cudaMemcpyDeviceToHost);
        cudaMemcpy(d->pinned_vel + first, d->dev_vel[k * 2 + src] + first,
                   bytes, cudaMemcpyDeviceToHost);
    }
    CUDA_CHECK(cudaSetDevice(d->deviceId[0]));
}


template<typename VEC>
static void nbody_multi_broadcast_host(NBodyDataMulti<VEC>* d, int dst)
{
    const int nGPU = d->nGPU;
    #pragma omp parallel for schedule(static, 1) num_threads(nGPU)
    for (int k = 0; k < nGPU; k++) {
        cudaSetDevice(d->deviceId[k]);
        cudaMemcpy(d->dev_pos[k * 2 + dst], d->pinned_pos,
                   d->full_bytes, cudaMemcpyHostToDevice);
        cudaMemcpy(d->dev_vel[k * 2 + dst], d->pinned_vel,
                   d->full_bytes, cudaMemcpyHostToDevice);
    }
    CUDA_CHECK(cudaSetDevice(d->deviceId[0]));
}


template<typename VEC>
static void nbody_multi_exchange_direct(NBodyDataMulti<VEC>* d, int cur)
{
    const int N    = d->N;
    const int nGPU = d->nGPU;
    const int src  = cur ^ 1;
    const int dst  = cur;

    #pragma omp parallel for schedule(static, 1) num_threads(nGPU)
    for (int k = 0; k < nGPU; k++) {
        cudaSetDevice(d->deviceId[k]);
        int first = (N * k) / nGPU;
        int last  = (N * (k + 1)) / nGPU;
        if (last > N) last = N;
        int count = last - first;
        if (count <= 0) continue;
        size_t bytes = (size_t)count * sizeof(VEC);

        for (int t = 0; t < nGPU; t++) {
            VEC* dst_pos = d->dev_pos[t * 2 + dst] + first;
            VEC* dst_vel = d->dev_vel[t * 2 + dst] + first;
            VEC* src_pos = d->dev_pos[k * 2 + src] + first;
            VEC* src_vel = d->dev_vel[k * 2 + src] + first;

            if (t == k) {
                cudaMemcpy(dst_pos, src_pos, bytes, cudaMemcpyDeviceToDevice);
                cudaMemcpy(dst_vel, src_vel, bytes, cudaMemcpyDeviceToDevice);
            } else {
                cudaMemcpyPeer(dst_pos, d->deviceId[t], src_pos, d->deviceId[k], bytes);
                cudaMemcpyPeer(dst_vel, d->deviceId[t], src_vel, d->deviceId[k], bytes);
            }
        }
    }

    for (int k = 0; k < nGPU; k++) {
        CUDA_CHECK(cudaSetDevice(d->deviceId[k]));
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaGetLastError());
    }
    CUDA_CHECK(cudaSetDevice(d->deviceId[0]));
}


template<typename VEC>
static void nbody_run_multi_gpu(int N, int nGPU, const int* deviceId,
                                bool useDirect, int nIters,
                                float* outTotalMs, float* outKernelMs)
{
    *outTotalMs  = 0.0f;
    *outKernelMs = 0.0f;

    NBodyDataMulti<VEC> d;
    nbody_multi_init<VEC>(&d, N, nGPU, deviceId, useDirect);
    if (d.nGPU != nGPU) return;

    int cur = 0;
    for (int w = 0; w < 2; ++w) {
        nbody_multi_run_frame<VEC>(&d, cur);
        if (useDirect) {
            nbody_multi_exchange_direct<VEC>(&d, cur);
        } else {
            nbody_multi_gather_host<VEC>(&d, cur);
            nbody_multi_broadcast_host<VEC>(&d, cur ^ 1);
        }
        cur ^= 1;
    }
    CUDA_CHECK(cudaSetDevice(deviceId[0]));

    CUDA_CHECK(cudaEventRecord(d.start, 0));
    for (int f = 0; f < nIters; ++f) {
        nbody_multi_run_frame<VEC>(&d, cur);
        if (useDirect) {
            nbody_multi_exchange_direct<VEC>(&d, cur);
        } else {
            nbody_multi_gather_host<VEC>(&d, cur);
            nbody_multi_broadcast_host<VEC>(&d, cur ^ 1);
        }
        cur ^= 1;
    }
    CUDA_CHECK(cudaSetDevice(deviceId[0]));
    CUDA_CHECK(cudaEventRecord(d.stop, 0));
    CUDA_CHECK(cudaEventSynchronize(d.stop));
    float totalMs = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&totalMs, d.start, d.stop));

    CUDA_CHECK(cudaSetDevice(deviceId[0]));
    CUDA_CHECK(cudaEventRecord(d.kernelStart, 0));
    for (int f = 0; f < nIters; ++f) {
        nbody_multi_run_frame<VEC>(&d, cur);
        cur ^= 1;
    }
    CUDA_CHECK(cudaSetDevice(deviceId[0]));
    CUDA_CHECK(cudaEventRecord(d.kernelStop, 0));
    CUDA_CHECK(cudaEventSynchronize(d.kernelStop));
    float kernelMs = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&kernelMs, d.kernelStart, d.kernelStop));

    *outTotalMs  = totalMs  / (float)nIters;
    *outKernelMs = kernelMs / (float)nIters;

    nbody_multi_free<VEC>(&d);
}


static int iters_for(int N, bool useDirect) {
    if (N >= 262144) return 1;
    if (N >= 131072) return useDirect ? 1 : 2;
    if (N >= 65536)  return useDirect ? 2 : 3;
    return useDirect ? 3 : 5;
}


void test_nbody_multi_gpu_table()
{
    int actualCount = 0;
    CUDA_CHECK(cudaGetDeviceCount(&actualCount));
    printf("GPUs available: %d\n", actualCount);

    const int nGPUs[] = { 1, 2, 4 };
    const int nGPUn   = sizeof(nGPUs) / sizeof(nGPUs[0]);
    const int Ns[]    = { 4096, 8192, 16384, 32768, 65536, 131072, 262144 };
    const int nNs     = sizeof(Ns) / sizeof(Ns[0]);
    const int BS      = 256;

    int maxGPU = 0;
    for (int i = 0; i < nGPUn; i++) if (nGPUs[i] > maxGPU) maxGPU = nGPUs[i];
    int* devIds = new int[maxGPU];
    for (int i = 0; i < maxGPU; i++) devIds[i] = i;

    bool directOk = (actualCount >= 2) && p2p_available(actualCount);
    if (!directOk) {
        printf("multi_direct skipped: P2P not available on this machine\n");
    }

    FILE* csv = fopen("nbody_multi_gpu_results.csv", "w");
    if (!csv) {
        fprintf(stderr, "Cannot open nbody_multi_gpu_results.csv for writing\n");
    } else {
        fprintf(csv,
            "variant,gpus,type,N,BS,avg_ms,ms_per_pair,tflops,"
            "N,nGPU,frame_ms,step_ms,speedup,efficiency\n");
    }

    #define RUN_VARIANT(VARIANT_NAME, USE_DIRECT, VEC)                              \
    do {                                                                            \
        float base[64] = {0};                                                       \
        for (int ni = 0; ni < nNs; ni++) {                                          \
            int N = Ns[ni];                                                         \
            for (int g = 0; g < nGPUn; g++) {                                       \
                int ng = nGPUs[g];                                                  \
                if (ng > actualCount) continue;                                     \
                if ((USE_DIRECT) && (ng > 1) && !directOk) continue;                \
                float totalMs = 0.0f, kernelMs = 0.0f;                              \
                nbody_run_multi_gpu<VEC>(N, ng, devIds, (USE_DIRECT),               \
                                         iters_for(N, (USE_DIRECT)),                              \
                                         &totalMs, &kernelMs);                      \
                if (totalMs <= 0.0f) continue;                                      \
                if (g == 0) base[ni] = totalMs;                                     \
                float speedup = (base[ni] > 0.0f) ? base[ni] / totalMs : 0.0f;      \
                float eff     = (ng > 0) ? speedup / ng : 0.0f;                     \
                long long pairs = (long long)N * (long long)N;                      \
                double mspp  = totalMs / (double)pairs;                             \
                double tflops = (double)pairs * 18 / (totalMs * 1e-3) / 1e12;       \
                printf("%-12s %-8s %8d | %6d | %12.3f | %12.3f | %10.3f | %10.3f\n",\
                       VARIANT_NAME, Traits<VEC>::name(), N, ng,                    \
                       totalMs, kernelMs, speedup, eff);                            \
                if (csv) {                                                          \
                    fprintf(csv,                                                    \
                        "%s,%d,%s,%d,%d,%.6f,%.6e,%.6f,"                            \
                        "%d,%d,%.6f,%.6f,%.6f,%.6f\n",                              \
                        VARIANT_NAME, ng, Traits<VEC>::name(), N, BS,               \
                        totalMs, mspp, tflops,                                      \
                        N, ng, totalMs, kernelMs, speedup, eff);                    \
                    fflush(csv);                                                    \
                }                                                                   \
            }                                                                       \
        }                                                                           \
    } while (0)

    printf("\n=== N-body, multi-GPU (range split, full replicas) ===\n");
    printf("%-12s %-8s %8s | %6s | %12s | %12s | %10s | %10s\n",
           "VARIANT", "TYPE", "N", "nGPU",
           "total [ms]", "kernel [ms]", "speedup", "efficiency");
    printf("-------------+----------+---------+--------+--------------+--------------+------------+------------\n");

    RUN_VARIANT("multi_host",   false, float3);
    RUN_VARIANT("multi_host",   false, float4);
    RUN_VARIANT("multi_host",   false, double3);
    RUN_VARIANT("multi_host",   false, double4);

    if (directOk) {
        RUN_VARIANT("multi_direct", true, float3);
        RUN_VARIANT("multi_direct", true, float4);
        RUN_VARIANT("multi_direct", true, double3);
        RUN_VARIANT("multi_direct", true, double4);
    }

    #undef RUN_VARIANT

    if (csv) fclose(csv);
    delete[] devIds;
}


int main(int argc, char* argv[])
{
    test_nbody_multi_gpu_table();
    return 0;
}