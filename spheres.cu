// Multi-GPU ray tracing
//
// Стратегия:
//   * Сцена (массив Sphere) копируется на каждую GPU целиком (≈48 КБ для 2000 сфер).
//   * Изображение DIM x DIM делится на N горизонтальных полос по rows = DIM / nGPU строк.
//   * Каждая GPU рендерит свою полосу независимо (гало-обмена нет).
//   * В конце полосы собираются в один общий буфер на хосте (pinned memory).
//
// Что измеряем:
//   * kernel_ms  — только время работы GPU-ядер;
//   * frame_ms   — полное время (ядро + DeviceToHost-копирование).

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <omp.h>

#define SPHERES_DEFAULT 2000
#define INF 2e10f
#define rnd(x) ((x) * rand() / RAND_MAX)

#define CUDA_CHECK(expr)                                                        \
    do {                                                                        \
        cudaError_t _e = (expr);                                                \
        if (_e != cudaSuccess) {                                                \
            fprintf(stderr, "[CUDA ERROR] %s:%d  %s  ->  %s\n",                 \
                    __FILE__, __LINE__, #expr, cudaGetErrorString(_e));         \
            exit(EXIT_FAILURE);                                                 \
        }                                                                       \
    } while (0)


struct Sphere
{
    float r, g, b;
    float radius;
    float x, y, z;

    __device__ float hit(float ox, float oy, float *n)
    {
        float dx = ox - x;
        float dy = oy - y;
        if (dx*dx + dy*dy < radius*radius) {
            float dz = sqrtf(radius*radius - dx*dx - dy*dy);
            *n = dz / sqrtf(radius*radius);
            return dz + z;
        }
        return -INF;
    }
};


__global__ void spheres_kernel_strip(unsigned char *ptr, const Sphere *spheres,
                                    int dim, int rowStart, int rows, int nSpheres)
{
    int x = threadIdx.x + blockIdx.x * blockDim.x;
    int y_local = threadIdx.y + blockIdx.y * blockDim.y;
    if (x >= dim || y_local >= rows) return;

    int y_global = rowStart + y_local;
    int offset = x + y_local * dim;

    float ox = (x - dim / 2);
    float oy = (y_global - dim / 2);

    float r = 0, g = 0, b = 0;
    float maxz = -INF;
    for (int i = 0; i < nSpheres; i++) {
        float n;
        float t = spheres[i].hit(ox, oy, &n);
        if (t > maxz) {
            float fscale = n;
            r = spheres[i].r * fscale;
            g = spheres[i].g * fscale;
            b = spheres[i].b * fscale;
            maxz = t;
        }
    }

    ptr[offset*4 + 0] = (int)(r * 255);
    ptr[offset*4 + 1] = (int)(g * 255);
    ptr[offset*4 + 2] = (int)(b * 255);
    ptr[offset*4 + 3] = 255;
}


struct SpheresTiming {
    float totalMs;
    float kernelMs;
};

struct SphereDataMulti
{
    int dim;
    int nGPU;
    int rows;
    int nSpheres;
    size_t strip_bytes;
    size_t full_bytes;

    Sphere *host_spheres;

    int *deviceId;
    Sphere **dev_spheres;
    unsigned char **dev_bitmap;
    unsigned char *host_bitmap;

    cudaEvent_t start, stop;
    cudaEvent_t kernelStart, kernelStop;
};


static void spheres_multi_init(SphereDataMulti *d, int dim, int nGPU,
                               const int *deviceId, int nSpheres)
{
    memset(d, 0, sizeof(*d));
    d->nGPU = 0;

    int actualCount = 0;
    CUDA_CHECK(cudaGetDeviceCount(&actualCount));
    if (nGPU > actualCount) {
        fprintf(stderr, "spheres_multi: requested %d GPU, only %d available\n",
                nGPU, actualCount);
        return;
    }
    for (int k = 0; k < nGPU; k++) {
        if (deviceId[k] < 0 || deviceId[k] >= actualCount) {
            fprintf(stderr, "spheres_multi: invalid deviceId[%d]=%d\n", k, deviceId[k]);
            return;
        }
    }
    if (dim % nGPU != 0 || dim % 16 != 0 || (dim / nGPU) % 16 != 0) {
        fprintf(stderr, "spheres_multi: dim must be multiple of nGPU*16\n");
        return;
    }

    d->dim         = dim;
    d->nGPU        = nGPU;
    d->rows        = dim / nGPU;
    d->nSpheres    = nSpheres;
    d->strip_bytes = (size_t)d->rows * dim * 4;
    d->full_bytes  = (size_t)dim * dim * 4;

    // Одна и та же сцена на всех запусках (фиксированный seed)
    srand(42);
    d->host_spheres = (Sphere*)malloc(sizeof(Sphere) * nSpheres);
    for (int i = 0; i < nSpheres; i++) {
        d->host_spheres[i].r      = rnd(1.0f);
        d->host_spheres[i].g      = rnd(1.0f);
        d->host_spheres[i].b      = rnd(1.0f);
        d->host_spheres[i].x      = rnd(1000.0f) - 500;
        d->host_spheres[i].y      = rnd(1000.0f) - 500;
        d->host_spheres[i].z      = rnd(1000.0f) - 500;
        d->host_spheres[i].radius = rnd(100.0f) + 20;
    }

    d->deviceId    = new int[nGPU];
    d->dev_spheres = new Sphere*[nGPU];
    d->dev_bitmap  = new unsigned char*[nGPU];

    // throw PCI: direct to device
    CUDA_CHECK(cudaMallocHost((void**)&d->host_bitmap, d->full_bytes));

    for (int k = 0; k < nGPU; k++) {
        d->deviceId[k] = deviceId[k];
        CUDA_CHECK(cudaSetDevice(deviceId[k]));
        CUDA_CHECK(cudaMalloc((void**)&d->dev_spheres[k], sizeof(Sphere) * nSpheres));
        CUDA_CHECK(cudaMalloc((void**)&d->dev_bitmap[k],  d->strip_bytes));
        CUDA_CHECK(cudaMemcpy(d->dev_spheres[k], d->host_spheres,
                              sizeof(Sphere) * nSpheres, cudaMemcpyHostToDevice));
    }

    CUDA_CHECK(cudaSetDevice(d->deviceId[0]));
    CUDA_CHECK(cudaEventCreate(&d->start));
    CUDA_CHECK(cudaEventCreate(&d->stop));
    CUDA_CHECK(cudaEventCreate(&d->kernelStart));
    CUDA_CHECK(cudaEventCreate(&d->kernelStop));
}


static void spheres_multi_free(SphereDataMulti *d)
{
    if (d->nGPU <= 0) return;

    for (int k = 0; k < d->nGPU; k++) {
        CUDA_CHECK(cudaSetDevice(d->deviceId[k]));
        cudaFree(d->dev_spheres[k]);
        cudaFree(d->dev_bitmap[k]);
    }
    CUDA_CHECK(cudaSetDevice(d->deviceId[0]));
    cudaEventDestroy(d->start);
    cudaEventDestroy(d->stop);
    cudaEventDestroy(d->kernelStart);
    cudaEventDestroy(d->kernelStop);
    cudaFreeHost(d->host_bitmap);
    free(d->host_spheres);
    delete[] d->deviceId;
    delete[] d->dev_spheres;
    delete[] d->dev_bitmap;
}


static void spheres_multi_run_frame(SphereDataMulti *d)
{
    dim3 threads(16, 16);
    dim3 blocks((d->dim + 15) / 16, (d->rows + 15) / 16);

    #pragma omp parallel for schedule(static, 1) num_threads(d->nGPU)
    for (int k = 0; k < d->nGPU; k++) {
        cudaSetDevice(d->deviceId[k]);
        int rowStart = k * d->rows;
        spheres_kernel_strip<<<blocks, threads>>>(
            d->dev_bitmap[k], d->dev_spheres[k],
            d->dim, rowStart, d->rows, d->nSpheres);
    }

    for (int k = 0; k < d->nGPU; k++) {
        CUDA_CHECK(cudaSetDevice(d->deviceId[k]));
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaGetLastError());
    }
}


static void spheres_multi_gather(SphereDataMulti *d)
{
    #pragma omp parallel for schedule(static, 1) num_threads(d->nGPU)
    for (int k = 0; k < d->nGPU; k++) {
        cudaSetDevice(d->deviceId[k]);
        cudaMemcpy(&d->host_bitmap[(size_t)k * d->rows * d->dim * 4],
                d->dev_bitmap[k],
                d->strip_bytes,
                cudaMemcpyDeviceToHost);
    }
}


static SpheresTiming spheres_run_multi_gpu(int dim, int nGPU, const int *deviceId,
                                        int nSpheres, int nFrames)
{
    SpheresTiming result = { 0.0f, 0.0f };

    SphereDataMulti d;
    spheres_multi_init(&d, dim, nGPU, deviceId, nSpheres);
    if (d.nGPU != nGPU) return result;

    // Прогрев (JIT, первичные cudaSetDevice, прогрев кэша)
    for (int w = 0; w < 2; ++w) {
        spheres_multi_run_frame(&d);
        spheres_multi_gather(&d);
    }
    CUDA_CHECK(cudaSetDevice(deviceId[0]));

    // 1) Total
    CUDA_CHECK(cudaEventRecord(d.start, 0));
    for (int f = 0; f < nFrames; ++f) {
        spheres_multi_run_frame(&d);
        spheres_multi_gather(&d);
    }
    CUDA_CHECK(cudaEventRecord(d.stop, 0));
    CUDA_CHECK(cudaEventSynchronize(d.stop));
    float totalMs = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&totalMs, d.start, d.stop));

    // 2) Kernel only
    CUDA_CHECK(cudaEventRecord(d.kernelStart, 0));
    for (int f = 0; f < nFrames; ++f) {
        spheres_multi_run_frame(&d);
    }
    CUDA_CHECK(cudaEventRecord(d.kernelStop, 0));
    CUDA_CHECK(cudaEventSynchronize(d.kernelStop));
    float kernelMs = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&kernelMs, d.kernelStart, d.kernelStop));

    result.totalMs  = totalMs  / (float)nFrames;
    result.kernelMs = kernelMs / (float)nFrames;

    spheres_multi_free(&d);
    return result;
}


void test_spheres_multi_gpu_table()
{
    int actualCount = 0;
    CUDA_CHECK(cudaGetDeviceCount(&actualCount));
    printf("GPUs available: %d\n", actualCount);

    const int nGPUs[] = { 1, 2, 4 };
    const int nGPUn   = sizeof(nGPUs) / sizeof(nGPUs[0]);
    const int dims[]  = { 64, 128, 256, 512, 1024, 2048, 4096 };
    const int nDims   = sizeof(dims) / sizeof(dims[0]);
    const int nSpheres = SPHERES_DEFAULT;
    const int frames   = 5;

    int maxGPU = 0;
    for (int i = 0; i < nGPUn; i++) if (nGPUs[i] > maxGPU) maxGPU = nGPUs[i];
    int *devIds = new int[maxGPU];
    for (int i = 0; i < maxGPU; i++) devIds[i] = i;

    FILE *csv = fopen("spheres_multi_gpu_results.csv", "w");
    if (!csv) {
        fprintf(stderr, "Cannot open spheres_multi_gpu_results.csv for writing\n");
    } else {
        fprintf(csv, "DIM,nGPU,frame_ms,step_ms,speedup,efficiency\n");
    }

    printf("\n=== Sphere tracing, multi-GPU (rows split) ===\n");
    printf("%6s | %6s | %12s | %12s | %10s | %10s\n",
        "DIM", "nGPU", "total [ms]", "kernel [ms]", "speedup", "efficiency");
    printf("-------+--------+--------------+--------------+------------+------------\n");

    for (int d = 0; d < nDims; d++) {
        int dim = dims[d];
        float t1 = 0.0f;
        for (int g = 0; g < nGPUn; g++) {
            int ng = nGPUs[g];
            if (ng > actualCount) {
                printf("%6d | %6d |      skip (only %d GPU)\n", dim, ng, actualCount);
                continue;
            }
            if (dim % ng != 0 || dim % 16 != 0 || (dim/ng) % 16 != 0) {
                printf("%6d | %6d |      skip (divisibility)\n", dim, ng);
                continue;
            }

            SpheresTiming t = spheres_run_multi_gpu(dim, ng, devIds, nSpheres, frames);
            if (g == 0) t1 = t.totalMs;
            float speedup = (t.totalMs > 0 && t1 > 0) ? t1 / t.totalMs : 0.0f;
            float eff     = (ng > 0) ? speedup / ng : 0.0f;

            printf("%6d | %6d | %12.3f | %12.3f | %10.3f | %10.3f\n",
                dim, ng, t.totalMs, t.kernelMs, speedup, eff);

            if (csv) {
                fprintf(csv, "%d,%d,%.6f,%.6f,%.6f,%.6f\n",
                        dim, ng, t.totalMs, t.kernelMs, speedup, eff);
            }
        }
        printf("-------+--------+--------------+--------------+------------+------------\n");
    }

    if (csv) fclose(csv);
    delete[] devIds;
}


/*
nvcc -O2 -Xcompiler -fopenmp spheres.cu -o spheres
./spheres
*/

int main(int argc, char* argv[])
{
    test_spheres_multi_gpu_table();
    return 0;
}