#include <stdio.h>
#include <string.h>
#include <omp.h>

void viewDeviceProps()
{
    int count;
    cudaGetDeviceCount(&count);
    printf("Device count: %d\n", count);

    cudaDeviceProp prop;
    for (int i = 0; i < count; i++)
    {
        cudaGetDeviceProperties(&prop, i);
        printf("\n=== Device Base Info ===\n");
        printf("Name: %s\n", prop.name);
        printf("Major/minor: %d.%d\n", prop.major, prop.minor);

        int clockRateKHz;
        cudaDeviceGetAttribute(&clockRateKHz, cudaDevAttrClockRate, i);
        printf("Clock rate: %d\n", clockRateKHz);

        int deviceOverlap;
        cudaDeviceGetAttribute(&deviceOverlap, cudaDevAttrGpuOverlap, i);
        printf("Device Overlap: %d\n", deviceOverlap);

        printf("\n=== Device Memory ===\n");
        printf("Total Global Mem: %ld\n", prop.totalGlobalMem);
        printf("Total Const Mem: %ld\n", prop.totalConstMem);
        printf("Mem Pitch: %ld\n", prop.memPitch);
        printf("Texture Alignment: %ld\n", prop.textureAlignment);

        printf("\n=== Device Multi Processors ===\n");
        printf("mpCount: %d\n", prop.multiProcessorCount);
        printf("shared mem per block: %ld\n", prop.sharedMemPerBlock);
        printf("regs per block: %d\n", prop.regsPerBlock);
        printf("warp size: %d\n", prop.warpSize);
        printf("max threads per block: %d\n", prop.maxThreadsPerBlock);
        printf("max threads dims: (%d %d %d)\n", prop.maxThreadsDim[0], prop.maxThreadsDim[1], prop.maxThreadsDim[2]);
        printf("max grid size: (%d %d %d)\n", prop.maxGridSize[0], prop.maxGridSize[1], prop.maxGridSize[2]);

        printf("\n=== Device Additional Info ===\n");
        printf("Integrated: %d\n", prop.integrated);
        printf("canMapHostMemory: %d\n", prop.canMapHostMemory);

        int kernelTimeout;
        cudaDeviceGetAttribute(&kernelTimeout, cudaDevAttrKernelExecTimeout, i);
        printf("kernelExecTimeoutEnabled: %d\n", kernelTimeout);

        printf("\n");
    }
}


#define MAX_TEMP 1.0f
#define MIN_TEMP 0.0001f
#define SPEED 0.25f
#define HEAT_STEPS_PER_FRAME 90

#define CUDA_CHECK(expr)                                                        \
    do {                                                                        \
        cudaError_t _e = (expr);                                                \
        if (_e != cudaSuccess) {                                                \
            fprintf(stderr, "[CUDA ERROR] %s:%d  %s  ->  %s\n",                 \
                    __FILE__, __LINE__, #expr, cudaGetErrorString(_e));         \
            exit(EXIT_FAILURE);                                                 \
        }                                                                       \
    } while (0)


#pragma region Heat_SingleGPU_Clean

struct HeatDataSingle
{
    float *dev_inSrc;
    float *dev_outSrc;
    float *dev_constSrc;
    unsigned char *output_bitmap;
};

static void heat_init_host(float *temp, int dim)
{
    const float s = (float)dim / 1024.0f;
    for (int i = 0; i < dim * dim; i++) temp[i] = 0.0f;

    int x0 = (int)(300*s), x1 = (int)(600*s);
    int y0 = (int)(310*s), y1 = (int)(601*s);
    for (int y = y0; y < y1; y++)
        for (int x = x0; x < x1; x++)
            temp[y*dim + x] = MAX_TEMP;

    temp[(int)(100*s)*dim + (int)(100*s)] = (MAX_TEMP + MIN_TEMP) * 0.5f;
    temp[(int)(100*s)*dim + (int)(700*s)] = MIN_TEMP;
    temp[(int)(300*s)*dim + (int)(300*s)] = MIN_TEMP;
    temp[(int)(700*s)*dim + (int)(200*s)] = MIN_TEMP;

    for (int y = (int)(800*s); y < (int)(900*s); y++)
        for (int x = (int)(400*s); x < (int)(500*s); x++)
            temp[y*dim + x] = MIN_TEMP;
}

static void heat_init_host_in(float *temp, int dim)
{
    heat_init_host(temp, dim);
    const float s = (float)dim / 1024.0f;
    for (int y = (int)(800*s); y < dim; y++)
        for (int x = 0; x < (int)(200*s); x++)
            temp[y*dim + x] = MAX_TEMP;
}


__global__ void blend_kernel_dim(float *outSrc, const float *inSrc, int dim)
{
    int x = threadIdx.x + blockIdx.x * blockDim.x;
    int y = threadIdx.y + blockIdx.y * blockDim.y;
    int offset = x + y * blockDim.x * gridDim.x;

    int left  = offset - 1;
    int right = offset + 1;
    if (x == 0)      left++;
    if (x == dim-1)  right--;

    int top    = offset - dim;
    int bottom = offset + dim;
    if (y == 0)      top    += dim;
    if (y == dim-1)  bottom -= dim;

    outSrc[offset] = inSrc[offset] + SPEED *
        (inSrc[top] + inSrc[bottom] + inSrc[left] + inSrc[right] - 4.0f * inSrc[offset]);
}

__global__ void copy_const_kernel_dim(float *iptr, const float *cptr, int dim)
{
    int x = threadIdx.x + blockIdx.x * blockDim.x;
    int y = threadIdx.y + blockIdx.y * blockDim.y;
    int offset = x + y * blockDim.x * gridDim.x;
    if (cptr[offset] != 0.0f) iptr[offset] = cptr[offset];
}


static void heat_alloc(HeatDataSingle *d, int dim, size_t *img_bytes)
{
    *img_bytes = (size_t)dim * dim * sizeof(float);
    CUDA_CHECK(cudaMalloc((void**)&d->dev_inSrc,    *img_bytes));
    CUDA_CHECK(cudaMalloc((void**)&d->dev_outSrc,   *img_bytes));
    CUDA_CHECK(cudaMalloc((void**)&d->dev_constSrc, *img_bytes));
    CUDA_CHECK(cudaMalloc((void**)&d->output_bitmap,(size_t)dim * dim * 4));
}

static void heat_free(HeatDataSingle *d)
{
    cudaFree(d->dev_inSrc);
    cudaFree(d->dev_outSrc);
    cudaFree(d->dev_constSrc);
    cudaFree(d->output_bitmap);
}

static void heat_upload(HeatDataSingle *d, int dim)
{
    float *tmp_const = (float*)malloc((size_t)dim * dim * sizeof(float));
    float *tmp_in    = (float*)malloc((size_t)dim * dim * sizeof(float));
    heat_init_host(tmp_const, dim);
    heat_init_host_in(tmp_in, dim);

    size_t bytes = (size_t)dim * dim * sizeof(float);
    CUDA_CHECK(cudaMemcpy(d->dev_inSrc,    tmp_in,    bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d->dev_constSrc, tmp_const, bytes, cudaMemcpyHostToDevice));

    free(tmp_const);
    free(tmp_in);
}

static float heat_run_single_gpu(int dim, int nFrames, bool verbose)
{
    HeatDataSingle d = {};
    size_t img_bytes = 0;
    heat_alloc(&d, dim, &img_bytes);
    heat_upload(&d, dim);

    dim3 blocks(dim / 16, dim / 16);
    dim3 threads(16, 16);

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    for (int w = 0; w < 3; ++w) {
        for (int i = 0; i < HEAT_STEPS_PER_FRAME; ++i) {
            copy_const_kernel_dim<<<blocks, threads>>>(d.dev_inSrc,  d.dev_constSrc, dim);
            blend_kernel_dim    <<<blocks, threads>>>(d.dev_outSrc, d.dev_inSrc,    dim);
            float *tmp = d.dev_inSrc; d.dev_inSrc = d.dev_outSrc; d.dev_outSrc = tmp;
        }
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaGetLastError());

    float totalMs = 0.0f;
    CUDA_CHECK(cudaEventRecord(start, 0));
    for (int f = 0; f < nFrames; ++f) {
        for (int i = 0; i < HEAT_STEPS_PER_FRAME; ++i) {
            copy_const_kernel_dim<<<blocks, threads>>>(d.dev_inSrc,  d.dev_constSrc, dim);
            blend_kernel_dim    <<<blocks, threads>>>(d.dev_outSrc, d.dev_inSrc,    dim);
            float *tmp = d.dev_inSrc; d.dev_inSrc = d.dev_outSrc; d.dev_outSrc = tmp;
        }
    }
    CUDA_CHECK(cudaEventRecord(stop, 0));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventElapsedTime(&totalMs, start, stop));

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    float avgMs = totalMs / (float)nFrames;

    if (verbose) {
        printf("[heat 1GPU] dim=%d, frames=%d, avg frame = %.3f ms (%.3f ms/step)\n",
            dim, nFrames, avgMs, avgMs / HEAT_STEPS_PER_FRAME);
    }

    heat_free(&d);
    return avgMs;
}


void test_heat_single_gpu_table()
{
    const int dims[]      = { 64, 128, 256, 512, 1024, 2048 };
    const int nDims       = sizeof(dims) / sizeof(dims[0]);
    const int framesToAvg = 5;

    printf("\n=== Heat equation, single GPU ===\n");
    printf("%8s | %12s | %12s\n", "DIM", "frame [ms]", "step [ms]");
    printf("---------+--------------+-------------\n");

    for (int k = 0; k < nDims; ++k) {
        int dim = dims[k];
        float ms = heat_run_single_gpu(dim, framesToAvg, false);
        printf("%8d | %12.3f | %12.3f\n", dim, ms, ms / HEAT_STEPS_PER_FRAME);
    }
    printf("\n");
}

#pragma endregion


#pragma region Heat_MultiGPU

__global__ void blend_kernel_strip(float *outSrc, const float *inSrc, int dim, int rows)
{
    int x = threadIdx.x + blockIdx.x * blockDim.x;
    int y = threadIdx.y + blockIdx.y * blockDim.y;
    if (x >= dim || y < 1 || y > rows) return;

    int offset = x + y * dim;

    int left  = offset - 1;
    int right = offset + 1;
    if (x == 0)       left++;
    if (x == dim - 1) right--;

    int top    = offset - dim;
    int bottom = offset + dim;

    outSrc[offset] = inSrc[offset] + SPEED *
        (inSrc[top] + inSrc[bottom] + inSrc[left] + inSrc[right] - 4.0f * inSrc[offset]);
}

__global__ void copy_const_kernel_strip(float *iptr, const float *cptr, int dim, int rows)
{
    int x = threadIdx.x + blockIdx.x * blockDim.x;
    int y = threadIdx.y + blockIdx.y * blockDim.y;
    if (x >= dim || y < 1 || y > rows) return;
    int offset = x + y * dim;
    if (cptr[offset] != 0.0f) iptr[offset] = cptr[offset];
}

struct HeatDataMulti
{
    int dim;
    int nGPU;
    int rows;
    int stride;
    size_t strip_bytes;

    int     *deviceId;
    float  **dev_inSrc;
    float  **dev_outSrc;
    float  **dev_constSrc;
    float  **host_in;
    float  **host_out;

    cudaEvent_t start, stop;
};

static void heat_multi_init(HeatDataMulti *d, int dim, int nGPU, const int *deviceId)
{
    d->nGPU = 0;

    int actualCount = 0;
    CUDA_CHECK(cudaGetDeviceCount(&actualCount));
    if (nGPU > actualCount) {
        fprintf(stderr, "heat_multi: requested %d GPU, but only %d available\n",
                nGPU, actualCount);
        return;
    }
    for (int k = 0; k < nGPU; k++) {
        if (deviceId[k] < 0 || deviceId[k] >= actualCount) {
            fprintf(stderr, "heat_multi: invalid deviceId[%d] = %d\n", k, deviceId[k]);
            return;
        }
    }

    if (dim % nGPU != 0 || dim % 16 != 0 || (dim / nGPU) % 16 != 0) {
        fprintf(stderr, "heat_multi: dim must be multiple of nGPU*16\n");
        return;
    }

    d->dim         = dim;
    d->nGPU        = nGPU;
    d->rows        = dim / nGPU;
    d->stride      = dim;
    d->strip_bytes = (size_t)(d->rows + 2) * dim * sizeof(float);

    d->deviceId    = new int[nGPU];
    d->dev_inSrc   = new float*[nGPU];
    d->dev_outSrc  = new float*[nGPU];
    d->dev_constSrc= new float*[nGPU];
    d->host_in     = new float*[nGPU];
    d->host_out    = new float*[nGPU];

    const float s = (float)dim / 1024.0f;
    float *full_const = (float*)calloc((size_t)dim * dim, sizeof(float));
    float *full_in    = (float*)calloc((size_t)dim * dim, sizeof(float));

    for (int i = 0; i < dim * dim; i++) {
        int x = i % dim, y = i / dim;
        if ((x > 300*s) && (x < 600*s) && (y > 310*s) && (y < 601*s))
            full_const[i] = MAX_TEMP;
    }
    full_const[(int)(100*s)*dim + (int)(100*s)] = (MAX_TEMP + MIN_TEMP) * 0.5f;
    full_const[(int)(100*s)*dim + (int)(700*s)] = MIN_TEMP;
    full_const[(int)(300*s)*dim + (int)(300*s)] = MIN_TEMP;
    full_const[(int)(700*s)*dim + (int)(200*s)] = MIN_TEMP;
    for (int y = (int)(800*s); y < (int)(900*s); y++)
        for (int x = (int)(400*s); x < (int)(500*s); x++)
            full_const[y*dim + x] = MIN_TEMP;

    memcpy(full_in, full_const, (size_t)dim*dim*sizeof(float));
    for (int y = (int)(800*s); y < dim; y++)
        for (int x = 0; x < (int)(200*s); x++)
            full_in[y*dim + x] = MAX_TEMP;

    for (int k = 0; k < nGPU; k++) {
        d->deviceId[k] = deviceId[k];
        CUDA_CHECK(cudaSetDevice(deviceId[k]));

        CUDA_CHECK(cudaMalloc((void**)&d->dev_inSrc[k],    d->strip_bytes));
        CUDA_CHECK(cudaMalloc((void**)&d->dev_outSrc[k],   d->strip_bytes));
        CUDA_CHECK(cudaMalloc((void**)&d->dev_constSrc[k], d->strip_bytes));
        CUDA_CHECK(cudaMallocHost((void**)&d->host_in[k],  d->strip_bytes));
        CUDA_CHECK(cudaMallocHost((void**)&d->host_out[k], d->strip_bytes));

        CUDA_CHECK(cudaMemset(d->dev_inSrc[k],    0, d->strip_bytes));
        CUDA_CHECK(cudaMemset(d->dev_outSrc[k],   0, d->strip_bytes));
        CUDA_CHECK(cudaMemset(d->dev_constSrc[k], 0, d->strip_bytes));

        float *h = d->host_in[k];
        memset(h, 0, d->strip_bytes);
        for (int y = 1; y <= d->rows; y++) {
            int gy = k * d->rows + (y - 1);
            memcpy(&h[y * dim], &full_in[gy * dim], dim * sizeof(float));
        }
        if (k > 0) {
            int gy = k * d->rows - 1;
            memcpy(&h[0], &full_in[gy * dim], dim * sizeof(float));
        } else {
            memcpy(&h[0], &full_in[0], dim * sizeof(float));
        }
        if (k < nGPU - 1) {
            int gy = (k + 1) * d->rows;
            memcpy(&h[(d->rows + 1) * dim], &full_in[gy * dim], dim * sizeof(float));
        } else {
            int gy = dim - 1;
            memcpy(&h[(d->rows + 1) * dim], &full_in[gy * dim], dim * sizeof(float));
        }
        CUDA_CHECK(cudaMemcpy(d->dev_inSrc[k], h, d->strip_bytes, cudaMemcpyHostToDevice));

        float *hc = (float*)calloc(d->rows + 2, dim * sizeof(float));
        for (int y = 1; y <= d->rows; y++) {
            int gy = k * d->rows + (y - 1);
            memcpy(&hc[y * dim], &full_const[gy * dim], dim * sizeof(float));
        }
        CUDA_CHECK(cudaMemcpy(d->dev_constSrc[k], hc, d->strip_bytes, cudaMemcpyHostToDevice));
        free(hc);
    }

    free(full_const);
    free(full_in);

    CUDA_CHECK(cudaSetDevice(d->deviceId[0]));
    CUDA_CHECK(cudaEventCreate(&d->start));
    CUDA_CHECK(cudaEventCreate(&d->stop));
}

static void heat_multi_free(HeatDataMulti *d)
{
    if (d->nGPU <= 0) return;

    for (int k = 0; k < d->nGPU; k++) {
        cudaSetDevice(d->deviceId[k]);
        cudaFree(d->dev_inSrc[k]);
        cudaFree(d->dev_outSrc[k]);
        cudaFree(d->dev_constSrc[k]);
        cudaFreeHost(d->host_in[k]);
        cudaFreeHost(d->host_out[k]);
    }
    cudaSetDevice(d->deviceId[0]);
    cudaEventDestroy(d->start);
    cudaEventDestroy(d->stop);
    delete[] d->deviceId;
    delete[] d->dev_inSrc;
    delete[] d->dev_outSrc;
    delete[] d->dev_constSrc;
    delete[] d->host_in;
    delete[] d->host_out;
}

static void heat_multi_exchange_halos(HeatDataMulti *d)
{
    const int dim = d->dim, rows = d->rows;
    const size_t row_bytes = (size_t)dim * sizeof(float);

    for (int k = 0; k < d->nGPU; k++) {
        CUDA_CHECK(cudaSetDevice(d->deviceId[k]));
        CUDA_CHECK(cudaMemcpy(&d->host_in[k][0],
                              &d->dev_inSrc[k][1 * dim],
                              row_bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&d->host_in[k][dim],
                              &d->dev_inSrc[k][rows * dim],
                              row_bytes, cudaMemcpyDeviceToHost));
    }

    for (int k = 0; k < d->nGPU; k++) {
        if (k > 0) {
            memcpy(&d->host_out[k][0],
                   &d->host_in[k-1][dim], row_bytes);
        } else {
            memcpy(&d->host_out[k][0],
                   &d->host_in[k][0], row_bytes);
        }
        if (k < d->nGPU - 1) {
            memcpy(&d->host_out[k][dim],
                   &d->host_in[k+1][0], row_bytes);
        } else {
            memcpy(&d->host_out[k][dim],
                   &d->host_in[k][dim], row_bytes);
        }
    }

    for (int k = 0; k < d->nGPU; k++) {
        CUDA_CHECK(cudaSetDevice(d->deviceId[k]));
        CUDA_CHECK(cudaMemcpy(&d->dev_inSrc[k][0],
                              &d->host_out[k][0],
                              row_bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(&d->dev_inSrc[k][(rows + 1) * dim],
                              &d->host_out[k][dim],
                              row_bytes, cudaMemcpyHostToDevice));
    }
}

static void heat_multi_run_frame(HeatDataMulti *d)
{
    dim3 threads(16, 16);
    dim3 blocks((d->dim + 15) / 16, (d->rows + 2 + 15) / 16);

    #pragma omp parallel for schedule(static, 1) num_threads(d->nGPU)
    for (int k = 0; k < d->nGPU; k++) {
        cudaSetDevice(d->deviceId[k]);
        copy_const_kernel_strip<<<blocks, threads>>>(d->dev_inSrc[k],  d->dev_constSrc[k],
                                                     d->dim, d->rows);
        blend_kernel_strip    <<<blocks, threads>>>(d->dev_outSrc[k], d->dev_inSrc[k],
                                                     d->dim, d->rows);
        float *t = d->dev_inSrc[k];
        d->dev_inSrc[k]  = d->dev_outSrc[k];
        d->dev_outSrc[k] = t;
    }

    for (int k = 0; k < d->nGPU; k++) {
        CUDA_CHECK(cudaSetDevice(d->deviceId[k]));
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaGetLastError());
    }
    heat_multi_exchange_halos(d);
}

static float heat_run_multi_gpu(int dim, int nGPU, const int *deviceId, int nFrames, bool verbose)
{
    HeatDataMulti d = {};
    heat_multi_init(&d, dim, nGPU, deviceId);
    if (d.nGPU != nGPU) return -1.0f;

    CUDA_CHECK(cudaSetDevice(deviceId[0]));
    CUDA_CHECK(cudaEventRecord(d.start, 0));
    for (int f = 0; f < nFrames; ++f) {
        for (int i = 0; i < HEAT_STEPS_PER_FRAME; ++i) {
            heat_multi_run_frame(&d);
        }
    }

    CUDA_CHECK(cudaSetDevice(deviceId[0]));
    CUDA_CHECK(cudaEventRecord(d.stop, 0));
    CUDA_CHECK(cudaEventSynchronize(d.stop));

    float totalMs = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&totalMs, d.start, d.stop));
    float avgMs = totalMs / (float)nFrames;

    if (verbose)
        printf("[heat %dGPU] dim=%d, frames=%d, avg frame = %.3f ms (%.3f ms/step)\n",
               nGPU, dim, nFrames, avgMs, avgMs / HEAT_STEPS_PER_FRAME);

    heat_multi_free(&d);
    return avgMs;
}

void test_heat_multi_gpu_table()
{
    int actualCount = 0;
    CUDA_CHECK(cudaGetDeviceCount(&actualCount));
    printf("GPUs available: %d\n", actualCount);

    const int nGPUs[] = { 1, 2, 4 };
    const int nGPUn   = sizeof(nGPUs) / sizeof(nGPUs[0]);
    const int dims[]  = { 64, 128, 256, 512, 1024, 2048 };
    const int nDims   = sizeof(dims) / sizeof(dims[0]);
    const int frames  = 5;

    int maxGPU = 0;
    for (int i = 0; i < nGPUn; i++) if (nGPUs[i] > maxGPU) maxGPU = nGPUs[i];
    int *devIds = new int[maxGPU];
    for (int i = 0; i < maxGPU; i++) devIds[i] = i;

    printf("\n=== Heat equation, multi-GPU (rows split + halo exchange) ===\n");
    printf("%6s | %6s | %12s | %12s | %10s | %10s\n",
           "DIM", "nGPU", "frame [ms]", "step [ms]", "speedup", "efficiency");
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
            float ms = heat_run_multi_gpu(dim, ng, devIds, frames, false);
            if (g == 0) t1 = ms;
            float speedup = (ms > 0 && t1 > 0) ? t1 / ms : 0.0f;
            float eff     = (ng > 0) ? speedup / ng : 0.0f;
            printf("%6d | %6d | %12.3f | %12.3f | %10.3f | %10.3f\n",
                   dim, ng, ms, ms / HEAT_STEPS_PER_FRAME, speedup, eff);
        }
        printf("-------+--------+--------------+--------------+------------+------------\n");
    }
    delete[] devIds;
}

#pragma endregion


#pragma region Heat_MultiGPU_Optimized

struct HeatDataMultiOpt
{
    int dim;
    int nGPU;
    int rows;
    int stride;
    size_t strip_bytes;
    size_t row_bytes;

    bool peerAvailable;
    bool peerEnabled;

    int        *deviceId;
    float     **dev_inSrc;
    float     **dev_outSrc;
    float     **dev_constSrc;
    float     **dev_topHalo;
    float     **dev_botHalo;

    float     **host_topHalo;
    float     **host_botHalo;

    cudaStream_t *stream;
    cudaEvent_t   start, stop;
};

static bool heat_check_peer_access(const int *deviceId, int nGPU)
{
    for (int i = 0; i < nGPU; i++) {
        CUDA_CHECK(cudaSetDevice(deviceId[i]));
        for (int j = 0; j < nGPU; j++) {
            if (i == j) continue;
            int can = 0;
            CUDA_CHECK(cudaDeviceCanAccessPeer(&can, deviceId[i], deviceId[j]));
            if (!can) return false;
        }
    }
    return true;
}

static void heat_enable_peer_access(const int *deviceId, int nGPU)
{
    for (int i = 0; i < nGPU; i++) {
        CUDA_CHECK(cudaSetDevice(deviceId[i]));
        for (int j = 0; j < nGPU; j++) {
            if (i == j) continue;
            cudaError_t err = cudaDeviceEnablePeerAccess(deviceId[j], 0);
            if (err != cudaSuccess && err != cudaErrorPeerAccessAlreadyEnabled) {
                CUDA_CHECK(err);
            }
        }
    }
}

static void heat_multi_opt_init(HeatDataMultiOpt *d, int dim, int nGPU, const int *deviceId)
{
    memset(d, 0, sizeof(*d));
    d->nGPU = 0;

    int actualCount = 0;
    CUDA_CHECK(cudaGetDeviceCount(&actualCount));
    if (nGPU > actualCount) {
        fprintf(stderr, "heat_multi: requested %d GPU, but only %d available\n",
                nGPU, actualCount);
        return;
    }
    for (int k = 0; k < nGPU; k++) {
        if (deviceId[k] < 0 || deviceId[k] >= actualCount) {
            fprintf(stderr, "heat_multi: invalid deviceId[%d] = %d\n", k, deviceId[k]);
            return;
        }
    }
    if (dim % nGPU != 0 || dim % 16 != 0 || (dim / nGPU) % 16 != 0) {
        fprintf(stderr, "heat_multi: dim must be multiple of nGPU*16\n");
        return;
    }

    d->dim          = dim;
    d->nGPU         = nGPU;
    d->rows         = dim / nGPU;
    d->stride       = dim;
    d->strip_bytes  = (size_t)(d->rows + 2) * dim * sizeof(float);
    d->row_bytes    = (size_t)dim * sizeof(float);

    d->peerAvailable = (nGPU > 1) && heat_check_peer_access(deviceId, nGPU);
    d->peerEnabled   = false;

    if (d->peerAvailable) {
        heat_enable_peer_access(deviceId, nGPU);
        d->peerEnabled = true;
    } else if (nGPU > 1) {
        fprintf(stderr, "heat_multi: peer access NOT available, using host staging\n");
    }

    d->deviceId     = new int[nGPU];
    d->dev_inSrc    = new float*[nGPU];
    d->dev_outSrc   = new float*[nGPU];
    d->dev_constSrc = new float*[nGPU];
    d->dev_topHalo  = new float*[nGPU];
    d->dev_botHalo  = new float*[nGPU];
    d->host_topHalo = new float*[nGPU];
    d->host_botHalo = new float*[nGPU];
    d->stream       = new cudaStream_t[nGPU];

    const float s = (float)dim / 1024.0f;
    float *full_const = (float*)calloc((size_t)dim * dim, sizeof(float));
    float *full_in    = (float*)calloc((size_t)dim * dim, sizeof(float));

    for (int i = 0; i < dim * dim; i++) {
        int x = i % dim, y = i / dim;
        if ((x > 300*s) && (x < 600*s) && (y > 310*s) && (y < 601*s))
            full_const[i] = MAX_TEMP;
    }
    full_const[(int)(100*s)*dim + (int)(100*s)] = (MAX_TEMP + MIN_TEMP) * 0.5f;
    full_const[(int)(100*s)*dim + (int)(700*s)] = MIN_TEMP;
    full_const[(int)(300*s)*dim + (int)(300*s)] = MIN_TEMP;
    full_const[(int)(700*s)*dim + (int)(200*s)] = MIN_TEMP;
    for (int y = (int)(800*s); y < (int)(900*s); y++)
        for (int x = (int)(400*s); x < (int)(500*s); x++)
            full_const[y*dim + x] = MIN_TEMP;

    memcpy(full_in, full_const, (size_t)dim*dim*sizeof(float));
    for (int y = (int)(800*s); y < dim; y++)
        for (int x = 0; x < (int)(200*s); x++)
            full_in[y*dim + x] = MAX_TEMP;

    for (int k = 0; k < nGPU; k++) {
        d->deviceId[k] = deviceId[k];
        CUDA_CHECK(cudaSetDevice(deviceId[k]));

        CUDA_CHECK(cudaMalloc((void**)&d->dev_inSrc[k],    d->strip_bytes));
        CUDA_CHECK(cudaMalloc((void**)&d->dev_outSrc[k],   d->strip_bytes));
        CUDA_CHECK(cudaMalloc((void**)&d->dev_constSrc[k], d->strip_bytes));
        CUDA_CHECK(cudaMalloc((void**)&d->dev_topHalo[k],  d->row_bytes));
        CUDA_CHECK(cudaMalloc((void**)&d->dev_botHalo[k],  d->row_bytes));

        CUDA_CHECK(cudaMallocHost((void**)&d->host_topHalo[k], d->row_bytes));
        CUDA_CHECK(cudaMallocHost((void**)&d->host_botHalo[k], d->row_bytes));

        CUDA_CHECK(cudaMemset(d->dev_inSrc[k],    0, d->strip_bytes));
        CUDA_CHECK(cudaMemset(d->dev_outSrc[k],   0, d->strip_bytes));
        CUDA_CHECK(cudaMemset(d->dev_constSrc[k], 0, d->strip_bytes));

        float *h = (float*)calloc(d->rows + 2, dim * sizeof(float));
        for (int y = 1; y <= d->rows; y++) {
            int gy = k * d->rows + (y - 1);
            memcpy(&h[y * dim], &full_in[gy * dim], d->row_bytes);
        }
        if (k > 0) {
            int gy = k * d->rows - 1;
            memcpy(&h[0], &full_in[gy * dim], d->row_bytes);
        } else {
            memcpy(&h[0], &full_in[0], d->row_bytes);
        }
        if (k < nGPU - 1) {
            int gy = (k + 1) * d->rows;
            memcpy(&h[(d->rows + 1) * dim], &full_in[gy * dim], d->row_bytes);
        } else {
            int gy = dim - 1;
            memcpy(&h[(d->rows + 1) * dim], &full_in[gy * dim], d->row_bytes);
        }
        CUDA_CHECK(cudaMemcpy(d->dev_inSrc[k], h, d->strip_bytes, cudaMemcpyHostToDevice));
        free(h);

        float *hc = (float*)calloc(d->rows + 2, dim * sizeof(float));
        for (int y = 1; y <= d->rows; y++) {
            int gy = k * d->rows + (y - 1);
            memcpy(&hc[y * dim], &full_const[gy * dim], d->row_bytes);
        }
        CUDA_CHECK(cudaMemcpy(d->dev_constSrc[k], hc, d->strip_bytes, cudaMemcpyHostToDevice));
        free(hc);

        CUDA_CHECK(cudaStreamCreate(&d->stream[k]));
    }

    free(full_const);
    free(full_in);

    CUDA_CHECK(cudaSetDevice(d->deviceId[0]));
    CUDA_CHECK(cudaEventCreate(&d->start));
    CUDA_CHECK(cudaEventCreate(&d->stop));
}

static void heat_multi_opt_free(HeatDataMultiOpt *d)
{
    if (d->nGPU <= 0) return;

    for (int k = 0; k < d->nGPU; k++) {
        CUDA_CHECK(cudaSetDevice(d->deviceId[k]));
        cudaFree(d->dev_inSrc[k]);
        cudaFree(d->dev_outSrc[k]);
        cudaFree(d->dev_constSrc[k]);
        cudaFree(d->dev_topHalo[k]);
        cudaFree(d->dev_botHalo[k]);
        cudaFreeHost(d->host_topHalo[k]);
        cudaFreeHost(d->host_botHalo[k]);
        cudaStreamDestroy(d->stream[k]);
    }
    if (d->peerEnabled) {
        for (int i = 0; i < d->nGPU; i++) {
            CUDA_CHECK(cudaSetDevice(d->deviceId[i]));
            for (int j = 0; j < d->nGPU; j++) {
                if (i == j) continue;
                cudaDeviceDisablePeerAccess(d->deviceId[j]);
            }
        }
    }
    CUDA_CHECK(cudaSetDevice(d->deviceId[0]));
    cudaEventDestroy(d->start);
    cudaEventDestroy(d->stop);
    delete[] d->deviceId;
    delete[] d->dev_inSrc;
    delete[] d->dev_outSrc;
    delete[] d->dev_constSrc;
    delete[] d->dev_topHalo;
    delete[] d->dev_botHalo;
    delete[] d->host_topHalo;
    delete[] d->host_botHalo;
    delete[] d->stream;
}

static void heat_multi_opt_exchange_peer(HeatDataMultiOpt *d)
{
    const int dim = d->dim, rows = d->rows;
    const size_t rb = d->row_bytes;

    for (int k = 0; k < d->nGPU; k++) {
        CUDA_CHECK(cudaSetDevice(d->deviceId[k]));
        cudaStream_t s = d->stream[k];

        if (k > 0) {
            CUDA_CHECK(cudaMemcpyPeerAsync(
                d->dev_topHalo[k], d->deviceId[k],
                &d->dev_inSrc[k-1][rows * dim], d->deviceId[k-1],
                rb, s));
        } else {
            CUDA_CHECK(cudaMemcpyAsync(
                d->dev_topHalo[k], &d->dev_inSrc[k][1 * dim],
                rb, cudaMemcpyDeviceToDevice, s));
        }

        if (k < d->nGPU - 1) {
            CUDA_CHECK(cudaMemcpyPeerAsync(
                d->dev_botHalo[k], d->deviceId[k],
                &d->dev_inSrc[k+1][1 * dim], d->deviceId[k+1],
                rb, s));
        } else {
            CUDA_CHECK(cudaMemcpyAsync(
                d->dev_botHalo[k], &d->dev_inSrc[k][rows * dim],
                rb, cudaMemcpyDeviceToDevice, s));
        }
    }
}

static void heat_multi_opt_exchange_host(HeatDataMultiOpt *d)
{
    const int dim = d->dim, rows = d->rows;
    const size_t rb = d->row_bytes;

    for (int k = 0; k < d->nGPU; k++) {
        CUDA_CHECK(cudaSetDevice(d->deviceId[k]));
        CUDA_CHECK(cudaMemcpyAsync(d->host_topHalo[k],
                                   &d->dev_inSrc[k][1 * dim],
                                   rb, cudaMemcpyDeviceToHost, d->stream[k]));
        CUDA_CHECK(cudaMemcpyAsync(d->host_botHalo[k],
                                   &d->dev_inSrc[k][rows * dim],
                                   rb, cudaMemcpyDeviceToHost, d->stream[k]));
    }
    for (int k = 0; k < d->nGPU; k++) {
        CUDA_CHECK(cudaSetDevice(d->deviceId[k]));
        CUDA_CHECK(cudaStreamSynchronize(d->stream[k]));
    }

    for (int k = 0; k < d->nGPU; k++) {
        if (k > 0) {
            memcpy(d->host_topHalo[k], d->host_botHalo[k-1], rb);
        }
        if (k < d->nGPU - 1) {
            memcpy(d->host_botHalo[k], d->host_topHalo[k+1], rb);
        }
    }

    for (int k = 0; k < d->nGPU; k++) {
        CUDA_CHECK(cudaSetDevice(d->deviceId[k]));
        CUDA_CHECK(cudaMemcpyAsync(&d->dev_inSrc[k][0],
                                   d->host_topHalo[k],
                                   rb, cudaMemcpyHostToDevice, d->stream[k]));
        CUDA_CHECK(cudaMemcpyAsync(&d->dev_inSrc[k][(rows + 1) * dim],
                                   d->host_botHalo[k],
                                   rb, cudaMemcpyHostToDevice, d->stream[k]));
    }
    for (int k = 0; k < d->nGPU; k++) {
        CUDA_CHECK(cudaSetDevice(d->deviceId[k]));
        CUDA_CHECK(cudaStreamSynchronize(d->stream[k]));
    }
}

static void heat_multi_opt_run_frame(HeatDataMultiOpt *d)
{
    if (d->nGPU == 1) {
        dim3 blocks(d->dim / 16, d->dim / 16);
        dim3 threads(16, 16);
        copy_const_kernel_dim<<<blocks, threads>>>(d->dev_inSrc[0], d->dev_constSrc[0], d->dim);
        blend_kernel_dim    <<<blocks, threads>>>(d->dev_outSrc[0], d->dev_inSrc[0], d->dim);
        float *t = d->dev_inSrc[0]; d->dev_inSrc[0] = d->dev_outSrc[0]; d->dev_outSrc[0] = t;
        return;
    }

    dim3 threads(16, 16);
    dim3 blocks((d->dim + 15) / 16, (d->rows + 2 + 15) / 16);

    #pragma omp parallel for schedule(static, 1) num_threads(d->nGPU)
    for (int k = 0; k < d->nGPU; k++) {

        cudaSetDevice(d->deviceId[k]);
        cudaStream_t s = d->stream[k];

        copy_const_kernel_strip<<<blocks, threads, 0, s>>>(
            d->dev_inSrc[k],  d->dev_constSrc[k], d->dim, d->rows);

        blend_kernel_strip<<<blocks, threads, 0, s>>>(
            d->dev_outSrc[k], d->dev_inSrc[k], d->dim, d->rows);
    }

    #pragma omp parallel for schedule(static, 1) num_threads(d->nGPU)
    for (int k = 0; k < d->nGPU; k++) {
        cudaSetDevice(d->deviceId[k]);

        cudaStreamSynchronize(d->stream[k]);
        cudaGetLastError();
    }

    #pragma omp parallel for schedule(static, 1) num_threads(d->nGPU)
    for (int k = 0; k < d->nGPU; k++) {
        float *t = d->dev_inSrc[k];
        d->dev_inSrc[k]  = d->dev_outSrc[k];
        d->dev_outSrc[k] = t;
    }

    if (d->peerEnabled) {
        heat_multi_opt_exchange_peer(d);
    } else {
        heat_multi_opt_exchange_host(d);
    }

    #pragma omp parallel for schedule(static, 1) num_threads(d->nGPU)
    for (int k = 0; k < d->nGPU; k++) {
        cudaSetDevice(d->deviceId[k]);

        cudaStream_t s = d->stream[k];
        cudaMemcpyAsync(&d->dev_inSrc[k][0],
                        d->dev_topHalo[k], d->row_bytes,
                        cudaMemcpyDeviceToDevice, s);
        cudaMemcpyAsync(&d->dev_inSrc[k][(d->rows + 1) * d->dim],
                        d->dev_botHalo[k], d->row_bytes,
                        cudaMemcpyDeviceToDevice, s);
    }

    #pragma omp parallel for schedule(static, 1) num_threads(d->nGPU)
    for (int k = 0; k < d->nGPU; k++) {
        cudaSetDevice(d->deviceId[k]);
        cudaStreamSynchronize(d->stream[k]);
        cudaGetLastError();
    }
}

static float heat_run_multi_gpu_opt(int dim, int nGPU, const int *deviceId, int nFrames, bool verbose)
{
    HeatDataMultiOpt d;
    heat_multi_opt_init(&d, dim, nGPU, deviceId);
    if (d.nGPU != nGPU) return -1.0f;

    CUDA_CHECK(cudaSetDevice(deviceId[0]));
    CUDA_CHECK(cudaEventRecord(d.start, 0));
    for (int f = 0; f < nFrames; ++f) {
        for (int i = 0; i < HEAT_STEPS_PER_FRAME; ++i) {
            heat_multi_opt_run_frame(&d);
        }
    }
    CUDA_CHECK(cudaSetDevice(deviceId[0]));
    CUDA_CHECK(cudaEventRecord(d.stop, 0));
    CUDA_CHECK(cudaEventSynchronize(d.stop));

    float totalMs = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&totalMs, d.start, d.stop));
    float avgMs = totalMs / (float)nFrames;

    if (verbose)
        printf("[heat %dGPU opt] dim=%d, frames=%d, avg frame = %.3f ms (%.3f ms/step)\n",
               nGPU, dim, nFrames, avgMs, avgMs / HEAT_STEPS_PER_FRAME);

    heat_multi_opt_free(&d);
    return avgMs;
}

void test_heat_multi_gpu_opt_table()
{
    int actualCount = 0;
    CUDA_CHECK(cudaGetDeviceCount(&actualCount));
    printf("GPUs available: %d\n", actualCount);

    const int nGPUs[] = { 1, 2, 4 };
    const int nGPUn   = sizeof(nGPUs) / sizeof(nGPUs[0]);
    const int dims[]  = { 64, 128, 256, 512, 1024, 2048, 4096 };
    const int nDims   = sizeof(dims) / sizeof(dims[0]);
    const int frames  = 5;

    int maxGPU = 0;
    for (int i = 0; i < nGPUn; i++) if (nGPUs[i] > maxGPU) maxGPU = nGPUs[i];
    int *devIds = new int[maxGPU];
    for (int i = 0; i < maxGPU; i++) devIds[i] = i;

    FILE *csv = fopen("heat_multi_gpu_results.csv", "w");
    if (!csv) {
        fprintf(stderr, "Cannot open heat_multi_gpu_results.csv for writing\n");
    } else {
        fprintf(csv, "DIM,nGPU,frame_ms,step_ms,speedup,efficiency\n");
    }

    printf("\n=== Heat equation, multi-GPU OPT (peer async + streams) ===\n");
    printf("%6s | %6s | %12s | %12s | %10s | %10s\n",
           "DIM", "nGPU", "frame [ms]", "step [ms]", "speedup", "efficiency");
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
            float ms = heat_run_multi_gpu_opt(dim, ng, devIds, frames, false);
            if (g == 0) t1 = ms;
            float speedup = (ms > 0 && t1 > 0) ? t1 / ms : 0.0f;
            float eff     = (ng > 0) ? speedup / ng : 0.0f;
            float stepMs  = ms / HEAT_STEPS_PER_FRAME;

            printf("%6d | %6d | %12.3f | %12.3f | %10.3f | %10.3f\n",
                   dim, ng, ms, stepMs, speedup, eff);

            if (csv) {
                fprintf(csv, "%d,%d,%.6f,%.6f,%.6f,%.6f\n",
                        dim, ng, ms, stepMs, speedup, eff);
            }
        }
        printf("-------+--------+--------------+--------------+------------+------------\n");
    }

    if (csv) fclose(csv);

    delete[] devIds;
}

#pragma endregion


int main (int argc, char* argv[])
{
    test_heat_multi_gpu_opt_table();
    return 0;
}