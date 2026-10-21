#include <stdio.h>

#include "example/common/book.h"
#include "example/common/cpu_bitmap.h"
#include "example/common/cpu_anim.h"

#define N 20

#define DIM 1024
#define PI 3.1415926535897932f

#define INF 2e10f
#define rnd( x ) (x * rand() / RAND_MAX)
#define SPHERES 2000

#define MAX_TEMP 1.0f
#define MIN_TEMP 0.0001f
#define SPEED 0.25f


#pragma region Chapter 3

__global__ void add (int a, int b, int* c)
{
    *c = a + b;
}

void testAdd()
{

    int c;
    int *dev_c;
    HANDLE_ERROR( cudaMalloc( (void**)&dev_c, sizeof(int) ) );
    
    int a = 3;
    int b = 4;
    
    add<<<1,1>>>(a, b, dev_c);
    
    HANDLE_ERROR( cudaMemcpy( &c, dev_c, sizeof(int), cudaMemcpyDeviceToHost) );
    
    printf("%d + %d = %d\n", a, b, c);
    cudaFree(dev_c);
}


void viewDeviceProps()
{
    int count;
    HANDLE_ERROR( cudaGetDeviceCount(&count) );
    printf("Device count: %d\n", count);
    
    cudaDeviceProp prop;
    for (int i = 0; i < count; i++)
    {
        HANDLE_ERROR( cudaGetDeviceProperties( &prop, i) );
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
        cudaDeviceGetAttribute(&kernelTimeout, cudaDevAttrKernelExecTimeout , i);
        printf("kernelExecTimeoutEnabled: %d\n", kernelTimeout);
        
        printf("\n");
    }
}

void filterDevices()
{
    
    int dev;
    HANDLE_ERROR( cudaGetDevice(&dev) );
    printf("Current device id: %d\n", dev);
    
    int count;
    HANDLE_ERROR( cudaGetDeviceCount(&count) );
    
    cudaDeviceProp prop;
    memset(&prop, 0, sizeof(cudaDeviceProp));
    prop.major = 1;
    prop.minor = 3;
    
    HANDLE_ERROR( cudaChooseDevice(&dev, &prop) );
    printf("Filtered device id: %d\n", dev);

    HANDLE_ERROR( cudaSetDevice(dev));
}

#pragma endregion


#pragma region Chapter 4

__global__ void addVectors(int* a, int* b, int* c)
{
    int tid = blockIdx.x;
    if (tid < N)
    {
        c[tid] = a[tid] + b[tid];
    }
}

void parallelExample()
{
    int a[N];
    int b[N];
    int c[N];
    int *dev_a;
    int *dev_b;
    int *dev_c;

    HANDLE_ERROR( cudaMalloc( (void**)&dev_a, N*sizeof(int) ) );
    HANDLE_ERROR( cudaMalloc( (void**)&dev_b, N*sizeof(int) ) );
    HANDLE_ERROR( cudaMalloc( (void**)&dev_c, N*sizeof(int) ) );

    for (int i = 0; i < N; i++)
    {
        a[i] = -i;
        b[i] = i*i;
    }
    

    HANDLE_ERROR( cudaMemcpy( dev_a, a, N*sizeof(int), cudaMemcpyHostToDevice) );
    HANDLE_ERROR( cudaMemcpy( dev_b, b, N*sizeof(int), cudaMemcpyHostToDevice) );
    
    
    addVectors<<<N,1>>> (dev_a, dev_b, dev_c);
    
    HANDLE_ERROR( cudaMemcpy( c, dev_c, N*sizeof(int), cudaMemcpyDeviceToHost) );

    for (int i = 0; i < N; i++)
    {
        printf("%d + %d = %d\n", a[i], b[i], c[i]);
    }


    cudaFree(dev_a);
    cudaFree(dev_b);
    cudaFree(dev_c);
}


struct cuComplex
{
    float r;
    float i;

    __device__ cuComplex (float a, float b) : r(a), i(b) {}

    __device__ float magnitude2( void )
    { 
        return r*r + i*i;
    }

    __device__ cuComplex operator*(const cuComplex& a)
    {
        return cuComplex(r*a.r-i*a.i, i*a.r+r*a.i);
    }

    __device__ cuComplex operator+(const cuComplex& a)
    {
        return cuComplex(r+a.r, i+a.i);
    }
};


__device__ int julia(int x, int y)
{
    const float scale = 1.5;
    float jx = scale * (float)(DIM/2 - x)/(DIM/2);
    float jy = scale * (float)(DIM/2 - y)/(DIM/2);

    cuComplex c(-0.8, 0.156);
    cuComplex a(jx, jy);

    int i = 0;
    for (i = 0; i < 200; i++)
    {
        a = a * a + c;
        if (a.magnitude2() > 1000)
            return 0;
    }

    return 1;
}


__global__ void kernel(unsigned char* ptr)
{
    int x = blockIdx.x;
    int y = blockIdx.y;
    int offset = x + y * gridDim.x;

    int juliaValue = julia(x, y);
    ptr[offset*4 + 0] = 255 * juliaValue;
    ptr[offset*4 + 1] = 20;
    ptr[offset*4 + 2] = 20;
    ptr[offset*4 + 3] = 255;
}

void fractalExample()
{
    CPUBitmap bitmap (DIM, DIM);
    unsigned char *dev_bitmap;
    
    HANDLE_ERROR( cudaMalloc( (void**)&dev_bitmap, bitmap.image_size() ) );
    
    dim3 grid(DIM, DIM);
    kernel<<<grid,1>>>(dev_bitmap);
    
    HANDLE_ERROR( cudaMemcpy( bitmap.get_ptr(),
        dev_bitmap,
        bitmap.image_size(),
        cudaMemcpyDeviceToHost ) );
    
    bitmap.display_and_exit();
    
    cudaFree(dev_bitmap);
}


#pragma endregion

#pragma region Chapter 5

//========== test blocks and threads ================

__global__ void addVectors_threads(int* a, int* b, int* c)
{
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    while (tid < N)
    {
        c[tid] = a[tid] + b[tid];
        tid += blockDim.x * gridDim.x;
    }
}

void parallelExample_threads()
{
    int a[N];
    int b[N];
    int c[N];
    int *dev_a;
    int *dev_b;
    int *dev_c;

    HANDLE_ERROR( cudaMalloc( (void**)&dev_a, N*sizeof(int) ) );
    HANDLE_ERROR( cudaMalloc( (void**)&dev_b, N*sizeof(int) ) );
    HANDLE_ERROR( cudaMalloc( (void**)&dev_c, N*sizeof(int) ) );

    for (int i = 0; i < N; i++)
    {
        a[i] = -i;
        b[i] = i*i;
    }
    

    HANDLE_ERROR( cudaMemcpy( dev_a, a, N*sizeof(int), cudaMemcpyHostToDevice) );
    HANDLE_ERROR( cudaMemcpy( dev_b, b, N*sizeof(int), cudaMemcpyHostToDevice) );
    
    
    addVectors_threads<<<128,128>>> (dev_a, dev_b, dev_c);
    
    HANDLE_ERROR( cudaMemcpy( c, dev_c, N*sizeof(int), cudaMemcpyDeviceToHost) );

    for (int i = 0; i < N; i++)
    {
        printf("%d + %d = %d\n", a[i], b[i], c[i]);
    }


    cudaFree(dev_a);
    cudaFree(dev_b);
    cudaFree(dev_c);
}

//========== test animation ================

struct DataBlock
{
    unsigned char *dev_bitmap;
    CPUAnimBitmap *bitmap;
};

void cleanup (DataBlock *d)
{
    cudaFree(d->dev_bitmap);
}

__global__ void animationKernel(unsigned char *ptr, int ticks)
{
	int x = threadIdx.x + blockIdx.x * blockDim.x;
	int y = threadIdx.y + blockIdx.y * blockDim.y;
	int offset = x + y * blockDim.x * gridDim.x;
	
	// now calculate the value at that position
	float fx = x - DIM/2;
	float fy = y - DIM/2;
	float d = sqrtf( fx * fx + fy * fy );

    /*
	unsigned char grey = (unsigned char) (128.0f + 127.0f * cos(d/10.0f - ticks / 7.0f) / (d / 10.0f + 1.0f));
    ptr[offset*4 + 0] = grey;
	ptr[offset*4 + 1] = grey;
	ptr[offset*4 + 2] = grey;
	ptr[offset*4 + 3] = 255;
    */

    unsigned char turquoise = (unsigned char)(80.0f + 175.0f * cosf(d/10.0f - ticks/7.0f) / (d/10.0f + 1.0f));

    ptr[offset*4 + 0] = turquoise * 0.2f;
    ptr[offset*4 + 1] = turquoise;
    ptr[offset*4 + 2] = turquoise * 0.9f;
    ptr[offset*4 + 3] = 255;
}

void generate_frame(DataBlock *d, int ticks)
{
    dim3 blocks(DIM/16, DIM/16);
    dim3 threads(16, 16);
    
    animationKernel<<<blocks,threads>>> (d->dev_bitmap, ticks);

    HANDLE_ERROR( cudaMemcpy( d->bitmap->get_ptr(), d->dev_bitmap, d->bitmap->image_size(), cudaMemcpyDeviceToHost));
}

void testAnimation()
{
    DataBlock data;
    CPUAnimBitmap bitmap(DIM, DIM, &data);
    data.bitmap = &bitmap;

    HANDLE_ERROR( cudaMalloc( (void**)&data.dev_bitmap, bitmap.image_size()));

    bitmap.anim_and_exit( (void (*)(void*,int))generate_frame, (void (*)(void*))cleanup );
}

//========== test dot product ================

#define imin(a,b) (a<b?a:b)

const int M = 33 * 1024;
const int threadsPerBlock = 256;
const int blocksPerGrid = imin(32, (M+threadsPerBlock-1)/threadsPerBlock);

__global__ void dot (float *a, float *b, float *c)
{
    __shared__ float cache[threadsPerBlock];
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    int cacheIndex = threadIdx.x;
    float temp = 0;
    while (tid < M)
    {
        temp += a[tid] * b[tid];
        tid += blockDim.x * gridDim.x;
    }

    cache[cacheIndex] = temp;

    __syncthreads();

    int i = blockDim.x/2;
    while (i != 0)
    {
        if (cacheIndex < i)
            cache[cacheIndex] += cache[cacheIndex + i];
        __syncthreads();
        i /= 2;
    }

    if (cacheIndex == 0)
        c[blockIdx.x] = cache[0];
}

void testDotProduct()
{
    float *a, *b, c, *partial_c;
    float *dev_a, *dev_b, *dev_partial_c;

    a = (float *)malloc(M*sizeof(float));
    b = (float *)malloc(M*sizeof(float));
    partial_c = (float *)malloc(blocksPerGrid*sizeof(float));

	HANDLE_ERROR(cudaMalloc((void**)&dev_a, M*sizeof(float)));
	HANDLE_ERROR(cudaMalloc((void**)&dev_b, M*sizeof(float)));
	HANDLE_ERROR(cudaMalloc((void**)&dev_partial_c, blocksPerGrid*sizeof(float)));
	
	for(int i=0; i<M; i++)
    {
		a[i] = i;
		b[i] = i*2;
	}
	
	
	HANDLE_ERROR(cudaMemcpy(dev_a, a, M*sizeof(float), cudaMemcpyHostToDevice));
	HANDLE_ERROR(cudaMemcpy(dev_b, b, M*sizeof(float), cudaMemcpyHostToDevice));
	
	dot<<<blocksPerGrid, threadsPerBlock>>>(dev_a, dev_b, dev_partial_c);
	
	HANDLE_ERROR(cudaMemcpy(partial_c, dev_partial_c, blocksPerGrid*sizeof(float), cudaMemcpyDeviceToHost));
	
	c = 0;
	for(int i=0; i<blocksPerGrid; i++) {
		c += partial_c[i];
	}
	
	#define sum_squares(x) (x*(x+1)*(2*x+1)/6)
	printf("Does GPU value %.6g = %.6g?\n", c, 2*sum_squares((float)(M-1)));
	
	cudaFree(dev_a);
	cudaFree(dev_b);
	cudaFree(dev_partial_c);
	
	free(a);
	free(b);
	free(partial_c);
}

//========== test shared raster ================

__global__ void bitmapKernel( unsigned char *ptr ) {

	int x = threadIdx.x + blockIdx.x * blockDim.x;
	int y = threadIdx.y + blockIdx.y * blockDim.y;
	int offset = x + y * blockDim.x * gridDim.x;

	__shared__ float shared[16][16];
	

	const float period = 128.0f;
	
	shared[threadIdx.x][threadIdx.y] = 
			255 * (sinf(x*2.0f*PI/ period) + 1.0f) *
                (sinf(y*2.0f*PI/ period) + 1.0f) / 4.0f;
	
	__syncthreads();
	
	ptr[offset*4 + 0] = 0;
	ptr[offset*4 + 1] = shared[15-threadIdx.x][15-threadIdx.y];
	ptr[offset*4 + 2] = shared[15-threadIdx.x][15-threadIdx.y];
	ptr[offset*4 + 3] = 255;
}


void testSharedRaster()
{
    CPUBitmap bitmap( DIM, DIM );
	unsigned char *dev_bitmap;

	HANDLE_ERROR( cudaMalloc( (void**)&dev_bitmap, bitmap.image_size() ) );

	dim3 grids( DIM/16, DIM/16 );
	dim3 threads(16,16);
	
	bitmapKernel<<<grids,threads>>>( dev_bitmap );

	HANDLE_ERROR( cudaMemcpy( bitmap.get_ptr(), 
                dev_bitmap, 
                bitmap.image_size(), 
                cudaMemcpyDeviceToHost ) );
	bitmap.display_and_exit();

	HANDLE_ERROR( cudaFree( dev_bitmap ) );
}

#pragma endregion

#pragma region Chapter 6

struct Sphere
{
	float r,b,g;
	float radius;
	float x,y,z;
	__device__ float hit(float ox, float oy, float *n)
    {
		float dx = ox - x;
		float dy = oy - y;
		if(dx*dx + dy*dy < radius*radius) {
			float dz = sqrtf( radius*radius - dx*dx - dy*dy);
			*n = dz / sqrtf( radius*radius );
			return dz + z;
		}
		return -INF;
	}
};

__constant__ Sphere s[SPHERES];

__global__ void spheresKernel_constant(unsigned char* ptr )
{
	int x = threadIdx.x + blockIdx.x * blockDim.x;
	int y = threadIdx.y + blockIdx.y * blockDim.y;
	int offset = x + y * blockDim.x * gridDim.x;
	float ox = (x - DIM/2);
	float oy = (y - DIM/2);
	
	float r=0, g=0, b=0;
	float maxz = -INF;
	for(int i=0; i<SPHERES; i++)
    {
		float n;
		float t = s[i].hit(ox, oy, &n);
		if(t > maxz)
        {
			float fscale = n;
			r = s[i].r * fscale;
			g = s[i].g * fscale;
			b = s[i].b * fscale;
			maxz = t;
		}
	}
	
	ptr[offset*4 + 0] = (int)(r * 255);
	ptr[offset*4 + 1] = (int)(g * 255);
	ptr[offset*4 + 2] = (int)(b * 255);
	ptr[offset*4 + 3] = 255;
}
__global__ void spheresKernel(unsigned char* ptr, Sphere *spheres)
{
	int x = threadIdx.x + blockIdx.x * blockDim.x;
	int y = threadIdx.y + blockIdx.y * blockDim.y;
	int offset = x + y * blockDim.x * gridDim.x;
	float ox = (x - DIM/2);
	float oy = (y - DIM/2);
	
	float r=0, g=0, b=0;
	float maxz = -INF;
	for(int i=0; i<SPHERES; i++)
    {
		float n;
		float t = spheres[i].hit(ox, oy, &n);
		if(t > maxz)
        {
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

void testSpheres_constant()
{
	cudaEvent_t start, stop;
	HANDLE_ERROR( cudaEventCreate( &start ) );
	HANDLE_ERROR( cudaEventCreate( &stop ) );
	
	CPUBitmap bitmap( DIM, DIM );
	unsigned char *dev_bitmap;
	
	HANDLE_ERROR( cudaMalloc( (void**)&dev_bitmap, bitmap.image_size() ) );
	
	Sphere *temp_s = (Sphere*)malloc( sizeof(Sphere) * SPHERES );
	
	for(int i=0; i<SPHERES; i++) {
		temp_s[i].r = rnd( 1.0f );
		temp_s[i].g = rnd( 1.0f );
		temp_s[i].b = rnd( 1.0f );
		temp_s[i].x = rnd( 1000.0f ) - 500;
		temp_s[i].y = rnd( 1000.0f ) - 500;
		temp_s[i].z = rnd( 1000.0f ) - 500;
		temp_s[i].radius = rnd( 100.0f ) + 20;
	}
	
	HANDLE_ERROR( cudaMemcpyToSymbol(s, temp_s, sizeof(Sphere) * SPHERES ) );
	free( temp_s );
	
	dim3 grids(DIM/16, DIM/16);
	dim3 threads(16, 16);
    HANDLE_ERROR( cudaEventRecord( start, 0 ) );
	spheresKernel_constant<<<grids,threads>>>(dev_bitmap);
	
	HANDLE_ERROR( cudaEventRecord( stop, 0 ) );
	HANDLE_ERROR( cudaEventSynchronize( stop ) );
	
	float elapsedTime;
	HANDLE_ERROR( cudaEventElapsedTime( &elapsedTime, start, stop ) );
	printf( "Time to generate: %3.1f ms\n", elapsedTime);
	
	HANDLE_ERROR( cudaEventDestroy( start ) );
	HANDLE_ERROR( cudaEventDestroy( stop ) );
	
	HANDLE_ERROR( cudaMemcpy( bitmap.get_ptr(), dev_bitmap, bitmap.image_size(), cudaMemcpyDeviceToHost ) );
	bitmap.display_and_exit();
	
	cudaFree( dev_bitmap );	
}

void testSpheres()
{
	cudaEvent_t start, stop;
	HANDLE_ERROR( cudaEventCreate( &start ) );
	HANDLE_ERROR( cudaEventCreate( &stop ) );
	
	CPUBitmap bitmap( DIM, DIM );
	unsigned char *dev_bitmap;
    Sphere *spheres;
	
	HANDLE_ERROR( cudaMalloc( (void**)&dev_bitmap, bitmap.image_size() ) );
	HANDLE_ERROR( cudaMalloc( (void**)&spheres, sizeof(Sphere)*SPHERES ) );
	
	Sphere *temp_s = (Sphere*)malloc( sizeof(Sphere) * SPHERES );
	
	for(int i=0; i<SPHERES; i++) {
		temp_s[i].r = rnd( 1.0f );
		temp_s[i].g = rnd( 1.0f );
		temp_s[i].b = rnd( 1.0f );
		temp_s[i].x = rnd( 1000.0f ) - 500;
		temp_s[i].y = rnd( 1000.0f ) - 500;
		temp_s[i].z = rnd( 1000.0f ) - 500;
		temp_s[i].radius = rnd( 100.0f ) + 20;
	}
	
    HANDLE_ERROR( cudaMemcpy(spheres, temp_s, sizeof(Sphere) * SPHERES, cudaMemcpyHostToDevice) );
	
	dim3 grids(DIM/16, DIM/16);
	dim3 threads(16, 16);
    HANDLE_ERROR( cudaEventRecord( start, 0 ) );
	spheresKernel<<<grids,threads>>>(dev_bitmap, spheres);
	
	HANDLE_ERROR( cudaEventRecord( stop, 0 ) );
	HANDLE_ERROR( cudaEventSynchronize( stop ) );
	
	float elapsedTime;
	HANDLE_ERROR( cudaEventElapsedTime( &elapsedTime, start, stop ) );
	printf( "Time to generate: %3.1f ms\n", elapsedTime);
	
	HANDLE_ERROR( cudaEventDestroy( start ) );
	HANDLE_ERROR( cudaEventDestroy( stop ) );
	
	HANDLE_ERROR( cudaMemcpy( bitmap.get_ptr(), dev_bitmap, bitmap.image_size(), cudaMemcpyDeviceToHost ) );
	bitmap.display_and_exit();
	
	cudaFree( dev_bitmap );	
    cudaFree( spheres );
}

#pragma endregion


#pragma region Chapter 7

struct DataBlock_heat 
{
	unsigned char	*output_bitmap;
	float			*dev_inSrc;
	float			*dev_outSrc;
	float			*dev_constSrc;
	CPUAnimBitmap	*bitmap;
	cudaEvent_t		start, stop;
	float			totalTime;
	float			frames;

    cudaTextureObject_t texIn;
    cudaTextureObject_t texOut;
    cudaTextureObject_t texConstSrc;
    bool isTex2D;
};

__global__ void blend_kernel( float *outSrc, const float *inSrc )
{
	int x = threadIdx.x + blockIdx.x * blockDim.x;
	int y = threadIdx.y + blockIdx.y * blockDim.y;
	int offset = x + y * blockDim.x * gridDim.x;
	
	int left = offset - 1;
	int right = offset + 1;
	if(x == 0) left++;
	if(x == DIM-1) right--;
	
	int top = offset - DIM;
	int bottom = offset + DIM;
	if(y == 0) top += DIM;
	if(y == DIM-1) bottom -= DIM;
	
	outSrc[offset] = inSrc[offset] + SPEED * (inSrc[top] + inSrc[bottom] + inSrc[left] + inSrc[right] - inSrc[offset] * 4);
}
__global__ void blend_kernel_tex( float *dst, const cudaTextureObject_t tex )
{
	int x = threadIdx.x + blockIdx.x * blockDim.x;
	int y = threadIdx.y + blockIdx.y * blockDim.y;
	int offset = x + y * blockDim.x * gridDim.x;
	
	int left = offset - 1;
	int right = offset + 1;
	if(x == 0) left++;
	if(x == DIM-1) right--;
	
	int top = offset - DIM;
	int bottom = offset + DIM;
	if(y == 0) top += DIM;
	if(y == DIM-1) bottom -= DIM;
    
    float t, l, c, r, b;
    t = tex1Dfetch<float>(tex, top);
    l = tex1Dfetch<float>(tex, left);
    c = tex1Dfetch<float>(tex, offset);
    r = tex1Dfetch<float>(tex, right);
    b = tex1Dfetch<float>(tex, bottom);
    

    dst[offset] = c + SPEED * (t + b + r + l - 4 * c);
}
__global__ void blend_kernel_tex2D( float *dst, const cudaTextureObject_t tex )
{
	int x = threadIdx.x + blockIdx.x * blockDim.x;
	int y = threadIdx.y + blockIdx.y * blockDim.y;
	int offset = x + y * blockDim.x * gridDim.x;
	
    float t, l, c, r, b;
    t = tex2D<float>(tex, x, y-1);
    l = tex2D<float>(tex, x-1, y);
    c = tex2D<float>(tex, x, y);
    r = tex2D<float>(tex, x+1, y);
    b = tex2D<float>(tex, x, y+1);

    dst[offset] = c + SPEED * (t + b + r + l - 4 * c);
}

__global__ void copy_const_kernel ( float *iptr, const float *cptr ) 
{
	int x = threadIdx.x + blockIdx.x * blockDim.x;
	int y = threadIdx.y + blockIdx.y * blockDim.y;
	int offset = x + y * blockDim.x * gridDim.x;
	
	if(cptr[offset] != 0) iptr[offset] = cptr[offset];
}
__global__ void copy_const_kernel_tex ( float *iptr, const cudaTextureObject_t& texConstSrc ) 
{
	int x = threadIdx.x + blockIdx.x * blockDim.x;
	int y = threadIdx.y + blockIdx.y * blockDim.y;
	int offset = x + y * blockDim.x * gridDim.x;
	
    float c = tex1Dfetch<float>(texConstSrc, offset);
    if (c != 0)
        iptr[offset] = c;
}
__global__ void copy_const_kernel_tex2D ( float *iptr, const cudaTextureObject_t& texConstSrc ) 
{
	int x = threadIdx.x + blockIdx.x * blockDim.x;
	int y = threadIdx.y + blockIdx.y * blockDim.y;
	int offset = x + y * blockDim.x * gridDim.x;
	
    float c = tex2D<float>(texConstSrc, x, y);
    if (c != 0)
        iptr[offset] = c;
}

void anim_gpu( DataBlock_heat *d, int ticks ) 
{
	HANDLE_ERROR( cudaEventRecord( d->start, 0 ) );
	dim3 blocks(DIM/16,DIM/16);
	dim3 threads(16,16);
	CPUAnimBitmap *bitmap = d->bitmap;
	
	for(int i=0; i<90; i++)
    {
		copy_const_kernel<<<blocks,threads>>>(d->dev_inSrc,d->dev_constSrc);
		blend_kernel<<<blocks,threads>>>(d->dev_outSrc,d->dev_inSrc);
		swap( d->dev_inSrc, d->dev_outSrc );
	}
	float_to_color<<<blocks,threads>>>( d->output_bitmap, d->dev_inSrc );
	
	HANDLE_ERROR( cudaMemcpy( bitmap->get_ptr(), d->output_bitmap, bitmap->image_size(), cudaMemcpyDeviceToHost ) );
	HANDLE_ERROR( cudaEventRecord( d->stop, 0 ) );
	HANDLE_ERROR( cudaEventSynchronize( d->stop ) );
	float elapsedTime;
	HANDLE_ERROR( cudaEventElapsedTime( &elapsedTime, d->start, d->stop ) );
	
	d->totalTime += elapsedTime;
	++d->frames;
	printf("Average time per frame: %3.1f ms\n", d->totalTime/d->frames);
}

void anim_gpu_tex( DataBlock_heat *d, int ticks ) 
{
	HANDLE_ERROR( cudaEventRecord( d->start, 0 ) );
	dim3 blocks(DIM/16,DIM/16);
	dim3 threads(16,16);
	CPUAnimBitmap *bitmap = d->bitmap;
	
    bool dstOut = true;
	for(int i=0; i<90; i++)
    {
        float *in, *out;
        cudaTextureObject_t tex;
        if (dstOut)
        {
            in = d->dev_inSrc;
            out = d->dev_outSrc;
            tex = d->texIn;
        }
        else 
        {
            out = d->dev_inSrc;
            in = d->dev_outSrc;
            tex = d->texOut;
        }

        if (d->isTex2D)
        {
            copy_const_kernel_tex2D<<<blocks,threads>>>(in, d->texConstSrc);
            blend_kernel_tex2D<<<blocks,threads>>>(out, tex);
        }
        else
        {
            copy_const_kernel_tex<<<blocks,threads>>>(in, d->texConstSrc);
            blend_kernel_tex<<<blocks,threads>>>(out, tex);
        }
		dstOut = !dstOut;
	}
	float_to_color<<<blocks,threads>>>( d->output_bitmap, d->dev_inSrc );
	
	HANDLE_ERROR( cudaMemcpy( bitmap->get_ptr(), d->output_bitmap, bitmap->image_size(), cudaMemcpyDeviceToHost ) );
	HANDLE_ERROR( cudaEventRecord( d->stop, 0 ) );
	HANDLE_ERROR( cudaEventSynchronize( d->stop ) );
	float elapsedTime;
	HANDLE_ERROR( cudaEventElapsedTime( &elapsedTime, d->start, d->stop ) );
	
	d->totalTime += elapsedTime;
	++d->frames;
	printf("Average time per frame: %3.1f ms\n", d->totalTime/d->frames);
}

void anim_exit( DataBlock_heat *d ) 
{
    cudaDestroyTextureObject(d->texIn);
    cudaDestroyTextureObject(d->texOut);
    cudaDestroyTextureObject(d->texConstSrc);
	cudaFree( d->dev_inSrc );
	cudaFree( d->dev_outSrc );
	cudaFree( d->dev_constSrc );
	
	HANDLE_ERROR( cudaEventDestroy( d->start ) );
	HANDLE_ERROR( cudaEventDestroy( d->stop ) ); 
}

void test_heat_animation ()
{
	DataBlock_heat	data;
	CPUAnimBitmap bitmap( DIM, DIM, &data );
	data.bitmap = &bitmap;
	data.totalTime = 0;
	data.frames = 0;
	HANDLE_ERROR( cudaEventCreate( &data.start ) );
	HANDLE_ERROR( cudaEventCreate( &data.stop ) );
	
	HANDLE_ERROR( cudaMalloc( (void**)&data.output_bitmap, bitmap.image_size() ) );
	
	// assume float == 4 chars in size (ie., rgba)
    HANDLE_ERROR( cudaMalloc( (void**)&data.dev_inSrc, bitmap.image_size() ) );
	HANDLE_ERROR( cudaMalloc( (void**)&data.dev_outSrc, bitmap.image_size() ) );
	HANDLE_ERROR( cudaMalloc( (void**)&data.dev_constSrc, bitmap.image_size() ) );
    
	float *temp = (float*)malloc( bitmap.image_size() );
	for(int i=0; i<DIM*DIM; i++){
		temp[i] = 0;
		int x = i % DIM;
		int y = i / DIM;
		if((x>300) && (x<600) && (y>310) && (y<601))
			temp[i] = MAX_TEMP;
	}
	temp[DIM*100+100] = (MAX_TEMP + MIN_TEMP)/2;
	temp[DIM*700+100] = MIN_TEMP;
	temp[DIM*300+300] = MIN_TEMP;
	temp[DIM*200+700] = MIN_TEMP;
	for(int y=800; y<900; y++){
		for(int x=400; x<500; x++){
			temp[x+y*DIM] = MIN_TEMP;
		}
	}

    HANDLE_ERROR( cudaMemcpy( data.dev_constSrc, temp, bitmap.image_size(), cudaMemcpyHostToDevice ) );

	for(int y=800; y<DIM; y++){
		for(int x=0; x<200; x++){
			temp[x+y*DIM] = MAX_TEMP;
		}
	}

    HANDLE_ERROR( cudaMemcpy( data.dev_inSrc, temp, bitmap.image_size(), cudaMemcpyHostToDevice ) );
	free( temp );
	
    bitmap.anim_and_exit( (void (*)(void*,int))anim_gpu, (void (*)(void*))anim_exit );
}


void test_heat_animation_tex (const bool isTex2D)
{
	DataBlock_heat	data;
	CPUAnimBitmap bitmap( DIM, DIM, &data );
	data.bitmap = &bitmap;
	data.totalTime = 0;
	data.frames = 0;
    data.isTex2D = isTex2D;
	HANDLE_ERROR( cudaEventCreate( &data.start ) );
	HANDLE_ERROR( cudaEventCreate( &data.stop ) );
	
	HANDLE_ERROR( cudaMalloc( (void**)&data.output_bitmap, bitmap.image_size() ) );

    
    cudaTextureDesc texDesc = {};
    texDesc.readMode = cudaReadModeElementType;
    texDesc.filterMode = cudaFilterModePoint;
    texDesc.normalizedCoords = false;    
    texDesc.addressMode[0] = cudaAddressModeClamp;
    texDesc.addressMode[1] = cudaAddressModeClamp;

    size_t pitch;
    if (isTex2D)
    {
        HANDLE_ERROR( cudaMallocPitch( (void**)&data.dev_constSrc, &pitch, DIM * sizeof(float), DIM ) );
        HANDLE_ERROR( cudaMallocPitch( (void**)&data.dev_inSrc, &pitch, DIM * sizeof(float), DIM ) );
        HANDLE_ERROR( cudaMallocPitch( (void**)&data.dev_outSrc, &pitch, DIM * sizeof(float), DIM ) );

        cudaResourceDesc resDescConst = {};
        resDescConst.resType = cudaResourceTypePitch2D;
        resDescConst.res.pitch2D.devPtr = data.dev_constSrc;
        resDescConst.res.pitch2D.desc = cudaCreateChannelDesc<float>();
        resDescConst.res.pitch2D.width = DIM;
        resDescConst.res.pitch2D.height = DIM;
        resDescConst.res.pitch2D.pitchInBytes = pitch;
        cudaCreateTextureObject(&data.texConstSrc, &resDescConst, &texDesc, NULL);

        cudaResourceDesc resDescIn = {};
        resDescIn.resType = cudaResourceTypePitch2D;
        resDescIn.res.pitch2D.devPtr = data.dev_inSrc;
        resDescIn.res.pitch2D.desc = cudaCreateChannelDesc<float>();
        resDescIn.res.pitch2D.width = DIM;
        resDescIn.res.pitch2D.height = DIM;
        resDescIn.res.pitch2D.pitchInBytes = pitch;
        cudaCreateTextureObject(&data.texIn, &resDescIn, &texDesc, NULL);

        cudaResourceDesc resDescOut = {};
        resDescOut.resType = cudaResourceTypePitch2D;
        resDescOut.res.pitch2D.devPtr = data.dev_outSrc;
        resDescOut.res.pitch2D.desc = cudaCreateChannelDesc<float>();
        resDescOut.res.pitch2D.width = DIM;
        resDescOut.res.pitch2D.height = DIM;
        resDescOut.res.pitch2D.pitchInBytes = pitch;
        cudaCreateTextureObject(&data.texOut, &resDescOut, &texDesc, NULL);
    }
    else
    {
        HANDLE_ERROR( cudaMalloc( (void**)&data.dev_inSrc, bitmap.image_size() ) );
        HANDLE_ERROR( cudaMalloc( (void**)&data.dev_outSrc, bitmap.image_size() ) );
        HANDLE_ERROR( cudaMalloc( (void**)&data.dev_constSrc, bitmap.image_size() ) );

        cudaResourceDesc resDesc = {};
        resDesc.resType = cudaResourceTypeLinear;
        resDesc.res.linear.desc = cudaCreateChannelDesc<float>();
        resDesc.res.linear.sizeInBytes = bitmap.image_size();

        resDesc.res.linear.devPtr = data.dev_constSrc;
        cudaCreateTextureObject(&data.texConstSrc, &resDesc, &texDesc, NULL);
        
        resDesc.res.linear.devPtr = data.dev_inSrc;
        cudaCreateTextureObject(&data.texIn, &resDesc, &texDesc, NULL);
        
        resDesc.res.linear.devPtr = data.dev_outSrc;
        cudaCreateTextureObject(&data.texOut, &resDesc, &texDesc, NULL);
    }
	
	float *temp = (float*)malloc( bitmap.image_size() );
	for(int i=0; i<DIM*DIM; i++){
		temp[i] = 0;
		int x = i % DIM;
		int y = i / DIM;
		if((x>300) && (x<600) && (y>310) && (y<601))
			temp[i] = MAX_TEMP;
	}
	temp[DIM*100+100] = (MAX_TEMP + MIN_TEMP)/2;
	temp[DIM*700+100] = MIN_TEMP;
	temp[DIM*300+300] = MIN_TEMP;
	temp[DIM*200+700] = MIN_TEMP;
	for(int y=800; y<900; y++){
		for(int x=400; x<500; x++){
			temp[x+y*DIM] = MIN_TEMP;
		}
	}

    if (isTex2D)
    {
        HANDLE_ERROR( cudaMemcpy2D( data.dev_constSrc, pitch, 
            temp, DIM * sizeof(float), 
            DIM * sizeof(float), DIM, 
            cudaMemcpyHostToDevice ) );
    }
    else
    {
        HANDLE_ERROR( cudaMemcpy( data.dev_constSrc, temp, bitmap.image_size(), cudaMemcpyHostToDevice ) );
    }

	for(int y=800; y<DIM; y++){
		for(int x=0; x<200; x++){
			temp[x+y*DIM] = MAX_TEMP;
		}
	}

    if (isTex2D)
    {
        HANDLE_ERROR( cudaMemcpy2D( data.dev_inSrc, pitch, 
                                    temp, DIM * sizeof(float), 
                                    DIM * sizeof(float), DIM, 
                                    cudaMemcpyHostToDevice ) );
    }
    else
    {
        HANDLE_ERROR( cudaMemcpy( data.dev_inSrc, temp, bitmap.image_size(), cudaMemcpyHostToDevice ) );
    }
    
	free( temp );
	
    bitmap.anim_and_exit( (void (*)(void*,int))anim_gpu_tex, (void (*)(void*))anim_exit );
}




#pragma endregion


#pragma region Heat_SingleGPU_Clean

#define HEAT_STEPS_PER_FRAME 90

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
    HANDLE_ERROR(cudaMalloc((void**)&d->dev_inSrc,   *img_bytes));
    HANDLE_ERROR(cudaMalloc((void**)&d->dev_outSrc,  *img_bytes));
    HANDLE_ERROR(cudaMalloc((void**)&d->dev_constSrc,*img_bytes));
    HANDLE_ERROR(cudaMalloc((void**)&d->output_bitmap, (size_t)dim * dim * 4));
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
    HANDLE_ERROR(cudaMemcpy(d->dev_constSrc, tmp_const, bytes, cudaMemcpyHostToDevice));
    HANDLE_ERROR(cudaMemcpy(d->dev_inSrc,    tmp_in,    bytes, cudaMemcpyHostToDevice));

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
    HANDLE_ERROR(cudaEventCreate(&start));
    HANDLE_ERROR(cudaEventCreate(&stop));

    // прогрев (несколько кадров без замера)
    for (int w = 0; w < 3; ++w) {
        for (int i = 0; i < HEAT_STEPS_PER_FRAME; ++i) {
            copy_const_kernel_dim<<<blocks, threads>>>(d.dev_inSrc,  d.dev_constSrc, dim);
            blend_kernel_dim    <<<blocks, threads>>>(d.dev_outSrc, d.dev_inSrc,    dim);
            float *tmp = d.dev_inSrc; d.dev_inSrc = d.dev_outSrc; d.dev_outSrc = tmp;
        }
    }
    HANDLE_ERROR(cudaDeviceSynchronize());

    float totalMs = 0.0f;
    HANDLE_ERROR(cudaEventRecord(start, 0));
    for (int f = 0; f < nFrames; ++f) {
        for (int i = 0; i < HEAT_STEPS_PER_FRAME; ++i) {

            copy_const_kernel_dim<<<blocks, threads>>>(d.dev_inSrc,  d.dev_constSrc, dim);
            blend_kernel_dim    <<<blocks, threads>>>(d.dev_outSrc, d.dev_inSrc,    dim);
            
            float *tmp = d.dev_inSrc; d.dev_inSrc = d.dev_outSrc; d.dev_outSrc = tmp;
        }
    }
    HANDLE_ERROR(cudaEventRecord(stop, 0));
    HANDLE_ERROR(cudaEventSynchronize(stop));
    HANDLE_ERROR(cudaEventElapsedTime(&totalMs, start, stop));

    HANDLE_ERROR(cudaEventDestroy(start));
    HANDLE_ERROR(cudaEventDestroy(stop));

    float avgMs = totalMs / (float)nFrames;

    if (verbose) {
        printf("[heat 1GPU] dim=%d, frames=%d, avg frame time = %.3f ms (%.3f ms/step)\n",
            dim, nFrames, avgMs, avgMs / HEAT_STEPS_PER_FRAME);
    }

    heat_free(&d);
    return avgMs;
}


void test_heat_single_gpu_table()
{
    const int dims[]       = { 64, 128, 256, 512, 1024, 2048 };
    const int nDims        = sizeof(dims) / sizeof(dims[0]);
    const int framesToAvg  = 5;

    printf("\n=== Heat equation, single GPU ===\n");
    printf("%8s | %12s | %12s\n", "DIM", "frame [ms]", "step [ms]");
    printf("---------+--------------+-------------\n");

    for (int k = 0; k < nDims; ++k) {
        int dim = dims[k];
        float ms = heat_run_single_gpu(dim, framesToAvg, /*verbose=*/false);
        printf("%8d | %12.3f | %12.3f\n", dim, ms, ms / HEAT_STEPS_PER_FRAME);
    }
    printf("\n");
}

#pragma endregion


#pragma region Heat_MultiGPU

// ============================================================
//  Теплообмен на N GPU.
//  Разбиение: полосы по строкам (rows = DIM / nGPU).
//  Каждая GPU держит (rows+2) x DIM — 2 гало-строки.
//  Обмен гало: через pinned host staging (D2H -> H2D).
//  Замер: cudaEvent вокруг цикла кадров.
// ============================================================

#define HEAT_STEPS_PER_FRAME 90

// ---- Ядра для полосы с гало ----
// буфер: (rows+2) x dim, stride = dim
// полезная область: y in [1, rows]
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
    if (dim % nGPU != 0 || dim % 16 != 0 || (dim / nGPU) % 16 != 0) {
        fprintf(stderr, "heat_multi: dim must be multiple of nGPU*16\n");
        d->nGPU = 0;
        return;
    }

    d->dim        = dim;
    d->nGPU       = nGPU;
    d->rows       = dim / nGPU;
    d->stride     = dim;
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
        cudaSetDevice(deviceId[k]);

        HANDLE_ERROR(cudaMalloc((void**)&d->dev_inSrc[k],  d->strip_bytes));
        HANDLE_ERROR(cudaMalloc((void**)&d->dev_outSrc[k], d->strip_bytes));
        HANDLE_ERROR(cudaMalloc((void**)&d->dev_constSrc[k], d->strip_bytes));
        HANDLE_ERROR(cudaMallocHost((void**)&d->host_in[k],  d->strip_bytes));
        HANDLE_ERROR(cudaMallocHost((void**)&d->host_out[k], d->strip_bytes));

        HANDLE_ERROR(cudaMemset(d->dev_inSrc[k],    0, d->strip_bytes));
        HANDLE_ERROR(cudaMemset(d->dev_outSrc[k],   0, d->strip_bytes));
        HANDLE_ERROR(cudaMemset(d->dev_constSrc[k], 0, d->strip_bytes));

        // host_in = полная полоса с гало (зеркальные границы на краях)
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
        HANDLE_ERROR(cudaMemcpy(d->dev_inSrc[k], h, d->strip_bytes, cudaMemcpyHostToDevice));

        // constSrc = та же полоса без гало
        float *hc = (float*)calloc(d->rows + 2, dim * sizeof(float));
        for (int y = 1; y <= d->rows; y++) {
            int gy = k * d->rows + (y - 1);
            memcpy(&hc[y * dim], &full_const[gy * dim], dim * sizeof(float));
        }
        HANDLE_ERROR(cudaMemcpy(d->dev_constSrc[k], hc, d->strip_bytes, cudaMemcpyHostToDevice));
        free(hc);
    }

    free(full_const);
    free(full_in);

    cudaSetDevice(d->deviceId[0]);
    HANDLE_ERROR(cudaEventCreate(&d->start));
    HANDLE_ERROR(cudaEventCreate(&d->stop));
}

// ---- Освобождение ----
static void heat_multi_free(HeatDataMulti *d)
{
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

// ---- Обмен гало через pinned host staging ----
static void heat_multi_exchange_halos(HeatDataMulti *d)
{
    const int dim = d->dim, rows = d->rows;

    // 1) Забрать с каждой GPU ПОЛЕЗНЫЕ граничные строки (y=1 и y=rows) в host_in
    //    (копируем всю полосу — проще; для оптимизации можно только 2 строки)
    for (int k = 0; k < d->nGPU; k++) {
        cudaSetDevice(d->deviceId[k]);
        HANDLE_ERROR(cudaMemcpy(d->host_in[k], d->dev_inSrc[k],
                                d->strip_bytes, cudaMemcpyDeviceToHost));
    }

    // 2) Собрать новые гало-строки в host_out, зеркальные на краях
    for (int k = 0; k < d->nGPU; k++) {
        if (k > 0) {
            memcpy(&d->host_out[k][0],
                   &d->host_in[k-1][rows * dim], dim * sizeof(float));
        } else {
            memcpy(&d->host_out[k][0],
                   &d->host_in[k][1 * dim], dim * sizeof(float));
        }
        if (k < d->nGPU - 1) {
            memcpy(&d->host_out[k][(rows + 1) * dim],
                   &d->host_in[k+1][1 * dim], dim * sizeof(float));
        } else {
            memcpy(&d->host_out[k][(rows + 1) * dim],
                   &d->host_in[k][rows * dim], dim * sizeof(float));
        }
    }

    // 3) Залить обратно только 2 гало-строки
    for (int k = 0; k < d->nGPU; k++) {
        cudaSetDevice(d->deviceId[k]);
        HANDLE_ERROR(cudaMemcpy(&d->dev_inSrc[k][0],
                                &d->host_out[k][0], dim * sizeof(float),
                                cudaMemcpyHostToDevice));
        HANDLE_ERROR(cudaMemcpy(&d->dev_inSrc[k][(rows + 1) * dim],
                                &d->host_out[k][(rows + 1) * dim], dim * sizeof(float),
                                cudaMemcpyHostToDevice));
    }
}

// ---- Один шаг (copy_const + blend + обмен гало) ----
static void heat_multi_run_frame(HeatDataMulti *d)
{
    dim3 threads(16, 16);
    dim3 blocks((d->dim + 15) / 16, (d->rows + 2 + 15) / 16);

    #pragma omp parallel num_threads(d->nGPU)
    {
        #pragma omp for schedule(static, 1)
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
    }

    for (int k = 0; k < d->nGPU; k++) {
        cudaSetDevice(d->deviceId[k]);
        HANDLE_ERROR(cudaDeviceSynchronize());
    }
    heat_multi_exchange_halos(d);
}


static float heat_run_multi_gpu(int dim, int nGPU, const int *deviceId,
                                int nFrames, bool verbose)
{
    HeatDataMulti d = {};
    heat_multi_init(&d, dim, nGPU, deviceId);
    if (d.nGPU != nGPU) return -1.0f;

    cudaSetDevice(deviceId[0]);
    HANDLE_ERROR(cudaEventRecord(d.start, 0));
    for (int f = 0; f < nFrames; ++f) {
        for (int i = 0; i < HEAT_STEPS_PER_FRAME; ++i) {
            heat_multi_run_frame(&d);
        }
    }
    HANDLE_ERROR(cudaEventRecord(d.stop, 0));
    HANDLE_ERROR(cudaEventSynchronize(d.stop));
    HANDLE_ERROR(cudaGetLastError());

    float totalMs;
    HANDLE_ERROR(cudaEventElapsedTime(&totalMs, d.start, d.stop));
    float avgMs = totalMs / (float)nFrames;

    if (verbose)
        printf("[heat %dGPU] dim=%d, frames=%d, avg frame = %.3f ms (%.3f ms/step)\n",
            nGPU, dim, nFrames, avgMs, avgMs / HEAT_STEPS_PER_FRAME);

    heat_multi_free(&d);
    return avgMs;
}


void test_heat_multi_gpu_table()
{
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
            if (dim % ng != 0 || dim % 16 != 0 || (dim/ng) % 16 != 0) {
                printf("%6d | %6d |      skip (divisibility)\n", dim, ng);
                continue;
            }
            float ms = heat_run_multi_gpu(dim, ng, devIds, frames, false);
            if (g == 0) t1 = ms;
            float speedup = (ms > 0) ? t1 / ms : 0.0f;
            float eff     = (ng > 0) ? speedup / ng : 0.0f;
            printf("%6d | %6d | %12.3f | %12.3f | %10.3f | %10.3f\n",
                dim, ng, ms, ms / HEAT_STEPS_PER_FRAME, speedup, eff);
        }
        printf("-------+--------+--------------+--------------+------------+------------\n");
    }
    delete[] devIds;
}

#pragma endregion


int main (int argc, char* argv[])
{
    //viewDeviceProps();

    //========== laba 3 ================
    
    //parallelExample_threads();
    //testAnimation();
    //testDotProduct();
    //testSharedRaster();
    
    
    //========== laba 4 ================
    //testSpheres();
    //testSpheres_constant();


    //========== laba 5 ================
    //test_heat_animation();
    test_heat_single_gpu_table();
    //test_heat_multi_gpu_table();

    //bool isTex2D = true;
    //isTex2D = false;
    //test_heat_animation_tex(isTex2D);

    return 0;
}