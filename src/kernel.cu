#include "kernel.cuh"

// Kernel: zero out FFT bins above/below cutoff frequencies
__global__ void cutoff_kernel(cufftComplex* data, int n, float sampleRate, float cutoffHzMin, float cutoffHzMax)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    int bin = idx <= n / 2 ? idx : n - idx;
    float freq = bin * sampleRate / (float)n;

    if (freq < cutoffHzMin || freq > cutoffHzMax)
    {
        data[idx].x = 0.0f;
        data[idx].y = 0.0f;
    }
}

// Kernel: multiply 2 FFT bins
__global__ void convolve_kernel(const __restrict__ float4* a, const __restrict__ float4* b, float4* out, int n)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n / 2) return;

    // complex multiplication: (a+bi)(c+di) = (ac-bd) + (ad+bc)i

    float4 c1 = a[idx];
    float4 c2 = b[idx];

    float x = c1.x * c2.x - c1.y * c2.y;
    float y = c1.x * c2.y + c1.y * c2.x;
    float z = c1.z * c2.z - c1.w * c2.w;
    float w = c1.z * c2.w + c1.w * c2.z;
    
    out[idx] = make_float4(x,y,z,w);
}

// Kernel: shift bins to phase shift pitch
__global__ void pitchshift_kernel(cufftComplex* in, cufftComplex* out, int n, float ratio)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    out[idx] = {0.0f, 0.0f};
    if (idx > n / 2) return;

    float srcF = idx / ratio;
    int   src0 = (int)srcF;
    int   src1 = src0 + 1;
    float t    = srcF - src0;  // fractional part

    if (src0 >= n / 2) return;

    cufftComplex a = in[src0];
    cufftComplex b = (src1 < n / 2) ? in[src1] : cufftComplex{0.0f, 0.0f};

    // lerp between adjacent bins
    out[idx].x = a.x + t * (b.x - a.x);
    out[idx].y = a.y + t * (b.y - a.y);
}

// Kernel: normalize IFFT output (cuFFT does unnormalized IFFT)
__global__ void normalize_kernel(cufftComplex* data, int n)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    data[idx].x /= (float)n;
    data[idx].y /= (float)n;
}

// Kernel launch wrappers

void launch_cutoff_kernel(cufftComplex* data, int n, float sampleRate, float cutoffHzMin, float cutoffHzMax) {
    int threads = 256;
    int blocks  = (n + threads - 1) / threads;
    cutoff_kernel<<<blocks,threads>>>(data, n, sampleRate, cutoffHzMin, cutoffHzMax);
}

void launch_convolve_kernel(cufftComplex* a, cufftComplex* b, cufftComplex* out, int n) {
    int threads = 256;
    int blocks  = ((n / 2) + threads - 1) / threads;
    convolve_kernel<<<blocks,threads>>>((float4*)a,(float4*)b,(float4*)out,n);
}

void launch_pitchshift_kernel(cufftComplex* in, cufftComplex* out, int n, float ratio) {
    int threads = 256;
    int blocks  = (n + threads - 1) / threads;
    pitchshift_kernel<<<blocks,threads>>>(in, out, n, ratio);
}

void launch_normalize_kernel(cufftComplex* data, int n) {
    int threads = 256;
    int blocks  = (n + threads - 1) / threads;
    normalize_kernel<<<blocks,threads>>>(data, n);
}