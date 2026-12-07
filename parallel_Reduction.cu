// reduction.cu
// Compile: nvcc -o reduction reduction.cu

#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>

// Warp-level reduction using shuffle instructions
__device__ float warpReduce(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

// Block-level reduction: warp reduce then shared memory
__global__ void blockReduce(const float *input, float *output, int n) {
    __shared__ float shared[32];  // One slot per warp

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int lane = threadIdx.x % 32;        // Thread index within warp
    int warpId = threadIdx.x / 32;      // Warp index within block

    // Each thread loads one element (or 0 if out of bounds)
    float val = (idx < n) ? input[idx] : 0.0f;

    // Reduce within each warp
    val = warpReduce(val);

    // First thread in each warp writes to shared memory
    if (lane == 0) {
        shared[warpId] = val;
    }
    __syncthreads();

    // First warp reduces the per-warp results
    if (warpId == 0) {
        val = (threadIdx.x < blockDim.x / 32) ? shared[lane] : 0.0f;
        val = warpReduce(val);
    }

    // Block result written by thread 0
    if (threadIdx.x == 0) {
        atomicAdd(output, val);
    }
}

int main() {
    int n = 1 << 24;  // ~16 million elements
    size_t bytes = n * sizeof(float);

    float *h_input = (float *)malloc(bytes);
    float h_output = 0.0f;

    // Fill with 1.0 so expected sum = n
    for (int i = 0; i < n; i++) h_input[i] = 1.0f;

    float *d_input, *d_output;
    cudaMalloc(&d_input, bytes);
    cudaMalloc(&d_output, sizeof(float));
    cudaMemcpy(d_input, h_input, bytes, cudaMemcpyHostToDevice);
    cudaMemset(d_output, 0, sizeof(float));

    int blockSize = 256;
    int gridSize = (n + blockSize - 1) / blockSize;

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);

    blockReduce<<<gridSize, blockSize>>>(d_input, d_output, n);

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float ms = 0;
    cudaEventElapsedTime(&ms, start, stop);

    cudaMemcpy(&h_output, d_output, sizeof(float), cudaMemcpyDeviceToHost);
    printf("Sum: %.0f (expected: %d)\n", h_output, n);
    printf("Time: %.3f ms, Bandwidth: %.1f GB/s\n",
           ms, n * sizeof(float) / (ms * 1e6));

    cudaFree(d_input); cudaFree(d_output);
    free(h_input);
    return 0;
}