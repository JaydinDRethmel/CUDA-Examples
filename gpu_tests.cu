#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t _error = (call);                                            \
        if (_error != cudaSuccess) {                                            \
            throw std::runtime_error(std::string(#call) + " failed: " +         \
                                     cudaGetErrorString(_error));               \
        }                                                                       \
    } while (0)

constexpr int TILE_SIZE = 16;

__global__ void vectorAdd(const float* a, const float* b, float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        c[i] = a[i] + b[i];
    }
}

__global__ void matmulTiled(const float* a, const float* b, float* c,
                            int n) {
    __shared__ float tileA[TILE_SIZE][TILE_SIZE];
    __shared__ float tileB[TILE_SIZE][TILE_SIZE];

    int row = blockIdx.y * TILE_SIZE + threadIdx.y;
    int col = blockIdx.x * TILE_SIZE + threadIdx.x;
    float sum = 0.0f;

    for (int tile = 0; tile < (n + TILE_SIZE - 1) / TILE_SIZE; ++tile) {
        int aColumn = tile * TILE_SIZE + threadIdx.x;
        int bRow = tile * TILE_SIZE + threadIdx.y;

        tileA[threadIdx.y][threadIdx.x] =
            (row < n && aColumn < n) ? a[row * n + aColumn] : 0.0f;
        tileB[threadIdx.y][threadIdx.x] =
            (bRow < n && col < n) ? b[bRow * n + col] : 0.0f;

        __syncthreads();

        for (int k = 0; k < TILE_SIZE; ++k) {
            sum += tileA[threadIdx.y][k] * tileB[k][threadIdx.x];
        }

        __syncthreads();
    }

    if (row < n && col < n) {
        c[row * n + col] = sum;
    }
}

__device__ float warpReduce(float value) {
    for (int offset = 16; offset > 0; offset /= 2) {
        value += __shfl_down_sync(0xffffffff, value, offset);
    }
    return value;
}

__global__ void blockReduce(const float* input, float* output, int n) {
    __shared__ float shared[32];

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int lane = threadIdx.x % 32;
    int warp = threadIdx.x / 32;
    float value = (i < n) ? input[i] : 0.0f;

    value = warpReduce(value);
    if (lane == 0) {
        shared[warp] = value;
    }
    __syncthreads();

    if (warp == 0) {
        value = (lane < blockDim.x / 32) ? shared[lane] : 0.0f;
        value = warpReduce(value);
    }

    if (threadIdx.x == 0) {
        atomicAdd(output, value);
    }
}

__global__ void adjustBrightness(unsigned char* image, int width, int height,
                                 float factor) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        int i = (y * width + x) * 4;
        for (int channel = 0; channel < 3; ++channel) {
            float value = image[i + channel] * factor;
            image[i + channel] =
                static_cast<unsigned char>(fminf(fmaxf(value, 0.0f), 255.0f));
        }
    }
}

static void printDeviceAndTiming(const char* name, cudaEvent_t start,
                                 cudaEvent_t stop) {
    float milliseconds = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&milliseconds, start, stop));
    cudaDeviceProp properties{};
    CUDA_CHECK(cudaGetDeviceProperties(&properties, 0));
    std::cout << "-- Overview --\n" << name << '\n';
    std::cout << "GPU: " << properties.name << '\n';
    std::cout << "-- Timing --\n";
    std::cout << milliseconds << " ms\n";
}

static void runVectorAdd() {
    constexpr int n = 1000000;
    const size_t bytes = n * sizeof(float);
    std::vector<float> hA(n), hB(n), hC(n);
    for (int i = 0; i < n; ++i) {
        hA[i] = static_cast<float>(i % 1024);
        hB[i] = static_cast<float>(i % 257);
    }

    float *dA = nullptr, *dB = nullptr, *dC = nullptr;
    CUDA_CHECK(cudaMalloc(&dA, bytes));
    CUDA_CHECK(cudaMalloc(&dB, bytes));
    CUDA_CHECK(cudaMalloc(&dC, bytes));
    CUDA_CHECK(cudaMemcpy(dA, hA.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, hB.data(), bytes, cudaMemcpyHostToDevice));

    dim3 block(256);
    dim3 grid((n + block.x - 1) / block.x);
    cudaEvent_t start{}, stop{};
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));
    vectorAdd<<<grid, block>>>(dA, dB, dC, n);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaMemcpy(hC.data(), dC, bytes, cudaMemcpyDeviceToHost));

    for (int i = 0; i < n; ++i) {
        if (hC[i] != hA[i] + hB[i]) {
            throw std::runtime_error("vector_add: Incorrect result at index " +
                                     std::to_string(i));
        }
    }
    printDeviceAndTiming("vector_add", start, stop);
    std::cout << "PASS: all " << n << " additions verified\n";

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(dA));
    CUDA_CHECK(cudaFree(dB));
    CUDA_CHECK(cudaFree(dC));
}

static void runMatmulTiled() {
    constexpr int n = 64;
    const size_t bytes = n * n * sizeof(float);
    std::vector<float> hA(n * n), hB(n * n), hC(n * n);
    for (int row = 0; row < n; ++row) {
        for (int col = 0; col < n; ++col) {
            int i = row * n + col;
            hA[i] = static_cast<float>(i % 17);
            hB[i] = (row == col) ? 1.0f : 0.0f;
        }
    }

    float *dA = nullptr, *dB = nullptr, *dC = nullptr;
    CUDA_CHECK(cudaMalloc(&dA, bytes));
    CUDA_CHECK(cudaMalloc(&dB, bytes));
    CUDA_CHECK(cudaMalloc(&dC, bytes));
    CUDA_CHECK(cudaMemcpy(dA, hA.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, hB.data(), bytes, cudaMemcpyHostToDevice));

    dim3 block(TILE_SIZE, TILE_SIZE);
    dim3 grid((n + TILE_SIZE - 1) / TILE_SIZE,
              (n + TILE_SIZE - 1) / TILE_SIZE);
    cudaEvent_t start{}, stop{};
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));
    matmulTiled<<<grid, block>>>(dA, dB, dC, n);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaMemcpy(hC.data(), dC, bytes, cudaMemcpyDeviceToHost));

    for (int i = 0; i < n * n; ++i) {
        if (hC[i] != hA[i]) {
            throw std::runtime_error(
                "matmul_tiled: Incorrect result at row " +
                std::to_string(i / n) + ", column " + std::to_string(i % n));
        }
    }
    printDeviceAndTiming("matmul_tiled", start, stop);
    std::cout << "PASS: " << n << " * " << n
              << " identity-matrix multiplication verified\n";

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(dA));
    CUDA_CHECK(cudaFree(dB));
    CUDA_CHECK(cudaFree(dC));
}

static void runParallelReduction() {
    constexpr int n = 16000000;
    const size_t bytes = n * sizeof(float);
    std::vector<float> hInput(n, 1.0f);
    float hOutput = 0.0f;

    float *dInput = nullptr, *dOutput = nullptr;
    CUDA_CHECK(cudaMalloc(&dInput, bytes));
    CUDA_CHECK(cudaMalloc(&dOutput, sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dInput, hInput.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(dOutput, 0, sizeof(float)));

    constexpr int blockSize = 256;
    int gridSize = (n + blockSize - 1) / blockSize;
    cudaEvent_t start{}, stop{};
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));
    blockReduce<<<gridSize, blockSize>>>(dInput, dOutput, n);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaMemcpy(&hOutput, dOutput, sizeof(float),
                          cudaMemcpyDeviceToHost));

    if (hOutput != static_cast<float>(n)) {
        throw std::runtime_error("parallel_reduction: Expected " +
                                 std::to_string(static_cast<float>(n)) +
                                 ", received " + std::to_string(hOutput));
    }
    printDeviceAndTiming("parallel_reduction", start, stop);
    std::cout << "PASS: sum of " << n << " ones = " << hOutput << '\n';

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(dInput));
    CUDA_CHECK(cudaFree(dOutput));
}

static void runAdjustBrightness() {
    constexpr int width = 640;
    constexpr int height = 480;
    constexpr float factor = 0.5f;
    const size_t pixelCount = static_cast<size_t>(width) * height;
    const size_t bytes = pixelCount * 4;
    std::vector<unsigned char> hImage(bytes);
    for (size_t i = 0; i < pixelCount; ++i) {
        hImage[i * 4] = 128;
        hImage[i * 4 + 1] = 128;
        hImage[i * 4 + 2] = 128;
        hImage[i * 4 + 3] = 255;
    }

    unsigned char* dImage = nullptr;
    CUDA_CHECK(cudaMalloc(&dImage, bytes));
    CUDA_CHECK(cudaMemcpy(dImage, hImage.data(), bytes, cudaMemcpyHostToDevice));

    dim3 block(16, 16);
    dim3 grid((width + block.x - 1) / block.x,
              (height + block.y - 1) / block.y);
    cudaEvent_t start{}, stop{};
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));
    adjustBrightness<<<grid, block>>>(dImage, width, height, factor);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaMemcpy(hImage.data(), dImage, bytes, cudaMemcpyDeviceToHost));

    for (size_t i = 0; i < pixelCount; ++i) {
        for (int channel = 0; channel < 3; ++channel) {
            int value = hImage[i * 4 + channel];
            if (std::abs(value - 64) > 1) {
                throw std::runtime_error(
                    "adjust_brightness: Incorrect RGB value at pixel " +
                    std::to_string(i));
            }
        }
        if (hImage[i * 4 + 3] != 255) {
            throw std::runtime_error(
                "adjust_brightness: Alpha changed at pixel " +
                std::to_string(i));
        }
    }
    printDeviceAndTiming("adjust_brightness", start, stop);
    std::cout << "PASS: " << pixelCount << " pixels verified, including alpha\n";

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(dImage));
}

int main() {
    try {
        runVectorAdd();
        std::cout << '\n';
        runMatmulTiled();
        std::cout << '\n';
        runParallelReduction();
        std::cout << '\n';
        runAdjustBrightness();
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
