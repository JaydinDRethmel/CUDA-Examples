// brightness.cu
// Compile: nvcc -o brightness brightness.cu

#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>

__global__ void adjustBrightness(unsigned char *image, int width, int height,
                                  int channels, float factor) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        int pixelIdx = (y * width + x) * channels;
        for (int c = 0; c < channels && c < 3; c++) {
            float val = image[pixelIdx + c] * factor;
            // Clamp to [0, 255]
            image[pixelIdx + c] = (unsigned char)fminf(fmaxf(val, 0.0f), 255.0f);
        }
    }
}

int main() {
    int width = 3840, height = 2160, channels = 4;  // 4K RGBA image
    size_t imageBytes = width * height * channels * sizeof(unsigned char);

    unsigned char *h_image = (unsigned char *)malloc(imageBytes);
    for (size_t i = 0; i < width * height * channels; i++) {
        h_image[i] = rand() % 256;
    }

    unsigned char *d_image;
    cudaMalloc(&d_image, imageBytes);
    cudaMemcpy(d_image, h_image, imageBytes, cudaMemcpyHostToDevice);

    dim3 blockDim(16, 16);
    dim3 gridDim((width + 15) / 16, (height + 15) / 16);

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);

    adjustBrightness<<<gridDim, blockDim>>>(d_image, width, height, channels, 1.5f);

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float ms = 0;
    cudaEventElapsedTime(&ms, start, stop);

    cudaMemcpy(h_image, d_image, imageBytes, cudaMemcpyDeviceToHost);
    printf("Processed 4K image (%dx%d, %d channels) in %.3f ms\n",
           width, height, channels, ms);

    cudaFree(d_image);
    free(h_image);
    return 0;
}