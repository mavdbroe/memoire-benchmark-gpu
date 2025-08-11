#include <iostream>
#include <vector>

// Le kernel reste identique. Il effectue le calcul pur.
__global__ void matrix_mul_kernel(const float* A, const float* B, float* C, int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < N && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < N; ++k) {
            sum += A[row * N + k] * B[k * N + col];
        }
        C[row * N + col] = sum;
    }
}

// Ancienne fonction wrapper SYNCHRONE (nous la gardons pour comparer)
void matrix_mul_gpu_sync(const std::vector<float>& h_A, const std::vector<float>& h_B, std::vector<float>& h_C, int N) {
    size_t bytes = N * N * sizeof(float);
    float *d_A, *d_B, *d_C;
    cudaMalloc(&d_A, bytes);
    cudaMalloc(&d_B, bytes);
    cudaMalloc(&d_C, bytes);

    cudaMemcpy(d_A, h_A.data(), bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B.data(), bytes, cudaMemcpyHostToDevice);

    dim3 threadsPerBlock(16, 16);
    dim3 numBlocks((N + 15) / 16, (N + 15) / 16);

    matrix_mul_kernel<<<numBlocks, threadsPerBlock>>>(d_A, d_B, d_C, N);
    
    cudaDeviceSynchronize(); // Attente explicite

    cudaMemcpy(h_C.data(), d_C, bytes, cudaMemcpyDeviceToHost);

    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
}

// Nouvelle fonction wrapper ASYNCHRONE
// PREND DES POINTEURS DE MÉMOIRE ÉPINGLÉE ET UN STREAM EN ARGUMENT
void matrix_mul_gpu_async(float* h_A_pinned, float* h_B_pinned, float* h_C_pinned, float* d_A, float* d_B, float* d_C, int N, cudaStream_t stream) {
    size_t bytes = N * N * sizeof(float);
    
    // 2. Lancer les copies et le kernel de manière ASYNCHRONE sur le stream fourni
    cudaMemcpyAsync(d_A, h_A_pinned, bytes, cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(d_B, h_B_pinned, bytes, cudaMemcpyHostToDevice, stream);

    dim3 threadsPerBlock(16, 16);
    dim3 numBlocks((N + 15) / 16, (N + 15) / 16);

    matrix_mul_kernel<<<numBlocks, threadsPerBlock, 0, stream>>>(d_A, d_B, d_C, N);

    cudaMemcpyAsync(h_C_pinned, d_C, bytes, cudaMemcpyDeviceToHost, stream);
}