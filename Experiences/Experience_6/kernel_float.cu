#include <iostream>
#include <vector>

// Le Kernel : cette fonction est exécutée par chaque thread sur le GPU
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

// La fonction "Wrapper" : appelée par le CPU pour orchestrer le travail du GPU
void matrix_mul_gpu(const std::vector<float>& h_A, const std::vector<float>& h_B, std::vector<float>& h_C, int N) {
    size_t bytes = N * N * sizeof(float);

    // 1. Allouer la mémoire sur le GPU (Device)
    float *d_A, *d_B, *d_C;
    cudaMalloc(&d_A, bytes);
    cudaMalloc(&d_B, bytes);
    cudaMalloc(&d_C, bytes);

    // 2. Copier les données du CPU (Host) vers le GPU (Device)
    cudaMemcpy(d_A, h_A.data(), bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B.data(), bytes, cudaMemcpyHostToDevice);

    // 3. Définir la configuration de lancement du kernel
    int THREADS = 16;
    dim3 threadsPerBlock(THREADS, THREADS);
    dim3 numBlocks((N + THREADS - 1) / THREADS, (N + THREADS - 1) / THREADS);

    // 4. Lancer le kernel sur le GPU
    matrix_mul_kernel<<<numBlocks, threadsPerBlock>>>(d_A, d_B, d_C, N);

    // Attendre que le GPU termine et vérifier les erreurs
    cudaDeviceSynchronize();

    // 5. Copier le résultat du GPU (Device) vers le CPU (Host)
    cudaMemcpy(h_C.data(), d_C, bytes, cudaMemcpyDeviceToHost);

    // 6. Libérer la mémoire sur le GPU
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
}