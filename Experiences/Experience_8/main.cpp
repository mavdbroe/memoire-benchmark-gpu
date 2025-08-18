#include <iostream>
#include <vector>
#include <chrono>
#include <numeric>
#include <cuda_runtime.h>

// Déclaration de la fonction wrapper asynchrone définie dans kernel.cu
void matrix_mul_gpu_async(float* h_A_pinned, float* h_B_pinned, float* h_C_pinned, float* d_A, float* d_B, float* d_C, int N, cudaStream_t stream);

// Fonction de benchmark qui prend le nombre de streams en paramètre
double run_benchmark(int N, int num_tasks, int num_streams) {
    if (num_streams == 0) { // Cas synchrone
        std::vector<float> h_A(N * N, 1.0f);
        std::vector<float> h_B(N * N, 2.0f);
        std::vector<float> h_C(N * N);
        
        // Déclaration de la fonction synchrone (doit être dans kernel.cu)
        void matrix_mul_gpu_sync(const std::vector<float>& h_A, const std::vector<float>& h_B, std::vector<float>& h_C, int N);

        auto start = std::chrono::high_resolution_clock::now();
        for (int i = 0; i < num_tasks; ++i) {
            matrix_mul_gpu_sync(h_A, h_B, h_C, N);
        }
        auto end = std::chrono::high_resolution_clock::now();
        return std::chrono::duration<double, std::milli>(end - start).count();
    }

    // Cas asynchrone
    size_t bytes = N * N * sizeof(float);

    // Créer les streams
    std::vector<cudaStream_t> streams(num_streams);
    for (int i = 0; i < num_streams; ++i) {
        cudaStreamCreate(&streams[i]);
    }

    // Créer les buffers (un jeu par stream)
    std::vector<float*> h_A_pinned(num_streams), h_B_pinned(num_streams), h_C_pinned(num_streams);
    std::vector<float*> d_A(num_streams), d_B(num_streams), d_C(num_streams);

    for (int i = 0; i < num_streams; ++i) {
        cudaHostAlloc(&h_A_pinned[i], bytes, cudaHostAllocDefault);
        cudaHostAlloc(&h_B_pinned[i], bytes, cudaHostAllocDefault);
        cudaHostAlloc(&h_C_pinned[i], bytes, cudaHostAllocDefault);
        for(int j=0; j<N*N; ++j) { h_A_pinned[i][j] = 1.0f; h_B_pinned[i][j] = 2.0f; }

        cudaMalloc(&d_A[i], bytes);
        cudaMalloc(&d_B[i], bytes);
        cudaMalloc(&d_C[i], bytes);
    }

    auto start = std::chrono::high_resolution_clock::now();

    // Lancer les tâches en boucle sur les streams
    for (int i = 0; i < num_tasks; ++i) {
        int stream_idx = i % num_streams;
        matrix_mul_gpu_async(
            h_A_pinned[stream_idx], h_B_pinned[stream_idx], h_C_pinned[stream_idx],
            d_A[stream_idx], d_B[stream_idx], d_C[stream_idx],
            N, streams[stream_idx]
        );
    }

    cudaDeviceSynchronize();
    auto end = std::chrono::high_resolution_clock::now();

    // Nettoyage
    for (int i = 0; i < num_streams; ++i) {
        cudaFreeHost(h_A_pinned[i]);
        cudaFreeHost(h_B_pinned[i]);
        cudaFreeHost(h_C_pinned[i]);
        cudaFree(d_A[i]);
        cudaFree(d_B[i]);
        cudaFree(d_C[i]);
        cudaStreamDestroy(streams[i]);
    }

    return std::chrono::duration<double, std::milli>(end - start).count();
}

int main() {
    const int N = 1024;
    const int NUM_TASKS = 100;

    std::cout << "Nombre de Streams,Temps Total (ms)" << std::endl;

    // Test Synchrone (marqué comme 1 stream pour le graphique)
    double sync_time = run_benchmark(N, NUM_TASKS, 0);
    std::cout << "1 (Synchrone)," << sync_time << std::endl;

    // Tests Asynchrones
    std::vector<int> stream_counts = {2, 4, 8, 16};
    for (int count : stream_counts) {
        double async_time = run_benchmark(N, NUM_TASKS, count);
        std::cout << count << "," << async_time << std::endl;
    }

    return 0;
}