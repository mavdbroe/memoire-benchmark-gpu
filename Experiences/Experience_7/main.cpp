#include <iostream>
#include <vector>
#include <chrono>
#include <random>
#include <omp.h>

// Déclarations des 3 fonctions que nous allons comparer
// La version CPU est définie ici, les versions GPU sont dans kernel.cu
void matrix_mul_gpu_naive(const std::vector<float>& A, const std::vector<float>& B, std::vector<float>& C, int N);
void matrix_mul_gpu_optimized(const std::vector<float>& A, const std::vector<float>& B, std::vector<float>& C, int N);

void initialize_matrix(std::vector<float>& M, int N) {
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<> dis(0.0, 1.0);
    for (int i = 0; i < N * N; ++i) {
        M[i] = dis(gen);
    }
}

void matrix_mul_cpu(const std::vector<float>& A, const std::vector<float>& B, std::vector<float>& C, int N) {
    #pragma omp parallel for
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            float sum = 0.0f;
            for (int k = 0; k < N; ++k) {
                sum += A[i * N + k] * B[k * N + j];
            }
            C[i * N + j] = sum;
        }
    }
}

int main() {
    std::cout << "Taille,Temps CPU (ms),Temps GPU Naif (ms),Temps GPU Optimise (ms)" << std::endl;
    
    // Pour un test plus rapide, on peut réduire le nombre de tailles
    std::vector<int> sizes = {512, 1024, 2048};

    for (int N : sizes) {
        std::vector<float> h_A(N * N), h_B(N * N), h_C(N * N);
        initialize_matrix(h_A, N);
        initialize_matrix(h_B, N);

        // --- Test CPU ---
        auto start_cpu = std::chrono::high_resolution_clock::now();
        matrix_mul_cpu(h_A, h_B, h_C, N);
        auto end_cpu = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double, std::milli> cpu_duration = end_cpu - start_cpu;

        // --- Test GPU Naïf ---
        auto start_gpu_naive = std::chrono::high_resolution_clock::now();
        matrix_mul_gpu_naive(h_A, h_B, h_C, N);
        auto end_gpu_naive = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double, std::milli> gpu_naive_duration = end_gpu_naive - start_gpu_naive;

        // --- Test GPU Optimisé ---
        auto start_gpu_opt = std::chrono::high_resolution_clock::now();
        matrix_mul_gpu_optimized(h_A, h_B, h_C, N);
        auto end_gpu_opt = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double, std::milli> gpu_opt_duration = end_gpu_opt - start_gpu_opt;

        std::cout << N << "," << cpu_duration.count() << "," << gpu_naive_duration.count() << "," << gpu_opt_duration.count() << std::endl;
    }
    return 0;
}