#include <iostream>
#include <vector>
#include <chrono>
#include <random>
#include <omp.h>

void matrix_mul_cpu_double(const std::vector<double>& A, const std::vector<double>& B, std::vector<double>& C, int N);
void matrix_mul_gpu_double(const std::vector<double>& A, const std::vector<double>& B, std::vector<double>& C, int N);

void initialize_matrix_double(std::vector<double>& M, int N) {
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<double> dis(0.0, 1.0);
    for (int i = 0; i < N * N; ++i) {
        M[i] = dis(gen);
    }
}

int main() {
    std::cout << "Taille,Temps CPU (ms),Temps GPU (ms)" << std::endl;
    std::vector<int> sizes = {256, 512, 1024, 2048};

    for (int N : sizes) {
        std::vector<double> h_A(N * N);
        std::vector<double> h_B(N * N);
        std::vector<double> h_C(N * N);

        initialize_matrix_double(h_A, N);
        initialize_matrix_double(h_B, N);

        auto start_cpu = std::chrono::high_resolution_clock::now();
        matrix_mul_cpu_double(h_A, h_B, h_C, N);
        auto end_cpu = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double, std::milli> cpu_duration = end_cpu - start_cpu;

        auto start_gpu = std::chrono::high_resolution_clock::now();
        matrix_mul_gpu_double(h_A, h_B, h_C, N);
        auto end_gpu = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double, std::milli> gpu_duration = end_gpu - start_gpu;

        std::cout << N << "," << cpu_duration.count() << "," << gpu_duration.count() << std::endl;
    }
    return 0;
}

void matrix_mul_cpu_double(const std::vector<double>& A, const std::vector<double>& B, std::vector<double>& C, int N) {
    #pragma omp parallel for
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            double sum = 0.0;
            for (int k = 0; k < N; ++k) {
                sum += A[i * N + k] * B[k * N + j];
            }
            C[i * N + j] = sum;
        }
    }
}