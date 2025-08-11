#include <iostream>
#include <vector>
#include <chrono>
#include <random>

// Déclarations des fonctions que nous allons définir ailleurs
void matrix_mul_cpu(const std::vector<float>& A, const std::vector<float>& B, std::vector<float>& C, int N);
void matrix_mul_gpu(const std::vector<float>& A, const std::vector<float>& B, std::vector<float>& C, int N);

// Fonction pour initialiser les matrices avec des valeurs aléatoires
void initialize_matrix(std::vector<float>& M, int N) {
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<> dis(0.0, 1.0);
    for (int i = 0; i < N * N; ++i) {
        M[i] = dis(gen);
    }
}

int main() {
    std::cout << "Taille,Temps CPU (ms),Temps GPU (ms)" << std::endl;

    // Tailles de matrices à tester
    std::vector<int> sizes = {256, 512, 1024, 2048};

    for (int N : sizes) {
        // Allocation des matrices sur le CPU (Host)
        std::vector<float> h_A(N * N);
        std::vector<float> h_B(N * N);
        std::vector<float> h_C(N * N);

        initialize_matrix(h_A, N);
        initialize_matrix(h_B, N);

        // --- Test CPU ---
        auto start_cpu = std::chrono::high_resolution_clock::now();
        matrix_mul_cpu(h_A, h_B, h_C, N);
        auto end_cpu = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double, std::milli> cpu_duration = end_cpu - start_cpu;

        // --- Test GPU ---
        auto start_gpu = std::chrono::high_resolution_clock::now();
        matrix_mul_gpu(h_A, h_B, h_C, N);
        auto end_gpu = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double, std::milli> gpu_duration = end_gpu - start_gpu;

        // Affichage des résultats au format CSV
        std::cout << N << "," << cpu_duration.count() << "," << gpu_duration.count() << std::endl;
    }

    return 0;
}

// Définition de la fonction CPU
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