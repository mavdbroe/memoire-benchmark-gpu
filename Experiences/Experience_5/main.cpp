#include <iostream>
#include <vector>
#include <chrono>
#include <numeric>

// Inclure l'en-tête de l'API runtime de CUDA
#include <cuda_runtime.h>

// Déclarations des fonctions définies dans kernel.cu
void matrix_mul_gpu_sync(const std::vector<float>& h_A, const std::vector<float>& h_B, std::vector<float>& h_C, int N);
void matrix_mul_gpu_async(float* h_A_pinned, float* h_B_pinned, float* h_C_pinned, float* d_A, float* d_B, float* d_C, int N, cudaStream_t stream);


int main() {
    const int N = 1024; // Taille fixe pour cette expérience
    const int NUM_TASKS = 50; // Nombre de tâches à traiter en flux

    std::cout << "--- Expérience Asynchrone ---" << std::endl;
    std::cout << "Taille de la matrice : " << N << "x" << N << std::endl;
    std::cout << "Nombre de tâches : " << NUM_TASKS << std::endl;
    std::cout << "---------------------------" << std::endl;

    // --- Scénario 1 : Exécution Synchrone ---
    {
        std::vector<float> h_A(N * N, 1.0f);
        std::vector<float> h_B(N * N, 2.0f);
        std::vector<float> h_C(N * N);

        auto start = std::chrono::high_resolution_clock::now();
        for (int i = 0; i < NUM_TASKS; ++i) {
            matrix_mul_gpu_sync(h_A, h_B, h_C, N);
        }
        auto end = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double, std::milli> sync_duration = end - start;
        std::cout << "Temps total Synchrone : " << sync_duration.count() << " ms" << std::endl;
    }

    // --- Scénario 2 : Exécution Asynchrone ---
    {
        size_t bytes = N * N * sizeof(float);

        // 1. Créer les streams
        cudaStream_t stream1, stream2;
        cudaStreamCreate(&stream1);
        cudaStreamCreate(&stream2);

        // 2. Allouer la mémoire ÉPINGLÉE (pinned) sur le CPU
        float *h_A1_pinned, *h_B1_pinned, *h_C1_pinned;
        float *h_A2_pinned, *h_B2_pinned, *h_C2_pinned;
        cudaHostAlloc(&h_A1_pinned, bytes, cudaHostAllocDefault);
        cudaHostAlloc(&h_B1_pinned, bytes, cudaHostAllocDefault);
        cudaHostAlloc(&h_C1_pinned, bytes, cudaHostAllocDefault);
        cudaHostAlloc(&h_A2_pinned, bytes, cudaHostAllocDefault);
        cudaHostAlloc(&h_B2_pinned, bytes, cudaHostAllocDefault);
        cudaHostAlloc(&h_C2_pinned, bytes, cudaHostAllocDefault);

        // Initialiser les données
        for(int i=0; i<N*N; ++i) {
            h_A1_pinned[i] = h_A2_pinned[i] = 1.0f;
            h_B1_pinned[i] = h_B2_pinned[i] = 2.0f;
        }

        // 3. Allouer la mémoire sur le GPU
        float *d_A1, *d_B1, *d_C1, *d_A2, *d_B2, *d_C2;
        cudaMalloc(&d_A1, bytes); cudaMalloc(&d_B1, bytes); cudaMalloc(&d_C1, bytes);
        cudaMalloc(&d_A2, bytes); cudaMalloc(&d_B2, bytes); cudaMalloc(&d_C2, bytes);

        auto start = std::chrono::high_resolution_clock::now();
        
        // On pré-charge la première tâche
        matrix_mul_gpu_async(h_A1_pinned, h_B1_pinned, h_C1_pinned, d_A1, d_B1, d_C1, N, stream1);
        
        // Boucle principale de la pipeline
        for (int i = 1; i < NUM_TASKS; ++i) {
            if (i % 2 == 1) { // Utiliser le jeu de buffer 2 et le stream 2
                matrix_mul_gpu_async(h_A2_pinned, h_B2_pinned, h_C2_pinned, d_A2, d_B2, d_C2, N, stream2);
            } else { // Utiliser le jeu de buffer 1 et le stream 1
                 matrix_mul_gpu_async(h_A1_pinned, h_B1_pinned, h_C1_pinned, d_A1, d_B1, d_C1, N, stream1);
            }
        }
        
        // 4. Attendre que TOUT le travail sur le GPU soit terminé
        cudaDeviceSynchronize();
        auto end = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double, std::milli> async_duration = end - start;
        std::cout << "Temps total Asynchrone : " << async_duration.count() << " ms" << std::endl;

        // 5. Libérer toutes les ressources
        cudaFreeHost(h_A1_pinned); cudaFreeHost(h_B1_pinned); cudaFreeHost(h_C1_pinned);
        cudaFreeHost(h_A2_pinned); cudaFreeHost(h_B2_pinned); cudaFreeHost(h_C2_pinned);
        cudaFree(d_A1); cudaFree(d_B1); cudaFree(d_C1);
        cudaFree(d_A2); cudaFree(d_B2); cudaFree(d_C2);
        cudaStreamDestroy(stream1);
        cudaStreamDestroy(stream2);
    }

    return 0;
}