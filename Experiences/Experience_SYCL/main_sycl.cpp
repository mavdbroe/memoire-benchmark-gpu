#include <iostream>
#include <vector>
#include <chrono>
#include <sycl/sycl.hpp>

// Le code est dans un seul fichier
void matrix_mul_sycl(const std::vector<float>& A, const std::vector<float>& B, std::vector<float>& C, int N, sycl::queue& q) {
    size_t bytes = N * N * sizeof(float);

    // Crée des buffers pour gérer la mémoire entre le host et le device
    sycl::buffer<float, 2> bufA(A.data(), sycl::range<2>(N, N));
    sycl::buffer<float, 2> bufB(B.data(), sycl::range<2>(N, N));
    sycl::buffer<float, 2> bufC(C.data(), sycl::range<2>(N, N));

    // Soumet le travail à la queue
    q.submit([&](sycl::handler& h) {
        // Crée des accesseurs pour lire/écrire dans les buffers
        sycl::accessor accA(bufA, h, sycl::read_only);
        sycl::accessor accB(bufB, h, sycl::read_only);
        sycl::accessor accC(bufC, h, sycl::write_only);

        // Lance le kernel en parallèle
        h.parallel_for(sycl::range<2>(N, N), [=](sycl::id<2> idx) {
            int row = idx[0];
            int col = idx[1];
            float sum = 0.0f;
            for (int k = 0; k < N; ++k) {
                sum += accA[row][k] * accB[k][col];
            }
            accC[row][col] = sum;
        });
    });
    // La queue attend la fin du travail avant de continuer
    q.wait_and_throw();
}

int main() {
    int N = 2048; // Test sur une grande taille

    std::vector<float> h_A(N * N, 1.5f);
    std::vector<float> h_B(N * N, 2.5f);
    std::vector<float> h_C(N * N, 0.0f);

    try {
        // --- Exécution sur le GPU ---
        sycl::queue gpu_queue(sycl::gpu_selector_v);
        std::cout << "Exécution SYCL sur le device : " << gpu_queue.get_device().get_info<sycl::info::device::name>() << std::endl;

        auto start_gpu = std::chrono::high_resolution_clock::now();
        matrix_mul_sycl(h_A, h_B, h_C, N, gpu_queue);
        auto end_gpu = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double, std::milli> gpu_duration = end_gpu - start_gpu;
        std::cout << "Temps SYCL (GPU) : " << gpu_duration.count() << " ms" << std::endl;

        // --- Exécution sur le CPU ---
        sycl::queue cpu_queue(sycl::cpu_selector_v);
        std::cout << "Exécution SYCL sur le device : " << cpu_queue.get_device().get_info<sycl::info::device::name>() << std::endl;

        auto start_cpu = std::chrono::high_resolution_clock::now();
        matrix_mul_sycl(h_A, h_B, h_C, N, cpu_queue);
        auto end_cpu = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double, std::milli> cpu_duration = end_cpu - start_cpu;
        std::cout << "Temps SYCL (CPU) : " << cpu_duration.count() << " ms" << std::endl;

    } catch (sycl::exception const& e) {
        std::cerr << "SYCL exception caught: " << e.what() << std::endl;
        return 1;
    }

    std::cout << "\n--- Comparaison avec les résultats natifs pour N=2048 ---" << std::endl;
    // Rappelez ici vos résultats précédents pour CUDA et OpenMP
    // ex: std::cout << "Temps CUDA Natif : XX.XX ms" << std::endl;
    // ex: std::cout << "Temps OpenMP Natif : YYYY.YY ms" << std::endl;

    return 0;
}