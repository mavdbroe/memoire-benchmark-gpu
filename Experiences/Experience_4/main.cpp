#include <iostream>
#include <vector>
#include <chrono>
#include <random>
#include <omp.h>
#include <numeric> // Pour std::accumulate

// La fonction GPU reste inchangée
void convolution_gpu(const std::vector<float>& input, std::vector<float>& output, int width, int height, const std::vector<float>& kernel);

// MODIFICATION : La fonction CPU retourne maintenant un float
float convolution_cpu(const std::vector<float>& input, std::vector<float>& output, int width, int height, const std::vector<float>& kernel);

void initialize_image(std::vector<float>& image, int width, int height) {
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<> dis(0.0, 255.0);
    for (int i = 0; i < width * height; ++i) {
        image[i] = dis(gen);
    }
}

int main() {
    std::cout << "Taille,Temps CPU (ms),Temps GPU (ms)" << std::endl;
    std::vector<int> sizes = {512, 1024, 2048, 4096};
    const std::vector<float> blur_kernel = {
        1/9.0f, 1/9.0f, 1/9.0f, 1/9.0f, 1/9.0f, 1/9.0f, 1/9.0f, 1/9.0f, 1/9.0f
    };

    volatile float dummy_cpu_result = 0.0f; // volatile empêche l'optimisation

    for (int N : sizes) {
        int width = N;
        int height = N;
        std::vector<float> h_inputImage(width * height);
        std::vector<float> h_outputImage(width * height);
        initialize_image(h_inputImage, width, height);

        // --- Test CPU ---
        auto start_cpu = std::chrono::high_resolution_clock::now();
        // MODIFICATION : On stocke la valeur de retour
        dummy_cpu_result = convolution_cpu(h_inputImage, h_outputImage, width, height, blur_kernel);
        auto end_cpu = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double, std::milli> cpu_duration = end_cpu - start_cpu;

        // --- Test GPU ---
        std::fill(h_outputImage.begin(), h_outputImage.end(), 0.0f);
        auto start_gpu = std::chrono::high_resolution_clock::now();
        convolution_gpu(h_inputImage, h_outputImage, width, height, blur_kernel);
        auto end_gpu = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double, std::milli> gpu_duration = end_gpu - start_gpu;

        std::cout << N << "," << cpu_duration.count() << "," << gpu_duration.count() << std::endl;
    }

    // On utilise la variable pour être sûr qu'elle n'est pas optimisée
    if (dummy_cpu_result == 12345.0f) {
         std::cout << "Ce message ne s'affichera jamais" << std::endl;
    }

    return 0;
}

// MODIFICATION : La fonction retourne la somme de tous les pixels de sortie
float convolution_cpu(const std::vector<float>& input, std::vector<float>& output, int width, int height, const std::vector<float>& kernel) {
    const int kernel_width = 3;
    const int kernel_radius = kernel_width / 2;

    #pragma omp parallel for
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            float sum = 0.0f;
            for (int ky = -kernel_radius; ky <= kernel_radius; ++ky) {
                for (int kx = -kernel_radius; kx <= kernel_radius; ++kx) {
                    int ix = x + kx;
                    int iy = y + ky;
                    if (ix >= 0 && ix < width && iy >= 0 && iy < height) {
                        sum += input[iy * width + ix] * kernel[(ky + kernel_radius) * kernel_width + (kx + kernel_radius)];
                    }
                }
            }
            output[y * width + x] = sum;
        }
    }

    // On retourne une valeur qui dépend de TOUT le calcul
    return std::accumulate(output.begin(), output.end(), 0.0f);
}