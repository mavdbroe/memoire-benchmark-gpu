#include <iostream>
#include <vector>
#include <chrono>
#include <random>
#include <omp.h> // Pour OpenMP

// Déclarations des fonctions que nous allons définir ailleurs
void convolution_cpu(const std::vector<float>& input, std::vector<float>& output, int width, int height, const std::vector<float>& kernel);
void convolution_gpu(const std::vector<float>& input, std::vector<float>& output, int width, int height, const std::vector<float>& kernel);

// Fonction pour initialiser l'image avec des valeurs aléatoires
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

    // Tailles d'images carrées à tester (N x N)
    std::vector<int> sizes = {512, 1024, 2048, 4096};

    // Définition d'un simple filtre de flou 3x3
    const std::vector<float> blur_kernel = {
        1/9.0f, 1/9.0f, 1/9.0f,
        1/9.0f, 1/9.0f, 1/9.0f,
        1/9.0f, 1/9.0f, 1/9.0f
    };

    for (int N : sizes) {
        int width = N;
        int height = N;

        // Allocation des images sur le CPU (Host)
        std::vector<float> h_inputImage(width * height);
        std::vector<float> h_outputImage(width * height);

        initialize_image(h_inputImage, width, height);

        // --- Test CPU ---
        auto start_cpu = std::chrono::high_resolution_clock::now();
        convolution_cpu(h_inputImage, h_outputImage, width, height, blur_kernel);
        auto end_cpu = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double, std::milli> cpu_duration = end_cpu - start_cpu;
        // "Consommation" du résultat pour empêcher le compilateur d'optimiser le calcul
        float dummy_sum = 0.0f;
        for(size_t i = 0; i < 10; ++i) { // On ne regarde que les 10 premiers pixels pour ne pas ralentir la mesure
            dummy_sum += h_outputImage[i];
        }
        if (dummy_sum == 12345.0f) { // Condition toujours fausse
            std::cout << "Ce message ne s'affichera jamais" << std::endl;
        }

        // --- Test GPU ---
        // Réinitialiser l'image de sortie
        std::fill(h_outputImage.begin(), h_outputImage.end(), 0.0f);
        auto start_gpu = std::chrono::high_resolution_clock::now();
        convolution_gpu(h_inputImage, h_outputImage, width, height, blur_kernel);
        auto end_gpu = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double, std::milli> gpu_duration = end_gpu - start_gpu;

        // Affichage des résultats au format CSV
        std::cout << N << "," << cpu_duration.count() << "," << gpu_duration.count() << std::endl;
    }

    return 0;
}

// Définition de la fonction de convolution pour le CPU
void convolution_cpu(const std::vector<float>& input, std::vector<float>& output, int width, int height, const std::vector<float>& kernel) {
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

                    // Gestion simple des bords (clamp to edge)
                    if (ix >= 0 && ix < width && iy >= 0 && iy < height) {
                        float pixel_value = input[iy * width + ix];
                        float kernel_value = kernel[(ky + kernel_radius) * kernel_width + (kx + kernel_radius)];
                        sum += pixel_value * kernel_value;
                    }
                }
            }
            output[y * width + x] = sum;
        }
    }
}