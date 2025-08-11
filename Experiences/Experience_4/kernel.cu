#include <iostream>
#include <vector>

// Le Kernel : cette fonction est exécutée par chaque thread sur le GPU pour calculer un pixel de sortie
__global__ void convolution_kernel(const float* input, float* output, int width, int height, const float* kernel) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    const int kernel_width = 3;
    const int kernel_radius = kernel_width / 2;

    if (x < width && y < height) {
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

// La fonction "Wrapper" : orchestrée par le CPU pour gérer le travail du GPU
void convolution_gpu(const std::vector<float>& h_input, std::vector<float>& h_output, int width, int height, const std::vector<float>& h_kernel) {
    size_t image_bytes = width * height * sizeof(float);
    size_t kernel_bytes = h_kernel.size() * sizeof(float);

    // 1. Allouer la mémoire sur le GPU
    float *d_input, *d_output, *d_kernel;
    cudaMalloc(&d_input, image_bytes);
    cudaMalloc(&d_output, image_bytes);
    cudaMalloc(&d_kernel, kernel_bytes);

    // 2. Copier les données du CPU vers le GPU
    cudaMemcpy(d_input, h_input.data(), image_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_kernel, h_kernel.data(), kernel_bytes, cudaMemcpyHostToDevice);

    // 3. Définir la configuration de lancement du kernel
    dim3 threadsPerBlock(16, 16);
    dim3 numBlocks((width + threadsPerBlock.x - 1) / threadsPerBlock.x, (height + threadsPerBlock.y - 1) / threadsPerBlock.y);

    // 4. Lancer le kernel
    convolution_kernel<<<numBlocks, threadsPerBlock>>>(d_input, d_output, width, height, d_kernel);
    
    // Attendre que le GPU termine et vérifier les erreurs
    cudaDeviceSynchronize();

    // 5. Copier le résultat du GPU vers le CPU
    cudaMemcpy(h_output.data(), d_output, image_bytes, cudaMemcpyDeviceToHost);

    // 6. Libérer la mémoire sur le GPU
    cudaFree(d_input);
    cudaFree(d_output);
    cudaFree(d_kernel);
}