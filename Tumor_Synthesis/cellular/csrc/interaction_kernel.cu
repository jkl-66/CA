#include <torch/extension.h>
#include <ATen/ATen.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda.h>
#include <cuda_runtime.h>

// Forward declaration
__global__ void update_interaction_kernel(
    int* state, float* resistance, unsigned char* excluded, int* pressure,
    float* boundary_field,
    int D, int H, int W,
    int threshold, int organ_standard_val, int outrange_standard_val,
    float lambda_press, float lambda_inv, float lambda_boundary, float c_inv, float T,
    float p_death, int occupied_threshold,
    unsigned long long seed, int step, int death_mode
);

void update_interaction_cuda(
    torch::Tensor state,
    torch::Tensor resistance,
    torch::Tensor excluded,
    torch::Tensor pressure,
    torch::Tensor boundary_field,
    int threshold, int organ_standard_val, int outrange_standard_val,
    float lambda_press, float lambda_inv, float lambda_boundary, float c_inv, float T,
    float p_death, int occupied_threshold,
    unsigned long long seed, int step, int death_mode
) {
    auto D = state.size(0);
    auto H = state.size(1);
    auto W = state.size(2);

    const int threads = 128;
    const int blocks = 256;

    auto stream = c10::cuda::getCurrentCUDAStream();

    update_interaction_kernel<<<blocks, threads, 0, stream>>>(
        state.data_ptr<int>(),
        resistance.data_ptr<float>(),
        excluded.data_ptr<unsigned char>(),
        pressure.data_ptr<int>(),
        boundary_field.data_ptr<float>(),
        D, H, W,
        threshold, organ_standard_val, outrange_standard_val,
        lambda_press, lambda_inv, lambda_boundary, c_inv, T,
        p_death, occupied_threshold,
        seed, step, death_mode
    );
    // Check for CUDA launch errors (should-fix from review)
    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "update_interaction_kernel launch failed: ",
                cudaGetErrorString(err));
}
