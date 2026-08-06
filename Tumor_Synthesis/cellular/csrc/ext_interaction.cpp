#include <torch/extension.h>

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
);

void update_interaction(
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
    update_interaction_cuda(
        state, resistance, excluded, pressure, boundary_field,
        threshold, organ_standard_val, outrange_standard_val,
        lambda_press, lambda_inv, lambda_boundary, c_inv, T,
        p_death, occupied_threshold, seed, step, death_mode
    );
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("update_interaction", &update_interaction,
          "Interaction-Field CA update step (v2, with death phase)");
}
