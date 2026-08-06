#include <curand_kernel.h>
#include <cuda_runtime.h>
#include <math.h>

#define INFINITY_F __int_as_float(0x7f800000)

// 26 neighbor offsets (3x3x3 excluding center)
__constant__ int NEIGH_OFFSETS[26][3] = {
    {-1,-1,-1}, {-1,-1, 0}, {-1,-1, 1},
    {-1, 0,-1}, {-1, 0, 0}, {-1, 0, 1},
    {-1, 1,-1}, {-1, 1, 0}, {-1, 1, 1},
    { 0,-1,-1}, { 0,-1, 0}, { 0,-1, 1},
    { 0, 0,-1},             { 0, 0, 1},
    { 0, 1,-1}, { 0, 1, 0}, { 0, 1, 1},
    { 1,-1,-1}, { 1,-1, 0}, { 1,-1, 1},
    { 1, 0,-1}, { 1, 0, 0}, { 1, 0, 1},
    { 1, 1,-1}, { 1, 1, 0}, { 1, 1, 1},
};

__device__ inline bool in_bounds(int z, int y, int x, int D, int H, int W) {
    return z >= 0 && z < D && y >= 0 && y < H && x >= 0 && x < W;
}

/**
 * Interaction-Field CA kernel v2 (bug-fixed).
 *
 * R1: Proliferation — unchanged from Pixel2Cancer
 * R2: Field-driven invasion — softmax over 26 neighbors with pressure
 * R3: Crowding death — cells at threshold surrounded by >18 occupied neighbors → -1
 *
 * Hard constraints: duct/vessel lumina are excluded (bitmask), never invaded.
 * Directional pressure: accumulated per direction, reset on success, atomic ops.
 */
__global__ void update_interaction_kernel(
    int* state, float* resistance, unsigned char* excluded, int* pressure,
    float* boundary_field,
    int D, int H, int W,
    int threshold, int organ_standard_val, int outrange_standard_val,
    float lambda_press, float lambda_inv, float lambda_boundary, float c_inv, float T,
    float p_death, int occupied_threshold,
    unsigned long long seed, int step, int death_mode
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int total = D * H * W;
    int stride = gridDim.x * blockDim.x;
    int HPW = H * W;

    curandState local_state;
    curand_init(seed, tid, step, &local_state);

    // ===== Death spread mode (matches original Pixel2Cancer death phase) =====
    // Dead cells (-1) infect adjacent mature cells (state == threshold).
    // Triggered once after growth (50% chance, steps > 30), run for
    // int(steps/7+1) iterations => necrosis volume is controlled by spread
    // iterations, not by per-step crowding death.
    if (death_mode) {
        for (int idx = tid; idx < total; idx += stride) {
            if (state[idx] != -1) continue;
            int z = idx / HPW;
            int rem = idx % HPW;
            int y = rem / W;
            int x = rem % W;
            // Try up to 3 random neighbors (like original grow_per_cell=1,
            // max_try=3): infect a mature neighbor
            for (int attempt = 0; attempt < 3; attempt++) {
                int d = (int)(curand_uniform(&local_state) * 26.9999f);
                int nz = z + NEIGH_OFFSETS[d][0];
                int ny = y + NEIGH_OFFSETS[d][1];
                int nx = x + NEIGH_OFFSETS[d][2];
                if (!in_bounds(nz, ny, nx, D, H, W)) continue;
                int n_idx = nz * HPW + ny * W + nx;
                if (state[n_idx] == threshold) {
                    atomicExch(&state[n_idx], -1);
                    break;  // one infection per dead cell per step
                }
            }
        }
        return;  // death mode does not run growth rules
    }

    for (int idx = tid; idx < total; idx += stride) {
        int z = idx / HPW;
        int rem = idx % HPW;
        int y = rem / W;
        int x = rem % W;

        int curr = state[idx];

        // Skip dead cells
        if (curr < 0) continue;
        // Skip empty cells
        if (curr == organ_standard_val) continue;
        // Skip boundary markers
        if (curr >= outrange_standard_val) continue;

        // ===== R1: Proliferation (CAS to prevent overfull) =====
        if (curr < threshold) {
            // Conditional increment: only if still < threshold (S2 strict clamp)
            bool became_full = false;
            int old = state[idx];
            while (old >= 0 && old < threshold) {
                if (atomicCAS(&state[idx], old, old + 1) == old) {
                    became_full = (old + 1 >= threshold);
                    break;
                }
                old = state[idx];
            }
            if (!became_full) continue;  // still growing, no invasion this step
        }

        // ===== R2: Field-driven invasion =====
        float scores[26];
        float max_score = -INFINITY_F;
        float total_exp = 0.0f;
        int valid_count = 0;

        for (int d = 0; d < 26; d++) {
            int nz = z + NEIGH_OFFSETS[d][0];
            int ny = y + NEIGH_OFFSETS[d][1];
            int nx = x + NEIGH_OFFSETS[d][2];

            if (!in_bounds(nz, ny, nx, D, H, W)) {
                scores[d] = -INFINITY_F;
                continue;
            }

            int n_idx = nz * HPW + ny * W + nx;

            // Target occupied or dead (S1: exclude dead cells from invasion)
            if (state[n_idx] >= threshold || state[n_idx] < 0) {
                scores[d] = -INFINITY_F;
                continue;
            }

            // Hard constraint: duct/vessel lumen (0x03) can NEVER be invaded.
            // Extra-pancreatic (0x08) is SOFT (V3 fix): outside the gland is
            // high-resistance but NOT excluded — PDAC can break through the
            // capsule (T3) into peripancreatic fat, so 0x08 is no longer a
            // hard blocker; breakthrough is controlled by R_ext + boundary B_P.
            if (excluded[n_idx] & 0x03) {
                scores[d] = -INFINITY_F;
                continue;
            }

            // Score (V2, normalized fields):
            // S = -w_R·R_img(y) - w_B·B_P(y) + w_P·P_t(x,y) + w_I·c_inv + noise
            // Fields normalized to ~[0,1]; weights are unit-consistent.
            // bit2 (0x04) = extra-pancreatic: pressure not accumulated at the
            // interface (pressure = sustained attempt on a structural interface).
            float r = resistance[n_idx];
            float b = boundary_field[n_idx];
            int p = (excluded[n_idx] & 0x04) ? 0 : pressure[idx * 26 + d];
            float noise = (curand_uniform(&local_state) - 0.5f) * 0.2f;
            scores[d] = -r - lambda_boundary * b
                        + lambda_press * (float)p + lambda_inv * c_inv + noise;

            if (scores[d] > max_score) max_score = scores[d];
            valid_count++;
        }

        if (valid_count == 0) continue;

        // Softmax
        for (int d = 0; d < 26; d++) {
            if (scores[d] > -INFINITY_F / 2.0f) {
                total_exp += expf((scores[d] - max_score) / T);
            }
        }

        // Sample from softmax
        float rn = curand_uniform(&local_state);
        float cum = 0.0f;
        int chosen = -1;
        for (int d = 0; d < 26; d++) {
            if (scores[d] > -INFINITY_F / 2.0f) {
                cum += expf((scores[d] - max_score) / T) / total_exp;
                if (rn < cum) { chosen = d; break; }
            }
        }
        if (chosen < 0) continue;

        // Attempt invasion
        int nz = z + NEIGH_OFFSETS[chosen][0];
        int ny = y + NEIGH_OFFSETS[chosen][1];
        int nx = x + NEIGH_OFFSETS[chosen][2];
        int n_idx = nz * HPW + ny * W + nx;

        float r_target = resistance[n_idx];
        // bit2: extra-pancreatic breakthrough uses invasiveness only (no pressure)
        bool is_outside = (excluded[n_idx] & 0x04) != 0;
        float p_accum = is_outside ? 0.0f : (float)pressure[idx * 26 + chosen];
        float logit = lambda_press * p_accum + lambda_inv * c_inv - r_target;
        float success_prob = 1.0f / (1.0f + expf(-logit));

        if (curand_uniform(&local_state) < success_prob) {
            // Success: conditionally add 1 only if target is still empty/alive
            // (S1/S2 fix: use atomicCAS to prevent adding to dead or overfull cells)
            int old = state[n_idx];
            while (old >= 0 && old < threshold) {
                if (atomicCAS(&state[n_idx], old, old + 1) == old) break;
                old = state[n_idx];
            }
            atomicExch(&pressure[idx * 26 + chosen], 0);  // reset pressure, atomic
        } else {
            // Failure: accumulate pressure (atomic), but NOT for extra-pancreatic
            // targets (breakthrough is invasiveness-driven, not pressure-driven)
            if (!is_outside) {
                atomicAdd(&pressure[idx * 26 + chosen], 1);
            }
        }
    }

    // ===== R3: Crowding death (second pass) =====
    for (int idx = tid; idx < total; idx += stride) {
        int curr = state[idx];
        // S2 fix: include overfull cells (>= threshold), skip boundary markers
        if (curr < threshold || curr >= outrange_standard_val) continue;

        // Count occupied neighbors (state >= threshold)
        int z = idx / HPW;
        int rem = idx % HPW;
        int y = rem / W;
        int x = rem % W;

        int occupied = 0;
        for (int d = 0; d < 26; d++) {
            int nz = z + NEIGH_OFFSETS[d][0];
            int ny = y + NEIGH_OFFSETS[d][1];
            int nx = x + NEIGH_OFFSETS[d][2];
            if (!in_bounds(nz, ny, nx, D, H, W)) continue;
            int n_idx = nz * HPW + ny * W + nx;
            if (state[n_idx] >= threshold) occupied++;
        }

        // R3 crowding death: only cells almost completely surrounded
        // (occupied > occupied_threshold) die, with per-step probability p_death.
        // Parameterized so it can be calibrated independently (defaults:
        // occupied_threshold=24, p_death=0.01 => low necrosis, PDAC central only)
        // Note: "ghost pressure" — neighbors' pressure toward this dead cell is
        // retained (dead cells never resurrect, so it only mildly biases their
        // softmax; the chosen direction is rejected by CAS when target <0).
        // Accepted as-is; full cleanup deferred to double-buffer refactor.
        if (occupied > occupied_threshold && curand_uniform(&local_state) < p_death) {
            // S1/S3 fix: atomic write + clear all 26 pressure directions
            atomicExch(&state[idx], -1);
            for (int d = 0; d < 26; d++) {
                atomicExch(&pressure[idx * 26 + d], 0);
            }
        }
    }
}
