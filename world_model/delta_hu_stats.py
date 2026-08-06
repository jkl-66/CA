"""ΔHU statistics from real PDAC data (MSD Task07 Pancreas)
Computed from N=30 cases. Used as conditional prior for diffusion sampling.
"""
import json, numpy as np

DELTA_HU_STATS = {
    "n_cases": 30,
    "mean": -15.6, "std": 34.6,
    "p5": -80.7, "p25": -34.8, "p50": -9.5, "p75": 10.0, "p95": 32.4,
}

def sample_delta_hu(rng=None, mode="gaussian"):
    """Sample ΔHU from the real-data distribution."""
    if rng is None: rng = np.random
    if mode == "gaussian":
        return rng.normal(DELTA_HU_STATS["mean"], DELTA_HU_STATS["std"])
    elif mode == "uniform":
        return rng.uniform(DELTA_HU_STATS["p5"], DELTA_HU_STATS["p95"])
    else:  # empirical
        # Mixture: 70% hypodense (ΔHU<0), 30% isodense/hyperdense
        if rng.random() < 0.7:
            return -rng.exponential(25)  # mostly -10 to -80
        else:
            return rng.uniform(-10, 40)
