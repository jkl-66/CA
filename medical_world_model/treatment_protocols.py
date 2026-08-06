"""Treatment protocol definitions for MeWM simulation.
Each treatment is modeled as a set of CA parameter perturbations.

Distills MeWM (arXiv:2506.02327) framework:
  Policy Model → action plan (which treatment)
  Dynamics Model → CA simulates tumor under this treatment
  Inverse Dynamics → compare outcomes to select optimal plan
"""
import copy

# Baseline CA parameters (no treatment)
BASELINE_PARAMS = {
    'threshold': 10,
    'organ_standard_val': 0,
    'outrange_standard_val': 160,
    'lambda_press': 0.5,
    'lambda_inv': 0.3,
    'c_inv': 1.0,
    'T': 0.5,
    'p_death': 0.01,
    'occupied_threshold': 24,
    'n_steps': 200,
}

# Treatment effects: each modifies a SUBSET of parameters
# The CA reuses the same kernel - we just change inputs
TREATMENTS = {
    'no_treatment': {
        'label': 'No Treatment (Control)',
        'description': 'Tumor grows freely with baseline parameters',
        'params': {},  # no changes from baseline
        'color': 'red',
    },
    'chemotherapy': {
        'label': 'Chemotherapy',
        'description': 'Systemic cytotoxic: reduced growth + increased death',
        'params': {
            'lambda_inv': 0.15,      # reduced invasiveness (-50%)
            'c_inv': 0.5,            # reduced baseline invasion
            'p_death': 0.25,         # increased crowding death (+150%)
        },
        'color': 'blue',
    },
    'targeted_therapy': {
        'label': 'Targeted Therapy',
        'description': 'Molecular-targeted: directional growth inhibition',
        'params': {
            'lambda_inv': 0.2,       # reduced invasion
            'p_death': 0.15,         # slightly increased death
            'T': 0.3,                # lower softmax temp = more directional
        },
        'color': 'green',
    },
    'radiation': {
        'label': 'Radiation Therapy',
        'description': 'Focal damage: creates death zone at tumor center',
        'params': {
            'n_steps': 80,           # shorter simulation (tumor partially destroyed)
            'p_death': 0.5,          # high death probability
        },
        'color': 'orange',
    },
}


def get_treatment_params(treatment_name, steps=200):
    """Get full CA params for a given treatment.
    
    Returns dict with all PARAMS keys, overridden by treatment effects.
    Start from baseline, override with treatment-specific changes.
    """
    params = copy.deepcopy(BASELINE_PARAMS)
    params['n_steps'] = steps
    
    if treatment_name in TREATMENTS:
        overrides = TREATMENTS[treatment_name]['params']
        for k, v in overrides.items():
            if k in params:
                params[k] = v
    
    return params
