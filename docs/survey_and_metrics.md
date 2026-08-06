# PDAC Risk Factors: Systematic Survey & CA Integration

## 1. Literature Survey: Risk Factor Relative Risks

### Sources
American Cancer Society (2025), SEER (2018), IARC/WHO (2024 updates)

| Factor | RR | 95% CI | Source | Notes |
|--------|-----|--------|--------|-------|
| **Smoking** (current vs never) | **2.0** | 1.8-2.2 | ACS 2025; IARC Monograph 100E | ~25% of PDAC attributable to smoking |
| **Obesity** (BMI≥30 vs <25) | **1.2** | 1.1-1.4 | Renehan et al. Lancet 2008; ACS 2025 | Per 5 kg/m² increase: RR≈1.10 |
| **Diabetes** (T2DM) | **1.5** | 1.3-1.8 | ACS 2025; Bosetti et al. Ann Oncol 2014 | New-onset DM may be early marker |
| **Sex** (male vs female) | **1.2** | 1.1-1.3 | SEER 2018; ACS 2025 | Partially confounded by smoking |
| **Age** (per decade >45) | **~1.5×** per 10yr | — | SEER 2018 | Median dx age=70; risk rises sharply after 50 |
| **Chronic pancreatitis** | **2.0-3.0** | — | ACS 2025 | Confounded by smoking/alcohol |
| **Family history** (1st-degree) | **2.0** | 1.5-2.7 | Jacobs et al. 2021 | ~10% of PDAC have family history |
| **Alcohol** (heavy, >3 drinks/d) | **1.2** | — | Lucenteforte et al. Ann Oncol 2012 | Weak association, partly via pancreatitis |

### Implementation in CA
**Coding formula:** `grow_per_cell = ceil(Π RR_i)`
- Baseline: grow_per_cell=1 (single growth attempt per step)
- High-risk patient (smoker+obese+diabetic+male+70yr): grow_per_cell ≈ ceil(2.0×1.2×1.5×1.2×1.3) = ceil(5.6) = **6**

## 2. Evaluation Metrics

### 2.1 T-Stage Correspondence (Clinical Validity)
Measure generated tumor diameter vs AJCC 8th Edition T-stage cutoffs:

| T-stage | AJCC Definition | Voxel Equivalent | Our Target |
|---------|----------------|-----------------|------------|
| T1 | ≤2cm, confined to pancreas | ≤23 vox diameter | Small steps (60-80) |
| T2 | >2cm, confined to pancreas | >23 vox diameter | Medium steps (100-120) |
| T3 | Extends beyond pancreas | Capsule break = True | Large steps (150-200) |

### 2.2 Shape Metrics
- **Sphericity:** `(π^(1/3) × (6V)^(2/3)) / A` where A = surface area
- **Elongation ratio:** PCA λ₁/λ₃ (ratio of longest to shortest axis)
- **Surface regularity:** Convexity = V / V_convex_hull

### 2.3 Anisotropy Index
Measured by deviation from isotropic growth:
- **Isotropy score:** Variance of PCA eigenvalues / mean²
- **Directional bias:** Dot product of growth direction with vessel/duct axis

### 2.4 Volume Distribution
Risk-stratified volume comparison to verify:
- Low risk < mid risk < high risk (monotonic increase)
- Coefficient of variation across seeds at fixed parameters
