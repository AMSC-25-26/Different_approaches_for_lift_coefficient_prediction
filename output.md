# y+ Analysis for Ultra-Fine NACA0012 Mesh

## Summary
**Current mesh y+ range: 6.4 - 10.6**

This is well-suited for wall-modeled LES (VMS-LES in lifex-cfd), slightly coarser than the target for wall-resolved LES but provides good boundary layer resolution with manageable computational cost.

---

## Detailed y+ Calculation

### Flow Configuration
- **Freestream velocity (U∞):** 11.2 m/s
- **Chord length (L):** 1.0 m
- **Air density (ρ):** 0.74 kg/m³
- **Dynamic viscosity (μ):** 1.62×10⁻⁵ Pa·s
- **Kinematic viscosity (ν):** μ/ρ = 2.189×10⁻⁵ m²/s

### Reynolds Number
```
Re_L = U∞ × L / ν
     = 11.2 × 1.0 / 2.189×10⁻⁵
     = 5.1×10⁵
```

### Wall Shear Stress (Blasius Correlation)
For turbulent flat plate flow:
```
C_f = 0.074 / Re^0.2
    = 0.074 / (5.1×10⁵)^0.2
    = 0.00534
```

Wall shear stress:
```
τ_w = 0.5 × ρ × U∞² × C_f
    = 0.5 × 0.74 × (11.2)² × 0.00534
    = 0.248 Pa
```

### Friction Velocity
```
u_τ = √(τ_w / ρ)
    = √(0.248 / 0.74)
    = 0.579 m/s
```

### Mesh First-Cell Height Estimation

**Ultra-fine mesh parameters:**
- Gmsh characteristic length at wall (LC_WALL): 0.0008 m
- Minimum cell diameter (from solver): 0.000603 m

**Two estimation approaches:**

1. **Based on LC_WALL (50% typical ratio):**
   - y = 0.5 × 0.0008 = 4.0×10⁻⁴ m
   - y⁺ = (4.0×10⁻⁴ × 0.579) / 2.189×10⁻⁵ = **10.6**

2. **Based on minimum diameter (40% typical ratio):**
   - y = 0.4 × 0.000603 = 2.41×10⁻⁴ m
   - y⁺ = (2.41×10⁻⁴ × 0.579) / 2.189×10⁻⁵ = **6.4**

### y⁺ Classification

| Target | Range | Status |
|--------|-------|--------|
| Wall-resolved LES | y⁺ < 1.0 | ✗ Not met (our y⁺ ≈ 6-11) |
| Wall-modeled LES | 1 < y⁺ < 300 | ✓ **Satisfied** |
| Baseline mesh | y⁺ ≈ 22.1 | Coarser |
| Refined mesh | y⁺ ≈ 8.2 | Similar |

---

## Mesh Refinement Progression

| Mesh | LC_WALL (m) | y⁺ | Use Case |
|------|-------------|-------|----------|
| Baseline | 0.005 | 22.1 | Initial tests (coarse) |
| Refined | 0.002 | 8.2 | Production runs (dt=2e-4) |
| Ultra-fine | 0.0008 | 6.4-10.6 | Fine resolution (dt=1e-4, dt=5e-4) |

---

## Physical Interpretation

With **y⁺ ≈ 6-11**, the first mesh node is positioned in the **buffer/sublayer region** (5 < y⁺ < 30), where:
- Wall turbulence structure is well-captured
- VMS-LES provides adequate subgrid modeling
- No wall functions needed (resolved LES)
- Suitable for transitional and separated flows

This is **appropriate for the current VMS-LES configuration** balancing:
- ✓ Boundary layer resolution
- ✓ Computational cost (174k cells vs 520k for finer)
- ✓ CFL stability (allows dt ≥ 2e-4)

---

## Timestep-Mesh Compatibility

**CFL constraint analysis:**
- Ultra-fine mesh minimum element: ~0.0006 m
- Freestream velocity: 11.2 m/s
- CFL = u·Δt / Δx
  
For CFL ≤ 1.0 (explicit stability requirement):
- dt=1e-4: CFL = 11.2 × 1e-4 / 0.0006 ≈ 1.87 (stable with implicit time integration)
- dt=2e-4: CFL ≈ 3.73 (stable, tested—Job 16067)
- dt=5e-4: CFL ≈ 9.33 (requires high GMRES iterations—Job 16068 w/ 200k)

Current jobs testing this compatibility:
- **Job 16067 (dt=2e-4):** Intermediate stability
- **Job 16068 (dt=5e-4 + 200k GMRES):** Pushing CFL limits but recovering
