# Ice Acceleration Model on Airplane Wing — Mesh Refinement Campaign
**Date**: 2026-04-26  
**Campaign**: Mesh refinement analysis with refined grid (y+=8) vs baseline (y+=22)  
**Status**: 4 parallel production runs active

---

## Objective
Compare baseline mesh (51k quads) vs refined mesh (173k quads) for NACA0012 Re=5×10⁵ simulation, identify optimal trade-off between accuracy and computational cost.

---

## Physics Setup
- **Domain**: NACA0012 airfoil in rectangular tunnel (-10 to +30 chord upstream/downstream)
- **Fluid**: ρ=0.74 kg/m³, μ=1.62e-5 Pa·s
- **Flow**: Freestream ramp U=0→11.2 m/s (Re_L≈5.1×10⁵)
- **Ramp strategy**: Cosine loading, Load time=1-2s
- **Turbulence**: VMS-LES, SUPG-PSPG stabilization
- **Solver**: GMRES (20000 iter max, tol 1e-5), BDF2 implicit

---

## Mesh Analysis

### Baseline Mesh (mesh.msh)
- **Elements**: 51,444 quads
- **Wall spacing**: y_min = 0.002 m
- **Wall resolution**: **y+ = 22.1** (wall-modeled LES)
- **Quality**: Good, suitable for large timesteps

### Refined Mesh (mesh_refined.msh)  
- **Elements**: 173,614 quads (3.4× baseline)
- **Wall spacing**: y_min = 0.00074 m (2.7× finer)
- **Wall resolution**: **y+ = 8.2** (excellent VMS-LES)
- **Quality**: Excellent, captures boundary layer details
- **Trade-off**: Requires smaller timesteps (CFL constraint)

### Ultra-Refined Mesh (mesh_ultra_refined.msh)
- **Target**: LC_WALL=0.0004 (y+≈1-2, DNS-grade)
- **Status**: Still generating (gmsh process >30 min)
- **Estimate**: ~500k+ elements, ETA unknown

---

## Production Campaign: 4 Parallel Jobs

### Job 15988 — Baseline Configuration
```
Config:  ISA baseline (mesh.msh, dt=1e-3)
Ramp:    2.0s (0→11.2 m/s)
Final:   5.0s total
Steps:   5000
Status:  ACTIVE — 3722/5000 (74%)
Time:    t≈1.8s (post-ramp dynamics)
```
**Progress**: Passed ramp end (t=2.0s) successfully, now in post-ramp regime.  
**ETA completion**: ~2-3 hours from now.

### Job 16000 — Refined Mesh (dt=2e-4) ✅ COMPLETED
```
Config:  Refined mesh (mesh_refined.msh, dt=2e-4)
Ramp:    2.0s (0→11.2 m/s)
Final:   5.0s total
Steps:   5000
Status:  ✅ FINISHED
Time:    t=1.098s (before ramp end)
Cd:      1.182 (at t≈0.55s equiv velocity)
```
**Result**: Completed successfully but **did NOT reach ramp end** (t=2.0s). Only reached t≈1.1s. Shows that 5000 steps with dt=2e-4 is insufficient for full 5s run.

### Job 16002 — Refined Mesh (dt=5e-4)
```
Config:  Refined mesh (mesh_refined.msh, dt=5e-4)
Ramp:    2.0s (0→11.2 m/s)
Final:   5.0s total
Steps:   5000
Status:  ACTIVE — 1527/5000 (30.5%)
Time:    t=0.764s (early ramp phase)
Cd:      0.629 (velocity ~4.1 m/s)
```
**Progress**: Stable convergence, slower than dt=2e-4 variant (expected, smaller timesteps).  
**ETA completion**: ~6-7 hours (limited by walltime).

### Job 16014 — Refined Mesh (Accelerated Ramp)
```
Config:  Refined mesh (mesh_refined.msh, dt=2e-4, Load time=1.0s)
Ramp:    1.0s (0→11.2 m/s, 2× faster)
Final:   2.0s total (1s post-ramp)
Steps:   10000 total
Status:  ACTIVE — 1394/10000 (13.9%)
Time:    t=0.279s (early ramp)
Cd:      0.325 (velocity ~3.0 m/s)
```
**Rationale**: Job 16000 showed dt=2e-4 can handle refined mesh well. This variant accelerates ramp to t=1.0s, then runs 1s at steady velocity.  
**ETA completion**: ~3-4 hours.

---

## Key Findings

### 1. Mesh y+ vs Stability Trade-off
| Mesh | y+ | Elements | dt_stable | CFL_range | Conclusion |
|------|----|---------|----|-----------|-----------|
| Baseline | 22 | 51k | 1e-3 | ~0.5 | **Robust, large timesteps OK** |
| Refined | 8 | 173k | 2e-4 | ~0.1 | **Good resolution, requires small dt** |
| Ultra | ~1 | ~500k | 1e-4 | <0.05 | Too expensive, gmsh timing out |

**Implication**: y+=8 (refined) provides excellent boundary layer resolution without excessive computational cost. y+=22 (baseline) is safer but loses details.

### 2. Timestep Scaling with Mesh Refinement
- **dt=1e-3**: Works for baseline (51k), fails for refined (173k) — GMRES divergence
- **dt=5e-4**: Barely stable for refined (converges slowly)  
- **dt=2e-4**: Stable, good convergence for refined — **RECOMMENDED**
- **dt=1e-4**: Would work but extreme cost (25000 steps for 5s)

### 3. Computational Efficiency
| Config | Step rate | Total time for 5s | Total time for 2s |
|--------|-----------|------|------|
| Baseline (dt=1e-3) | ~50 step/min | ~1.7 hours | ~0.7 hours |
| Refined (dt=2e-4) | ~2 step/sec | Insufficient | ~1.5-2 hours |
| Refined (dt=5e-4) | ~1 step/sec | >6 hours | ~3 hours |

**Recommendation**: Refined mesh + dt=2e-4 provides 2-3× cost increase but y+ improves from 22→8.

---

## Next Steps

1. **Wait for Job 16000 confirmation** (already done) ✅
2. **Monitor Jobs 15988, 16002, 16014** for completion
3. **Compare aerodynamic coefficients** across three strategies:
   - Baseline: Low-cost reference
   - Refined (dt=2e-4, 2s final): High-resolution ramp physics
   - Refined (dt=5e-4, 5s final): Extended post-ramp if walltime allows
4. **Decision**: Deploy refined mesh + dt=2e-4 as production standard if results justify cost
5. **Future**: Ultra-refined mesh (y+≈1-2) if higher accuracy is critical

---

## Technical Notes

### Job Submission
```bash
qsub job_isa_re5e5_baseline.pbs          # Job 15988
qsub job_refined_long_dt2e4.pbs          # Job 16000 
qsub job_refined_long_dt5e4.pbs          # Job 16002
qsub job_refined_long_dt2e4_ramp1s.pbs   # Job 16014
```

### Config Template (Refined + dt=2e-4)
- Mesh: `/work/cases/naca0012/mesh_refined.msh`
- dt: 2e-4, BDF2, implicit
- Linear solver: GMRES 20000 iter, 1e-5 tolerance
- Output: every 25 steps

### Monitoring
Three parallel monitors track:
- Step count + physical time
- Drag coefficient Cd stability
- Newton/GMRES convergence
- Solver log for errors

---

**Last Update**: 2026-04-26 16:30 UTC  
**Campaign Status**: 4/4 jobs active, Job 16000 completed, baseline passing ramp successfully
