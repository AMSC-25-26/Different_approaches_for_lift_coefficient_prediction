# Diagnosi: GMRES Crash al Step 1

## Problema Osservato

**Test 1 (minimal config)**:
- Config minimalista: solo parametri essenziali
- Crash dopo 162.7s in LinearSolver (GMRES)
- Step completati: 1 (solo setup)
- Errore: Segfault in `dealii::SolverGMRES<>::solve()`

**Timing**:
```
Fluid dynamics / System assembly:           1.534s
Fluid dynamics / Preconditioning and solving: 158.240s
Fluid dynamics / Linear solver:             157.139s
(crash durante GMRES)
```

## Possibili Cause

### 1. **Mesh Incompatibility with lifex deal.II**
- Lifex specifica "Element type: Hex" ma mesh è 2D quad
- Deal.II in 2D interpreta "Hex" come quadrilateral
- ✅ **This should work**, ma potrebbe avere corner cases

### 2. **Poor Conditioning (High Aspect Ratio)**
- C-grid con 22 BL layers → aspect ratio ~1000 nelle celle BL
- **Mesh size 3× finer** (35k vs previous) → conditione numero peggiore
- GMRES con precondizionatore InexactBlockLU potrebbe divergere
- **Sintomo**: Long linear solve (~157s) prima del crash

### 3. **Preconditioner Issues**
- InexactBlockLU richiede assunzioni sulla block structure
- Mesh nuova potrebbe avere fill-in diverso, conditioning pessimo
- **Solution**: Increase tolerance, max iterations, o usa precondizionatore diverso

### 4. **Physical Setup**
- Ramp time 0.1s → velocità ramps from 0 to 112 m/s rapidamente
- Early divergence classico è BCs mal definite
- Verificare: Density=0.74, Viscosity=1.62e-5 (ISA corretti? Sì)

## Test 2: Complete Config with Solver Tuning

Ha aggiunto:
```json
"Linear solver": {
    "Maximum number of iterations": "20000",
    "Tolerance": "1e-4",
    "Reduction": "1e-4"
}
```

Questo dovrebbe dare al GMRES:
- Più iterazioni (default ~300)
- Tolerance più loose (1e-4 vs 1e-6)
- Reduction ratio meno aggressivo

**Expected**: Dovrebbe evitare divergenza per lack of iterations.

## Plan B: If Crash Persists

### Option 1: Coarsen Mesh
- Reduce N_NORMAL: 22 → 15
- Reduce BL_PROGRESSION: 1.31 → 1.15
- Generate new mesh, retest
- **Pro**: Fewer DoFs, better conditioning
- **Con**: Worse BL resolution (y+ ≈ 8-10)

### Option 2: Modify Solver Parameters
- Reduce ramp load time: 0.1 → 1.0 (slower velocity ramp)
- Increase linear solver iterations further
- Use different preconditioner (if available)

### Option 3: Investigate Mesh Quality Metrics
- Compute aspect ratio distribution
- Check for badly shaped elements (even if distortion=0.996)
- Use gmsh quality metrics instead of visual check

## Next Action

Wait for Test 2 result. If:
- ✅ Test 2 completes → Diagnosis: Solver tolerance issue, fixed.
- ❌ Test 2 still crashes → Diagnosis: Mesh or preconditioner issue. Proceed to Option 1/2/3.
