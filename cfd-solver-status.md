# CFD Solver Status

## 2026-04-12 - Continuation Re=100->300->1000 (mesh coarse)

### Summary
- B1 (Re=100, from zero): failed at physical step 2 (`t=0.002 s`), Newton reached max 30 iterations without convergence.
- B2 (Re=300, warm-start from B1): not executed because B1 did not produce a valid continuation state.
- B3 (Re=1000, warm-start from B2): not executed.
- Short diagnostic run (Re=100, `t_end=5e-4`): fully converged (`converged=1`, `NewtonIters=1`).

### Evidence
- B1 job: `14589.login01`
- B1 output: `output/cont_re100`
- SA init check in B1: `Init check: ||rho_nu~||_L2 = 0`
- B1 final non-converged residual breakdown at step 2:
  - `rho`: `L2 = 0.00391053`
  - `rho_u`: `L2 = 8.23167`
  - `rho_v`: `L2 = 1.52234`
  - `rho_E`: `L2 = 942.148` (dominant)
  - `rho_nu~`: `L2 = 0`
- Diagnostic job: `14592.login01`
- Diagnostic output: `output/cont_re100_diag_t5e4`

### Interpretation
- SA wall fix is active and effective on initialization (`rho_nu~` zero on wall path).
- The main unresolved nonlinearity is still energy-dominated (`rho_E`) beyond the very first tiny step.
- No complete Re=100 long run is available yet, so continuation to Re=300 and Re=1000 remains blocked.
