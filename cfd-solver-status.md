# CFD Solver Status

## 2026-04-13 - PTC sweep finale + continuation pipeline (fase 8)

### Summary
- PTC confermato efficace sul muro storico: step 3 superato stabilmente.
- Sweep finale completato:
  - `tau0=5e-4, ser=0.0` (tau fisso): run corta Re=100 completata fino a `t_end=0.003`.
  - `tau0=1e-4, ser=1.0`: fallimento severo a step 5 (`|R|/|R0|=0.743`).
- Best operativo corrente: `use_ptc=1`, `ptc_tau0=5e-4`, `ptc_ser_exp=0.0`.
- Run lunga Re=100 con `t_ramp=1.5` (job `14631`) fallita a step 16 (`t=0.008`, `|R|/|R0|=0.342`).
- Retry lunga Re=100 con ramp aumentata (`t_ramp=3.0`, job `14636`) fallita a step 18 (`t=0.009`, `|R|/|R0|=0.448731`).
- Probe aggiuntivo a smorzamento forte (`tau0=1e-5`, `ser=0.0`, job `14644`) fallito gia' a step 1.
- Continuation Re=300/Re=1000 non avviata: prerequisito Re=100 lunga convergente ancora non soddisfatto.

### Evidence
- Sweep jobs:
  - `14630.login01` (`output/ptc_re100_tau5e4_ser0`) -> completo, checkpoint scritto.
  - `14629.login01` (`output/ptc_re100_tau1e4_ser1`) -> fail step 5.
- Long jobs:
  - `14631.login01` (`output/cont_re100_ptc_long`) -> fail step 16.
  - `14636.login01` (`output/cont_re100_ptc_long_r30`) -> fail step 18.
  - `14644.login01` (`output/ptc_re100_tau1e5_ser0`) -> fail step 1.

### analytic_ad status
- Test `analytic_ad` eseguito con PTC best: job `14634.login01`.
- Esito: convergenza completa su run corta (`t_end=0.003`), output in `output/ptc_ad_re100_tau5e4_ser0`.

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
