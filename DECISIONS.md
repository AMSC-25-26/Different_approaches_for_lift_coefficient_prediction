# DECISIONS

## Decisioni vincolanti (da PLAN.md §0)

- Framework: lifex-cfd (MOX Polimi, basato su deal.II).
- Equazioni: Navier-Stokes incompressibile con elementi Taylor-Hood Q2-Q1.
- Compressibilita: correzione Prandtl-Glauert solo in post-processing (`Cl_comp = Cl_inc / sqrt(1 - M^2)`).
- Tempo: schema implicito BDF in unsteady con ramp lineare della velocita in ingresso.
- Direzione flusso: monodirezionale inlet -> outlet, senza farfield circolare.
- Validazione: avanzamento per step incrementali (A -> B -> C) senza salti.
- Esclusioni esplicite: no SA a Re=100, no compressibile monolitico, no farfield caratteristiche.

## Validation Gate per fase

### Step A - Cilindro 2D Re=100

- Cd medio atteso: 1.32-1.36 (tolleranza +/-5%).
- Cl ampiezza attesa: 0.30-0.35 (tolleranza +/-10%).
- Strouhal atteso: 0.164-0.166 (tolleranza +/-2%).
- Regola di avanzamento: se Step A non passa, STOP e non si procede a Step B.

### Step B - NACA0012 Re=1000

- Curva Cl-alpha coerente con confronto XFOIL.
- Cd in linea con letteratura per regime laminare a Re=1000.
- Assenza di oscillazioni spurie di pressione (no checkerboard).

## Anti-pattern vietati (da PLAN.md §6)

1. Compressibile low-Mach senza preconditioning.
2. Q1-Q1 monolitico con checkerboard di pressione.
3. Farfield circolare con BC caratteristiche (onde entranti non controllate).
4. SA attivo a Re=100.
5. Tuning eccessivo limiter/PTC/damping per mascherare bug strutturali.
6. Direct solver UMFPACK su sistemi monolitici grandi (non scalabile in memoria).
7. Usare ramping lungo come fix universale di instabilita spaziali.

## Log decisioni tecniche (datato)

- 2026-04-17: Avvio task #1 setup ambiente lifex-cfd. Policy operativa confermata: build e run via PBS mandatory, con sola diagnostica rapida in interattivo.
- 2026-04-17: Repository canonici fissati su branch main: lifex-public e lifex-cfd via HTTPS GitLab.
- 2026-04-17: Gate di validazione formalizzati da PLAN.md prima di qualsiasi passaggio di fase.
