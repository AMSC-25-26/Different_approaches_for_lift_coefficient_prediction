# Piano CFD — Riscrittura da zero con lifex-cfd

## 0. Decisioni vincolanti

- **Framework**: `lifex-cfd` (MOX Polimi, basato su deal.II)
- **Equazioni**: Navier-Stokes incompressibile (Q2-Q1 Taylor-Hood)
- **Compressibilità**: correzione Prandtl-Glauert in post-processing (`Cl_comp = Cl_inc / sqrt(1 - M²)`)
- **Tempo**: BDF implicito, unsteady con ramp lineare di velocità inlet
- **Direzione flusso**: monodirezionale (inlet → outlet), no farfield circolare
- **Validazione**: 3 step incrementali, no salti
- **Esclusioni esplicite**: niente SA a Re=100, niente compressibile monolitico, niente farfield caratteristiche

## 1. Setup ambiente

1. Clone `lifex` core + `lifex-cfd` da repo MOX
2. Build con deal.II già installata (versione richiesta da lifex)
3. Run di un tutorial vascolare incluso per verifica installazione
4. Ispezione struttura `lifex-cfd` per capire dove inserire nuovi casi:
   - cartella casi (probabilmente `apps/` o `examples/`)
   - parametri runtime (`.prm` files)
   - factory mesh / BC

Output atteso fase 0: tutorial vascolare gira, eseguibile lifex-cfd disponibile.

## 2. Step A — Cilindro 2D Re=100 (validazione solver)

### A.1 Dominio e mesh

- Rettangolo: `x ∈ [-15D, 25D]`, `y ∈ [-10D, 10D]` con `D=1`
- Cilindro centrato in `(0,0)`, diametro 1
- Boundary layer strutturato attorno al cilindro (10-15 layer, growth ratio 1.2)
- Transizione a triangoli/quad nel campo
- Wake refinement box `x ∈ [0.5, 15]`, `y ∈ [-2, 2]`
- Tag fisici **distinti**:
  - `1` = cilindro (no-slip)
  - `2` = inlet (left)
  - `3` = outlet (right)
  - `4` = top
  - `5` = bottom

Mesh size indicativi: `lc_wall=0.02`, `lc_wake=0.1`, `lc_far=0.5`. Target ~30k-50k celle.

### A.2 Boundary conditions

- **Inlet**: Dirichlet `u = (U(t), 0)`, dove `U(t) = U_∞ · min(t/t_ramp, 1)`
- **Outlet**: do-nothing (zero traction Neumann)
- **Top/bottom**: free-slip (`u·n = 0`, `τ·t = 0`)
- **Cilindro**: no-slip `u = 0`

Parametri: `U_∞ = 1`, `D = 1`, `ν = 0.01` → `Re = 100`. `t_ramp = 1.0` (1 tempo caratteristico).

### A.3 Discretizzazione e solver

- Elementi: Q2 velocità, Q1 pressione (Taylor-Hood, inf-sup stabile)
- Tempo: BDF2, `dt = 0.05` (`CFL ≈ 1` con velocità unitaria)
- Linearizzazione: 2-3 iterazioni Picard, poi Newton fino a `||R|| < 1e-8`
- Linear solver: GMRES + precondizionatore a blocchi (Cahouet-Chabard o SIMPLE-style già in lifex)
- `t_end = 100` (raggiunge regime di shedding stabile)

### A.4 Post-processing

- Cd, Cl per timestep (integrale forze su cilindro)
- FFT del Cl per estrarre Strouhal
- Output VTK ogni 1 unità di tempo

### A.5 Criteri di accettazione

| Quantità | Valore atteso | Tolleranza |
|---|---|---|
| Cd medio | 1.32-1.36 | ±5% |
| Cl ampiezza | 0.30-0.35 | ±10% |
| Strouhal | 0.164-0.166 | ±2% |

Riferimenti: Schäfer & Turek 1996, Henderson 1995, Williamson 1996.

**Se A non passa → STOP. Niente fase B.**

## 3. Step B — NACA0012 Re=1000 (validazione su profilo)

### B.1 Mesh

- Stesso dominio rettangolare (scalato per `c=1`): `x ∈ [-15c, 25c]`, `y ∈ [-10c, 10c]`
- C-grid o O-grid attorno al profilo, transizione a free mesh nel far-field
- Boundary layer strutturato: `y+ < 1` al primo nodo (per Re=1000 basta `Δy ≈ 1e-3 c`)
- Refinement leading edge e trailing edge
- Stessi 5 tag fisici di A

### B.2 BC e parametri

- Identici ad A, con `ν = 1e-3` per `Re = 1000`
- α inizialmente 0°, poi sweep `α ∈ {-4, -2, 0, 2, 4}`°
- α implementato come rotazione del vettore inlet: `u_in = U_∞ (cos α, sin α)`

### B.3 Criteri di accettazione

- Cl-α slope confronto con XFOIL (a Re=1000 è viscoso ma laminare)
- Cd valori in linea con letteratura
- Nessuna oscillazione spuria pressione (no checkerboard)

## 4. Step C — SC(2)-0010 a Re target paper

### C.1 Geometria

- Profilo SC(2)-0010 da coordinate ufficiali (Harris 1990, NASA TP-2969)
- Chord `c = 1`, parametrizzato per supportare variazioni `t/c` e `R_LE` (futuro dataset)

### C.2 Re e Mach

- Paper usa Re basato su corda con condizioni ISA 5000 m, M=0.35
- Ricalcolare `ν` corrispondente per ogni `c` del dataset
- `M=0` nel solver (incompressibile), correzione PG applicata in post

### C.3 Workflow dataset

Per ogni configurazione `(profilo, α)`:
1. Generazione mesh automatica da coordinate
2. Run lifex-cfd (steady-like via lungo unsteady o pseudo-time)
3. Estrazione Cl, Cd, Cm
4. Correzione PG: `Cl_comp = Cl_inc / sqrt(1 - 0.35²) = Cl_inc / 0.937`
5. Salvataggio `(geometria, α, Re, Cl_comp)` in dataset training

### C.4 Profili icati

- Import coordinate iced da codice icing esistente (output ML del paper)
- Mesh adattata a leading edge irregolare (Gmsh con refinement field su curvatura)
- Stesso workflow di C.3

## 5. Regole operative durante sviluppo

### Per il coding agent

- **Mai** introdurre un parametro nuovo senza prima provare i default lifex-cfd
- **Mai** disattivare stabilizzazioni built-in di lifex-cfd "per debug"
- Ogni run deve produrre log strutturato con: timestep, Newton iter, residuo, Cd, Cl
- Mesh in file separato `.msh`, geometria in `.geo` versionato
- Parametri in `.prm` file per ogni run, mai hardcoded
- Output in cartelle nominate `runID_descrittore` per evitare overwrite

### Per il supervisore (Claude)

- Validare ogni step prima di passare al successivo
- Confronto numerico esplicito con riferimenti pubblicati
- Bloccare salti di fase senza criteri soddisfatti
- Mantenere log decisioni tecniche in `DECISIONS.md`

## 6. Anti-pattern da evitare (lezioni dal codice precedente)

Da `MEMORY.md`, errori da NON ripetere:

1. **Compressibile a low-Mach senza preconditioning** → causa stiffness fatale
2. **Q1-Q1 monolitico** → checkerboard pressione, nessuna stabilizzazione locale risolve
3. **Farfield circolare con BC caratteristiche** → onde rho_E entranti unbounded
4. **SA attivo a Re=100** → inutile e fonte di instabilità
5. **Tuning ossessivo di limiter/PTC/damping** → maschera bug strutturali invece di risolverli
6. **Direct solver UMFPACK su sistema monolitico grande** → memoria esplode, no scaling
7. **Ramping più lungo come fix universale** → non risolve instabilità spaziali

## 7. Deliverable per fase

| Fase | Deliverable | Validazione |
|---|---|---|
| 0 | lifex-cfd buildato, tutorial gira | Output atteso tutorial |
| A | Cilindro Re=100 con Cd/Cl/St corretti | Schäfer-Turek match |
| B | NACA0012 Re=1000 con Cl-α | XFOIL confronto |
| C.1 | SC(2)-0010 clean Cl-α, sweep α | Trend fisico ragionevole |
| C.2 | Pipeline iced airfoils → dataset | Replica risultati paper |

## 8. Prossima azione concreta

**Coding agent task #1**: Setup ambiente lifex-cfd.

1. Identificare repo ufficiale lifex e lifex-cfd
2. Verificare prerequisiti (deal.II versione, Trilinos, p4est)
3. Build su macchina target
4. Run tutorial vascolare incluso, salvare log
5. Report al supervisore con: versioni, eventuali errori, output tutorial

Solo dopo successo task #1 si passa a Step A mesh generation.