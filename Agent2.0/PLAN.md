# Piano CFD — Riscrittura da zero con lifex-cfd

## 0. Decisioni vincolanti

### 0.1 Stack tecnico
- **Framework**: `lifex-cfd` (MOX Polimi, basato su deal.II)
- **Repository**:
  - **canonico**: `https://gitlab.com/lifex/lifex-public` (monorepo lifex 2.0+)
  - reference storico: `https://gitlab.com/lifex/lifex-cfd` (wiki archiviato, da valutare in Task #1)
  - versione target: lifex 2.0+ (Bucelli et al., MOX Report 102/2024)
  - policy: buildare e usare `lifex-public`. `lifex-cfd` standalone solo se modulo CFD non integrato nel core 2.0
- **Equazioni**: Navier-Stokes incompressibile (Q2-Q1 Taylor-Hood)
- **Compressibilità**: correzione Prandtl-Glauert in post-processing (`Cl_comp = Cl_inc / sqrt(1 - M²)`)
- **Tempo**: BDF implicito, unsteady con ramp lineare di velocità inlet
- **Direzione flusso**: monodirezionale (inlet → outlet), no farfield circolare
- **Validazione**: 3 step incrementali, no salti

### 0.2 Esecuzione
- **Ambiente**: cluster PBS (mandatory)
- **Limite job**: 4 attivi/account
- **Build**: solo via `qsub job_build.pbs`, mai locale
- **Run**: solo via `qsub`, mai locale
- **Interattivo**: solo `module`, `git`, editing file, `qstat`, `cat`/`tail` log

### 0.3 Esclusioni esplicite
- Niente SA a Re=100
- Niente solver compressibile monolitico
- Niente farfield caratteristiche
- Niente riuso script vecchio progetto (`build/example_cfd`, `job_run.pbs` legacy, `submit_dataset_campaign.sh` legacy)
- Niente CLI flag-based (lifex usa `.prm` files)

### 0.4 Stato infrastruttura cluster (aggiornato 2026-04-17)

**Diagnostica completata, 4 strade testate**:

| Strada | Stato | Esito |
|---|---|---|
| Module load HPC | NEGATIVA | Solo moduli base sistema, no stack HPC |
| Spack | PARZIALE | Trovato in `/work/u11022931/spack` v1.1.0; `dealii@9.6.2` presente ma **`~trilinos`** |
| Apptainer/Singularity | POSITIVA | `apptainer 1.4.5` disponibile |
| Conda/Mamba | NEGATIVA | Non installato |

**Vincolo emerso da Task #2**:
- deal.II Spack disponibile (`azip5pr`, `qnycdjr`) compilato `+mpi +p4est +petsc ~trilinos`
- lifex-public **richiede** deal.II `+trilinos` (per `LinearAlgebraTrilinos`, `sacado_dfad` AD)
- Build Spack-based **non praticabile** senza nuova installazione deal.II `+trilinos`
- Bonus problema: PETSc/MPICH ABI mismatch nello stack Spack

**Decisione**: percorso Spack abbandonato per Task #3. Apptainer diventa **percorso primario**.

## 1. Setup ambiente cluster

### 1.1 Discovery (interattivo)
1. `module avail | grep -i -E 'dealii|trilinos|p4est|petsc|gcc|cmake|mpi'`
2. `module list` corrente
3. `qstat -u $USER` stato attuale
4. Riportare versioni trovate al supervisore

Requisiti minimi lifex 2.0:
- deal.II ≥ 9.5
- MPI (OpenMPI o MPICH)
- CMake ≥ 3.12
- Trilinos OPPURE PETSc (lifex supporta entrambi)
- p4est (per partizionamento parallelo deal.II)

Se mancano: STOP, riportare blocker. Non installare manualmente.

### 1.2 Clone repository (interattivo)
```bash
git clone https://gitlab.com/lifex/lifex-public.git
git clone https://gitlab.com/lifex/lifex-cfd.git
```
Salvare commit hash di entrambi in `DECISIONS.md`.

**Verifica integrazione CFD** (interattivo, da fare subito dopo clone):
1. Ispezionare struttura `lifex-public/`: cercare cartelle/moduli `cfd`, `navier_stokes`, `incompressible`, `apps/cfd`
2. Leggere `README.md` di lifex-public 2.0
3. Decidere:
   - Se modulo CFD presente in lifex-public 2.0 → buildare solo lifex-public, lifex-cfd come reference docs
   - Se modulo CFD assente → buildare lifex-cfd contro lifex-public installato
4. Documentare decisione con motivazione in `DECISIONS.md`

### 1.3 Build via PBS

**Storia tentativi**:
- Tentativo 1 (module load): fallito — moduli HPC non esposti
- Tentativo 2 (Spack `dealii ~trilinos`): fallito — manca Trilinos/Sacado richiesto da lifex-public; PETSc/MPICH ABI mismatch
- Tentativo 3 (Apptainer): **percorso attivo** — vedi §1.6

### 1.4 Build via Apptainer (percorso primario attivo)

Bypass completo dipendenze host. Apptainer disponibile sul cluster (v1.4.5).

**Sequenza operativa Task #3**:

1. Identificare immagine container ufficiale lifex
   - Cercare su `lifex.gitlab.io`, paper Africa et al. 2024, GitLab Container Registry MOX
   - Candidati: `registry.gitlab.com/lifex/lifex-public:latest`, Docker Hub `lifex/lifex`
   - Se non disponibile: usare base image deal.II ufficiale (`dealii/dealii` su Docker Hub) e buildare lifex dentro
   - Documentare immagine scelta + tag/digest in `DECISIONS.md`

2. Pull immagine via Apptainer
   ```bash
   apptainer pull lifex.sif docker://<image>:<tag>
   ```
   Salvare in path stabile, es. `containers/lifex.sif`.

3. Verifica immagine (interattivo, leggera)
   ```bash
   apptainer exec lifex.sif which cmake mpicxx
   apptainer exec lifex.sif cat /etc/os-release
   apptainer exec lifex.sif ls /usr/lib/cmake/deal.II 2>/dev/null
   ```

4. Riscrivere `job_lifex_build.pbs` per Apptainer
   - Niente `module load` né `spack load`
   - Usare `apptainer exec --bind` per montare workspace
   - Build CMake dentro container, output in path bind-mounted

5. Submit build via PBS, attendere, verificare eseguibile

6. Tutorial verifica: stesso pattern Apptainer, run con `.prm` di esempio

**Pattern PBS Apptainer**:
```bash
apptainer exec \
  --bind $PBS_O_WORKDIR:/workspace \
  --bind /work:/work \
  containers/lifex.sif \
  bash -c "cd /workspace/build && cmake ../external/lifex-public && make -j"
```

### 1.5 Backup: build da sorgente in container custom (solo se 1.4 fallisce)

Se nessuna immagine lifex pronta esiste:
1. Pull `dealii/dealii:v9.6.0` da Docker Hub
2. Verificare ha `+trilinos +p4est +mpi`
3. Apptainer exec → clone lifex-public, cmake, make dentro container
4. Persistere artefatti compilati su filesystem cluster (non dentro `.sif`)

### 1.6 Tutorial di verifica via PBS

**Tipo accettato**: qualsiasi tutorial purché soddisfi i criteri assoluti. NON deve necessariamente essere vascolare.

Ordine di preferenza:
1. Esterno/canale aerodinamico (più vicino a use-case finale)
2. Stokes/Poiseuille in canale 2D (semplice, soluzione analitica, riproducibile)
3. Cavity flow / lid-driven cavity (benchmark canonico)
4. Vascolare semplice (ultima scelta)

Criteri assoluti (non negoziabili):
- mesh inclusa nel repo (no download esterno)
- run < 30 min CPU singola
- output numerico documentato confrontabile con valore atteso

Workflow:
- Identificare candidati tutorial in lifex-public/lifex-cfd
- Scegliere il primo che soddisfa criteri secondo ordine preferenza
- Scrivere `job_tutorial.pbs`
- Lancio via `qsub`, attesa, confronto numerico vs atteso
- Documentare scelta in `DECISIONS.md`

### 1.7 Output atteso fase 0
- `DECISIONS.md` aggiornato con immagine container scelta + digest
- `containers/lifex.sif` presente nel workspace
- Build success via Apptainer
- Tutorial passa con valore numerico atteso
- `job_lifex_build.pbs` riscritto per Apptainer, versionato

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

Mesh generata con Gmsh, file `.geo` versionato, file `.msh` formato compatibile lifex (probabilmente MSH 2.2 o MSH 4 hexa/tet).

### A.2 Boundary conditions

- **Inlet**: Dirichlet `u = (U(t), 0)`, dove `U(t) = U_∞ · min(t/t_ramp, 1)`
- **Outlet**: do-nothing (zero traction Neumann)
- **Top/bottom**: free-slip (`u·n = 0`, `τ·t = 0`)
- **Cilindro**: no-slip `u = 0`

Parametri: `U_∞ = 1`, `D = 1`, `ν = 0.01` → `Re = 100`. `t_ramp = 1.0`.

### A.3 Discretizzazione e solver (configurazione lifex `.prm`)

- Elementi: Q2 velocità, Q1 pressione (Taylor-Hood, inf-sup stabile)
- Tempo: BDF2, `dt = 0.05`
- Linearizzazione: 2-3 iterazioni Picard, poi Newton fino a `||R|| < 1e-8`
- Linear solver: GMRES + precondizionatore a blocchi (built-in lifex-cfd)
- `t_end = 100`

### A.4 Workflow PBS per Step A

Pattern (no flag CLI, solo `.prm`):
```bash
qsub -v PRM_FILE=cases/cyl_re100/run.prm,OUTPUT_SUBDIR=cyl_re100_baseline job_run.pbs
```

`job_run.pbs` nuovo deve:
- `module load` dipendenze
- `mkdir -p output/$OUTPUT_SUBDIR`
- Lanciare `mpirun build/lifex_cfd_main -f $PRM_FILE`
- Redirect log in `output/$OUTPUT_SUBDIR/run_live_${PBS_JOBID}.log`

### A.5 Post-processing

- Cd, Cl per timestep (integrale forze su cilindro)
- FFT del Cl per estrarre Strouhal
- Output VTK ogni 1 unità di tempo

### A.6 Criteri di accettazione

| Quantità | Valore atteso | Tolleranza |
|---|---|---|
| Cd medio | 1.32-1.36 | ±5% |
| Cl ampiezza | 0.30-0.35 | ±10% |
| Strouhal | 0.164-0.166 | ±2% |

Riferimenti: Schäfer & Turek 1996, Henderson 1995, Williamson 1996.

**Se A non passa → STOP. Niente fase B.**

## 3. Step B — NACA0012 Re=1000 (validazione su profilo)

### B.1 Mesh

- Stesso dominio rettangolare scalato per `c=1`: `x ∈ [-15c, 25c]`, `y ∈ [-10c, 10c]`
- C-grid o O-grid attorno al profilo, transizione a free mesh nel far-field
- Boundary layer strutturato: `Δy ≈ 1e-3 c` al primo nodo
- Refinement leading edge e trailing edge
- Stessi 5 tag fisici di A

### B.2 BC e parametri

- Identici ad A, con `ν = 1e-3` per `Re = 1000`
- α inizialmente 0°, poi sweep `α ∈ {-4, -2, 0, 2, 4}`°
- α implementato come rotazione del vettore inlet: `u_in = U_∞ (cos α, sin α)`

### B.3 Workflow campagna PBS

Generazione `.prm` da template via script (Python o bash + sed).
Submission con throttling `MAX_ACTIVE_JOBS=4`.
Pattern logico riutilizzabile da vecchio `submit_dataset_campaign.sh` ma con generazione `.prm` invece di flag.

### B.4 Criteri di accettazione

| Quantità | Valore atteso | Tolleranza | Riferimento |
|---|---|---|---|
| Cl-α slope (α ∈ [-2°, 2°]) | ~0.06-0.09 per deg | ±20% | XFOIL Re=1000, Kunz & Kroo 2000 |
| Cd a α=0° | 0.05-0.08 | ±25% | Letteratura Re basso |
| Cl asimmetria a α=0° (profilo simmetrico) | < 0.01 | assoluto | Test simmetria solver |
| Oscillazioni pressione spurie | nessun checkerboard visibile in ParaView | qualitativo | Anti-pattern §6.2 |
| Convergenza Newton per step | < 10 iter, residuo < 1e-6 | criterio fail-fast | Robustezza |

**Validation gate**: tutte e 5 devono passare. Asimmetria e checkerboard sono **bloccanti** anche se Cl/Cd cadono nel range — sono indicatori di solver malato.

**Se B non passa → STOP. Niente fase C.**

## 4. Step C — SC(2)-0010 a Re target paper

### C.1 Geometria

- Profilo SC(2)-0010 da coordinate ufficiali (Harris 1990, NASA TP-2969)
- Chord `c = 1`, parametrizzato per supportare variazioni `t/c` e `R_LE` (futuro dataset)

### C.2 Re e Mach

- Paper: ISA 5000 m, M=0.35
- Ricalcolare `ν` per ogni `c` del dataset
- `M=0` nel solver (incompressibile), correzione PG in post

### C.3 Workflow dataset

Per ogni configurazione `(profilo, α)`:
1. Generazione mesh automatica da coordinate
2. Generazione `.prm` da template
3. `qsub` via campaign script con throttling
4. Estrazione Cl, Cd, Cm da CSV output
5. Correzione PG: `Cl_comp = Cl_inc / 0.937`
6. Salvataggio in dataset training

### C.4 Profili icati

- Import coordinate iced da codice icing esistente
- Mesh adattata a leading edge irregolare (Gmsh refinement field su curvatura)
- Stesso workflow di C.3

## 5. Regole operative

### 5.1 Per il coding agent

- **Tutti** i workload computazionali via `qsub`, mai locale
- Mai introdurre parametro nuovo senza prima usare default lifex-cfd
- Mai disattivare stabilizzazioni built-in lifex "per debug"
- Ogni run produce log strutturato con: timestep, Newton iter, residuo, Cd, Cl
- Mesh in `.geo` versionato, `.msh` generato e salvato
- Parametri in `.prm` per ogni run, mai hardcoded
- Output in cartelle `output/<runID_descrittore>/`
- Rispettare `MAX_ACTIVE_JOBS=4` in tutte le fasi

### 5.2 Per il supervisore (Claude)

- Validare ogni step prima del successivo
- Confronto numerico esplicito con riferimenti pubblicati
- Bloccare salti di fase senza criteri soddisfatti
- Mantenere log decisioni in `DECISIONS.md`

## 6. Anti-pattern da evitare (lezioni dal codice precedente)

Da `MEMORY.md`, errori da NON ripetere:

1. **Compressibile a low-Mach senza preconditioning** → stiffness fatale
2. **Q1-Q1 monolitico** → checkerboard pressione, nessuna stabilizzazione locale risolve
3. **Farfield circolare con BC caratteristiche** → onde rho_E entranti unbounded
4. **SA attivo a Re=100** → inutile e fonte di instabilità
5. **Tuning ossessivo limiter/PTC/damping** → maschera bug strutturali
6. **Direct solver UMFPACK su monolitico grande** → memoria esplode
7. **Ramping più lungo come fix universale** → non risolve instabilità spaziali
8. **Riuso script vecchio progetto** → puntano a binario sbagliato

## 7. File PBS da scrivere ex-novo

| File | Scopo | Sostituisce |
|---|---|---|
| `job_build.pbs` | Build lifex-public + lifex-cfd via CMake | vecchio job_build.pbs |
| `job_run.pbs` | Esecuzione singolo caso con `.prm` | vecchio job_run.pbs |
| `job_tutorial.pbs` | Run tutorial verifica installazione | nuovo |
| `submit_campaign.sh` | Throttling 4-job, generazione `.prm` da template | submit_dataset_campaign.sh |
| `templates/*.prm.in` | Template parametrici per ogni step (A/B/C) | nuovo |
| `gen_prm.py` | Sostituzione variabili template → `.prm` | nuovo |

Tutti versionati nel project root.

## 8. Deliverable per fase

| Fase | Deliverable | Validazione |
|---|---|---|
| 0 | lifex-cfd buildato su cluster, tutorial passa | Output numerico tutorial vs atteso |
| A | Cilindro Re=100 con Cd/Cl/St corretti | Schäfer-Turek match |
| B | NACA0012 Re=1000 con Cl-α | XFOIL confronto |
| C.1 | SC(2)-0010 clean Cl-α, sweep α | Trend fisico ragionevole |
| C.2 | Pipeline iced airfoils → dataset | Replica risultati paper |

## 9. Prossima azione concreta

**Task #3**: Build via Apptainer (Spack abbandonato, vedi §0.4).

Sequenza operativa:
1. **Discovery immagine container** (interattivo)
   - Cercare immagine ufficiale lifex su GitLab Container Registry MOX
   - Verificare disponibilità Docker Hub `dealii/dealii` con `+trilinos`
   - Documentare immagine candidata + tag/digest in `DECISIONS.md`

2. **Pull immagine** (interattivo, leggero — solo download)
   - `apptainer pull containers/lifex.sif docker://<image>:<tag>`
   - Verificare dimensione e integrità

3. **Verifica veloce immagine** (interattivo)
   - `apptainer exec lifex.sif which cmake mpicxx`
   - `apptainer exec lifex.sif ls /usr/lib/cmake/deal.II`
   - Confermare presenza Trilinos: `apptainer exec lifex.sif find / -name "TrilinosConfig.cmake" 2>/dev/null | head`

4. **Riscrittura `job_lifex_build.pbs`** (file editing)
   - Pattern Apptainer con `--bind` per workspace
   - Niente `module load` né `spack load`
   - Tee log `cmake_configure.log` e `make_build.log`

5. **Submit build PBS**
   - `qsub job_lifex_build.pbs`
   - Monitor con `qstat`, `tail -f`
   - Verificare eseguibile prodotto

6. **Tutorial di verifica via Apptainer** (se build OK)
   - `job_tutorial.pbs` con stesso pattern Apptainer
   - Run tutorial più semplice, confronto numerico

7. **Report al supervisore**: immagine scelta + digest, esito pull/exec, esito build, esito tutorial, eventuali blocker

**Vincoli durante Task #3**:
- Solo discovery, pull e file editing in interattivo
- Build e tutorial via `qsub`
- Max 4 job PBS attivi
- Niente compilazione manuale dipendenze
- Niente nuovo tentativo Spack (escluso da §0.4)
- Niente escalation sysadmin se Apptainer funziona

**Criterio escalation sysadmin** (solo se Task #3 fallisce):
- Apptainer non riesce a pull immagini (firewall, registry irraggiungibile)
- Nessuna immagine deal.II `+trilinos` trovata pubblicamente
- Build dentro container fallisce per ragioni infrastrutturali (filesystem, mount, permessi)

In quel caso: report dettagliato con tentativi Spack + Apptainer documentati.