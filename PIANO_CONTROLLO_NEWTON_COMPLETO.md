# Piano di controllo completo Newton, Jacobiano, BC e mesh

## Obiettivo

Verificare in modo sistematico le possibili cause di non convergenza:

1. risoluzione lineare del sistema Jacobiano;
2. mal-condizionamento e sbilanciamento tra componenti del residuo;
3. compatibilita delle condizioni al contorno (energia e quantita di moto);
4. qualita mesh e impatto sulla robustezza numerica.

## Prerequisiti

1. build disponibile con eseguibile:

```bash
ls -l build/example_cfd
```

2. esecuzione da cluster tramite PBS (evitare run locali lunghi):

```bash
qsub job_run.pbs
```

## Fase 1 - Sanity check configurazione

### Step 1.1 - Verifica tag BC in mesh

Aspettativa:

1. wall = physical id 1;
2. farfield = physical id 2;
3. dominio fluido = physical id 100.

Comando:

```bash
grep -n "\$PhysicalNames" -n src/mesh/airfoil_2d.msh
```

### Step 1.2 - Verifica binding parametri runtime

Confermare che i parametri passati via CLI/PBS siano letti dal solver:

1. wall_boundary_id;
2. farfield_boundary_id;
3. fd_scheme;
4. segregated_solver;
5. debug_probes.

Controllo sul log run:

```bash
grep -n "wall_bid\|far_bid\|fd_scheme\|segregated\|debug_probes" run_live_*.log
```

## Fase 2 - Diagnostica lineare del Newton

## Step 2.1 - Abilitare diagnostica lineare

Nel solver ora e disponibile il monitor:

1. norma assoluta: |J*dU + R|;
2. norma relativa: |J*dU + R| / |R|.

Controllo log:

```bash
grep -n "DIAG: linear solve" run_live_*.log
```

Interpretazione rapida:

1. residuale lineare relativo molto piccolo (es. <= 1e-8): solve lineare coerente;
2. residuale lineare relativo alto: possibile matrice quasi singolare/ill-condizionata.

### Step 2.2 - Correlazione con non-descent

Confrontare nel log:

1. DIAG: linear solve;
2. DIAG: dU.R;
3. WARNING: non-descent Newton direction.

Se dU.R >= 0 con residuale lineare piccolo, il problema e piu spesso di linearizzazione/modello (non del solve diretto).

## Fase 3 - Sbilanciamento componenti residuo

### Step 3.1 - Estrarre breakdown per componente

```bash
grep -n "Per-component residual\|rho_E\|rho_nu~\|rho_u\|rho_v\|rho:" run_live_*.log
```

### Step 3.2 - Test sensitivita numerica

Eseguire micro-sweep su fd_scheme e fd_eps:

1. fd_scheme = forward, centered;
2. fd_eps = 1e-4, 1e-5, 1e-6;
3. stesso caso fisico e stessa mesh.

Esempio PBS singolo:

```bash
qsub -v ALPHA=2.0,REYNOLDS_TARGET=2000,TIME_DT=5e-4,TIME_END=0.02,TIME_RAMP=0.01,FD_SCHEME=centered,FD_EPS=1e-6,DEBUG_PROBES=1,OUTPUT_SUBDIR=diag_fd_centered_eps1e6 job_run.pbs
```

Obiettivo:

1. vedere se la convergenza cambia sensibilmente con la discretizzazione del Jacobiano;
2. identificare regioni di rumore numerico del Jacobiano FD.

## Fase 4 - Verifica BC (focus energia e rho*v)

### Step 4.1 - Casi simmetrici di controllo

Preparare due run a alpha = 0:

1. caso inviscido (mu_inf molto basso o fallback analitico compatibile col setup);
2. caso viscoso standard.

Atteso in simmetria:

1. componente trasversale globale piccola;
2. nessun drift anomalo su rho*v e energia vicino ai bordi.

### Step 4.2 - Controllo wall e farfield su energia

Verificare nel post-processing:

1. mappe di pressure e velocity_magnitude;
2. eventuali picchi non fisici vicino a wall/farfield;
3. evoluzione CL/CD stabile nel transitorio breve.

## Fase 5 - Analisi mesh

### Step 5.1 - Check topologico/geometrico base

Script disponibili:

1. mesh_fixes_tools/inspect_mesh.py;
2. mesh_fixes_tools/fix_mesh_permutations.py;
3. mesh_fixes_tools/fix_mesh.py.

Eseguire:

```bash
python3 mesh_fixes_tools/inspect_mesh.py
```

### Step 5.2 - Metriche globali consigliate

Calcolare e tracciare:

1. min quality per cella;
2. aspect ratio;
3. skewness;
4. distribuzione qualita near-wall vs farfield.

Se disponibile una mesh alternativa piu regolare, fare A/B test a pari setup numerico.

## Fase 6 - Campagna minima riproducibile

Lanciare 6 casi diagnostici (brevi):

1. Re=1000, alpha=0, forward, eps=1e-5;
2. Re=1000, alpha=0, centered, eps=1e-5;
3. Re=2000, alpha=2, forward, eps=1e-5;
4. Re=2000, alpha=2, centered, eps=1e-5;
5. Re=2000, alpha=2, analytic_ad (se disponibile);
6. Re=2000, alpha=2, analytic + remainder centered.

Per ogni caso salvare:

1. convergenza Newton per step;
2. numero non-descent;
3. omega medio line-search;
4. residuale lineare relativo medio;
5. breakdown residuo per componente.

## Fase 7 - Criteri decisionali causa-radice

Classificazione pratica:

1. linear residual alto e/o warning solve lineare: problema Jacobiano/condizionamento;
2. linear residual basso ma non-descent frequente: problema di linearizzazione/BC/modello;
3. forte sensitivita a fd_eps/fd_scheme: Jacobiano FD rumoroso;
4. picchi localizzati vicino bordi: possibile incompatibilita BC;
5. failure solo su una mesh e non su altra: criticita mesh-dipendente.

## Fase 8 - Azioni correttive prioritarie

1. mantenere diagnostica lineare sempre disponibile (gia integrata);
2. applicare scaling per componente del residuo/Jacobiano;
3. rafforzare line-search (Armijo forte);
4. definire in modo esplicito policy BC energia a parete (adiabatica/isoterma) e vincolo velocita coerente;
5. usare continuation su Re/viscosita nei casi stiff.

## Comandi PBS pronti (template)

Caso debug breve:

```bash
qsub -v ALPHA=2.0,REYNOLDS_TARGET=2000,TIME_DT=5e-4,TIME_END=0.02,TIME_RAMP=0.01,FD_SCHEME=forward,FD_EPS=1e-5,DEBUG_PROBES=1,SEGREGATED_SOLVER=0,OUTPUT_SUBDIR=diag_re2000_a2_fw job_run.pbs
```

Caso centered:

```bash
qsub -v ALPHA=2.0,REYNOLDS_TARGET=2000,TIME_DT=5e-4,TIME_END=0.02,TIME_RAMP=0.01,FD_SCHEME=centered,FD_EPS=1e-5,DEBUG_PROBES=1,SEGREGATED_SOLVER=0,OUTPUT_SUBDIR=diag_re2000_a2_ctr job_run.pbs
```

Caso con coupling debole NS-SA:

```bash
qsub -v ALPHA=2.0,REYNOLDS_TARGET=2000,TIME_DT=5e-4,TIME_END=0.02,TIME_RAMP=0.01,FD_SCHEME=forward,FD_EPS=1e-5,DEBUG_PROBES=1,SEGREGATED_SOLVER=1,OUTPUT_SUBDIR=diag_re2000_a2_segr job_run.pbs
```
