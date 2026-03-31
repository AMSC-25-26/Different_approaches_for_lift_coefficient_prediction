# Guida operativa: build e campagna dataset

Questa guida spiega cosa stiamo eseguendo, quali parametri puoi controllare e come lanciare la campagna sul cluster rispettando il limite di 4 job attivi per account.

## 1) Cosa stiamo runnando

Il binario eseguito e' build/example_cfd.

Il solver attivo e' la pipeline LifeX del progetto, con:
- Navier-Stokes compressibile 2D in forma conservativa
- modello di turbolenza Spalart-Allmaras (SA)
- avanzamento temporale implicito (modalita' unsteady)
- risoluzione non lineare con Newton
- Jacobiano numerico a differenze finite

In pratica, per ogni caso (Re, alpha, dt, ecc.) il codice:
1. legge mesh e parametri
2. imposta lo stato di freestream
3. avanza nel tempo fino a time_end
4. salva campi e coefficienti aerodinamici in output

## 2) File principali del flusso

- job_build.pbs: compila il progetto su nodo cluster e copia la build in work
- job_run.pbs: esegue un singolo caso con parametri passati via qsub -v
- submit_dataset_campaign.sh: invia automaticamente una griglia di casi (Re x alpha), con throttling sul numero massimo di job attivi

## 3) Build una volta sola

Lancia prima la build:

```bash
qsub job_build.pbs
```

Verifica che esista l'eseguibile:

```bash
ls -l build/example_cfd
```

## 4) Esecuzione di un singolo caso

Esempio singolo caso via PBS:

```bash
qsub -v ALPHA=2.0,REYNOLDS_TARGET=2000,TIME_DT=5e-4,TIME_END=0.2,TIME_RAMP=0.02,OUTPUT_SUBDIR=test_re2000_a2 job_run.pbs
```

## 5) Campagna completa con limite 4 job/account

Lo script submit_dataset_campaign.sh attende automaticamente quando i job attivi raggiungono il limite.

Esecuzione standard:

```bash
./submit_dataset_campaign.sh
```

Esecuzione personalizzata:

```bash
MAX_ACTIVE_JOBS=4 \
RE_VALUES_CSV="1000,2000,5000,10000,20000" \
ALPHA_VALUES_CSV="-2,0,2,4,6" \
TIME_DT="5e-4" \
TIME_END="0.2" \
TIME_RAMP="0.02" \
OUTPUT_ROOT="dataset_paper" \
./submit_dataset_campaign.sh
```

## 6) Parametri disponibili e significato

### Parametri fisici

- ALPHA
  - angolo di attacco in gradi
  - viene passato come --alpha

- REYNOLDS_TARGET
  - Reynolds target del caso
  - se presente, il codice calcola automaticamente mu_inf con:
    mu_inf = rho_inf * V_inf * c_ref / Re

- MU_INF
  - viscosita' dinamica imposta direttamente
  - se MU_INF e REYNOLDS_TARGET sono entrambi presenti, ha priorita' MU_INF

- MACH, RHO_INF, P_INF, C_REF
  - parametri freestream opzionali
  - se non passati, restano i default nel solver

### Parametri temporali e output

- TIME_DT
  - passo temporale

- TIME_END
  - tempo finale simulazione

- TIME_RAMP
  - tempo della rampa iniziale al far-field

- OUTPUT_FREQ
  - frequenza di scrittura dei file di output

- OUTPUT_SUBDIR
  - sottocartella in output dove salvare il caso
  - utile per separare i casi della campagna

- FORCE_CSV
  - nome del file CSV dei coefficienti aerodinamici

### Parametri numerici Newton

- NEWTON_MAX_ITER
  - numero massimo di iterazioni Newton per step

- NEWTON_TOL
  - tolleranza residuo Newton

- NEWTON_ABS_TOL
  - tolleranza assoluta residuo Newton

- FD_EPS
  - perturbazione per Jacobiano numerico (finite differences)

- FD_SCHEME
  - schema Jacobiano: `forward`, `centered`, `analytic`, `analytic_ad`
  - `analytic`: Jacobiano convettivo analitico + remainder via FD quando
    `ANALYTIC_VISCOUS_FALLBACK_FD=1`
  - `analytic_ad`: Jacobiano convettivo analitico + remainder via AD Sacado
    (richiede build con Trilinos/Sacado)

- NEWTON_MAX_BACKTRACK
  - massimo numero di riduzioni del passo Newton nella line search

- DEBUG_PROBES
  - abilita stampe diagnostiche aggiuntive (0/1)

- ANALYTIC_VISCOUS_FALLBACK_FD
  - controllo fallback della modalita' `analytic` (0/1)
  - `1`: non fallisce subito e usa fallback temporaneo Forward-FD
  - `0`: fail-fast esplicito per validare il percorso analytic puro

- REMAINDER_FD_SCHEME
  - schema FD usato solo per il residuo remainder (viscoso + SA) quando
    `fd_scheme=analytic` e `ANALYTIC_VISCOUS_FALLBACK_FD=1`
  - valori ammessi: `forward`, `centered`

## 7) Dove finiscono i risultati

Per ogni caso i risultati vengono sincronizzati in:

- output/OUTPUT_SUBDIR/

Tipicamente trovi:
- file di campo (VTU/VTK) nel path del caso
- file CSV delle forze (es. aero_coefficients.csv)
- log di esecuzione:
  - run_live_<PBS_JOBID>.log

## 8) Note pratiche per il cluster

- Limite account: 4 job attivi contemporaneamente
- Lo script submit_dataset_campaign.sh usa MAX_ACTIVE_JOBS=4 di default
- Se il cluster conta anche job in coda nel limite, il throttling rimane corretto
- Se vuoi cambiare il limite, imposta MAX_ACTIVE_JOBS prima del lancio

## 9) Workflow consigliato

1. qsub job_build.pbs
2. attesa build completata
3. ./submit_dataset_campaign.sh (o versione personalizzata)
4. monitor:
   - qstat -u $USER
   - tail -f run_live_<jobid>.log
5. post-process dei CSV in output/dataset...

## 10) Esempio minimo pronto

```bash
qsub job_build.pbs
MAX_ACTIVE_JOBS=4 RE_VALUES_CSV="1000,2000,5000,10000,20000" ALPHA_VALUES_CSV="-2,0,2,4,6" OUTPUT_ROOT="dataset_paper" ./submit_dataset_campaign.sh
```
