# PROGESS REPORT

## Obiettivo del file

Questo file raccoglie TUTTI i progressi operativi eseguiti finora sul setup e bootstrap di lifex/lifex-cfd nel workspace corrente.

## Progressi completati (cronologico)

- Avvio task #1: setup ambiente lifex-cfd con workflow orientato PBS.
- Definizione e consolidamento vincoli di piano (A -> B -> C) e anti-pattern vietati.
- Formalizzazione dei gate quantitativi per Step A (Cd, Cl, Strouhal) e vincolo STOP se fallisce.
- Chiarita base canonica: `lifex-public` monorepo attivo; `lifex-cfd` standalone mantenuto come riferimento storico.
- Verificata integrazione modulo CFD in `lifex-public` (`apps/fluid_dynamics` + esempi).
- Ispezionato esempio `fluid_dynamics_external_flow`:
  - Geometria canale con cilindro.
  - Output Cd/Cl su CSV.
  - Configurazione JSON (`config/nondefault.json`).
  - Identificato come candidato principale per bootstrap Step A.

## Diagnostica infrastruttura (4 strade)

- Strada 1 (Spack): positiva.
  - Spack trovato in `/work/u11022931/spack` (v1.1.0).
  - Pacchetti `dealii@9.6.2` presenti con prefissi installati.
- Strada 2 (CMake config discovery): positiva parziale.
  - Trovati `deal.IIConfig.cmake`, `BoostConfig.cmake`, `TrilinosConfig.cmake` in path di sistema.
  - Non trovato `p4estConfig.cmake` nei path standard ispezionati.
- Strada 3 (Container): positiva.
  - Runtime disponibili: `apptainer` e `singularity`.
- Strada 4 (Conda): negativa.
  - `conda`/`mamba` non disponibili in PATH.

## Progressi su build PBS

- Eseguiti tentativi PBS multipli con raccolta log strutturata.
- Primo blocco risolto a livello di configurazione: mismatch su Boost (config di sistema vs componenti Spack).
- Script PBS migrato a Spack (Task #2.3):
  - `source setup-env.sh`
  - `spack load` con hash pinning
  - `DEAL_II_DIR` esplicito
  - log dedicati `cmake_configure.log` e `make_build.log`
- Task #2.1 completato: feature check Spack su `dealii`.
- Task #2.2 completato: hash `azip5pr` selezionato e fissato.
- Task #2.4 completato: resubmit build PBS e verifica esito.

## Esito tecnico attuale

- Configurazione CMake: raggiunta/superata con fix `Boost_DIR` verso Spack Boost 1.88.
- Compilazione: ancora bloccata per due motivi strutturali:
  - PETSc/MPICH mismatch (`PETSc ... configured with MPICH but compiling with non-MPICH mpi.h`).
  - Incompatibilita AD/Trilinos (`LinearAlgebraTrilinos` assente, errori `sacado_dfad`) perche' i dealii Spack disponibili sono `~trilinos`.

## Stato delle dipendenze Spack trovate

- Hash `dealii` individuati: `azip5pr`, `qnycdjr`.
- Entrambi con feature principali: `+mpi +p4est +petsc ~trilinos`.
- Conclusione: lo stack Spack attualmente disponibile non basta per una build completa di lifex-public senza un `dealii` con Trilinos/Sacado.

## Artefatti e file aggiornati durante il lavoro

- `Agent2.0/DECISIONS.md`: log decisionale completo e aggiornato.
- `job_lifex_build.pbs`: migrazione PBS -> Spack con pinning e logging.
- `external/lifex-public/build/cmake_configure.log`: log configurazione CMake.
- `external/lifex-public/build/make_build.log`: log compilazione con errori diagnostici.

## Stato complessivo

- Progressi di analisi, diagnosi e migrazione workflow: completati.
- Build full pass: non ancora raggiunta per limiti dello stack disponibile nel tenant.
- Fallback praticabile gia' validato a livello infrastrutturale: percorso container (Apptainer/Singularity).
