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

## Aggiornamento Task #3 (Apptainer) - 2026-04-17

- Discovery immagini completato:
  - `dealii/dealii` disponibile su Docker Hub (tag validi trovati: `v9.7.1-jammy`, `master-jammy`, ecc.).
  - `lifex/lifex` non trovato su Docker Hub (404).
- Pull container completato:
  - `containers/lifex.sif` creato da `docker://dealii/dealii:v9.7.1-jammy`.
  - Dimensione immagine: ~1.9G.
- Verifica immagine completata:
  - `cmake` e `mpicxx` presenti nel container.
  - `deal.IIConfig.cmake` presente in `/usr/local/lib/cmake/deal.II`.
  - Feature dealii confermate: `DEAL_II_WITH_MPI=ON`, `P4EST=ON`, `PETSC=ON`, `TRILINOS=ON`.
- Script PBS migrato ad Apptainer:
  - `job_lifex_build.pbs` riscritto con `apptainer exec`, bind del workspace e build inside container.
  - Aggiunti hardening progressivi: `--cleanenv` e pulizia cache CMake (`rm -rf CMakeCache.txt CMakeFiles`).
- Build PBS Apptainer eseguite:
  - Job `15075`: contaminazione environment host (Spack) con errore NetCDF/VTK.
  - Job `15076`: tentativo con `--cleanenv`, ancora contaminazione da cache CMake precedente.
  - Job `15077`: cache pulita, toolchain container effettiva; nuovo blocco su Boost component config.
- Blocco tecnico corrente Task #3:
  - CMake fallisce su `boost_filesystem` (`BoostConfig 1.74` nel container non trova `boost_filesystemConfig.cmake`).

Nota operativa:
- Richiesta utente "aggiorna anche progress" soddisfatta: questo file ora include il tracciamento completo anche della fase Apptainer.

## Aggiornamento Task #3 (Step 1 + Step 2) - 2026-04-17

- Step 1 completato (check A/B/C):
  - `libboost-filesystem-dev` assente nei pacchetti del container.
  - `libboost_filesystem.so` assente nel path standard `/usr/lib/x86_64-linux-gnu/`.
  - Nessuna contaminazione bind-mount rilevata (nessuna traccia `*1.76*` nei check richiesti, mount pulito, workspace root senza `apptainer_tmp`).
- Decisione derivata:
  - Scenario D confermato (Boost incompleto nel container).
  - Mossa bind-fix non necessaria in questo ciclo.
- Step 2 eseguito con doppio tentativo container alternativo:
  - `dealii/dealii:master-jammy` -> `containers/lifex_master.sif` pull OK, ma Boost filesystem assente.
  - `dealii/dealii:v9.7.1-noble` -> `containers/lifex_noble.sif` pull OK, ma Boost filesystem assente.
- Verifica deal.II su entrambe le immagini:
  - `DEAL_II_WITH_MPI=ON`, `P4EST=ON`, `PETSC=ON`, `TRILINOS=ON`.
- Stato finale Step 2:
  - Nessuna immagine ufficiale testata risolve il blocco Boost.
  - Prossimo fallback necessario: immagine custom (mossa 2) con Boost filesystem installato.

## Aggiornamento percorso ufficiale lifex - 2026-04-17

- Rilevato container ufficiale gia' presente: `containers/lifex_official.sif` (origine inspect: `registry.gitlab.com/lifex/lifex/mk`).
- Verifica contenuti container ufficiale:
  - deal.II disponibile in `/u/sw/toolchains/gcc-glibc/11.2.0/pkgs/dealii/9.5.1/lib/cmake/deal.II`.
  - Feature deal.II: `MPI/P4EST/PETSC/TRILINOS` tutte ON.
  - Boost 1.76.0 disponibile in `/u/sw/toolchains/gcc-glibc/11.2.0/pkgs/boost/1.76.0`.
  - `boost_filesystemConfig.cmake` non presente (quindi config-mode component non risolvibile).
- Decisione applicata:
  - Pivot su container ufficiale lifex (`lifex_official.sif`).
  - Forzata modalita' `FindBoost` nel job PBS: `-DBoost_NO_BOOST_CMAKE=ON` + path Boost espliciti.
- `job_lifex_build.pbs` aggiornato:
  - container: `lifex_official.sif`
  - `DEAL_II_DIR` puntato a path `/u/sw/.../dealii/9.5.1/...`
  - hint Boost aggiunti (`BOOST_ROOT`, include/lib dirs)

## Aggiornamento retries PBS successivi - 2026-04-17

- Retry `15081`: aggiunto `CMAKE_FIND_PACKAGE_PREFER_CONFIG=FALSE`; esito invariato su Boost config-mode.
- Retry `15083`: aggiunto `CMAKE_POLICY_DEFAULT_CMP0167=OLD`; esito invariato su Boost config-mode.
- Evidenza risolutiva raccolta nel container ufficiale:
  - `BoostConfig.cmake` presente in `/u/sw/toolchains/gcc-glibc/11.2.0/pkgs/boost/1.76.0/lib/cmake/Boost-1.76.0`.
- Retry `15084`: aggiunto `-DBoost_DIR=.../Boost-1.76.0`; Boost finalmente risolto, nuovo blocco su VTK.
- Retry `15086`: aggiunto `-DVTK_DIR=/u/sw/toolchains/gcc-glibc/11.2.0/pkgs/vtk/9.0.3/lib/cmake/vtk-9.0`; VTK risolto, nuovo blocco su HDF5.
- Retry `15087` (RUN/END dopo ~11 min):
  - aggiunti HDF5 hints (`PATH` con `.../hdf5/1.12.0/bin` + `-DHDF5_ROOT=.../hdf5/1.12.0`).
  - Configurazione CMake completata con successo.
  - Build effettivamente partita e avanzata oltre il 20%.
  - Nuovo blocco: errori di compilazione C++ per incompatibilita' API tra codice lifex corrente e deal.II 9.5.1 (`serialization.cpp`, `interface_handler.cpp`).

## Stato aggiornato

- Task ambiente/dependency-discovery: sostanzialmente sbloccato (Boost, VTK, HDF5 trovati in modo riproducibile in PBS).
- Blocco residuo: compatibilita' versione codice/deal.II (non piu' setup infrastrutturale puro).

## Aggiornamento verifiche profonde (2026-04-17)

- Verifica 2 (storico sorgenti/CI) completata:
  - trovato commit `bf988ce` "Update to dealii v9.7" (2025-12-01);
  - CI corrente usa `dealii/9.8.0-pre` su immagine `registry.gitlab.com/lifex/lifex-public/mk:2025.0`;
  - i file in errore compile (`serialization.cpp`, `interface_handler.cpp`) non cambiano tra `v2.0.0` e `v2.1.0`, quindi downgrade tag non e' fix garantito.
- Verifica 1 (container alternativo) completata:
  - pull riuscito di `containers/lifex_env.sif` da `registry.gitlab.com/lifex/lifex-env`;
  - deal.II rilevato: `9.7.1` (`/opt/lifex-env/deal.II-9.7.1/...`).
- Verifica 3 (issue tracker) completata:
  - issue pubblica trovata: mismatch noto tra container `mk` (deal.II 9.5.1) e requisito lifex >= 9.7.1.

Direzione operativa aggiornata:
- preferire test PBS con `lifex_env.sif` nel ciclo successivo, senza patch ai sorgenti lifex.
