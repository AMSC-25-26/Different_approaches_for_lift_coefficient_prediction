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
- 2026-04-17: Base canonica confermata: lifex-public (monorepo attivo). lifex-cfd standalone mantenuto come riferimento storico.
- 2026-04-17: Verifica integrazione modulo CFD completata: presente in lifex-public in `apps/fluid_dynamics` ed esempi in `examples/fluid_dynamics_external_flow`.
- 2026-04-17: Build PBS fallita in configurazione per dipendenza Boost component in compute node (`boost_filesystemConfig.cmake` non trovato).
- 2026-04-17: Build locale su nodo login avanzata oltre Boost/deal.II ma bloccata su dipendenza Qt5 richiesta da VTK (`Qt5Config.cmake` non trovato).
- 2026-04-17: Ispezione esempio `examples/fluid_dynamics_external_flow` completata. Geometria: canale con cilindro immerso trasversale; output forze e coefficienti aerodinamici (C_D, C_L) su CSV; configurazione da JSON (`config/nondefault.json`) con `Mesh type = Channel with cylinder`.
- 2026-04-17: L'esempio external flow e' candidato primario per bootstrap di Step A (cilindro Re=100) tramite adattamento dei parametri/BC, evitando setup da zero.
- 2026-04-17: Diagnostica moduli su nodo login: module tree disponibile limitato ai soli moduli di base (`/usr/share/modules/modulefiles`), senza moduli HPC espliciti per boost/vtk/qt/dealii.
- 2026-04-17: Prossima azione operativa: build via PBS con `module load` best-effort in script e raccolta log CMake; se persistono errori Boost/Qt, escalation al sysadmin per module stack coerente (BoostConfig componenti e Qt5Config per VTK).
- 2026-04-17: Diagnostica Strada 1 (Spack): positiva. Spack non e' in PATH, ma installazione utilizzabile trovata in `/work/u11022931/spack` (versione `1.1.0`), con pacchetti `dealii@9.6.2` presenti e prefissi installati visibili.
- 2026-04-17: Diagnostica Strada 2 (CMake config discovery): positiva parziale. Trovati `deal.IIConfig.cmake` in `/usr/share/cmake/deal.II` e `BoostConfig.cmake` in `/usr/lib/x86_64-linux-gnu/cmake/Boost-1.83.0`; trovato `TrilinosConfig.cmake` in `/usr/lib/x86_64-linux-gnu/cmake/Trilinos`; non trovato `p4estConfig.cmake` nei path standard ispezionati.
- 2026-04-17: Diagnostica Strada 3 (container): positiva. Runtime disponibili: `/usr/bin/apptainer` e `/usr/bin/singularity` (`apptainer 1.4.5`). Strada container praticabile come bypass dipendenze host.
- 2026-04-17: Diagnostica Strada 4 (Conda): negativa. `conda` e `mamba` non presenti in PATH.
- 2026-04-17: Stato escalation sysadmin aggiornato: NON necessaria al momento, perche' Strada 1 e Strada 3 sono praticabili. Prossimo tentativo build: eseguire PBS con environment Spack esplicito (setup-env + `spack load dealii`) oppure workflow Apptainer headless.
- 2026-04-17: Task #2.1 completato: feature check Spack su `dealii` disponibile. Trovati due hash installati (`azip5pr`, `qnycdjr`), entrambi con `+mpi +p4est +petsc ~trilinos`.
- 2026-04-17: Task #2.2 completato: selezionato hash `azip5pr` e prefisso pinning esplicito in PBS per riproducibilita'.
- 2026-04-17: Task #2.3 completato: `job_lifex_build.pbs` migrato a stack Spack (setup-env, `spack load /azip5pr`, `DEAL_II_DIR` esplicito, `LIN_ALG=PETSc`, log `cmake_configure.log`/`make_build.log`).
- 2026-04-17: Task #2.4 eseguito con job PBS `15051.login01` (queue `cpu`): configurazione CMake superata dopo fix `Boost_DIR` esplicito su Spack Boost 1.88.
- 2026-04-17: Blocco compilazione emerso in build: PETSc/MPICH mismatch (`PETSc was configured with MPICH but now appears to be compiling using a non-MPICH mpi.h`) e incompatibilita' AD/Trilinos (`LinearAlgebraTrilinos` assente, errori `sacado_dfad`) perche' i soli `dealii` Spack disponibili sono `~trilinos`.
- 2026-04-17: Conclusione tecnica corrente: stack Spack disponibile nel tenant non e' sufficiente per build completa lifex-public senza un `dealii` compilato con Trilinos/Sacado (o in alternativa un ambiente container preallestito coerente).
- 2026-04-17: Task #3 avviato su percorso Apptainer. Discovery immagini: Docker Hub `dealii/dealii` disponibile (tag validi, incluso `v9.7.1-jammy`); `lifex/lifex` non trovato (404).
- 2026-04-17: Pull completato: `containers/lifex.sif` creato da `docker://dealii/dealii:v9.7.1-jammy` (dimensione ~1.9G).
- 2026-04-17: Verifica immagine completata: `cmake`/`mpicxx` presenti; `deal.IIConfig.cmake` in `/usr/local/lib/cmake/deal.II`; feature dealii confermate `MPI ON`, `P4EST ON`, `PETSC ON`, `TRILINOS ON`.
- 2026-04-17: `job_lifex_build.pbs` migrato a pattern Apptainer (`apptainer exec --bind`), senza `module load`/`spack load`.
- 2026-04-17: Build PBS job `15075` fallita: ambiente host contaminante (path Spack ereditati), CMake ha risolto VTK/Dealii esterni e fallito su NetCDF.
- 2026-04-17: Hardening script applicato: `--cleanenv` e unset variabili CMake/Boost/Dealii/VTK/PETSc.
- 2026-04-17: Build PBS job `15076` fallita per cache CMake sporca riusata (`CMakeCache.txt` puntava ancora a path Spack).
- 2026-04-17: Hardening aggiuntivo: pulizia cache CMake in build dir (`rm -rf CMakeCache.txt CMakeFiles`) prima di configurare.
- 2026-04-17: Build PBS job `15077` ha usato toolchain container pulita, ma CMake fallisce su Boost nel container (`BoostConfig 1.74` non trova `boost_filesystemConfig.cmake`).
- 2026-04-17: Stato attuale Task #3: progresso sostanziale confermato (immagine valida + pipeline PBS containerizzata attiva), build ancora bloccata su packaging Boost nel container scelto.
- 2026-04-17: Verifica Step 1 (A/B/C) completata: scenario D confermato. `libboost-filesystem-dev` assente nel container; `libboost_filesystem.so` assente in `/usr/lib/x86_64-linux-gnu`; nessuna evidenza di contaminazione bind-mount (`find ... *1.76*` vuoto, mount solo overlay base, workspace senza `apptainer_tmp` in root).
- 2026-04-17: Correzione diagnosi precedente: i path `1.76` osservati in diagnostica iniziale non sono contaminazione host attiva nel run corrente.
- 2026-04-17: Decisione aggiornata: mossa 3 (fix bind) non necessaria in questo ciclo; mantenuto `--cleanenv` per robustezza, ma root cause resta Boost filesystem mancante nelle immagini testate.
- 2026-04-17: Step 2 eseguito: pull `dealii/dealii:master-jammy` -> `containers/lifex_master.sif` (OK), verifica fallita su criterio Boost (`libboost-filesystem-dev` assente; `.so` assente).
- 2026-04-17: Step 2 fallback eseguito: pull `dealii/dealii:v9.7.1-noble` -> `containers/lifex_noble.sif` (OK), verifica fallita su criterio Boost (`libboost-filesystem-dev` assente; `.so` assente).
- 2026-04-17: Entrambe le immagini candidate soddisfano invece i requisiti deal.II (`MPI/P4EST/PETSC/TRILINOS` tutti ON).
- 2026-04-17: Stato decisionale post-Step 2: nessun container ufficiale testato soddisfa simultaneamente requisiti lifex + componente Boost filesystem. Prossimo fallback necessario: mossa 2 (immagine custom con Boost completo).
- 2026-04-17: Nuova evidenza strategica: `containers/lifex_official.sif` esiste e deriva da `registry.gitlab.com/lifex/lifex/mk` (inspect confermato).
- 2026-04-17: Nel container ufficiale trovati: `deal.IIConfig.cmake` in `/u/sw/toolchains/gcc-glibc/11.2.0/pkgs/dealii/9.5.1/lib/cmake/deal.II`, feature `MPI/P4EST/PETSC/TRILINOS` ON, Boost 1.76.0 in `/u/sw/toolchains/.../pkgs/boost/1.76.0`.
- 2026-04-17: Persistenza anomalia Boost: assente `boost_filesystemConfig.cmake` anche nel container ufficiale; decisione operativa: forzare `FindBoost` (`Boost_NO_BOOST_CMAKE=ON`) con path Boost espliciti nel job PBS.
- 2026-04-17: Aggiornato `job_lifex_build.pbs` per usare `containers/lifex_official.sif` e path dealii/boost del container ufficiale.
- 2026-04-17: Verifica runtime nel container ufficiale: `BoostConfig.cmake` presente in `/u/sw/toolchains/gcc-glibc/11.2.0/pkgs/boost/1.76.0/lib/cmake/Boost-1.76.0`; fix applicato nel PBS con `-DBoost_DIR=.../Boost-1.76.0`.
- 2026-04-17: Dopo fix Boost, emerso nuovo blocco su `VTKConfig.cmake`; fix applicato con `-DVTK_DIR=/u/sw/toolchains/gcc-glibc/11.2.0/pkgs/vtk/9.0.3/lib/cmake/vtk-9.0`.
- 2026-04-17: Dopo fix VTK, emerso blocco HDF5 (`HDF5_LIBRARIES/HDF5_INCLUDE_DIRS` mancanti); fix applicato aggiungendo HDF5 bin in `PATH` e `-DHDF5_ROOT=/u/sw/toolchains/gcc-glibc/11.2.0/pkgs/hdf5/1.12.0`.
- 2026-04-17: Job PBS `15087.login01` ha completato la configurazione CMake e avviato compilazione reale (dipendenze risolte in chain: Boost, deal.II, VTK, HDF5).
- 2026-04-17: Nuovo blocco attuale spostato a compile-time API mismatch tra `lifex v2.1.0` e `deal.II 9.5.1` (es. `get_mpi_communicator` assente, signature `CellStatus`, costruttori `AffineConstraints`), non piu' a livello di environment/package discovery.
- 2026-04-17: Inventory toolchain nel container ufficiale confermato: disponibile solo `dealii/9.5.1` in `/u/sw/toolchains/gcc-glibc/11.2.0/pkgs/dealii`.
- 2026-04-17: Correzione diagnostica esplicita: il downgrade cieco `v2.1.0 -> v2.0.0` non e' supportato dalle evidenze raccolte, perche' i file che falliscono in compilazione (`source/core/io/serialization.cpp`, `source/core/numerics/interface_handler.cpp`) non hanno commit nel range `v2.0.0..v2.1.0`.
- 2026-04-17: Verifica 2 completata (storico commit): trovato commit `bf988ce` (2025-12-01, "Update to dealii v9.7") e commit `2e898fc` (2025-12-05, "Fixed affine constraints"). Queste evidenze confermano transizione API/deal.II nel ramo recente.
- 2026-04-17: Verifica 2 completata (CI): `.gitlab-ci.yml` usa immagine `registry.gitlab.com/lifex/lifex-public/mk:2025.0` e `module load ... dealii/9.8.0-pre ...`, indicando baseline CI su deal.II > 9.5.
- 2026-04-17: Verifica 1 completata: pull `containers/lifex_env.sif` da `registry.gitlab.com/lifex/lifex-env` riuscito; `deal.IIConfig.cmake` trovato in `/opt/lifex-env/deal.II-9.7.1/lib/cmake/deal.II`.
- 2026-04-17: Verifica 1 completata (version macros): `DEAL_II_PACKAGE_VERSION "9.7.1"` confermato in `/opt/lifex-env/deal.II-9.7.1/include/deal.II/base/config.h`.
- 2026-04-17: Verifica 3 completata: issue tracker pubblico riporta item `Version mismatch: mk package provides deal.II 9.5.1 but lifex requires >= 9.7.1` (`lifex/lifex-public#1`, stato To do), confermando sospetto bug/disallineamento upstream su container `lifex/mk`.
- 2026-04-17: Decisione tecnica aggiornata per il ciclo corrente: priorita' al test build PBS con `lifex_env.sif` (deal.II 9.7.1) mantenendo invariata la policy di non patchare sorgenti upstream.
- 2026-04-17: Step finale Task #3 applicato: switch operativo del job PBS da `containers/lifex_official.sif` a `containers/lifex_env.sif`.
- 2026-04-17: Script PBS aggiornato per layout `lifex-env`: source `/opt/lifex-env/configuration/enable_lifex.sh` e hint CMake coerenti (`DEAL_II_DIR=/opt/lifex-env/deal.II-9.7.1`, `Boost_DIR=/opt/lifex-env/boost-1.86.0/lib/cmake/Boost-1.86.0`, `VTK_DIR=/opt/lifex-env/VTK-9.0.3/lib/cmake/vtk-9.0`, `HDF5_ROOT=/opt/lifex-env/hdf5_1.14.5`).
- 2026-04-17: Build cache precedente archiviata con rename (`build_old_lifex_mk_*`) e build dir ricreata pulita per evitare path stale `/u/sw/...`.
- 2026-04-17: PBS submit `15090.login01` avviato su `lifex-env`: configurazione completata con successo e compilazione in corso oltre i punti prima bloccanti (`serialization.cpp`, `interface_handler.cpp` compilati senza errori API deal.II 9.5.x).
- 2026-04-17: Riferimento upstream del mismatch: https://gitlab.com/lifex/lifex-public/-/work_items/1
- 2026-04-17: Esito finale job `15090.login01`: build completata con target al `100%` (inclusi `example_fluid_dynamics_external_flow`, `fluid_dynamics`, test CFD); tempo PBS riportato `01:21:07`.
- 2026-04-17: Verifica binari completata: presenti `external/lifex-public/build/examples/fluid_dynamics_external_flow/lifex_example_fluid_dynamics_external_flow` e `external/lifex-public/build/apps/fluid_dynamics/lifex_fluid_dynamics`.
- 2026-04-17: Smoke test runtime positivo dentro `containers/lifex_env.sif`: `lifex_example_fluid_dynamics_external_flow --help` risponde correttamente con `LD_LIBRARY_PATH=/work/external/lifex-public/build/lib:$LD_LIBRARY_PATH`.
- 2026-04-17: Stack vincente Task #3 (CLOSED): container `lifex_env.sif`, deal.II `9.7.1`, Boost `1.86.0`, VTK `9.0.3`, HDF5 `1.14.5`, MPI `MPICH 4.0`.
- 2026-04-17: Baseline Step A avviato con job PBS `15092.login01` usando `examples/fluid_dynamics_external_flow/config/nondefault.json` senza modifiche (baseline before customization).
- 2026-04-17: Baseline completato con successo (`qstat: Unknown Job Id 15092.login01` a fine run). Output run directory: `output/cyl_baseline_20260417_233453`.
- 2026-04-17: Artefatti baseline confermati: `force.csv` e `fluid_dynamics.csv`; output di campo in formato HDF5/XDMF (`fluid_dynamics_*.h5` + `fluid_dynamics_*.xdmf`), non in formato VTU/PVD.
- 2026-04-17: Nota metodologica: nessun riferimento esplicito a Schafer/Turek/DFG nel sorgente dell'esempio; baseline va trattato come smoke/instrumentation run, non come validazione benchmark canonica finche' non si verifica la geometria effettiva.
- 2026-04-17: Nota tecnica aperta: area di riferimento aerodinamica default `Obstacle characteristic surface area = 0.032185` e' potenzialmente non allineata ai coefficienti di benchmark cilindro 2D standard; da investigare dopo ispezione mesh/output.
- 2026-04-18: Ispezione geometria baseline da output (`fluid_dynamics_000000.xdmf` + dataset HDF5 `/nodes`) conferma dominio 3D: `GeometryType=XYZ`, `TopologyType=Hexahedron`, coordinate con estensione `X:[0,2.2]`, `Y:[0,0.41]`, `Z:[0,0.41]`.
- 2026-04-18: Verifica header deal.II (`GridGenerator::channel_with_cylinder`) conferma geometria benchmark Schafer-Turek: canale con boundary ids standard (`x=0 -> id 0`, `x=2.2 -> id 1`, cilindro `id 2`, pareti canale `id 3`) e riferimento bibliografico esplicito al paper Schafer-Turek 1996.
- 2026-04-18: Conclusione metodologica aggiornata: baseline eseguito non e' 2D ma 3D; Step A del progetto icing 2D richiede decisione esplicita tra (i) usare temporaneamente validazione 3D su canale-cilindro, oppure (ii) predisporre caso realmente 2D prima della validazione numerica target.
- 2026-04-18: Verifica parametri runtime: nel `.prm` dell'esempio non emerge un selettore diretto `dim=2/3`; nel `.cpp` l'uso di `dim` e' interno al modello gia' istanziato.
- 2026-04-18: Avviata strada B1 (build 2D dedicata) con nuovo script `job_lifex_build_2d.pbs`, build directory separata `external/lifex-public/build_2d` e flag CMake `-DLIFEX_DIM=2`.
- 2026-04-18: Job PBS `15119.login01` in esecuzione: configurazione CMake 2D completata con warning atteso "Support for physical dimensions other than 3 is experimental", compilazione avviata (oltre 10% nei primi log).
- 2026-04-18: Esito build 2D `15119.login01`: FALLITA a ~46-49% durante compilazione test, non durante configure.
- 2026-04-18: Root cause osservata: incompatibilita' 2D in `tests/multidomain_laplace/laplace.cpp` su chiamata `GridTools::rotate(axis, M_PI, triangulation.get())` (overload disponibile per asse 3D, mismatch su triangolazione 2D).
- 2026-04-18: Implicazione operativa: il core e diversi target helper/test compilano anche in 2D, ma il target globale `all` (che include alcuni test) non e' 2D-clean nel branch corrente.
- 2026-04-18: Strategia raccomandata post-failure: build 2D selettiva dei soli target necessari a Step A (`lifex_example_fluid_dynamics_external_flow` e/o `lifex_fluid_dynamics`) evitando la suite test non 2D-compatibile.
- 2026-04-18: Build 2D selettiva confermata con target `example_fluid_dynamics_external_flow` in `job_lifex_build_2d.pbs` (nessun target test/app non necessario).
- 2026-04-18: Job PBS `15120.login01` completato con successo; artefatti principali presenti in `build_2d`: executable `examples/fluid_dynamics_external_flow/lifex_example_fluid_dynamics_external_flow` e libreria `lib/liblifex_physics_fluiddynamics.so.2.1.0`.
- 2026-04-18: Smoke test runtime 2D positivo (`--help` risponde) con `LD_LIBRARY_PATH=/work/external/lifex-public/build_2d/lib:$LD_LIBRARY_PATH` nel container `lifex_env.sif`.
