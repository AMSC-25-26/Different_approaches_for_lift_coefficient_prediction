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
