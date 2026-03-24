## Plan: Parallel Single-Case Run (MPI deal.II)

Obiettivo: trasformare il solver da esecuzione seriale a vero parallelismo su un singolo caso CFD, distribuendo mesh/DoF/algebra lineare tra processi MPI e sostituendo il solve diretto seriale con solver iterativo parallelo. Strategia: MVP funzionante e verificabile in 1-4-8 processi, poi fase di hardening per scalabilita e robustezza.

**Steps**
1. Fase 0 - Snapshot richiesto dei file (bloccante)
Copiare integralmente il file sorgente richiesto in un file markdown dentro la repo, senza alterare contenuto (solo incapsulamento markdown). Questo step e richiesto prima di qualunque modifica al codice.
Dettaglio confermato: sorgente `/memories/session/plan.md` e destinazione in repo `plan_snapshot.md`.


2. Fase 1 - Prerequisiti toolchain (bloccante)
Verificare che installazione deal.II nel cluster abbia supporto MPI + PETSc + p4est; in caso contrario fermarsi e chiedere modulo/build corretto. Dipendenza bloccante per tutte le fasi successive.

3. Fase 2 - Bootstrap MPI runtime e build pipeline
Aggiornare bootstrap MPI in main per usare tutti i processi disponibili e stampare rank/size solo su rank 0. Allineare CMake con check espliciti su feature parallele e target run MPI separato dal run seriale. Questa fase e prerequisito per validare il percorso distribuito senza cambiare ancora la fisica.

3. Fase 2 - Migrazione strutture dati a distribuite (core)
Sostituire triangolazione seriale con parallel::distributed::Triangulation; mantenere DoFHandler ma gestire index set locally owned/locally relevant; migrare vettori e matrice a backend MPI (PETSc o Trilinos, consigliato PETSc). Aggiungere AffineConstraints e gestione communicator come membri di classe.

4. Fase 3 - Refactor assembly residual/Jacobian con ghost handling
Rifattorizzare assembleResidual e assembleLinearized per iterare solo su celle localmente possedute, leggere valori ghost, accumulare contributi locali e fare compress add su vettori/matrice. Applicare constraints con ordine corretto (close -> distribute_local_to_global -> compress) per evitare inconsistenze inter-rank.

5. Fase 4 - Sostituzione solver lineare seriale
Rimuovere dipendenza da SparseDirectUMFPACK nel loop Newton e introdurre solver iterativo parallelo (GMRES) con precondizionatore iniziale BlockJacobi/ASM. Mantenere tolleranze controllate da parametri runtime. Questa fase sblocca speedup reale su singolo caso.

6. Fase 5 - BC, update Newton e postprocessing globali
Consolidare applicazione BC con constraints distribuite; rendere update soluzione e clamp compatibili con vettori MPI; per coefficienti aerodinamici usare riduzioni MPI (Allreduce). Output con write_vtu_in_parallel.

7. Fase 6 - MVP verificabile (gate di accettazione)
Eseguire suite minima: consistenza numerica 1 vs 2 vs 4 processi, convergenza Newton su primi passi temporali, output VTU parallelo corretto. Accettazione MVP solo se risultati fisici sono coerenti entro tolleranza prefissata.

8. Fase 7 - Hardening e scalabilita (parallel con step 6)
Tuning preconditioner (AMG/hypre se disponibile), profiling assembly/solve/communication, strong scaling (1-2-4-8-16-28), weak scaling su mesh crescenti. Questa fase e parallelizzabile con parte della documentazione operativa.

9. Fase 8 - Operativita cluster
Creare job script separati: build fast multi-core, run MPI single-case, run serial fallback. Aggiungere dipendenze di job (afterok) e raccolta automatica metriche (tempo assembly/solve, iterazioni GMRES/Newton, speedup).

**Relevant files**
- /work/u10834099/Ice_acceleration_model_on_airplane_wing/src/main.cpp - bootstrap MPI e logging rank-aware.
- /work/u10834099/Ice_acceleration_model_on_airplane_wing/src/CFD_LifeX.hpp - tipi dati distribuiti, communicator, constraints, index set.
- /work/u10834099/Ice_acceleration_model_on_airplane_wing/src/CFD_LifeX.cpp - assembly distribuita, solver iterativo MPI, riduzioni globali, output parallelo.
- /work/u10834099/Ice_acceleration_model_on_airplane_wing/CMakeLists.txt - check feature parallel deal.II/PETSc/p4est e linking coerente.
- /work/u10834099/Ice_acceleration_model_on_airplane_wing/Makefile - target run MPI e serial separati.
- /work/u10834099/Ice_acceleration_model_on_airplane_wing/job_cfd_build_fast.pbs - build parallela incrementale.
- /work/u10834099/Ice_acceleration_model_on_airplane_wing/job_cfd_run_serial.pbs - fallback seriale.
- /work/u10834099/Ice_acceleration_model_on_airplane_wing/job_cfd_parallel.pbs - nuovo run MPI su singolo caso (da introdurre).

**Verification**
1. Sanity toolchain: confermare in configure log le feature parallele richieste (MPI, PETSc, p4est).
2. Regressione numerica: confrontare output chiave 1 processo vs N processi su stesso input (norme soluzione, residui, CL/CD).
3. Test determinismo: stessi risultati entro tolleranza su 2 run identici con stesso numero di processi.
4. Stabilita Newton: monitorare andamento residual ratio per i primi time-step e verificare assenza di stagnazione patologica legata a comunicazioni ghost.
5. Scaling: misurare wall-time totale, assembly, solve, communication e calcolare speedup/efficienza fino a 28 core.
6. Output: verificare apertura VTU/PVTU in ParaView e consistenza dei campi derivati.

**Decisions**
- Incluso: parallelismo reale su singolo caso con MPI distribuito end-to-end.
- Escluso in MVP: ottimizzazioni avanzate di modello fisico e redesign numerico profondo della formulazione SA.
- Backend preferito: PETSc per maturita su cluster e integrazione con deal.II.
- Strategia rilascio: prima MVP robusto su 4-8 rank, poi estensione a 28 con tuning.

**Further Considerations**
1. Preconditioner target: Option A BlockJacobi per avvio rapido; Option B ASM/hypre per scalabilita. Raccomandazione: A nel MVP, B in hardening.
2. Modalita job: Option A un solo nodo 28 core; Option B multi-nodo. Raccomandazione: A finche il comportamento numerico non e stabile.
3. Criterio di accettazione: Option A solo speedup; Option B speedup + equivalenza fisica. Raccomandazione: B.
