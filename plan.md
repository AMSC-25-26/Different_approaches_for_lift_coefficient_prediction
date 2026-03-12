# Ice_acceleration_model_on_airplane - Master Plan

WARNING TO THE AI AGENT: This file is your single source of truth. Always read it at the beginning of every session. If you change the architecture or complete a task, you MUST update this file before making a commit. Do not deviate from the approved stack.

## 1. Project Vision
The project will first concentrate to create a CFD of an airfoil using both appoach of OpenFOAM and LifeX, it's a Navier Stokes equation.
The project will first concentrate to calculate the coefficient like the lift

## 2. Architecture and Tech Stack
* Frontend: Python
* Backend: Only C++
* Database: Meshes
* Architectural Pattern: Pipes and Filters(sequence of filters)
* Forbidden UI Libraries:

## 3. Golden Rules for the AI
* No library hallucinations: Use only these dependencies: ...
* Code style: Write modular code, comment complex functions, and use [English] for variable names and commit messages.
* Error handling: Do not swallow errors in empty try/catch blocks. Always log the error to the console.

## 4. Progress Status (Task Board)

### TO DO

**Mesh**
- [ ] Implement Gmsh loader (.msh / .geo) – `Mesh.cpp`
- [ ] Implement VTK loader (.vtk / .vtu) – `Mesh.cpp`

**CFD_OpenFOAM**
- [ ] Build OpenFOAM case directory structure, write fvSchemes, fvSolution, boundary conditions – `CFD_OpenFOAM.cpp::assemble()`
- [ ] Configure linearization scheme (SIMPLE, PISO, PIMPLE) – `CFD_OpenFOAM.cpp::assembleLinearized()`
- [ ] Invoke the appropriate OpenFOAM solver (simpleFoam, pisoFoam, …) – `CFD_OpenFOAM.cpp::solve()`
- [ ] Copy / convert OpenFOAM results to the output directory – `CFD_OpenFOAM.cpp::output()`
- [ ] Read force coefficients from OpenFOAM postProcessing/ directory – `CFD_OpenFOAM.cpp::computeLiftCoefficient()`
- [ ] Read force coefficients from OpenFOAM postProcessing/ directory – `CFD_OpenFOAM.cpp::computeDragCoefficient()`

**CFD_LifeX – Remaining**

- [x] Wall-distance solver: replace the placeholder constant `d` in the SA destruction term with a proper wall-distance field (e.g. solve ∇²d = -1 or use a geometric search)

### IN PROGRESS
- [ ] OpenFOAM backend implementation (fvSchemes, fvSolution) => Next priority?oppure testare LifeX adesso che la fisica è al completo.

### DONE
- [x] **Passo 10** – Jacobiano Numerico a Differenze Finite: Sostituito lo Jacobiano di Newton analitico approssimativo in `assembleLinearized()` con una valutazione numerica basata su perturbazione locale dello stato (FD), calcolando variazioni di flussi viscosi e termini sorgente SA esatti rispetto al residuo per garantire una convergenza stringente e robusta.
- [x] **Passo 9** – Stabilizzazione Numerica: Viscosità artificiale di shock-capturing ($\sim h|V|$) sulle equazioni di Navier-Stokes, e formulazione Streamline Upwind Petrov-Galerkin (SUPG) esatta per l'equazione avvettiva della turbolenza di Spalart-Allmaras. Termini aggiunti sia al residuo che nel calcolo della matrice Jacobiana approssimata.
- [x] Newton solver with UMFPACK direct solver, under-relaxation and line search – `CFD_LifeX.cpp::solve()`
- [x] VTK/VTU output via deal.II DataOut (conservative + derived fields: p, Mach, |V|) – `CFD_LifeX.cpp::output()`
- [x] Lift coefficient: pressure + viscous force integration on airfoil boundary, rotation to wind axes – `CFD_LifeX.cpp::computeLiftCoefficient()`
- [x] Drag coefficient: same integration, wind-axis projection – `CFD_LifeX.cpp::computeDragCoefficient()`
- [x] Freestream initialization of solution vector – `CFD_LifeX.cpp::initializeSolutionToFreestream()`
- [x] Refactored residual assembly into reusable `assembleResidual()` for Newton loop
- [x] 2D airfoil mesh (Gmsh .geo/.msh) with Physical groups: airfoil (id 0), far-field (id 1)
- [x] Updated `main.cpp` to load real mesh and run LifeX pipeline with α=2°
- [x] Build the Jacobian for Newton linearization – `CFD_LifeX.cpp::assembleLinearized()`
- [x] Spalart-Allmaras turbulence model (5th equation, component 4) – `CFD_LifeX.cpp::assemble()`
- [x] Viscous (diffusive) flux terms for Navier-Stokes – `CFD_LifeX.cpp::assemble()`
- [x] CFD general class (C++ base class + OpenFOAM & LifeX subclasses + Mesh class)
- [x] **Passo 1** – FEM infrastructure with deal.II (`Triangulation<2>`, `FESystem<2>(FE_Q(1), 5)`, `DoFHandler<2>`), mesh reading via `GridIn`, DoF distribution
- [x] **Passo 2** – Linear algebra allocation (monolithic): `DynamicSparsityPattern` → `SparsityPattern` → `SparseMatrix<double>`, 3 vectors (`m_solution`, `m_newton_update`, `m_system_rhs`)
- [x] **Passo 3** – FE assembly loop skeleton: `QGauss<2>`, `FEValues<2>`, cell loop with `reinit` / `get_dof_indices` / local-to-global scatter
- [x] **Passo 4** – Euler inviscid flux residual: conservative → primitive, pressure EOS, convective fluxes F_x/F_y, weak form ∫ ∇φ_i · F dΩ (components 0–3)
- [x] **Passo 5** – Boundary conditions in weak form: `FEFaceValues<2>`, wall-slip (pressure flux p·n on momentum eqs, boundary_id=0), far-field placeholder (boundary_id=1)
- [x] **Passo 6** – Freestream state computation: ISA 5000m (p=54kPa, ρ=0.74 kg/m³, M=0.35), angle of attack from `setParameter("alpha")`, velocity components, total specific energy
- [x] **Passo 7** – Lax-Friedrichs numerical flux on far-field: internal/external states, normal fluxes F(U)·n, dissipation λ=|V_n|+a, H = ½(F_int+F_ext) - ½λ(U_ext-U_int)
- [x] **CMakeLists.txt**: `find_package(deal.II)` + `deal_ii_setup_target(cfd_core)`

## 5. Code Structure
Ice_acceleration_model_on_airplane_wing/
├── CMakeLists.txt              # Build system (C++17, deal.II, static lib cfd_core + example_cfd)
├── plan.md                     # This file – single source of truth
└── src/
    ├── Mesh.hpp / Mesh.cpp     # Mesh class: nodes, elements, boundary patches, file loading
    ├── CFD.hpp  / CFD.cpp      # Abstract base class – defines the pipeline interface
    ├── CFD_OpenFOAM.hpp / .cpp # OpenFOAM back-end (inherits CFD)
    ├── CFD_LifeX.hpp    / .cpp # LifeX back-end    (inherits CFD) – deal.II FEM
    └── main.cpp                # Example: runs both solvers on a sample mesh

### Class Hierarchy

- **Mesh** – Computational mesh (nodes, elements, boundary patches). Loaders for Gmsh (.msh/.geo) and VTK (.vtk/.vtu) stubbed.
- **CFD** (abstract) – Base class. Defines the Pipes-and-Filters pipeline:
  1. `assemble()` – build discrete system
  2. `assembleLinearized()` – linearized form (Newton / SIMPLE)
  3. `solve()` – solve the system
  4. `output(dir)` – write results to disk
  - `run(dir)` – convenience: executes all 4 steps
  - `computeLiftCoefficient()` / `computeDragCoefficient()` – post-processing hooks
  - `setMesh()` / `setParameter()` – configuration
- **CFD_OpenFOAM** : CFD – OpenFOAM-specific implementation (SIMPLE/PISO schemes)
- **CFD_LifeX** : CFD – deal.II FEM implementation for 2D compressible RANS with Spalart-Allmaras
  - 5-component state vector: [ρ, ρu, ρv, ρE, ρν̃]ᵀ (`FESystem<2>(FE_Q(1), 5)`)
  - Monolithic sparse linear system (`SparsityPattern` + `SparseMatrix<double>`)
  - `assemble()`: mesh read → DoF distribution → sparsity → freestream init → `assembleResidual()`
  - `assembleResidual()`: Euler + viscous + SA volume integrals, wall BC (no-slip + SA penalty), far-field Lax-Friedrichs. Includes Artificial Viscosity and SUPG stabilization.
  - `assembleLinearized()`: Exact Finite-Difference numerical Jacobian computed locally at quadrature points (includes all non-linear sources and numerical fluxes).
  - `solve()`: Newton iteration with UMFPACK direct solver, under-relaxation, line search
  - `output()`: VTK/VTU via `DataOut<2>` with derived fields (pressure, Mach, velocity)
  - `computeLiftCoefficient()` / `computeDragCoefficient()`: boundary integration → wind-axis rotation
  - Freestream state: ISA 5000m, M=0.35, configurable angle of attack

## 6. Pivot
- Basic classes to initialize examples
    - CFD classes: CFD_openFOAM, CFD_LIFEX
- Create mesh files (first look at library compatibility) 
- CFD functions (even for sub-classes): assemble, assemble_linearized, solve, output
- Example cases

1. Example Classes
2. CFD Classes (CFD_openFOAM, CFD_LIFEX) and Mesh classes
3. Methods for CFD classes