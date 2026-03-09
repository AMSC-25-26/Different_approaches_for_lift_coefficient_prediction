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

**CFD_LifeX**
- [ ] Use LifeX API to build FEM matrices (stiffness, mass, convection) – `CFD_LifeX.cpp::assemble()`
- [ ] Build the Jacobian for Newton linearization via LifeX – `CFD_LifeX.cpp::assembleLinearized()`
- [ ] Invoke LifeX linear/non-linear solver – `CFD_LifeX.cpp::solve()`
- [ ] Export solution in VTK / HDF5 format via LifeX – `CFD_LifeX.cpp::output()`
- [ ] Integrate pressure and viscous forces on airfoil boundary (lift) – `CFD_LifeX.cpp::computeLiftCoefficient()`
- [ ] Integrate pressure and viscous forces on airfoil boundary (drag) – `CFD_LifeX.cpp::computeDragCoefficient()`

### IN PROGRESS

### DONE
[x] CFD general class (C++ base class + OpenFOAM & LifeX subclasses + Mesh class)

## 5. Code Structure
Ice_acceleration_model_on_airplane_wing/
├── CMakeLists.txt              # Build system (C++17, static lib cfd_core + example_cfd)
├── plan.md                     # This file – single source of truth
└── src/
    ├── Mesh.hpp / Mesh.cpp     # Mesh class: nodes, elements, boundary patches, file loading
    ├── CFD.hpp  / CFD.cpp      # Abstract base class – defines the pipeline interface
    ├── CFD_OpenFOAM.hpp / .cpp # OpenFOAM back-end (inherits CFD)
    ├── CFD_LifeX.hpp    / .cpp # LifeX back-end    (inherits CFD)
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
- **CFD_LifeX** : CFD – LifeX FEM-specific implementation (Newton linearization)

## 6. Pivot
- Basic classes to initialize examples
    - CFD classes: CFD_openFOAM, CFD_LIFEX
- Create mesh files (first look at library compatibility) 
- CFD functions (even for sub-classes): assemble, assemble_linearized, solve, output
- Example cases

1. Example Classes
2. CFD Classes (CFD_openFOAM, CFD_LIFEX) and Mesh classes
3. Methods for CFD classes