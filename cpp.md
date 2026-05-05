# C++ Wrapper Report for lifex-public

## Scope
This report documents the C++ wrapper layer present in the current workspace that exposes lifex fluid-dynamics functionality to Python via pybind11, with focus on the aerodynamic post-processing path.

## What Was Wrapped (C++ API Surface)
- **Aerodynamic results POD**: `AerodynamicResults` is a small struct carrying `lift`, `drag`, `cl`, and `cd` fields. It is defined in [external/lifex-public/source/helpers/aerodynamic_coefficients_evaluator.hpp](external/lifex-public/source/helpers/aerodynamic_coefficients_evaluator.hpp#L13-L19).
- **Evaluator class**: `AerodynamicCoefficientsEvaluator` computes forces and coefficients using a `FluidDynamics` model reference. It is defined as a header-only class in [external/lifex-public/source/helpers/aerodynamic_coefficients_evaluator.hpp](external/lifex-public/source/helpers/aerodynamic_coefficients_evaluator.hpp#L24-L76).

## Class-Level Change Analysis (Examples)
### `AerodynamicResults`
- **Role**: value object for results, intended to cross the C++/Python boundary with minimal overhead.
- **Data-only design**: no methods, just four doubles; this keeps the ABI simple for pybind11 and avoids lifetime pitfalls. See [external/lifex-public/source/helpers/aerodynamic_coefficients_evaluator.hpp](external/lifex-public/source/helpers/aerodynamic_coefficients_evaluator.hpp#L13-L19).
- **No inheritance**: the type is a plain struct with no base class, so it behaves as a trivially copyable POD in bindings.

### `AerodynamicCoefficientsEvaluator`
- **Role**: thin adapter that reuses lifex internal physics results and exposes an aerodynamic post-processing API.
- **Construction**: takes a `const FluidDynamics &`, which explicitly avoids ownership and guarantees the evaluator does not manage solver lifetime. See [external/lifex-public/source/helpers/aerodynamic_coefficients_evaluator.hpp](external/lifex-public/source/helpers/aerodynamic_coefficients_evaluator.hpp#L31-L33).
- **Composition over inheritance**: the class stores a reference member `fluid_dynamics` and uses it to call `compute_force`. This is a deliberate choice to keep the class small and dependency-injected, instead of subclassing `FluidDynamics`. See [external/lifex-public/source/helpers/aerodynamic_coefficients_evaluator.hpp](external/lifex-public/source/helpers/aerodynamic_coefficients_evaluator.hpp#L51-L75).
- **Const-correct API**: `compute_coefficients(...)` is `const`, enabling safe use from binding code and reinforcing that it does not mutate the solver. See [external/lifex-public/source/helpers/aerodynamic_coefficients_evaluator.hpp](external/lifex-public/source/helpers/aerodynamic_coefficients_evaluator.hpp#L44-L71).
- **Single-responsibility**: the method focuses only on force projection and nondimensionalization, keeping solver state and mesh handling inside `FluidDynamics`.

## Inheritance and Ownership Strategy
- **No inheritance added**: both wrapper-side types are non-polymorphic and do not derive from lifex base classes, which keeps the boundary simple and avoids virtual dispatch in the binding layer.
- **Explicit lifetime policy**: the evaluator holds a `const FluidDynamics &` rather than a pointer or smart pointer, so ownership stays with the caller (typically the main lifex app or a higher-level model object). This reduces ambiguity and makes misuse visible at compile time.
- **Header-only implementation**: by placing the class in a header, the wrapper stays easy to include in both native code and pybind modules without extra link targets. See [external/lifex-public/source/helpers/aerodynamic_coefficients_evaluator.hpp](external/lifex-public/source/helpers/aerodynamic_coefficients_evaluator.hpp#L24-L76).

## C++ Implementation Details (Why This is a “Wrapper”)
- **Direct access to lifex solver data**: the evaluator calls `FluidDynamics::compute_force(airfoil_tag)` to obtain the residual-based force vector acting on the body. This makes the wrapper a thin, direct bridge to lifex internal force computation rather than a recomputation in Python. See [external/lifex-public/source/helpers/aerodynamic_coefficients_evaluator.hpp](external/lifex-public/source/helpers/aerodynamic_coefficients_evaluator.hpp#L44-L53).
- **Wind-frame projection**: the force components are projected into drag and lift using the wind-frame rotation:
  
  $$D = F_x\cos(\alpha) + F_y\sin(\alpha)$$
  $$L = -F_x\sin(\alpha) + F_y\cos(\alpha)$$
  
  The implementation is in [external/lifex-public/source/helpers/aerodynamic_coefficients_evaluator.hpp](external/lifex-public/source/helpers/aerodynamic_coefficients_evaluator.hpp#L55-L64).
- **Coefficient normalization**: the evaluator computes dynamic pressure and normalizes by a configurable `reference_area` $S$ to produce $C_L$ and $C_D$:
  
  $$q = \tfrac{1}{2}\,\rho\,V_\infty^2, \qquad C_L = \frac{L}{q\,S}, \qquad C_D = \frac{D}{q\,S}$$
  
  The parameter `reference_area` replaces the previous `chord` argument; if the caller passes $S \le 0$ the evaluator falls back to the chord length. This generalises the normalization beyond the unit-span 2D assumption. See [external/lifex-public/source/helpers/aerodynamic_coefficients_evaluator.hpp](external/lifex-public/source/helpers/aerodynamic_coefficients_evaluator.hpp#L66-L71).
- **Dynamic velocity**: $V_\infty$ passed to `compute_coefficients` is the instantaneous freestream velocity read from the BC time function at the current simulation time, not a fixed parameter. This ensures correct normalization throughout the simulation, in particular after the velocity ramp reaches its target value.
- **Header-only design**: there is no corresponding `.cpp` file, and the helper CMake list does not compile it into a dedicated library target, implying it is intended for inlining from headers. See [external/lifex-public/source/helpers/CMakeLists.txt](external/lifex-public/source/helpers/CMakeLists.txt#L20-L35).

## Python Binding Layer (pybind11)
- **Bindings are defined in a dedicated C++ translation unit**: `aerodynamics_wrap.cpp` includes pybind11 headers and the evaluator header, and provides `export_aerodynamics(py::module &m)` which registers the bindings. See [external/lifex-public/source/python/aerodynamics_wrap.cpp](external/lifex-public/source/python/aerodynamics_wrap.cpp#L1-L26).
- **Exposed types**:
  - `AerodynamicResults` with read-only fields `lift`, `drag`, `cl`, and `cd` for Python-side inspection. See [external/lifex-public/source/python/aerodynamics_wrap.cpp](external/lifex-public/source/python/aerodynamics_wrap.cpp#L11-L15).
  - `AerodynamicCoefficientsEvaluator` with a constructor taking a `const FluidDynamics &` and a `compute_aerodynamic_coefficients(...)` method mapped to the C++ `compute_coefficients`. The Python-side argument is named `reference_area` (previously `chord`) following the rename in commit `12ac68b`. See [external/lifex-public/source/python/aerodynamics_wrap.cpp](external/lifex-public/source/python/aerodynamics_wrap.cpp#L17-L26).

## Build/Integration Status (Evidence-Based)
- **No Python subdirectory wired in source CMake**: the main source CMake adds only `core` and `helpers` plus the `physics_fluiddynamics` library. There is no `python/` subdirectory or pybind module target referenced there. See [external/lifex-public/source/CMakeLists.txt](external/lifex-public/source/CMakeLists.txt#L20-L35).
- **Implication**: the wrapper exists in the source tree but requires an explicit pybind11 module target (or a higher-level build rule) to be compiled and linked. The code is ready, but build glue is currently absent in the visible CMake layer.

## Summary of “What You Did” in C++ Terms
- You introduced a **thin C++ evaluation layer** (`AerodynamicCoefficientsEvaluator`) that reuses lifex’s `FluidDynamics` force computation and performs the aerodynamic projection and normalization in C++.
- You created a **pybind11 export unit** that exposes both the results struct and the evaluator class to Python, preserving strong typing and minimizing Python-side math.
- In commit `12ac68b` you **generalised the normalization**: `chord` was replaced by `reference_area` throughout the evaluator and binding, with a fallback to chord when the caller passes $S \le 0$. Simultaneously, the caller site in `fluid_dynamics_airfoil.cpp` was updated to pass the instantaneous velocity $V_\infty(t)$ from the BC time function instead of the fixed `prm_reference_velocity`, ensuring the dynamic pressure denominator always matches the actual simulation velocity.
- The wrapper is **cleanly separated** from lifex core physics and uses a header-only evaluator, enabling easy reuse in other C++ or pybind modules.
- The final missing step is **build integration** for the Python module; the wrapper code is present but is not currently built by the lifex CMake configuration shown in this workspace.
