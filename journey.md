# Mathematical Journey for the NACA0012 Airfoil Case

## Configuration Source and Scope
This document describes the mathematical model and numerical pipeline implied by the NACA0012 configuration in [cases/naca0012/config_new_method.json](cases/naca0012/config_new_method.json#L1-L70). The focus is on governing equations, boundary conditions, stabilization, turbulence handling, time integration, and solver workflow.

## Physical Model (Governing Equations)
We solve the viscous incompressible flow around a 2D airfoil. The governing equations are the incompressible Navier–Stokes system for velocity $\mathbf{u}(\mathbf{x}, t)$ and pressure $p(\mathbf{x}, t)$:

$$
\nabla \cdot \mathbf{u} = 0,
$$
$$
\rho \left(\partial_t \mathbf{u} + (\mathbf{u} \cdot \nabla)\mathbf{u}\right) - \nabla \cdot \left(2\mu\,\boldsymbol{\varepsilon}(\mathbf{u})\right) + \nabla p = \mathbf{f},
$$

where $\rho$ is density, $\mu$ is dynamic viscosity, and $\boldsymbol{\varepsilon}(\mathbf{u}) = \tfrac{1}{2}(\nabla \mathbf{u} + \nabla \mathbf{u}^T)$ is the strain-rate tensor. The configuration specifies $\rho = 0.74$ and $\mu = 1.62\times 10^{-5}$ in the physical model section [cases/naca0012/config_new_method.json](cases/naca0012/config_new_method.json#L36-L39).

A characteristic length is set to $L = 1.0$ for the obstacle [cases/naca0012/config_new_method.json](cases/naca0012/config_new_method.json#L7-L7), and the inlet velocity magnitude is $U_\infty = 112.0$ [cases/naca0012/config_new_method.json](cases/naca0012/config_new_method.json#L24-L24). The corresponding Reynolds number is:

$$
\mathrm{Re} = \frac{\rho U_\infty L}{\mu} \approx \frac{0.74\cdot 112\cdot 1.0}{1.62\times 10^{-5}} \approx 5.1\times 10^6.
$$

This places the flow in a high-Reynolds regime where turbulence modeling and stabilization are essential.

## Geometry and Mesh Discretization
The mesh is read from a Gmsh file and used without additional refinement:

- Mesh type: File
- Element type: Hex
- Refinements: 0
- File: `/workspace/cases/naca0012/mesh_new_finer.msh`

See [cases/naca0012/config_new_method.json](cases/naca0012/config_new_method.json#L28-L35). The scaling factor is 1, so the mesh is used in its native dimensions.

## Boundary Conditions and Freestream Prescription
Boundary tags define the domain parts: wall, inlet, outlet, and farfield top/bottom [cases/naca0012/config_new_method.json](cases/naca0012/config_new_method.json#L3-L9).

- Wall (airfoil) tag: 3
- Inlet tag: 1
- Outlet tag: 2
- Farfield top tag: 4
- Farfield bottom tag: 5

Freestream conditions are applied with a **time ramp** from 0 to full strength over 2 seconds [cases/naca0012/config_new_method.json](cases/naca0012/config_new_method.json#L8-L18). Let $\alpha$ be the angle of attack (AoA), set to $0.0$ [cases/naca0012/config_new_method.json](cases/naca0012/config_new_method.json#L19-L20). The freestream velocity vector is then:

$$
\mathbf{u}_\infty(t) = \gamma(t)\,U_\infty\,(\cos\alpha, \sin\alpha),
$$

with ramp factor

$$
\gamma(t)=\begin{cases}
0, & t\le 0,\\
\dfrac{t}{2.0}, & 0<t<2.0,\\
1, & t\ge 2.0.
\end{cases}
$$

This smooth start avoids impulsive transients and helps nonlinear convergence in early time steps.

## Turbulence Modeling (VMS-LES)
The selected turbulence model is **VMS-LES** [cases/naca0012/config_new_method.json](cases/naca0012/config_new_method.json#L41-L43). In a variational multiscale (VMS) framework, the velocity field is decomposed into resolved and subgrid parts:

$$
\mathbf{u} = \mathbf{u}_h + \mathbf{u}',
$$

and the effect of unresolved scales is modeled via an eddy-viscosity-like contribution or residual-based term. A typical VMS-LES form augments the viscous term with an effective viscosity:

$$
\mu_{\text{eff}} = \mu + \mu_t(\mathbf{u}_h),
$$

where $\mu_t$ depends on local residuals and element sizes. This improves stability and accuracy in high-Reynolds flows while preserving large-scale structures.

## Stabilization (SUPG-PSPG)
The configuration selects **SUPG-PSPG** stabilization [cases/naca0012/config_new_method.json](cases/naca0012/config_new_method.json#L41-L43), which addresses convection-dominated behavior and pressure stability in equal-order or mixed discretizations.

- **SUPG (Streamline-Upwind Petrov–Galerkin)** adds a streamline-directed test-function perturbation to stabilize advection-dominated momentum:

$$
\int_{\Omega} \tau_{\text{SUPG}} (\mathbf{u}_h\cdot\nabla \mathbf{v}_h) \cdot \mathcal{R}_m(\mathbf{u}_h,p_h)\, d\Omega,
$$

where $\mathcal{R}_m$ is the momentum residual and $\tau_{\text{SUPG}}$ is a stabilization parameter depending on local velocity, viscosity, and mesh size.

- **PSPG (Pressure-Stabilizing/Petrov–Galerkin)** adds a pressure stabilization that couples pressure test functions to the momentum residual:

$$
\int_{\Omega} \tau_{\text{PSPG}} (\nabla q_h) \cdot \mathcal{R}_m(\mathbf{u}_h,p_h)\, d\Omega.
$$

This mitigates pressure oscillations and improves compatibility between velocity and pressure spaces.

## Backflow Stabilization
At the outflow boundary (tag 2), **Inertial backflow stabilization** is enabled with parameter $\beta=0.5$ [cases/naca0012/config_new_method.json](cases/naca0012/config_new_method.json#L55-L59). This adds extra dissipation when the local flow re-enters at the outlet, for example through a term of the form:

$$
\int_{\Gamma_{\text{out}}} \beta\,\rho\,\max(0,-\mathbf{u}\cdot\mathbf{n})\,\mathbf{u}\cdot\mathbf{v}\, d\Gamma,
$$

which penalizes negative normal velocity at outflow and prevents non-physical energy influx.

## Time Integration and Nonlinearity Treatment
The solver uses a second-order **BDF2** scheme with implicit nonlinearity handling [cases/naca0012/config_new_method.json](cases/naca0012/config_new_method.json#L45-L50).

- Time step: $\Delta t = 5\times 10^{-4}$
- Final time: $T = 4.0$
- BDF order: 2
- Non-linearity treatment: Implicit

The BDF2 approximation for time derivative is:

$$
\partial_t \mathbf{u}^{n+1} \approx \frac{3\mathbf{u}^{n+1} - 4\mathbf{u}^{n} + \mathbf{u}^{n-1}}{2\Delta t}.
$$

Implicit treatment means the nonlinear terms are evaluated at $n+1$ and solved within each time step, requiring a nonlinear solver loop.

## Nonlinear and Linear Solvers
The configuration specifies a **nonlinear solve** (not linearized) [cases/naca0012/config_new_method.json](cases/naca0012/config_new_method.json#L36-L37). This typically implies a Newton or Picard iteration on each time step, with the exact strategy chosen by lifex.

Inside each nonlinear iteration, the linear system is solved by **GMRES** with:

- Maximum iterations: 100000
- Tolerance: $5\times 10^{-4}$
- Reduction: $1\times 10^{-4}$
- GMRES basis size: 200

See [cases/naca0012/config_new_method.json](cases/naca0012/config_new_method.json#L38-L44). The reduction criterion generally refers to relative residual reduction, while tolerance caps the absolute residual target.

## Aerodynamic Coefficient Evaluation
Aerodynamic coefficient output is configured with:

- Inlet velocity: 112.0
- Obstacle characteristic surface area: 1.0
- Output filename: `force_new_method.csv`

See [cases/naca0012/config_new_method.json](cases/naca0012/config_new_method.json#L23-L26). The resulting forces are typically nondimensionalized using:

$$
C_D = \frac{D}{\tfrac{1}{2}\rho U_\infty^2 S}, \quad C_L = \frac{L}{\tfrac{1}{2}\rho U_\infty^2 S},
$$

where $S$ is the characteristic surface area (here set to 1.0).

## Output and Sampling
The solver writes output every 10 time steps [cases/naca0012/config_new_method.json](cases/naca0012/config_new_method.json#L52-L54). This defines the temporal resolution of saved fields and diagnostics.

## End-to-End Mathematical Workflow
1) **Initialize** the flow at rest and ramp the freestream to full speed over the first 2 seconds.
2) **At each time step**, apply BDF2 to the time derivative and assemble the stabilized, VMS-LES-augmented variational form.
3) **Solve the nonlinear system** implicitly at $t^{n+1}$, using a nonlinear iteration and GMRES for the linearized subproblems.
4) **Apply backflow stabilization** on the outlet to prevent non-physical energy influx.
5) **Compute aerodynamic forces and coefficients** using the configured reference values.
6) **Write outputs** every 10 steps until $t = 4.0$.

This pipeline combines high-Reynolds turbulence modeling (VMS-LES), robust stabilization (SUPG-PSPG), and implicit time integration (BDF2) to produce stable and accurate NACA0012 flow predictions in the configured regime.
