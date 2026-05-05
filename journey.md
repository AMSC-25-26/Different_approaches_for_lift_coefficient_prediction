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
- File: `/workspace/cases/naca0012/mesh_oldbutcorrect.msh` (52k nodes, $h_{\min} \approx 2\times10^{-3}$ m)

See [cases/naca0012/config_new_method.json](cases/naca0012/config_new_method.json#L28-L35). The scaling factor is 1, so the mesh is used in its native dimensions.

## Boundary Conditions and Freestream Prescription
Boundary tags define the domain parts: wall, inlet, outlet, and farfield top/bottom [cases/naca0012/config_new_method.json](cases/naca0012/config_new_method.json#L3-L9).

- Wall (airfoil) tag: 3
- Inlet tag: 1
- Outlet tag: 2
- Farfield top tag: 4
- Farfield bottom tag: 5

Freestream conditions are applied via a `UniformFreestream` space function (normalization: `UnitVelocity`) combined with a **time ramp** that drives the velocity from 0 to $U_\infty = 112$ m/s over a load time $T_{\text{ramp}}$. Let $\alpha$ be the angle of attack (AoA), set to $0.0$ for the reference case. The freestream velocity vector imposed on the inlet and farfield boundaries is:

$$
\mathbf{u}_\infty(t) = g(t)\,(\cos\alpha,\,\sin\alpha),
$$

where $g(t)$ is the ramp time function:

$$
g(t)=\begin{cases}
0, & t\le 0,\\
\dfrac{U_\infty\,t}{T_{\text{ramp}}}, & 0<t<T_{\text{ramp}},\\
U_\infty, & t\ge T_{\text{ramp}}.
\end{cases}
$$

With `UnitVelocity` normalization the time function directly carries the physical velocity in m/s, so at $t \ge T_{\text{ramp}}$ the inlet velocity equals $U_\infty = 112$ m/s. The load time $T_{\text{ramp}}$ is chosen large enough to keep the CFL-driven nonlinear stiffness manageable during the acceleration phase; current runs test $T_{\text{ramp}} \in \{10, 20\}$ s. The final simulation time is set strictly greater than $T_{\text{ramp}}$ so that a post-ramp steady regime is always reached.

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

- Time step: $\Delta t \in \{10^{-4},\, 2\times 10^{-4}\}$ (under tuning — see CFL discussion below)
- Final time: $T > T_{\text{ramp}}$ (at least $T_{\text{ramp}} + 5$ s to ensure post-ramp regime)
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
- Tolerance: $10^{-3}$
- Reduction: $10^{-3}$
- GMRES basis size: 1000

See [cases/naca0012/config_new_method.json](cases/naca0012/config_new_method.json#L38-L44). The reduction criterion generally refers to relative residual reduction, while tolerance caps the absolute residual target.

## Aerodynamic Coefficient Evaluation
Aerodynamic forces are computed via a residual-based approach integrated over the airfoil wall (tag 3), then projected onto the wind-frame axes to obtain lift $L$ and drag $D$. The non-dimensional coefficients are:

$$
C_L = \frac{L}{\tfrac{1}{2}\rho\,V_\infty(t)^2\,S}, \qquad C_D = \frac{D}{\tfrac{1}{2}\rho\,V_\infty(t)^2\,S},
$$

where:

- $\rho = 0.74$ kg/m³ (ISA density at ~4000 m altitude),
- $S = 1.0$ m² is the reference surface area (`Obstacle characteristic surface area`; if set to zero the chord length is used as fallback),
- $V_\infty(t)$ is the **instantaneous freestream velocity** read dynamically from the BC time function $g(t)$.

The key design choice is that $V_\infty(t) = g(t)$, i.e. the same physical velocity that the simulation is actually imposing at the inlet. This ensures correct normalization at every instant. In particular:

- **During the ramp** ($t < T_{\text{ramp}}$): $V_\infty(t) < U_\infty$, so the denominator is small and $C_L, C_D$ are not physically meaningful — they reflect transient startup forces, not aerodynamic performance.
- **After the ramp** ($t \ge T_{\text{ramp}}$): $V_\infty = U_\infty = 112$ m/s, giving the correct dynamic pressure $q_\infty = \tfrac{1}{2}\times 0.74 \times 112^2 \approx 4641$ Pa and physically meaningful coefficients. Expected values for NACA0012 at $\mathrm{Re} \approx 5.1\times10^6$, $\alpha = 0°$: $C_D \approx 0.006$–$0.008$, $C_L \approx 0$.

Results are written to `force_new_method.csv` every 10 time steps.

## Output and Sampling
The solver writes output every 10 time steps [cases/naca0012/config_new_method.json](cases/naca0012/config_new_method.json#L52-L54). This defines the temporal resolution of saved fields and diagnostics.

## End-to-End Mathematical Workflow
1) **Initialize** the flow at rest and ramp the freestream from 0 to $U_\infty = 112$ m/s over $T_{\text{ramp}}$ seconds.
2) **At each time step**, apply BDF2 to the time derivative and assemble the stabilized, VMS-LES-augmented variational form.
3) **Solve the nonlinear system** implicitly at $t^{n+1}$, using a nonlinear iteration and GMRES for the linearized subproblems.
4) **Apply backflow stabilization** on the outlet to prevent non-physical energy influx.
5) **Compute aerodynamic forces and coefficients** using the configured reference values.
6) **Write outputs** every 10 steps until $t = T_{\text{final}} > T_{\text{ramp}}$; only post-ramp values of $C_L, C_D$ are physically meaningful.

This pipeline combines high-Reynolds turbulence modeling (VMS-LES), robust stabilization (SUPG-PSPG), and implicit time integration (BDF2) to produce stable and accurate NACA0012 flow predictions in the configured regime.
