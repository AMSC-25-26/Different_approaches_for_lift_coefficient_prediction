# Transition to Unsteady Simulation and Aerodynamic Logging

## Objective
The Navier-Stokes simulation at $Re=1000$ exhibits von Kármán vortex shedding. A steady-state solver (PTC) cannot converge this case because the true physical state is periodic, not stationary. To determine when the flow reaches a "quasi-steady" regime (where the vortex release is stable and periodic) and extract meaningful constant-mean coefficients, we must convert the code to a true **Time-Accurate Unsteady Simulation**.

## Proposed Changes

### 1. Extractor for Aerodynamic Coefficients ($C_L$, $C_D$)
We will implement a new function `computeAerodynamicCoefficients()` that evaluates the exact Lift and Drag acting on the airfoil.
- Loop over `bid == 1` (Wall boundary).
- For each face quadrature point, extract $p$ (pressure) and $\tau$ (viscous shear stress from gradients).
- Integrate $F_x = \int (p n_x - \tau_x) dS$ and $F_y = \int (p n_y - \tau_y) dS$.
- Rotate by angle of attack $\alpha=2^\circ$ to compute aligned Lift and Drag.
- Non-dimensionalize with $\frac{1}{2} \rho_\infty V_\infty^2 c$ to get $C_L$ and $C_D$.
- Print these coefficients at the end of every time step.

### 2. Time-Accurate BDF2/Implicit Euler Stepping
- Drop the variable CFL pseudo-time ramping.
- Set a **fixed physical $\Delta t$**. At Mach 0.35 ($V_\infty \approx 111$ m/s) and $c=1$ m, the shedding frequency is roughly $20$ Hz. A good time step to resolve the shedding is $\Delta t = 5 \times 10^{-4}$ s.
- In [solve()](file:///work/u10834099/Ice_acceleration_model_on_airplane_wing/src/CFD_LifeX.cpp#667-1094), loop over physical time `t` up to a `t_max` (e.g., $0.2$ s to wash out early transients, requiring $\sim 400$ steps).
- At each step, Newton will solve $M \frac{U^{n+1} - U^n}{\Delta t} = R(U^{n+1})$ accurately.

### 3. Periodic VTU Video Output
- Instead of outputting `lifex.vtu` only at the very end, we will output `output/lifex_0001.vtu`, `lifex_0002.vtu`, etc... every $N$ time steps (e.g., every 10 steps).
- This will allow you to open the series in ParaView and watch the vortices travel downstream.

## Identifying the "Regime"
With the Unsteady mode:
1. You will see $C_L$ and $C_D$ printed on the terminal at every step.
2. Initially, they will spike dramatically (due to the uniform flow hitting the wing).
3. Then they will settle into a smoothly oscillating sine wave.
4. When the amplitude and mean value of the $C_L$ oscillation become perfectly periodic, the flow has reached its "**quasi-steady** regime" (regime periodico).

### User Review
Do you approve this transition plan to Unsteady Time-Stepping and the implementation of the Lift/Drag monitors? This is the definitive path for this specific Reynolds number.
