#ifndef CFD_LIFEX_HPP
#define CFD_LIFEX_HPP

#include "CFD.hpp"

// deal.II headers for FEM infrastructure
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/grid/tria.h>
#include <deal.II/grid/grid_tools.h>
#include <deal.II/numerics/vector_tools.h>
#include <deal.II/base/point.h>

// deal.II headers for linear algebra
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <deal.II/lac/sparse_matrix.h>
#include <deal.II/lac/vector.h>

#include <array>
#include <string>
#include <utility>

/**
 * @brief CFD solver back-end using deal.II FEM for 2D compressible RANS.
 *
 * Five-component monolithic system [ρ, ρu, ρv, ρE, ρν̃] with
 * Spalart-Allmaras turbulence model.  Newton iteration with
 * UMFPACK direct solver.
 */
class CFD_LifeX : public CFD {
public:
  /**
   * @brief Construct a LifeX-based CFD solver.
   */
  explicit CFD_LifeX();

  ~CFD_LifeX() override = default;

  // Pipeline stages
  void assemble() override;
  void assembleLinearized() override;
  void solve() override;
  void output(const std::string &outputDir) override;

  // Post-processing
  double computeLiftCoefficient() const override;
  double computeDragCoefficient() const override;

private:
  bool m_assembled = false;
  bool m_solved = false;
  bool m_mesh_loaded = false; ///< true after first call to assemble()

  // Newton iteration parameters
  unsigned int m_max_newton_iterations = 200;
  double m_newton_tolerance = 1.0e-4;
  double m_newton_abs_tolerance = 5.0;

  // Globalization (Armijo) and convergence-by-update tolerance
  double m_armijo_c = 1.0e-4;
  double m_newton_update_tolerance = 1.0e-6;

  // Component-scaled residual norm. When enabled, |R| is normalized
  // per-component against a reference computed at the first Newton step
  // of the first time step. This prevents one component (e.g. ρE) from
  // dominating the descent metric.
  bool m_use_scaled_norm = true;
  mutable std::array<double, 5> m_residual_ref{{0.0, 0.0, 0.0, 0.0, 0.0}};
  mutable bool m_residual_ref_initialized = false;

  // Variable scaling for the linear system: symmetric D·J·D scaling.
  // m_var_scale[c] = 1/ref_c so that the scaled system has balanced components.
  std::array<double, 5> m_var_scale{{1.0, 1.0, 1.0, 1.0, 1.0}};
  std::array<double, 5> m_var_scale_nominal{{1.0, 1.0, 1.0, 1.0, 1.0}};
  bool m_var_scale_initialized = false;
  std::vector<unsigned int> m_dof_block_comp; ///< maps global DOF → component (0-4)

  // Adaptive variable scaling retries on non-converged time step.
  bool m_use_adaptive_scaling = false;
  unsigned int m_adaptive_scaling_retries = 2;
  double m_adaptive_scaling_eps = 1.0e-10;

  // deal.II FEM infrastructure
  dealii::Triangulation<2> m_triangulation;
  dealii::FESystem<2> m_fe;
  dealii::DoFHandler<2> m_dof_handler;

  // deal.II linear algebra (monolithic system)
  dealii::SparsityPattern m_sparsity_pattern;
  dealii::SparseMatrix<double> m_system_matrix;
  dealii::Vector<double> m_solution;
  dealii::Vector<double> m_newton_update;
  dealii::Vector<double> m_system_rhs;
  dealii::Vector<double> m_mass_diag;

  // Freestream (far-field) state – ISA 5000 m
  double m_rho_inf = 0.0;
  double m_u_inf = 0.0;
  double m_v_inf = 0.0;
  double m_p_inf = 0.0;
  double m_E_inf = 0.0;
  double m_alpha_deg = 0.0;

  // Boundary IDs from Gmsh/deal.II
  unsigned int m_wall_boundary_id = 1;
  unsigned int m_farfield_boundary_id = 2;

  // Reference quantities for force coefficients
  double m_V_inf = 0.0;    ///< freestream velocity magnitude [m/s]
  double m_c_ref = 1.0;    ///< reference chord length [m]

  // Numerical Stabilization parameters
  double m_c_art_visc = 0.5; ///< Shock-capturing artificial viscosity scaling
  double m_c_supg_sa  = 1.0; ///< SUPG scaling for Spalart-Allmaras
  
  // Numerical Jacobian parameter
  double m_fd_eps = 1.0e-7;  ///< Finite difference step size
  std::string m_fd_scheme = "centered"; ///< Finite difference Jacobian scheme: centered|forward
  
  // Pseudo-Transient Continuation (PTC) parameters
  bool m_use_ptc = false;
  double m_ptc_tau0 = -1.0;
  double m_ptc_ser_exp = 1.0;

  // Runtime debug probes for Newton/FD diagnostics
  bool m_debug_probes = false;
  bool m_check_jacobian = false;

  // Context for residual diagnostics during Newton solves.
  int m_current_time_step = -1;
  int m_current_newton_iteration = -1;

  // Farfield rhoE contribution probe (assembled on demand when debug_probes is on).
  bool m_collect_farfield_rhoe_probe = false;
  double m_farfield_rhoe_max_contrib = 0.0;
  double m_farfield_rhoe_probe_p_int = 0.0;
  double m_farfield_rhoe_probe_rhoE_int = 0.0;
  double m_farfield_rhoe_probe_Vn_int = 0.0;
  double m_farfield_rhoe_probe_lam = 0.0;
  dealii::Point<2> m_farfield_rhoe_probe_point;

  // Physical constants for viscous / SA model
  // Default corresponds to approximately Re ~ 1000 for ISA 5000 m and c_ref=1.
  // Can be overridden at runtime with parameters "mu_inf" or "reynolds_target".
  double m_mu_inf = 0.082769; ///< dynamic viscosity [Pa·s]

  static constexpr double m_Pr = 0.72; // laminar Prandtl number
  static constexpr double m_Pr_t = 0.9; // turbulent Prandtl number
  double m_nu_tilde_inf = 0.0;          // freestream SA variable [m²/s]

  // Unsteady simulation and time-stepping parameters
  bool m_unsteady_mode = false;          ///< Enable unsteady mode
  bool m_segregated_solver = false;      ///< Enable segregated solver (weak NS-SA)
  std::vector<unsigned int> m_dof_block; ///< 0 for NS, 1 for SA
  double m_dt = 0.001;                   ///< Time step size [s]
  double m_t_ramp = 40.0;                ///< Ramp duration [s]
  double m_t_end = 40.0;                 ///< End time [s]
  double m_ramp_factor = 1.0;            ///< Smooth ramp factor [0, 1]

  // Solution history for time-dependent equations
  dealii::Vector<double> m_solution_old; ///< Solution from previous time step

  /** @brief Compute freestream conservative state from flight conditions. */
  void computeFreestreamState();

  /** @brief Integrate wall forces and return {C_L, C_D}. */
  std::pair<double, double> computeAerodynamicCoefficients() const;

  // Wall distance configuration
  std::vector<dealii::Point<2>> m_wall_points;
  void initializeWallPoints();
  double computeDistanceToWall(const dealii::Point<2> &p) const;

  /** @brief Initialize solution vector to uniform freestream state. */
  void initializeSolutionToFreestream();

  /** @brief Initialize solution vector to zero. */
  void initializeSolutionToZero();

  /**
   * @brief Assemble the FEM residual (RHS) from current m_solution.
   */
  void assembleResidual();

  /**
   * @brief Compute the cell-level residual vector for a single cell.
   *
   * Reads from m_solution, m_solution_old, m_dt, m_ramp_factor.
   * fe_values must already be reinit'd to the cell.
   */
  void assembleResidualOnCell(
      const dealii::DoFHandler<2>::active_cell_iterator& cell,
      dealii::FEValues<2>& fe_values,
      dealii::FEFaceValues<2>& fe_face_values,
      dealii::Vector<double>& cell_rhs);

    /**
     * @brief Assemble only non-convective terms (viscous + SA closure terms)
     * on one cell from an arbitrary state vector.
     *
     * Used by analytic mode with FD fallback to avoid double-counting
     * convective derivatives: J = J_conv_analytic + J_remainder_FD.
     */
    void assembleRemainderResidualOnCell(
      const dealii::DoFHandler<2>::active_cell_iterator& cell,
      dealii::FEValues<2>& fe_values,
      dealii::FEFaceValues<2>& fe_face_values,
      const dealii::Vector<double>& state,
      dealii::Vector<double>& cell_rhs) const;

#ifdef DEAL_II_WITH_TRILINOS
    void assembleRemainderJacobianSacado(
      const dealii::DoFHandler<2>::active_cell_iterator& cell,
      dealii::FEValues<2>& fe_values,
      dealii::FEFaceValues<2>& fe_face_values,
      const dealii::Vector<double>& state,
      dealii::FullMatrix<double>& cell_matrix) const;
#endif

  /** @brief Compute max CFL = |u| dt / h over active cells using current solution. */
  double computeMaxCfl() const;

  /**
   * @brief Component-scaled L2 norm of a residual-shaped vector.
   *
   * Returns sqrt((1/5) Σ_c (|R|_c / ref_c)²) when scaling is active, where
   * ref_c is m_residual_ref[c] (frozen at the first Newton step of the
   * first time step). When scaling is disabled or the reference is not
   * yet initialized, behaves as a passthrough to R.l2_norm().
   */
  double componentScaledNorm(const dealii::Vector<double>& R) const;

  /** @brief Print residual L2 localization over interior/wall/farfield DoFs. */
  void printResidualLocalization(const dealii::Vector<double> &R,
                                 const std::string &label) const;

  /** @brief Compare J*dU vs R(U+dU)-R(U) at frozen time parameters. */
  void runJacobianConsistencyCheck();

  /**
   * @brief Compute and freeze m_residual_ref from the very first |R0|.
   *
   * Per-component L2 of @p R0 is taken; a physical floor based on
   * freestream conservative variables guarantees no division by zero.
   */
  void initializeResidualReference(const dealii::Vector<double>& R0) const;

  /**
   * @brief Assemble analytic convective Jacobian skeleton.
   *
   * This hook is the entry point for a future analytic (or semi-analytic)
   * linearization path. Current implementation builds convective analytic terms
   * and optionally adds FD derivatives of the non-convective remainder
   * (viscous + SA closure terms) when analytic_viscous_fallback_fd is enabled.
   */
  void assembleAnalyticConvectiveJacobian();

  /** @brief Compute variable scaling factors from freestream state. */
  void initializeVariableScaling();

  /** @brief Apply symmetric D·J·D scaling to system matrix and RHS. */
  void applySymmetricScaling();

  /** @brief Un-scale Newton update: δU = D · z (back to physical space). */
  void unscaleNewtonUpdate();
};

#endif // CFD_LIFEX_HPP
