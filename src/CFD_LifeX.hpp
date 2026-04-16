#ifndef CFD_LIFEX_HPP
#define CFD_LIFEX_HPP

#include "CFD.hpp"

#include <deal.II/dofs/dof_handler.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/grid/tria.h>
#include <deal.II/grid/grid_tools.h>
#include <deal.II/numerics/vector_tools.h>
#include <deal.II/base/point.h>

#include <deal.II/dofs/dof_tools.h>
#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <deal.II/lac/sparse_matrix.h>
#include <deal.II/lac/vector.h>

#include <array>
#include <string>
#include <utility>

// 2D compressible RANS solver using deal.II FEM.
// Five-component monolithic system [rho, rho*u, rho*v, rho*E, rho*nu_tilde]
// with Spalart-Allmaras turbulence model and Newton + UMFPACK direct solver.
class CFD_LifeX : public CFD {
public:
  explicit CFD_LifeX();
  ~CFD_LifeX() override = default;

  void assemble() override;
  void assembleLinearized() override;
  void solve() override;
  void output(const std::string &outputDir) override;

  double computeLiftCoefficient() const override;
  double computeDragCoefficient() const override;

private:
  bool m_assembled = false;
  bool m_solved = false;
  bool m_mesh_loaded = false;

  // Newton iteration
  unsigned int m_max_newton_iterations = 200;
  double m_newton_tolerance = 1.0e-4;
  double m_newton_abs_tolerance = 5.0;
  double m_armijo_c = 1.0e-4;
  double m_newton_update_tolerance = 1.0e-6;

  // Component-scaled residual norm: normalizes per-component against a
  // reference computed at the first Newton step to prevent rho*E from
  // dominating the descent metric.
  bool m_use_scaled_norm = true;
  mutable std::array<double, 5> m_residual_ref{{0.0, 0.0, 0.0, 0.0, 0.0}};
  mutable bool m_residual_ref_initialized = false;

  // Variable scaling: symmetric D*J*D for balanced components
  std::array<double, 5> m_var_scale{{1.0, 1.0, 1.0, 1.0, 1.0}};
  std::array<double, 5> m_var_scale_nominal{{1.0, 1.0, 1.0, 1.0, 1.0}};
  bool m_var_scale_initialized = false;
  std::vector<unsigned int> m_dof_block_comp; // maps global DOF -> component (0-4)

  // Adaptive variable scaling retries on non-converged time step
  bool m_use_adaptive_scaling = false;
  unsigned int m_adaptive_scaling_retries = 2;
  double m_adaptive_scaling_eps = 1.0e-10;

  // deal.II FEM infrastructure
  dealii::Triangulation<2> m_triangulation;
  dealii::FESystem<2> m_fe;
  dealii::DoFHandler<2> m_dof_handler;

  // Monolithic linear algebra
  dealii::SparsityPattern m_sparsity_pattern;
  dealii::SparseMatrix<double> m_system_matrix;
  dealii::Vector<double> m_solution;
  dealii::Vector<double> m_newton_update;
  dealii::Vector<double> m_system_rhs;
  dealii::Vector<double> m_mass_diag;

  // Freestream state (ISA 5000 m)
  double m_rho_inf = 0.0;
  double m_u_inf = 0.0;
  double m_v_inf = 0.0;
  double m_p_inf = 0.0;
  double m_E_inf = 0.0;
  double m_alpha_deg = 0.0;

  // Boundary IDs (Gmsh/deal.II)
  unsigned int m_wall_boundary_id = 1;
  unsigned int m_farfield_boundary_id = 2;

  // Reference quantities for force coefficients
  double m_V_inf = 0.0;
  double m_c_ref = 1.0;

  // Numerical stabilization
  double m_c_art_visc = 0.5;
  double m_c_art_floor = 0.01;
  double m_bp_coeff = 0.0;
  double m_c_supg_sa  = 1.0;

  // Numerical Jacobian
  double m_fd_eps = 1.0e-7;
  std::string m_fd_scheme = "centered"; // centered|forward|analytic|analytic_ad

  // Pseudo-Transient Continuation (PTC)
  bool m_use_ptc = false;
  double m_ptc_tau0 = -1.0;
  double m_ptc_ser_exp = 1.0;
  double m_ptc_tau_E_factor = 1.0;
  bool m_ptc_adaptive = false;
  bool m_ptc_component_scale = false;
  double m_ptc_tau_min = 1e-8;
  double m_ptc_first_R0 = -1.0;

  // Farfield boundary condition selector
  bool m_use_nrbc = false;
  double m_nrbc_damp_coeff = 1.0;
  bool m_nrbc_adaptive_entropy = false;
  bool m_use_nrbc_kj = false;
  bool m_inflow_outflow_split = false;
  double m_farfield_vx = -1.0;
  double m_cl_prev = 0.0;

  // Debug
  bool m_debug_probes = false;
  bool m_check_jacobian = false;
  bool m_export_newton_iters = false;
  unsigned int m_export_newton_step_start = 19;
  unsigned int m_export_newton_step_end = 20;
  int m_current_time_step = -1;
  int m_current_newton_iteration = -1;

  // Farfield rhoE diagnostics
  bool m_collect_farfield_rhoe_probe = false;
  double m_farfield_rhoe_max_contrib = 0.0;
  double m_farfield_rhoe_probe_p_int = 0.0;
  double m_farfield_rhoe_probe_rhoE_int = 0.0;
  double m_farfield_rhoe_probe_Vn_int = 0.0;
  double m_farfield_rhoe_probe_lam = 0.0;
  dealii::Point<2> m_farfield_rhoe_probe_point;
  unsigned int m_farfield_inflow_q_count = 0;
  unsigned int m_farfield_outflow_q_count = 0;

  // Viscosity. Default ~ Re 1000 at ISA 5000m, c_ref=1.
  // Override at runtime via "mu_inf" or "reynolds_target".
  double m_mu_inf = 0.082769;

  static constexpr double m_Pr = 0.72;
  static constexpr double m_Pr_t = 0.9;
  double m_nu_tilde_inf = 0.0;

  // Unsteady time-stepping
  bool m_unsteady_mode = false;
  bool m_segregated_solver = false;
  bool m_newton_advance_on_fail = false;
  std::vector<unsigned int> m_dof_block; // 0 for NS, 1 for SA
  double m_dt = 0.001;
  double m_t_ramp = 40.0;
  double m_t_end = 40.0;
  double m_ramp_factor = 1.0;
  dealii::Vector<double> m_solution_old;

  // Steady-state mode (STEP A)
  bool   m_steady_mode      = false;
  double m_steady_tau0      = 1e-3;
  double m_steady_ser_exp   = 1.0;
  int    m_steady_max_iter  = 500;
  double m_steady_rel_tol   = 1e-4;
  double m_steady_abs_tol   = 1e-8;
  int    m_steady_sa_warmup = 50;

  void computeFreestreamState();
  std::pair<double, double> computeAerodynamicCoefficients() const;

  std::vector<dealii::Point<2>> m_wall_points;
  void initializeWallPoints();
  double computeDistanceToWall(const dealii::Point<2> &p) const;

  void initializeSolutionToFreestream();
  void initializeSolutionToZero();
  void assembleResidual();

  void assembleResidualOnCell(
      const dealii::DoFHandler<2>::active_cell_iterator& cell,
      dealii::FEValues<2>& fe_values,
      dealii::FEFaceValues<2>& fe_face_values,
      dealii::Vector<double>& cell_rhs);

  // Assembles only non-convective terms (viscous + SA closure)
  // for the hybrid analytic/FD Jacobian path.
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

  double computeMaxCfl() const;
  double componentScaledNorm(const dealii::Vector<double>& R) const;
  void printResidualLocalization(const dealii::Vector<double> &R,
                                 const std::string &label) const;
  void runJacobianConsistencyCheck();
  void initializeResidualReference(const dealii::Vector<double>& R0) const;
  void assembleAnalyticConvectiveJacobian();
  void initializeVariableScaling();
  void applySymmetricScaling();
  void unscaleNewtonUpdate();
};

#endif // CFD_LIFEX_HPP
