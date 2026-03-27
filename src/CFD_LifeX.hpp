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

  // Freestream (far-field) state – ISA 5000 m
  double m_rho_inf = 0.0;
  double m_u_inf = 0.0;
  double m_v_inf = 0.0;
  double m_p_inf = 0.0;
  double m_E_inf = 0.0;
  double m_alpha_deg = 0.0;

  // Reference quantities for force coefficients
  double m_V_inf = 0.0;    ///< freestream velocity magnitude [m/s]
  double m_c_ref = 1.0;    ///< reference chord length [m]

  // Numerical Stabilization parameters
  double m_c_art_visc = 0.5; ///< Shock-capturing artificial viscosity scaling
  double m_c_supg_sa  = 1.0; ///< SUPG scaling for Spalart-Allmaras
  
  // Numerical Jacobian parameter
  double m_fd_eps = 1.0e-7;  ///< Finite difference step size
  
  // Pseudo-Transient Continuation (PTC) parameters
  double m_ptc_cfl = 1.0;         ///< Current CFL for PTC
  double m_ptc_cfl_max = 1.0e4;   ///< Max CFL (effectively steady-state)
  double m_ptc_cfl_growth = 2.0;  ///< CFL growth factor on Newton convergence
  double m_h_min = 1.0;           ///< Minimum cell diameter (computed from mesh)

  // Physical constants for viscous / SA model
  // --- OLD PARAMETER (High Reynolds number case: Re ~ 5*10^6) ---
  // static constexpr double m_mu_inf =
  //     1.628e-5;                        // dynamic viscosity [Pa·s] at ISA 5000 m
  // --------------------------------------------------------------------------
  
  // --- NEW PARAMETER (Low Reynolds number case: Re ~ 1000) ---
  // To achieve Re = 1000 while keeping Mach 0.35, rho = 0.74, and L = 1.0 m:
  // mu = (rho * V * L) / Re = (0.74 * 111.85 * 1.0) / 1000 ≈ 0.082769 Pa·s
  static constexpr double m_mu_inf = 0.082769; 
  // --------------------------------------------------------------------------

  static constexpr double m_Pr = 0.72; // laminar Prandtl number
  static constexpr double m_Pr_t = 0.9; // turbulent Prandtl number
  double m_nu_tilde_inf = 0.0;          // freestream SA variable [m²/s]

  // Unsteady simulation and time-stepping parameters
  bool m_unsteady_mode = false;          ///< Enable unsteady mode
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
};

#endif // CFD_LIFEX_HPP
