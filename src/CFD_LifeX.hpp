#ifndef CFD_LIFEX_HPP
#define CFD_LIFEX_HPP

#include "CFD.hpp"

// deal.II headers for FEM infrastructure
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/grid/triangulation.h>

// deal.II headers for linear algebra
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <deal.II/lac/sparse_matrix.h>
#include <deal.II/lac/vector.h>

/**
 * @brief CFD solver back-end wrapping life^x (LifeX).
 *
 * LifeX is a finite-element library for cardiac / fluid simulations.
 * This class implements the four pipeline stages (assemble,
 * assembleLinearized, solve, output) using the LifeX API.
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

  // Physical constants for viscous / SA model
  static constexpr double m_mu_inf =
      1.628e-5;                        // dynamic viscosity [Pa·s] at ISA 5000 m
  static constexpr double m_Pr = 0.72; // laminar Prandtl number
  static constexpr double m_Pr_t = 0.9; // turbulent Prandtl number
  double m_nu_tilde_inf = 0.0;          // freestream SA variable [m²/s]

  /** @brief Compute freestream conservative state from flight conditions. */
  void computeFreestreamState();
};

#endif // CFD_LIFEX_HPP
