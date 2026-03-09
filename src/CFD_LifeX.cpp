#include "CFD_LifeX.hpp"
#include <stdexcept>
#include <filesystem>

// -----------------------------------------------------------------
// Construction
// -----------------------------------------------------------------

CFD_LifeX::CFD_LifeX()
    : CFD("LifeX")
{
}

// -----------------------------------------------------------------
// Pipeline stages
// -----------------------------------------------------------------

void CFD_LifeX::assemble()
{
    validateSetup();

    std::cout << "[LifeX] Assembling FEM Navier-Stokes system..." << std::endl;

    // TODO: Use LifeX API to build finite-element matrices
    //       (stiffness, mass, convection) from the mesh.

    m_assembled = true;
    std::cout << "[LifeX] Assembly complete." << std::endl;
}

void CFD_LifeX::assembleLinearized()
{
    if (!m_assembled)
    {
        throw std::runtime_error(
            "[LifeX] Cannot linearize before assembly. Call assemble() first.");
    }

    std::cout << "[LifeX] Assembling linearized system (Newton)..." << std::endl;

    // TODO: Build the Jacobian for Newton linearization via LifeX.

    std::cout << "[LifeX] Linearized assembly complete." << std::endl;
}

void CFD_LifeX::solve()
{
    if (!m_assembled)
    {
        throw std::runtime_error(
            "[LifeX] System not assembled. Call assemble() first.");
    }

    std::cout << "[LifeX] Launching FEM solver..." << std::endl;

    // TODO: Invoke LifeX linear/non-linear solver.

    m_solved = true;
    std::cout << "[LifeX] Solver finished." << std::endl;
}

void CFD_LifeX::output(const std::string &outputDir)
{
    if (!m_solved)
    {
        throw std::runtime_error(
            "[LifeX] No solution available. Call solve() first.");
    }

    std::cout << "[LifeX] Writing results to " << outputDir << std::endl;

    if (!std::filesystem::exists(outputDir))
    {
        std::filesystem::create_directories(outputDir);
    }

    // TODO: Export solution in VTK / HDF5 format via LifeX.

    std::cout << "[LifeX] Output complete." << std::endl;
}

// -----------------------------------------------------------------
// Post-processing
// -----------------------------------------------------------------

double CFD_LifeX::computeLiftCoefficient() const
{
    if (!m_solved)
    {
        std::cerr << "[LifeX] Warning: solve() has not been called yet." << std::endl;
        return 0.0;
    }

    // TODO: Integrate pressure and viscous forces on the airfoil boundary.
    std::cout << "[LifeX] Computing lift coefficient (stub)." << std::endl;
    return 0.0;
}

double CFD_LifeX::computeDragCoefficient() const
{
    if (!m_solved)
    {
        std::cerr << "[LifeX] Warning: solve() has not been called yet." << std::endl;
        return 0.0;
    }

    // TODO: Integrate pressure and viscous forces on the airfoil boundary.
    std::cout << "[LifeX] Computing drag coefficient (stub)." << std::endl;
    return 0.0;
}
