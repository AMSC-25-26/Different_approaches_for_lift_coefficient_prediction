#include "CFD_OpenFOAM.hpp"
#include <stdexcept>
#include <filesystem>

// -----------------------------------------------------------------
// Construction
// -----------------------------------------------------------------

CFD_OpenFOAM::CFD_OpenFOAM()
    : CFD("OpenFOAM")
{
}

// -----------------------------------------------------------------
// Pipeline stages
// -----------------------------------------------------------------

void CFD_OpenFOAM::assemble()
{
    validateSetup();

    std::cout << "[OpenFOAM] Assembling discrete Navier-Stokes system..." << std::endl;

    // TODO: Build OpenFOAM case directory structure,
    //       write fvSchemes, fvSolution, boundary conditions, etc.

    m_assembled = true;
    std::cout << "[OpenFOAM] Assembly complete." << std::endl;
}

void CFD_OpenFOAM::assembleLinearized()
{
    if (!m_assembled)
    {
        throw std::runtime_error(
            "[OpenFOAM] Cannot linearize before assembly. Call assemble() first.");
    }

    std::cout << "[OpenFOAM] Assembling linearized system (SIMPLE/PISO)..." << std::endl;

    // TODO: Configure linearization scheme (e.g. SIMPLE, PISO, PIMPLE).

    std::cout << "[OpenFOAM] Linearized assembly complete." << std::endl;
}

void CFD_OpenFOAM::solve()
{
    if (!m_assembled)
    {
        throw std::runtime_error(
            "[OpenFOAM] System not assembled. Call assemble() first.");
    }

    std::cout << "[OpenFOAM] Launching solver..." << std::endl;

    // TODO: Invoke the appropriate OpenFOAM solver (simpleFoam, pisoFoam, …).

    m_solved = true;
    std::cout << "[OpenFOAM] Solver finished." << std::endl;
}

void CFD_OpenFOAM::output(const std::string &outputDir)
{
    if (!m_solved)
    {
        throw std::runtime_error(
            "[OpenFOAM] No solution available. Call solve() first.");
    }

    std::cout << "[OpenFOAM] Writing results to " << outputDir << std::endl;

    if (!std::filesystem::exists(outputDir))
    {
        std::filesystem::create_directories(outputDir);
    }

    // TODO: Copy / convert OpenFOAM results to the output directory.

    std::cout << "[OpenFOAM] Output complete." << std::endl;
}

// -----------------------------------------------------------------
// Post-processing
// -----------------------------------------------------------------

double CFD_OpenFOAM::computeLiftCoefficient() const
{
    if (!m_solved)
    {
        std::cerr << "[OpenFOAM] Warning: solve() has not been called yet." << std::endl;
        return 0.0;
    }

    // TODO: Read force coefficients from OpenFOAM postProcessing/ directory.
    std::cout << "[OpenFOAM] Computing lift coefficient (stub)." << std::endl;
    return 0.0;
}

double CFD_OpenFOAM::computeDragCoefficient() const
{
    if (!m_solved)
    {
        std::cerr << "[OpenFOAM] Warning: solve() has not been called yet." << std::endl;
        return 0.0;
    }

    // TODO: Read force coefficients from OpenFOAM postProcessing/ directory.
    std::cout << "[OpenFOAM] Computing drag coefficient (stub)." << std::endl;
    return 0.0;
}
