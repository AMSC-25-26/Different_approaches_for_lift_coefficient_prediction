#include "CFD.hpp"
#include <stdexcept>

// -----------------------------------------------------------------
// Construction
// -----------------------------------------------------------------

CFD::CFD(const std::string &name)
    : m_name(name), m_mesh(nullptr)
{
}

// -----------------------------------------------------------------
// Configuration
// -----------------------------------------------------------------

void CFD::setMesh(std::shared_ptr<Mesh> mesh)
{
    if (!mesh)
    {
        throw std::runtime_error("[" + m_name + "] Cannot set a null mesh.");
    }
    m_mesh = mesh;
    std::cout << "[" << m_name << "] Mesh attached ("
              << m_mesh->numNodes() << " nodes, "
              << m_mesh->numElements() << " elements)." << std::endl;
}

void CFD::setParameter(const std::string &key, const std::string &value)
{
    m_parameters[key] = value;
}

std::string CFD::getParameter(const std::string &key) const
{
    auto it = m_parameters.find(key);
    return (it != m_parameters.end()) ? it->second : "";
}

// -----------------------------------------------------------------
// Pipeline convenience
// -----------------------------------------------------------------

void CFD::run(const std::string &outputDir)
{
    std::cout << "[" << m_name << "] === Running full pipeline ===" << std::endl;

    validateSetup();

    std::cout << "[" << m_name << "] Step 1/4 – assemble" << std::endl;
    assemble();

    std::cout << "[" << m_name << "] Step 2/4 – assembleLinearized" << std::endl;
    assembleLinearized();

    std::cout << "[" << m_name << "] Step 3/4 – solve" << std::endl;
    solve();

    std::cout << "[" << m_name << "] Step 4/4 – output → " << outputDir << std::endl;
    output(outputDir);

    std::cout << "[" << m_name << "] === Pipeline complete ===" << std::endl;
}

// -----------------------------------------------------------------
// Post-processing (default implementations)
// -----------------------------------------------------------------

double CFD::computeLiftCoefficient() const
{
    std::cerr << "[" << m_name
              << "] Warning: computeLiftCoefficient() not overridden, returning 0.0"
              << std::endl;
    return 0.0;
}

double CFD::computeDragCoefficient() const
{
    std::cerr << "[" << m_name
              << "] Warning: computeDragCoefficient() not overridden, returning 0.0"
              << std::endl;
    return 0.0;
}

// -----------------------------------------------------------------
// Internal helpers
// -----------------------------------------------------------------

void CFD::validateSetup() const
{
    if (!m_mesh)
    {
        throw std::runtime_error(
            "[" + m_name + "] No mesh attached. Call setMesh() first.");
    }
    if (m_mesh->numNodes() == 0)
    {
        std::cerr << "[" << m_name
                  << "] Warning: mesh has 0 nodes – results may be invalid."
                  << std::endl;
    }
}
