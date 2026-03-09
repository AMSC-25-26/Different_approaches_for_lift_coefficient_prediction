#include "Mesh.hpp"
#include <fstream>
#include <sstream>
#include <filesystem>

// -----------------------------------------------------------------
// Constructors
// -----------------------------------------------------------------

Mesh::Mesh(int dimension)
    : m_dimension(dimension)
{
}

Mesh::Mesh(const std::string &filepath, int dimension)
    : m_dimension(dimension)
{
    load(filepath);
}

// -----------------------------------------------------------------
// Public interface
// -----------------------------------------------------------------

void Mesh::load(const std::string &filepath)
{
    if (!std::filesystem::exists(filepath))
    {
        throw std::runtime_error("Mesh file not found: " + filepath);
    }

    m_filepath = filepath;

    // Determine format from extension
    std::string ext = std::filesystem::path(filepath).extension().string();

    if (ext == ".msh" || ext == ".geo")
    {
        // TODO: Implement Gmsh loader
        std::cerr << "[Mesh] Warning: Gmsh loader not yet implemented for "
                  << filepath << std::endl;
    }
    else if (ext == ".vtk" || ext == ".vtu")
    {
        // TODO: Implement VTK loader
        std::cerr << "[Mesh] Warning: VTK loader not yet implemented for "
                  << filepath << std::endl;
    }
    else
    {
        throw std::runtime_error("Unsupported mesh format: " + ext);
    }

    std::cout << "[Mesh] Loaded mesh: "
              << m_nodes.size() << " nodes, "
              << m_elements.size() << " elements, "
              << "dimension " << m_dimension << std::endl;
}

void Mesh::printSummary() const
{
    std::cout << "=== Mesh Summary ===" << std::endl;
    std::cout << "  File:       " << m_filepath << std::endl;
    std::cout << "  Dimension:  " << m_dimension << std::endl;
    std::cout << "  Nodes:      " << m_nodes.size() << std::endl;
    std::cout << "  Elements:   " << m_elements.size() << std::endl;
    std::cout << "  Patches:    " << m_boundaryPatches.size() << std::endl;
    for (const auto &[name, indices] : m_boundaryPatches)
    {
        std::cout << "    - " << name << " (" << indices.size() << " entries)" << std::endl;
    }
}
