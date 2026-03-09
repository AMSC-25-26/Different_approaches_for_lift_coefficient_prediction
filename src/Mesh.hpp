#ifndef MESH_HPP
#define MESH_HPP

#include <string>
#include <vector>
#include <map>
#include <array>
#include <stdexcept>
#include <iostream>

/**
 * @brief Represents a computational mesh for CFD simulations.
 *
 * Handles mesh loading, storage, and basic queries.
 * Supports 2D and 3D meshes with named boundary patches.
 */
class Mesh
{
public:
    /// A node is a point in 3D space (z = 0 for 2D meshes).
    using Node = std::array<double, 3>;

    /// An element is defined by its node indices.
    using Element = std::vector<unsigned int>;

    // -----------------------------------------------------------------
    // Construction
    // -----------------------------------------------------------------

    /**
     * @brief Default constructor – creates an empty mesh.
     * @param dimension Spatial dimension (2 or 3).
     */
    explicit Mesh(int dimension = 2);

    /**
     * @brief Construct and immediately load a mesh from file.
     * @param filepath Path to the mesh file.
     * @param dimension Spatial dimension (2 or 3).
     */
    Mesh(const std::string &filepath, int dimension = 2);

    virtual ~Mesh() = default;

    // -----------------------------------------------------------------
    // Public interface
    // -----------------------------------------------------------------

    /**
     * @brief Load a mesh from a file.
     * @param filepath Path to the mesh file.
     * @throws std::runtime_error if the file cannot be opened or parsed.
     */
    void load(const std::string &filepath);

    /** @brief Return the number of nodes. */
    std::size_t numNodes() const { return m_nodes.size(); }

    /** @brief Return the number of elements. */
    std::size_t numElements() const { return m_elements.size(); }

    /** @brief Return the spatial dimension. */
    int dimension() const { return m_dimension; }

    /** @brief Return the file path the mesh was loaded from. */
    const std::string &filepath() const { return m_filepath; }

    /** @brief Const-access to node list. */
    const std::vector<Node> &nodes() const { return m_nodes; }

    /** @brief Const-access to element list. */
    const std::vector<Element> &elements() const { return m_elements; }

    /** @brief Const-access to boundary patches. */
    const std::map<std::string, std::vector<unsigned int>> &boundaryPatches() const
    {
        return m_boundaryPatches;
    }

    /** @brief Print a brief summary to stdout. */
    void printSummary() const;

private:
    int m_dimension;
    std::string m_filepath;
    std::vector<Node> m_nodes;
    std::vector<Element> m_elements;
    std::map<std::string, std::vector<unsigned int>> m_boundaryPatches;
};

#endif // MESH_HPP
