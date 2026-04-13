#ifndef MESH_HPP
#define MESH_HPP

#include <string>
#include <vector>
#include <map>
#include <array>
#include <stdexcept>
#include <iostream>

// Computational mesh for CFD simulations.
// Supports 2D and 3D meshes with named boundary patches.
class Mesh
{
public:
    using Node = std::array<double, 3>;
    using Element = std::vector<unsigned int>;

    explicit Mesh(int dimension = 2);
    Mesh(const std::string &filepath, int dimension = 2);
    virtual ~Mesh() = default;

    void load(const std::string &filepath);

    std::size_t numNodes() const { return m_nodes.size(); }
    std::size_t numElements() const { return m_elements.size(); }
    int dimension() const { return m_dimension; }
    const std::string &filepath() const { return m_filepath; }
    const std::vector<Node> &nodes() const { return m_nodes; }
    const std::vector<Element> &elements() const { return m_elements; }

    const std::map<std::string, std::vector<unsigned int>> &boundaryPatches() const
    {
        return m_boundaryPatches;
    }

    void printSummary() const;

private:
    int m_dimension;
    std::string m_filepath;
    std::vector<Node> m_nodes;
    std::vector<Element> m_elements;
    std::map<std::string, std::vector<unsigned int>> m_boundaryPatches;
};

#endif // MESH_HPP
