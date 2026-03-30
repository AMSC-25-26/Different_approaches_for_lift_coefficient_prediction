#include "Mesh.hpp"
#include <fstream>
#include <sstream>
#include <filesystem>
#include <unordered_map>

namespace
{
int gmshElementDimension(const int type)
{
    switch (type)
    {
    case 1:  // 2-node line
    case 8:  // 3-node second-order line
        return 1;
    case 2:  // 3-node triangle
    case 3:  // 4-node quadrangle
    case 9:  // 6-node second-order triangle
    case 10: // 9-node second-order quadrangle
    case 16: // 8-node second-order quadrangle
        return 2;
    case 4:  // 4-node tetrahedron
    case 5:  // 8-node hexahedron
    case 6:  // 6-node prism
    case 7:  // 5-node pyramid
    case 11: // 10-node second-order tetrahedron
    case 12: // 27-node second-order hexahedron
    case 17: // 20-node second-order hexahedron
    case 18: // 15-node second-order prism
    case 19: // 13-node second-order pyramid
        return 3;
    default:
        return 0;
    }
}

int gmshElementNodeCount(const int type)
{
    switch (type)
    {
    case 1:
        return 2;
    case 2:
        return 3;
    case 3:
        return 4;
    case 4:
        return 4;
    case 5:
        return 8;
    case 6:
        return 6;
    case 7:
        return 5;
    case 8:
        return 3;
    case 9:
        return 6;
    case 10:
        return 9;
    case 11:
        return 10;
    case 12:
        return 27;
    case 16:
        return 8;
    case 17:
        return 20;
    case 18:
        return 15;
    case 19:
        return 13;
    default:
        return 0;
    }
}
} // namespace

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
    m_nodes.clear();
    m_elements.clear();
    m_boundaryPatches.clear();

    // Determine format from extension
    std::string ext = std::filesystem::path(filepath).extension().string();

    if (ext == ".msh")
    {
        std::ifstream in(filepath);
        if (!in.is_open())
        {
            throw std::runtime_error("Cannot open mesh file: " + filepath);
        }

        std::unordered_map<int, std::string> physical_names;
        std::unordered_map<unsigned int, unsigned int> node_id_to_index;

        std::string token;
        while (in >> token)
        {
            if (token == "$PhysicalNames")
            {
                unsigned int n_phys = 0;
                in >> n_phys;
                std::string line;
                std::getline(in, line); // consume endline after count

                for (unsigned int i = 0; i < n_phys; ++i)
                {
                    std::getline(in, line);
                    if (line.empty())
                    {
                        continue;
                    }

                    std::istringstream ls(line);
                    int dim = 0;
                    int phys_id = 0;
                    ls >> dim >> phys_id;

                    const std::size_t q1 = line.find('"');
                    const std::size_t q2 = (q1 == std::string::npos) ? std::string::npos : line.find('"', q1 + 1);
                    if (q1 != std::string::npos && q2 != std::string::npos && q2 > q1)
                    {
                        physical_names[phys_id] = line.substr(q1 + 1, q2 - q1 - 1);
                    }
                }
            }
            else if (token == "$Nodes")
            {
                unsigned int n_nodes = 0;
                in >> n_nodes;
                m_nodes.reserve(n_nodes);
                node_id_to_index.reserve(n_nodes);

                for (unsigned int i = 0; i < n_nodes; ++i)
                {
                    unsigned int node_id = 0;
                    double x = 0.0, y = 0.0, z = 0.0;
                    in >> node_id >> x >> y >> z;
                    node_id_to_index[node_id] = static_cast<unsigned int>(m_nodes.size());
                    m_nodes.push_back({x, y, z});
                }
            }
            else if (token == "$Elements")
            {
                unsigned int n_elements = 0;
                in >> n_elements;

                for (unsigned int i = 0; i < n_elements; ++i)
                {
                    int elem_id = 0;
                    int elem_type = 0;
                    int n_tags = 0;
                    in >> elem_id >> elem_type >> n_tags;

                    std::vector<int> tags(n_tags);
                    for (int t = 0; t < n_tags; ++t)
                    {
                        in >> tags[t];
                    }

                    const int n_elem_nodes = gmshElementNodeCount(elem_type);
                    std::vector<unsigned int> elem_node_ids;
                    elem_node_ids.reserve((n_elem_nodes > 0) ? static_cast<std::size_t>(n_elem_nodes) : 0);

                    if (n_elem_nodes <= 0)
                    {
                        std::string skip_line;
                        std::getline(in, skip_line);
                        continue;
                    }

                    for (int k = 0; k < n_elem_nodes; ++k)
                    {
                        unsigned int nid = 0;
                        in >> nid;
                        elem_node_ids.push_back(nid);
                    }

                    const int elem_dim = gmshElementDimension(elem_type);
                    if (elem_dim == m_dimension)
                    {
                        Element elem;
                        elem.reserve(elem_node_ids.size());
                        for (const auto nid : elem_node_ids)
                        {
                            const auto it = node_id_to_index.find(nid);
                            if (it != node_id_to_index.end())
                            {
                                elem.push_back(it->second);
                            }
                        }
                        if (!elem.empty())
                        {
                            m_elements.push_back(std::move(elem));
                        }
                    }
                    else if (elem_dim == m_dimension - 1 && !tags.empty())
                    {
                        const int phys_id = tags[0];
                        const auto name_it = physical_names.find(phys_id);
                        const std::string patch_name =
                            (name_it != physical_names.end())
                                ? name_it->second
                                : ("physical_" + std::to_string(phys_id));
                        m_boundaryPatches[patch_name].push_back(static_cast<unsigned int>(elem_id));
                    }
                }
            }
        }
    }
    else if (ext == ".geo")
    {
        std::cerr << "[Mesh] Warning: .geo is a geometry script, not a discretized mesh. "
                  << "Please provide a generated .msh file: "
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
