#ifndef CFD_HPP
#define CFD_HPP

#include "Mesh.hpp"
#include <string>
#include <vector>
#include <memory>
#include <map>
#include <iostream>

// Abstract base class for CFD solvers.
// Pipeline: mesh → assemble → assembleLinearized → solve → output
class CFD
{
public:
    explicit CFD(const std::string &name = "GenericCFD");
    virtual ~CFD() = default;

    void setMesh(std::shared_ptr<Mesh> mesh);
    std::shared_ptr<const Mesh> getMesh() const { return m_mesh; }

    void setParameter(const std::string &key, const std::string &value);
    std::string getParameter(const std::string &key) const;
    const std::string &name() const { return m_name; }

    // Pipeline stages (pure virtual)
    virtual void assemble() = 0;
    virtual void assembleLinearized() = 0;
    virtual void solve() = 0;
    virtual void output(const std::string &outputDir) = 0;

    // Run full pipeline: assemble → assembleLinearized → solve → output
    void run(const std::string &outputDir);

    virtual double computeLiftCoefficient() const;
    virtual double computeDragCoefficient() const;

protected:
    std::string m_name;
    std::shared_ptr<Mesh> m_mesh;
    std::map<std::string, std::string> m_parameters;

    void validateSetup() const;
};

#endif // CFD_HPP
