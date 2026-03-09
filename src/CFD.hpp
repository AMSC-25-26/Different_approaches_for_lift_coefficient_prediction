#ifndef CFD_HPP
#define CFD_HPP

#include "Mesh.hpp"
#include <string>
#include <vector>
#include <memory>
#include <map>
#include <iostream>

/**
 * @brief Abstract base class for CFD solvers.
 *
 * Defines the common interface that every CFD back-end (OpenFOAM, LifeX, …)
 * must implement.  The pipeline follows a Pipes-and-Filters pattern:
 *
 *   mesh → assemble → (assemble_linearized) → solve → output
 *
 * Derived classes override the pure-virtual methods to provide
 * solver-specific implementations.
 */
class CFD
{
public:
    // -----------------------------------------------------------------
    // Construction / Destruction
    // -----------------------------------------------------------------

    /**
     * @brief Construct a CFD solver with a name tag.
     * @param name Human-readable solver name (e.g. "OpenFOAM", "LifeX").
     */
    explicit CFD(const std::string &name = "GenericCFD");

    virtual ~CFD() = default;

    // -----------------------------------------------------------------
    // Configuration
    // -----------------------------------------------------------------

    /**
     * @brief Attach a mesh to this solver.
     * @param mesh Shared pointer to a Mesh object.
     */
    void setMesh(std::shared_ptr<Mesh> mesh);

    /** @brief Get the attached mesh (const). */
    std::shared_ptr<const Mesh> getMesh() const { return m_mesh; }

    /**
     * @brief Set a generic solver parameter.
     * @param key   Parameter name.
     * @param value Parameter value as string.
     */
    void setParameter(const std::string &key, const std::string &value);

    /** @brief Retrieve a solver parameter (empty string if not set). */
    std::string getParameter(const std::string &key) const;

    /** @brief Return the solver name. */
    const std::string &name() const { return m_name; }

    // -----------------------------------------------------------------
    // Pipeline – pure virtual methods (Pipes and Filters)
    // -----------------------------------------------------------------

    /**
     * @brief Assemble the discrete system (matrices / right-hand side)
     *        from the mesh and physical parameters.
     *
     * This is the first stage of the CFD pipeline.
     *
     * @throws std::runtime_error on assembly failure.
     */
    virtual void assemble() = 0;

    /**
     * @brief Assemble the linearized form of the governing equations.
     *
     * Used for Newton-type or iterative linearization schemes.
     * May re-use data produced by assemble().
     *
     * @throws std::runtime_error on assembly failure.
     */
    virtual void assembleLinearized() = 0;

    /**
     * @brief Solve the assembled system.
     *
     * After this call the solution field is available for post-processing.
     *
     * @throws std::runtime_error on solver failure.
     */
    virtual void solve() = 0;

    /**
     * @brief Write the solution to disk.
     * @param outputDir Directory where output files are written.
     *
     * @throws std::runtime_error on I/O failure.
     */
    virtual void output(const std::string &outputDir) = 0;

    // -----------------------------------------------------------------
    // Convenience – run full pipeline
    // -----------------------------------------------------------------

    /**
     * @brief Execute the full pipeline: assemble → assembleLinearized → solve → output.
     * @param outputDir Directory where output files are written.
     */
    void run(const std::string &outputDir);

    // -----------------------------------------------------------------
    // Post-processing queries
    // -----------------------------------------------------------------

    /**
     * @brief Compute and return the lift coefficient.
     *
     * Default implementation returns 0.0; override in sub-classes to
     * provide a meaningful value.
     */
    virtual double computeLiftCoefficient() const;

    /**
     * @brief Compute and return the drag coefficient.
     *
     * Default implementation returns 0.0; override in sub-classes.
     */
    virtual double computeDragCoefficient() const;

protected:
    std::string m_name;
    std::shared_ptr<Mesh> m_mesh;
    std::map<std::string, std::string> m_parameters;

    /**
     * @brief Validate that the solver is ready (mesh set, etc.).
     * @throws std::runtime_error if validation fails.
     */
    void validateSetup() const;
};

#endif // CFD_HPP
