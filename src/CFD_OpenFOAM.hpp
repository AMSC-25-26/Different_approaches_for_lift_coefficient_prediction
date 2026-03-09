#ifndef CFD_OPENFOAM_HPP
#define CFD_OPENFOAM_HPP

#include "CFD.hpp"

/**
 * @brief CFD solver back-end wrapping OpenFOAM.
 *
 * Implements the four pipeline stages (assemble, assembleLinearized,
 * solve, output) by delegating to the OpenFOAM runtime.
 */
class CFD_OpenFOAM : public CFD
{
public:
    /**
     * @brief Construct an OpenFOAM-based CFD solver.
     */
    explicit CFD_OpenFOAM();

    ~CFD_OpenFOAM() override = default;

    // Pipeline stages
    void assemble() override;
    void assembleLinearized() override;
    void solve() override;
    void output(const std::string &outputDir) override;

    // Post-processing
    double computeLiftCoefficient() const override;
    double computeDragCoefficient() const override;

private:
    /// Flag indicating whether the system has been assembled.
    bool m_assembled = false;

    /// Flag indicating whether the system has been solved.
    bool m_solved = false;
};

#endif // CFD_OPENFOAM_HPP
