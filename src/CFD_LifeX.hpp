#ifndef CFD_LIFEX_HPP
#define CFD_LIFEX_HPP

#include "CFD.hpp"

/**
 * @brief CFD solver back-end wrapping life^x (LifeX).
 *
 * LifeX is a finite-element library for cardiac / fluid simulations.
 * This class implements the four pipeline stages (assemble,
 * assembleLinearized, solve, output) using the LifeX API.
 */
class CFD_LifeX : public CFD
{
public:
    /**
     * @brief Construct a LifeX-based CFD solver.
     */
    explicit CFD_LifeX();

    ~CFD_LifeX() override = default;

    // Pipeline stages
    void assemble() override;
    void assembleLinearized() override;
    void solve() override;
    void output(const std::string &outputDir) override;

    // Post-processing
    double computeLiftCoefficient() const override;
    double computeDragCoefficient() const override;

private:
    bool m_assembled = false;
    bool m_solved = false;
};

#endif // CFD_LIFEX_HPP
