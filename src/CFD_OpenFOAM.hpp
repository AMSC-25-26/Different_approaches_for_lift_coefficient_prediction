#ifndef CFD_OPENFOAM_HPP
#define CFD_OPENFOAM_HPP

#include "CFD.hpp"

// CFD solver back-end wrapping OpenFOAM.
class CFD_OpenFOAM : public CFD
{
public:
    explicit CFD_OpenFOAM();
    ~CFD_OpenFOAM() override = default;

    void assemble() override;
    void assembleLinearized() override;
    void solve() override;
    void output(const std::string &outputDir) override;

    double computeLiftCoefficient() const override;
    double computeDragCoefficient() const override;

private:
    bool m_assembled = false;
    bool m_solved = false;
};

#endif // CFD_OPENFOAM_HPP
