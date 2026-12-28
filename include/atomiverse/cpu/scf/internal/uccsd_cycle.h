#pragma once

#include "atomiverse/cpu/scf/internal/ccsd_pack.h"
#include "atomiverse/cpu/scf/internal/correlation_controls.h"
#include <array>

namespace ATV::cpu::scf::internal
{

// Canonical Gauss–Stanton update shared by ground-state and EOM drivers.
// Only independent spin-conserving entries enter the residual and Pulay history.
class UccsdCycle
{
  public:
    UccsdCycle(const IntegralView& /*ints*/, const SlaterDeterminant& /*det*/, double reference, int diis_history);
    void update();
    void mix();
    void energy();
    [[nodiscard]] double residual() const { return l2; }
    CCSDSolution solution;
    double e_scf, e_corr = 0, maximum = 0, l2 = 0, energy_change = 0;
    bool trivial = false;

  private:
    struct Excitation
    {
        int i, j, a, b;
        double denominator;
    };
    std::vector<Excitation> excitations;
    xt::xtensor<double, 2> Fvv, Foo, Fme;
    xt::xtensor<double, 4> tau, tau_h, Wmnij, Wabef, ladder, left, right, ring, interaction;
    static constexpr int depth = AmplitudeIteration::max_diis_history;
    int history; ///< Vectors in the extrapolation, 1 without DIIS.
    int count = 0;
    std::array<std::vector<double>, depth> amplitudes, errors;
    double gram[depth][depth]{};
};
} // namespace ATV::cpu::scf::internal
