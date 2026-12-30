#pragma once

#include "atomiverse/cpu/scf/internal/ccsd_pack.h"
#include "atomiverse/cpu/scf/internal/correlation_controls.h"
#include <array>
#include <utility>

namespace ATV::cpu::scf::internal
{

// Canonical Gauss–Stanton update shared by ground-state and EOM drivers.
// Only independent spin-conserving entries enter the residual and Pulay history.
struct UccsdCycle
{
    struct Excitation
    {
        int i, j, a, b;
        double denominator;
    };

    UccsdCycle(const IntegralView& ints, const SlaterDeterminant& det, double reference, int diis_history);
    void update();
    void mix();
    void energy();
    [[nodiscard]] double residual() const { return l2; }
    CCSDSolution solution;
    double e_scf, e_corr = 0, maximum = 0, l2 = 0, energy_change = 0;
    bool trivial = false;

    std::vector<Excitation> excitations;
    xt::xtensor<double, 2> Fvv, Foo, Fme, Fvv_doubles, Foo_doubles;
    xt::xtensor<double, 4> tau_h, left, right, ring, interaction;

    // Independent occupied and virtual pairs in the order of the doubles.
    struct Ladder
    {
        std::vector<std::pair<int, int>> holes, particles;
        std::size_t offset;
        xt::xtensor<double, 2> integrals, tau, Wmnij, Wabef;
    };
    std::array<Ladder, 3> ladders{}; // alpha-alpha, beta-beta, alpha-beta
    std::vector<double> ladder;
    static constexpr int depth = AmplitudeIteration::max_diis_history;
    int history; ///< Vectors in the extrapolation, 1 without DIIS.
    int count = 0;
    std::array<std::vector<double>, depth> amplitudes, errors;
    double gram[depth][depth]{};
};
} // namespace ATV::cpu::scf::internal
