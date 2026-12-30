#pragma once

#include "atomiverse/cpu/scf/internal/ccsd_pack.h"
#include "atomiverse/cpu/scf/internal/correlation_controls.h"
#include "atomiverse/cpu/scf/internal/df_uccsd.h"
#include <array>
#include <optional>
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

    UccsdCycle(const IntegralView& ints, const SlaterDeterminant& det, double reference, int diis_history,
               const RealMatrix* fit = nullptr);
    void update();
    void mix();
    void energy();
    [[nodiscard]] double residual() const { return l2; }
    CCSDSolution solution;
    double e_scf, e_corr = 0, maximum = 0, l2 = 0, energy_change = 0;
    bool trivial = false;

    std::vector<Excitation> excitations;
    xt::xtensor<double, 2> Fvv, Foo, Fme, Fvv_doubles, Foo_doubles;
    xt::xtensor<double, 4> tau, tau_h, ring;

    // Rows (m,e) of W have fixed spin(m) - spin(e). T2 couples
    // opposite transfers, whose dimensions can differ for a UHF reference.
    struct RingSector
    {
        std::vector<std::pair<int, int>> pairs;
        xt::xtensor<double, 2> interaction, bare, dressed, doubles, singles, product;
    };
    std::array<RingSector, 3> sectors{};
    xt::xtensor<double, 2> hole_term, particle_term;
    std::vector<double> singles_in, singles_out;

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
    bool first_update = false;
    std::array<std::vector<double>, depth> amplitudes, errors;
    double gram[depth][depth]{};
    std::optional<DfUccsd> fitted_;
};
} // namespace ATV::cpu::scf::internal
