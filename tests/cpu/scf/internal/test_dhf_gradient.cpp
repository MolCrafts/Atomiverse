#include "atomiverse/cpu/scf/internal/dhf_gradient.h"
#include "atomiverse/cpu/scf/internal/integrals.h"
#include <gtest/gtest.h>

namespace
{
using namespace ATV;
using namespace ATV::cpu::scf;

// PySCF 2.15.1, H2/STO-3G, point charges at (0,0,0) and (.30,-.40,.60) Å.
// P = Q = B ⊗ [[1,.2],[.2,.8]] ⊗ I₂, in normalized j-spinors.
// grad.dhf.Gradients.hcore_generator(mol)(0) contracted with P, and
// twice the atom-0 bra traces of get_ovlp and get_coulomb_hf(level="SSSS").
void check_terms(const double (&block)[2][2], const std::array<double, 3>& core, const std::array<double, 3>& metric,
                 const std::array<double, 3>& two_body)
{
    cpu::Frame frame(2);
    for (int i = 0; i < 2; ++i)
    {
        frame.span(kAtom_atomic_number)[i] = 1;
        frame.span(kAtom_x)[i] = .30 * i;
        frame.span(kAtom_y)[i] = -.40 * i;
        frame.span(kAtom_z)[i] = .60 * i;
    }
    const cpu::scf::internal::IntegralWorkspace pack(frame, BasisSet::STO3G, 0, false, {}, {}, false, true);
    auto p = cpu::scf::internal::zeros(8, 8);
    constexpr double spatial[2][2] = {{1., .2}, {.2, .8}};
    for (int i = 0; i < 8; ++i)
    {
        for (int j = i % 2; j < 8; j += 2)
            p(i, j) = block[i / 4][j / 4] * spatial[i / 2 % 2][j / 2 % 2];
    }
    const cpu::scf::internal::DhfGradient g(pack.view(), p, p);
    for (int d = 0; d < 3; ++d)
    {
        EXPECT_NEAR(g.core(0, d), core[d], 1e-12 * std::max(1., std::abs(core[d])));
        EXPECT_NEAR(g.metric(0, d), metric[d], 1e-12);
        EXPECT_NEAR(g.coulomb_exchange(0, d), two_body[d], 1e-12);
    }
}

TEST(DhfGradient, ConstructorContractsPureSmallDensity)
{
    check_terms({{0., 0.}, {0., 1.}}, {-.09118205107143224, .12157606809524306, -.18236410214286455},
                {2.4274444197952938e-6, -3.2365925597270595e-6, 4.854888839590588e-6},
                {1.2098530277536633e-10, -1.6131373703382172e-10, 2.4197060555073266e-10});
}

TEST(DhfGradient, ConstructorContractsMixedDensity)
{
    check_terms({{1., .25}, {.25, .5}}, {-.7261386193823672, .9681848258431567, -1.4522772387647345},
                {.10567516456768855, -.14090021942358474, .2113503291353771},
                {.2257238544583722, -.30096513927782953, .4514477089167443});
}
} // namespace
