#include "atomiverse/cpu/potentials/pair_colloid.h"
#include "cpu/potentials/pair_virial_helpers.h"
#include "cpu/potentials/special_bonds_helpers.h"
#include <gtest/gtest.h>

namespace
{
using namespace ATV;
using cpu::PairColloid;
namespace pt = atv_test::potentials;
using Rows = std::map<std::pair<int, int>, PairColloid::Coefficient>;
const Rows kRows{{{0, 0}, {144, 1, 0, 0, 3}}, {{1, 0}, {71, .94, 1.2, 0, 3.2}}, {{1, 1}, {38, .95, 1.2, 1.2}}};

TEST(PairColloid, LaunchScalesShiftedPointSpherePair)
{
    // LAMMPS 22 Jul 2025 Update 4, units lj, pair_style colloid 4,
    // pair_coeff 1 2 71 .94 0 1.2 3.2, shift yes, dx=-1.75. run 0:
    // pe (norm no), fx and volume times compute pressure NULL pair [1].
    for (double w : {0., 0.25, 1.})
    {
        auto f = pt::four_atom_chain();
        f.span(kAtom_x)[3] = 1.75;
        f.span(kAtom_type)[3] = 1;
        PairColloid pair(kRows, 4, true, {0, 0, w});
        EXPECT_DOUBLE_EQ(pair.pair_cutoff(), 3.2);
        double energy = 0;
        pt::Voigt stress;
        pt::run_style(pair, f, energy, stress);
        EXPECT_NEAR(energy, w * -0.12927781721942405, 1e-13);
        EXPECT_NEAR(f.span(kAtom_fx)[0], w * 0.46021513636851274, 1e-13);
        EXPECT_NEAR(stress.v[0], w * -0.8053764886448974, 1e-13);
    }
}
} // namespace
