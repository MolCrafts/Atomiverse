#include <gtest/gtest.h>
#include <limits>

#include "../../../../benchmarks/perf/scf/uhf_tda.h"

namespace
{
using namespace atv_perf::uhf_tda;
using namespace ATV;

TEST(UhfTda, GeometryPlacesSixteenPairsWithOneStretchedBond)
{
    auto frame = geometry("h32");
    ASSERT_EQ(frame.nlocal(), 32);
    for (int pair = 0; pair < 16; ++pair)
    {
        for (int i : {2 * pair, 2 * pair + 1})
        {
            EXPECT_EQ(frame.span(kAtom_atomic_number)[i], 1);
            EXPECT_DOUBLE_EQ(frame.span(kAtom_x)[i], 3. * pair);
            EXPECT_DOUBLE_EQ(frame.span(kAtom_y)[i], 0.);
        }
        const int first = 2 * pair;
        EXPECT_DOUBLE_EQ(frame.span(kAtom_z)[first], 0.);
        EXPECT_DOUBLE_EQ(frame.span(kAtom_z)[first + 1], pair == 0 ? 1.1 : .74);
    }
}

TEST(UhfTda, GeometryRejectsUnknownVariant) { EXPECT_THROW(geometry("typo"), std::invalid_argument); }

TEST(UhfTda, RequireSpectrumRejectsTruncatedOrNonfiniteResponse)
{
    cpu::scf::ExcitedStatesResult r;
    r.energy_ev = {1., 2.};
    r.oscillator_strength = {0., 1.};
    r.transition_dipole_au = {{0., 0., 0.}, {1., 0., 0.}};
    EXPECT_NO_THROW(require_spectrum(r, 2));
    EXPECT_THROW(require_spectrum(r, 3), std::runtime_error);
    r.transition_dipole_au(1, 2) = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(require_spectrum(r, 2), std::runtime_error);
}
} // namespace
