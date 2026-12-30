#include "../neighbor/periodic_neighbor_fixture.h"
#include "atomiverse/cpu/potentials/reaxff_bonds.h"
#include "support/data_path.h"
#include <fstream>
#include <gtest/gtest.h>
#include <sstream>

namespace
{
using namespace ATV;
using cpu::ReaxFFBonds;

std::string cho()
{
    std::ifstream input(atv_test::data_path("reaxff_cho.txt"));
    std::ostringstream text;
    text << input.rdbuf();
    return text.str();
}

TEST(ReaxFFBonds, ConstructorRejectsInvalidSelectionsAndRecords)
{
    auto text = cho();
    EXPECT_THROW(ReaxFFBonds(text, {}), std::invalid_argument);
    EXPECT_THROW(ReaxFFBonds(text, {{0, "C"}}), std::invalid_argument);
    EXPECT_THROW(ReaxFFBonds(text, {{1, "H"}, {6, "H"}}), std::invalid_argument);
    EXPECT_THROW(ReaxFFBonds(text, {{7, "N"}}), std::invalid_argument);
    EXPECT_THROW(ReaxFFBonds(text.substr(0, text.size() - 12), {{6, "C"}}), std::invalid_argument);
    const auto records = text.substr(text.find('\n'));
    const auto real = "UNITS: real" + records;
    const auto metal = "UNITS: metal" + records;
    for (const char* prefix : {"", "# ", "! ", "#", "!"})
    {
        EXPECT_NO_THROW(ReaxFFBonds(prefix + real, {{6, "C"}}));
        EXPECT_THROW(ReaxFFBonds(prefix + metal, {{6, "C"}}), std::invalid_argument);
    }
    for (const char* bad : {"nan", "inf", "-1", "0.5 0.2"})
    {
        auto malformed = text;
        malformed.replace(text.find("1.3825"), 6, bad);
        EXPECT_THROW(ReaxFFBonds(malformed, {{6, "C"}}), std::invalid_argument);
    }
}

TEST(ReaxFFBonds, LaunchSeparatesForceAndStressRequests)
{
    // LAMMPS 22 Jul 2025 Update 4, real, CHO 2011-02-18. Bond-only
    // isolation as in test_reaxff_bonds.py, periodic CO, c_terms[1],
    // reaxff/atom, atom 1 fx and pair pxy * volume / 68568.415.
    ReaxFFBonds term(cho(), {{6, "C"}, {8, "O"}});
    for (bool force : {false, true})
    {
        for (bool stress : {false, true})
        {
            cpu::Frame frame(2);
            frame.box = cpu::Box::cubic(28);
            for (int i = 0; i < 2; ++i)
            {
                frame.span(kAtom_tag)[i] = i + 1;
                frame.span(kAtom_atomic_number)[i] = i == 0 ? 6 : 8;
                frame.span(kAtom_x)[i] = i == 0 ? 27.7 : .81;
                frame.span(kAtom_y)[i] = i == 0 ? 5.1 : 5.22;
                frame.span(kAtom_z)[i] = i == 0 ? 8.2 : 8.31;
            }
            test::ListedFrame data(frame, term.neighbor_cutoff());
            auto& ctx = data.context;
            ctx.units = units::from_style("real");
            term.build({ctx, frame});
            term.launch({ctx, frame, 0, 0, force, stress});
            ctx.md.chunk_forces->flush();
            ASSERT_EQ(term.bond_orders().size(), 1U);
            EXPECT_NEAR(term.bond_orders()[0], 2.4205502823281124, 2e-8);
            EXPECT_NEAR(frame.meta.get(kEnergyBond), -377.4037337719313, 3e-6);
            EXPECT_DOUBLE_EQ(frame.meta.get(kEnergy), frame.meta.get(kEnergyBond));
            EXPECT_NEAR(frame.span(kAtom_fx)[0], force ? 549.7710009311465 : 0., force ? 5e-6 : 0.);
            EXPECT_NEAR(frame.meta.get(kStress)[3], stress ? -65.97252011173758 : 0., stress ? 6e-7 : 0.);
        }
    }
}
} // namespace
