#include "../neighbor/periodic_neighbor_fixture.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/rebo.h"
#include "support/reference.h"
#include <gtest/gtest.h>

namespace
{
using namespace ATV;

// LAMMPS 22 Jul 2025 update 4, metal, periodic 20 x 21 x 22, newton on,
// pair_style rebo, pair_coeff * * CH.rebo C H, neighbor 0.3 bin, run 0.
// Input Z,x,y,z and output fx,fy,fz in creation order. Scalars are pe,
// compute pair rebo [1] and compute pressure NULL pair * vol/1.6021765e6.
struct Pin
{
    int count{};
    double energy{}, pair{};
    std::array<double, 6> stress{};
    std::vector<std::array<double, 7>> atoms;
    void read(atv_test::Reference& in)
    {
        in(count, energy, pair, stress);
        atoms.resize(count);
        for (auto& atom : atoms)
            in(atom);
    }
};

template <class Body>
void with_list(const Pin& pin, Body&& body)
{
    cpu::Frame frame(pin.count);
    frame.box = cpu::Box::orthorhombic(20, 21, 22);
    for (int i = 0; i < pin.count; ++i)
    {
        frame.span(kAtom_tag)[i] = i + 1;
        frame.span(kAtom_atomic_number)[i] = static_cast<int>(pin.atoms[i][0]);
        frame.span(kAtom_x)[i] = pin.atoms[i][1];
        frame.span(kAtom_y)[i] = pin.atoms[i][2];
        frame.span(kAtom_z)[i] = pin.atoms[i][3];
    }
    cpu::REBO term;
    test::PeriodicNeighborFixture fixture(frame, term.halo_cutoff() + .3, term.declare_ghosts());
    auto& ctx = fixture.context;
    ctx.units = units::from_style("metal");
    cpu::NeighborList<> list{term.neighbor_cutoff(), .3};
    list.configure_lists(false, true, true);
    list.build({ctx, frame});
    list.launch({ctx, frame, 0, 0});
    term.build({ctx, frame});
    body(frame, ctx, term);
    term.destroy({ctx, frame});
    list.destroy({ctx, frame});
}

TEST(REBO, LaunchMatchesHydrocarbonBondsWithIndependentTallies)
{
    for (const auto& pin : atv_test::Reference::load<std::vector<Pin>>("rebo"))
    {
        SCOPED_TRACE(pin.energy);
        with_list(pin, [&](cpu::Frame& frame, cpu::Context& ctx, cpu::REBO& term) {
            for (bool forces : {false, true})
            {
                frame.meta.get(kEnergy) = frame.meta.get(kEnergyPair) = 0;
                term.launch({ctx, frame, 0, 0, forces, !forces});
                ctx.md.chunk_forces->flush();
                EXPECT_NEAR(frame.meta.get(kEnergy), pin.energy, 1e-8 * std::abs(pin.energy));
                EXPECT_NEAR(frame.meta.get(kEnergyPair), pin.pair, 1e-8 * std::abs(pin.pair));
                if (forces)
                    ctx.md.comm->reverse_comm({ctx, frame, 0, 0});
                for (int i = 0; i < pin.count; ++i)
                {
                    const auto& atom = pin.atoms[frame.span(kAtom_tag)[i] - 1];
                    int index = 4;
                    for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
                    {
                        const double expected = forces ? atom[index] : 0;
                        EXPECT_NEAR(frame.span(key)[i], expected, 1e-8 * std::abs(expected));
                        ++index;
                    }
                }
                for (int n = 0; n < 6; ++n)
                    EXPECT_NEAR(frame.meta.get(kStress)[n], pin.stress[n], 1e-8 * std::abs(pin.stress[n]));
            }
        });
    }
}

// Stretch the C-H leg through the switching range without rebuilding the list.
TEST(REBO, LaunchRefreshesCoordinationWithAnUnchangedList)
{
    const auto pin = atv_test::Reference::load<std::vector<Pin>>("rebo").at(3);
    with_list(pin, [&](cpu::Frame& frame, cpu::Context& ctx, cpu::REBO& term) {
        frame.span(kAtom_x)[0] -= .14;
        term.launch({ctx, frame, 0, 0, false, false});
        const double before = frame.meta.get(kEnergy);
        frame.span(kAtom_x)[0] = pin.atoms[0][1];
        frame.meta.get(kEnergy) = 0;
        term.launch({ctx, frame, 0, 0, false, false});
        EXPECT_NE(frame.meta.get(kEnergy), before);
        EXPECT_NEAR(frame.meta.get(kEnergy), pin.energy, 1e-8 * std::abs(pin.energy));
    });
}
} // namespace
