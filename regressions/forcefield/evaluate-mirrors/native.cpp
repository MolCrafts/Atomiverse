// Independent C++ inputs for evaluate.py. See REFERENCE.md for replay.
#include <array>
#include <cstdio>
#include <numbers>
#include <stdexcept>
#include <utility>

#include "atomiverse/cpu/dynamics/fix_efield.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/longrange/pme.h"
#include "atomiverse/cpu/longrange/pppm.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/angle_cosine.h"
#include "atomiverse/cpu/potentials/angle_harmonic.h"
#include "atomiverse/cpu/potentials/bond_harmonic.h"
#include "atomiverse/cpu/potentials/dihedral_multi_harmonic.h"
#include "atomiverse/cpu/potentials/pair_born.h"
#include "atomiverse/cpu/potentials/pair_lj_cut_coul_long.h"

using namespace ATV;

namespace {
using Point = std::array<double, 3>;
constexpr Point chain[] = {
    {4, 4, 4}, {5.125, 4.5, 4.375}, {5.75, 5.625, 5.25}, {6.25, 6.25, 6.125}};
constexpr Point dimer[] = {{4, 4, 4}, {4.75, 4.5, 4.25}};
constexpr Point ions[] = {{4, 4, 4}, {8.25, 7.125, 6.375}};

template <std::size_t N>
void sample(const char* name, const Point (&xyz)[N], double side,
            const char* units, const auto& configure) {
    cpu::Frame f(N);
    f.box = cpu::Box::cubic(side);
    for (std::size_t i = 0; i < N; ++i) {
        f.span(kAtom_tag)[i] = i;
        f.span(kAtom_type)[i] = 0;
        f.span(kAtom_mass)[i] = 1;
        f.span(kAtom_x)[i] = xyz[i][0];
        f.span(kAtom_y)[i] = xyz[i][1];
        f.span(kAtom_z)[i] = xyz[i][2];
    }
    f.clear_tag_index();
    f.rebuild_tag_index(0, N);
    cpu::Evaluate driver;
    driver.set_units(units);
    configure(f, driver);
    driver.build();
    driver.run(f);
    std::array<int, N> rows;
    rows.fill(-1);
    for (int i = 0; i < f.nlocal(); ++i)
        rows.at(f.span(kAtom_tag)[i]) = i;
    std::printf("{\"native\":\"%s\",\"values\":[%.17g", name,
                f.meta.get(kEnergy));
    for (int i : rows) {
        if (i < 0)
            throw std::runtime_error("Missing owned tag");
        std::printf(",%.17g,%.17g,%.17g", f.span(kAtom_fx)[i],
                    f.span(kAtom_fy)[i], f.span(kAtom_fz)[i]);
    }
    for (int i = 0; i < 6; ++i)
        std::printf(",%.17g", f.meta.get(kStress)[i]);
    std::puts("]}");
}
} // namespace

int main() {
    sample("born", dimer, 12, "lj", [](cpu::Frame&, cpu::Evaluate& d) {
        d.set_neighbor(cpu::md::NeighborList<>{3, .5});
        d.set_evaluator(cpu::PairBorn{10, .3, .5, .2, .1, 3});
    });
    for (bool mutate : {false, true})
        sample(mutate ? "mutation" : "bond", chain, 12, "lj",
               [=](cpu::Frame& f, cpu::Evaluate& d) {
                   for (int i = 0; i < 3; ++i)
                       f.add_bond(i, i + 1, i % 2);
                   d.set_evaluator(cpu::BondHarmonic{{mutate ? 3.3 : 3.2, 2.1},
                                                     {1.1, 1.3}});
               });
    for (bool cosine : {false, true})
        sample(cosine ? "cosine" : "angle", chain, 12, "lj",
               [=](cpu::Frame& f, cpu::Evaluate& d) {
                   f.add_angle(0, 1, 2, 0);
                   f.add_angle(1, 2, 3, 1);
                   constexpr double degree = std::numbers::pi / 180;
                   if (cosine)
                       d.set_evaluator(cpu::AngleCosine{{2.3, 1.2}});
                   else
                       d.set_evaluator(cpu::AngleHarmonic{
                           {2.3, 1.2}, {112 * degree, 98 * degree}});
               });
    sample("dihedral", chain, 12, "lj", [](cpu::Frame& f, cpu::Evaluate& d) {
        f.add_dihedral(0, 1, 2, 3, 0);
        d.set_evaluator(cpu::DihedralMultiHarmonic{{{.5, -1.3, .8, .4, -.2}}});
    });
    for (bool metal : {false, true})
        sample(metal ? "field-metal" : "field-lj", dimer, 12,
               metal ? "metal" : "lj", [](cpu::Frame& f, cpu::Evaluate& d) {
                   f.span(kAtom_charge)[0] = .75;
                   f.span(kAtom_charge)[1] = -.5;
                   f.span(kAtom_image)(0, 0) = 1;
                   f.span(kAtom_image)(0, 1) = -1;
                   f.span(kAtom_image)(1, 2) = 1;
                   d.set_evaluator(cpu::md::FixEfield{.1, -.2, .35});
               });
    auto reciprocal = [](const char* name, auto solver) {
        sample(name, ions, 12, "lj", [&](cpu::Frame& f, cpu::Evaluate& d) {
            f.span(kAtom_charge)[0] = 1;
            f.span(kAtom_charge)[1] = -1;
            d.set_neighbor(cpu::md::NeighborList<>{3, .5});
            d.set_evaluator(cpu::PairLJCutCoulLong{{{0, 0, .1, 1}}, .35, 3});
            d.set_evaluator_ref(solver);
        });
    };
    reciprocal("pppm", cpu::KSpacePPPM{.35, {32, 32, 32}, 6});
    reciprocal("spacing", cpu::KSpacePPPM{.35, .375, 6});
    reciprocal("coarse", cpu::KSpacePME{.35, .75, 6});
    reciprocal("pme", cpu::KSpacePME{.35, .25, 10});
    for (bool scaled : {false, true})
        sample(scaled ? "scaled" : "ordinary", chain, 16, "lj",
               [=](cpu::Frame& f, cpu::Evaluate& d) {
                   constexpr double q[] = {.003, -.002, .002, -.003};
                   for (int i = 0; i < 4; ++i)
                       f.span(kAtom_charge)[i] = q[i];
                   for (int i = 0; i < 3; ++i)
                       f.add_bond(i, i + 1, 0);
                   f.build_special_list();
                   cpu::PairLJCutCoulLong pair{{{0, 0, 1, 1}}, .32, 7};
                   pair.set_energy_shift(false);
                   if (scaled)
                       pair.set_special_bonds(.25, .5, .75, .875, .625, .375);
                   else
                       pair.set_special_bonds(1, 1, 1, 1, 1, 1);
                   d.set_neighbor(cpu::md::NeighborList<>{7, .5});
                   d.set_evaluator(std::move(pair));
                   d.set_evaluator(cpu::KSpacePPPM{.32, .5, 6});
               });
}
