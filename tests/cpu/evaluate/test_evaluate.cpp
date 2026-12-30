/// @file tests/cpu/evaluate/test_evaluate.cpp
/// @brief Unit tests of `cpu::Evaluate` (cpu/evaluate/evaluate.h): the
///        default Plan the constructor and `install_defaults()` compile, the
///        role and neighbor-list checks of `build()`, and the one pass of
///        `run()` (accumulating sources sum into `kEnergy`, a nested method
///        driver publishes its energy, recorders and thermo see step 0).

#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/plan.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/component.h"
#include "atomiverse/cpu/component/potential.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/frame/box.h"
#include "atomiverse/cpu/frame/frame.h"

#ifdef ATV_HAS_POTENTIALS
#include <memory>
#include <numbers>

#include "atomiverse/cpu/potentials/dihedral_fourier.h"
#include "atomiverse/cpu/potentials/dihedral_multi_harmonic.h"
#include "atomiverse/cpu/potentials/improper_cvff.h"
#include "atomiverse/cpu/potentials/improper_harmonic.h"
#include "atomiverse/cpu/potentials/internal/bonded_types.h"
#include "support/reference.h"
#endif
#ifdef ATV_HAS_CLASS2
#include "atomiverse/cpu/potentials/angle_harmonic.h"
#include "atomiverse/cpu/potentials/bond_harmonic.h"
#include "atomiverse/cpu/potentials/class2/angle_class2.h"
#include "atomiverse/cpu/potentials/class2/bond_class2.h"
#endif
#if defined(ATV_HAS_POTENTIALS) && defined(ATV_HAS_NEIGHBOR)
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/bond_fene_expand.h"
#include "atomiverse/cpu/potentials/bond_fene_nm.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"
#ifdef ATV_HAS_MOLPY
#include "atomiverse/cpu/potentials/gb_obc2.h"
#include "atomiverse/molpy.hpp"
#endif
#endif
#if defined(ATV_HAS_IO) && defined(ATV_HAS_MINIMIZER) && defined(ATV_HAS_POTENTIALS) && defined(ATV_HAS_NEIGHBOR)
#include <filesystem>
#include <system_error>

#include "atomiverse/cpu/record/xyz_recorder.h"

#include "cpu/minimize/minimize_output_helpers.h"
#endif
#ifdef ATV_HAS_HF
#include "atomiverse/cpu/scf/methods.h"
#endif

#include "cpu/driver/driver_test_helpers.h"

using namespace ATV;

namespace
{

/// @brief Energy the classical stub contributes, per launch [eV].
constexpr double kStubEnergy = 1.5;

/// @brief Assertion tolerance on `kEnergy` [eV].
constexpr double kEnergyTol = 1e-12;

/// @brief Energy-only source that counts its launches.
struct EnergyOnlyPotential : cpu::Potential
{
    int launch_count = 0;
    [[nodiscard]] std::string name() const override { return "energy_only"; }
    void launch(const cpu::LaunchContext& /*ctx*/) override { ++launch_count; }
};

/// @brief Minimal classical energy source: `kEnergy += ...` only.
class AccumulatingStub final : public cpu::Potential
{
  public:
    AccumulatingStub(double e, std::string tag) : e_(e), tag_(std::move(tag)) {}

    [[nodiscard]] std::string name() const override { return tag_; }

    void launch(const cpu::LaunchContext& ctx) override
    {
        ++launches_;
        ctx.frame.meta.get(kEnergy) += e_;
    }

    [[nodiscard]] int launches() const { return launches_; }

  private:
    int launches_ = 0;
    double e_;
    std::string tag_;
};

cpu::Frame make_h2()
{
    cpu::Frame f(2);
    f.span(kAtom_x)[0] = -0.3561;
    f.span(kAtom_x)[1] = 0.3561;
    f.span(kAtom_y)[0] = 0.0;
    f.span(kAtom_y)[1] = 0.0;
    f.span(kAtom_z)[0] = 0.0;
    f.span(kAtom_z)[1] = 0.0;
    f.span(kAtom_atomic_number)[0] = 1;
    f.span(kAtom_atomic_number)[1] = 1;
    f.span(kAtom_mass)[0] = 1.008;
    f.span(kAtom_mass)[1] = 1.008;
    f.span(kAtom_tag)[0] = 1;
    f.span(kAtom_tag)[1] = 2;
    f.box = cpu::Box::cubic(20.0);
    return f;
}

/// @brief Component-name sequence of one compiled Plan phase slot.
std::vector<std::string> slot_names(const Plan<cpu::Component>& plan, std::size_t phase)
{
    std::vector<std::string> names;
    for (const auto& op : plan.slots[phase].ops)
        names.push_back(op.component->name());
    return names;
}

#if defined(ATV_HAS_POTENTIALS) && defined(ATV_HAS_NEIGHBOR)
// LAMMPS 22 Jul 2025 Update 4, units lj, bond_style fene, special_bonds fene.
// The file stores xyz and K, R0, epsilon, sigma by bond type for each deck.
// Pair style zero 2.5 or shifted lj/cut as below. Run 0, thermo_modify norm no,
// pe, ebond, epair, gather_atoms f in ID order and compute pressure NULL pair
// bond times volume (xx, yy, zz, xy, xz, yz).
struct FenePin
{
    std::string name;
    std::vector<std::array<double, 3>> xyz;
    std::vector<double> stiffness, extension, epsilon, sigma;
    bool with_pair{};
    double energy{}, bond{}, pair{};
    std::vector<std::array<double, 3>> forces;
    std::array<double, 6> virial{};

    void read(atv_test::Reference& in)
    {
        in(name, xyz, stiffness, extension, epsilon, sigma, with_pair, energy, bond, pair, forces, virial);
    }
};

constexpr double kCutoff = 6.0;
constexpr double kEps = 0.0104;
constexpr double kSigma = 3.4;
constexpr double kSkin = 0.3;

const std::unordered_set<std::string> kDeadCommNames{
    "halo_send", "halo_recv", "migrate", "halo_refresh_x", "halo_refresh_v", "halo_refresh_q", "halo_refresh"};

std::vector<std::string> plan_names(const Plan<cpu::Component>& plan)
{
    std::vector<std::string> names;
    for (const auto& slot : plan.slots)
    {
        for (const auto& op : slot.ops)
        {
            if (op.component)
                names.push_back(op.component->name());
        }
    }
    return names;
}

bool has_name(const std::vector<std::string>& names, const std::string& want)
{
    return std::ranges::find(names, want) != names.end();
}

std::string dead_hit(const std::vector<std::string>& names)
{
    for (const auto& n : names)
    {
        if (kDeadCommNames.contains(n))
            return n;
    }
    return {};
}
#endif

#ifdef ATV_HAS_POTENTIALS
cpu::Frame right_angle_frame()
{
    auto frame = atv_test::make_trivial_frame(4);
    frame.box = cpu::Box::cubic(20);
    for (int i = 0; i < 4; ++i)
        frame.span(kAtom_mass)[i] = 12;
    frame.span(kAtom_x)[1] = 1;
    frame.span(kAtom_x)[2] = 1;
    frame.span(kAtom_x)[3] = 1;
    frame.span(kAtom_y)[2] = 1;
    frame.span(kAtom_y)[3] = 1;
    frame.span(kAtom_z)[3] = 1;
    frame.rebuild_tag_index(0, 4);
    return frame;
}
#endif

} // namespace

// ─── build(): default Plan (constructor + install_defaults) ─────────────

TEST(Evaluate, BuildCompilesDefaultPlanShape)
{
    cpu::Evaluate ev;
    atv_test::StubEnergyEvaluator eval;
    ev.on(evaluate::Phase::evaluate).add_ref(eval);
    ev.build();

    const auto& plan = ev.plan();
    ASSERT_EQ(plan.slots.size(), static_cast<std::size_t>(evaluate::Phase::COUNT));
    EXPECT_EQ(slot_names(plan, static_cast<std::size_t>(evaluate::Phase::prepare)),
              (std::vector<std::string>{"zero_forces", "zero_energy", "zero_stress"}));
    EXPECT_EQ(slot_names(plan, static_cast<std::size_t>(evaluate::Phase::evaluate)),
              (std::vector<std::string>{"stub_energy", "reduce"}));
    EXPECT_TRUE(slot_names(plan, static_cast<std::size_t>(evaluate::Phase::finalize)).empty());
}

#if defined(ATV_HAS_POTENTIALS) && defined(ATV_HAS_NEIGHBOR)
TEST(Evaluate, InstallDefaultsMountsReduceWithoutHaloPlugins)
{
    cpu::Evaluate eval;
    eval.set_evaluator(cpu::PairLJCut{kEps, kSigma, kCutoff});
    eval.set_neighbor(cpu::NeighborList<>{kCutoff, kSkin});
    eval.build();

    const auto names = plan_names(eval.plan());
    EXPECT_TRUE(has_name(names, "reduce")) << "Reduce must stay on the Evaluate Plan";
    EXPECT_TRUE(dead_hit(names).empty()) << "dead comm plugin still on the Evaluate Plan: " << dead_hit(names);
}

// ─── build(): validation ────────────────────────────────────────────────

TEST(Evaluate, BuildRejectsPairPotentialWithoutNeighborList)
{
    cpu::Evaluate eval;
    eval.set_evaluator(cpu::PairLJCut{kEps, kSigma, kCutoff});
    try
    {
        eval.build();
        FAIL() << "expected throw — Evaluate pair without set_neighbor";
    }
    catch (const std::runtime_error& e)
    {
        const std::string msg = e.what();
        EXPECT_NE(msg.find("neighbor"), std::string::npos) << msg;
    }
}
#endif

TEST(Evaluate, BuildAcceptsEnergyOnlyPotential)
{
    cpu::Evaluate e;
    EnergyOnlyPotential energy;
    e.on(evaluate::Phase::evaluate).add_ref(energy);
    EXPECT_NO_THROW(e.build());

    auto frame = atv_test::make_trivial_frame();
    e.run(frame);
    EXPECT_EQ(energy.launch_count, 1);
}

// ─── run() ──────────────────────────────────────────────────────────────

#if defined(ATV_HAS_POTENTIALS) && defined(ATV_HAS_NEIGHBOR)
TEST(Evaluate, RunExcludesDirectPairsFromPeriodicFeneNMChain)
{
    // LAMMPS 22 Jul 2025 Update 4, units lj, atom_style bond, periodic box and chain below,
    // bond_style fene/nm types 1,2,1 with coefficients below. pair_style zero 2.5 or
    // lj/cut 2.5 (1,1), shift no, special_bonds lj/coul 0 1 1, neighbor 0.3 bin.
    // run 0, thermo_modify norm no. pe, ebond, epair, gather_atoms f by tag,
    // pressure NULL virial times volume in xx, yy, zz, xy, xz, yz order.
    constexpr double xyz[][3] = {{11.5, 2, 3}, {0.25, 2.5, 3.25}, {1.25, 2.125, 3.625}, {1.75, 2.875, 3.375}};
    constexpr double pins[][21] = {{45.99072399712714,   45.99072399712714,   0,
                                    25.40949239608316,   16.939661597388774,  8.469830798694387,
                                    2.4322076220909032,  -27.38029910420405,  1.970806708120886,
                                    -10.902038420785289, 35.85012990289843,   -18.91046830550966,
                                    -16.939661597388774, -25.40949239608316,  8.469830798694387,
                                    -55.368650113930826, -31.442189160812486, -8.150154464402922,
                                    -14.968854889267886, -12.558095206488868, 6.032696764729324},
                                   {45.61196311877976,   45.99072399712714,   -0.3787608783473809, 25.727843047985854,
                                    16.975780605219846,  8.575499654756822,   3.3518961370009883,  -27.150376975476526,
                                    2.047447417696727,   -11.178243094698216, 35.83040099761894,   -19.009112831907135,
                                    -17.901496090288628, -25.655804627362258, 8.386165759453585,   -57.32636951612055,
                                    -31.545217411977873, -8.224021505722684,  -15.385141397339332, -12.861488933794371,
                                    5.985479644381858}};
    for (bool lj : {false, true})
    {
        SCOPED_TRACE(lj);
        cpu::Frame frame(4);
        frame.box = cpu::Box::orthorhombic(12, 13, 14);
        for (int i = 0; i < 4; ++i)
        {
            frame.span(kAtom_tag)[i] = i;
            frame.span(kAtom_type)[i] = 0;
            frame.span(kAtom_mass)[i] = 1;
            frame.span(kAtom_x)[i] = xyz[i][0];
            frame.span(kAtom_y)[i] = xyz[i][1];
            frame.span(kAtom_z)[i] = xyz[i][2];
        }
        frame.rebuild_tag_index(0, 4);
        for (int i = 0; i < 3; ++i)
            frame.add_bond(i, i + 1, i % 2);
        frame.build_special_list();

        cpu::Evaluate eval;
        eval.set_units("lj");
        eval.set_evaluator(cpu::BondFeneNM{{30, 18}, {1.5, 1.8}, {1, 0.7}, {1, 1.2}, {14, 9.5}, {7, 4.25}});
        if (lj)
        {
            eval.set_neighbor(cpu::NeighborList<>{2.5, 0.3});
            cpu::PairLJCut pair(1, 1, 2.5);
            pair.set_energy_shift(false);
            pair.set_special_bonds(0, 1, 1);
            eval.set_evaluator(std::move(pair));
        }
        eval.build();
        eval.run(frame);

        const auto& expected = pins[lj ? 1 : 0];
        const auto check = [](double actual, double ref) { EXPECT_NEAR(actual, ref, 1e-8 * std::abs(ref)); };
        check(frame.meta.get(kEnergy), expected[0]);
        check(frame.meta.get(kEnergyBond), expected[1]);
        check(frame.meta.get(kEnergyPair), expected[2]);
        for (int i = 0; i < 4; ++i)
        {
            const auto tag = frame.span(kAtom_tag)[i];
            ASSERT_GE(tag, 0);
            ASSERT_LT(tag, 4);
            check(frame.span(kAtom_fx)[i], expected[3 + 3 * tag]);
            check(frame.span(kAtom_fy)[i], expected[4 + 3 * tag]);
            check(frame.span(kAtom_fz)[i], expected[5 + 3 * tag]);
        }
        for (int k = 0; k < 6; ++k)
            check(frame.meta.get(kStress)[k], expected[15 + k]);
    }
}
#endif

TEST(Evaluate, RunSumsAccumulatingSourcesIntoEnergy)
{
    cpu::Frame frame = make_h2();

    AccumulatingStub a{kStubEnergy, "stub_a"};
    AccumulatingStub b{2.0 * kStubEnergy, "stub_b"};

    cpu::Evaluate eval;
    eval.on(evaluate::Phase::evaluate).add_ref(a, /*order=*/0);
    eval.on(evaluate::Phase::evaluate).add_ref(b, /*order=*/10);
    eval.set_threads(1);
    eval.build();
    eval.run(frame);

    ASSERT_EQ(a.launches(), 1);
    ASSERT_EQ(b.launches(), 1);
    EXPECT_NEAR(static_cast<double>(frame.meta.get(kEnergy)), 3.0 * kStubEnergy, kEnergyTol)
        << "two classical `+=` sources in one Evaluate pass did not sum — the "
           "harness (ZeroEnergy @ -999 + one pass) is broken";
}

#ifdef ATV_HAS_POTENTIALS
TEST(Evaluate, RunMixedTorsionsWithRepeatedRows)
{
    // LAMMPS 22 Jul 2025 Update 4, units real, pair_style zero 4, run 0, pe.
    // Hybrid fourier (1 1 0, 2 2 180), opls (2 3 4 5), zero and fourier (2 2 37).
    // The repeated first type contributes both terms on each occurrence.
    auto frame = right_angle_frame();
    for (int type : {1, 0, 2, 19, 1})
        frame.add_dihedral(1, 2, 3, 4, type);
    using Types = cpu::internal::BondedTypes;
    auto types = std::make_shared<Types>(std::vector<std::array<int, 3>>{{0, 0, 0}, {19, 1, 0}, {1, 2, 0}, {2, 2, 1}});
    cpu::DihedralMultiHarmonic polynomial{{{6, -5, 17, 8, -20}}};
    cpu::DihedralFourier phased{{{{2, 2, 37 * std::numbers::pi / 180}}}};
    cpu::DihedralFourier periodic{{{{1, 1, 0}, {2, 2, std::numbers::pi}}, {}}};
    Types::assign(types, polynomial, 0);
    Types::assign(types, phased, 1);
    Types::assign(types, periodic, 2);
    cpu::Evaluate eval;
    eval.set_units("real");
    eval.set_evaluator(std::move(polynomial));
    eval.set_evaluator(std::move(phased));
    eval.set_evaluator(std::move(periodic));
    eval.run(frame);
    EXPECT_NEAR(frame.meta.get(kEnergy), 16.402728979905415, kEnergyTol);
}
#endif

#if defined(ATV_HAS_POTENTIALS) && defined(ATV_HAS_NEIGHBOR)
TEST(Evaluate, RunMixedImpropersWithUnstyledBonds)
{
    // LAMMPS 22 Jul 2025 Update 4, units real, bond_style zero, hybrid cvff/harmonic,
    // lj/cut 4, special_bonds lj/coul 0 0 0.5, run 0, evdwl and pe. Only 1-4 survives.
    auto frame = right_angle_frame();
    for (int i = 1; i <= 3; ++i)
        frame.add_bond(i, i + 1, 7);
    frame.add_improper(1, 2, 3, 4, 1);
    frame.add_improper(1, 2, 3, 4, 0);
    frame.build_special_list();
    using Types = cpu::internal::BondedTypes;
    auto types = std::make_shared<Types>(std::vector<std::array<int, 3>>{{1, 0, 0}, {0, 1, 0}});
    cpu::ImproperCvff periodic{{1.1}, {-1}, {2}};
    cpu::ImproperHarmonic harmonic{{1}, {0}};
    Types::assign(types, periodic, 0);
    Types::assign(types, harmonic, 1);
    cpu::PairLJCut pair{{{0, 0, 0.1, 1}}, 4};
    pair.set_energy_shift(false);
    pair.set_special_bonds(0, 0, 0.5);
    cpu::Evaluate eval;
    eval.set_units("real");
    eval.set_neighbor(cpu::NeighborList<>{4, 0.3});
    eval.set_evaluator(std::move(pair));
    eval.set_evaluator(std::move(periodic));
    eval.set_evaluator(std::move(harmonic));
    eval.run(frame);
    EXPECT_NEAR(frame.meta.get(kEnergyPair), -0.007133058984910836, kEnergyTol);
    EXPECT_NEAR(frame.meta.get(kEnergy), 4.660268041287429, kEnergyTol);
}
#endif

#ifdef ATV_HAS_CLASS2
TEST(Evaluate, RunMixedBondedStyles)
{
    // LAMMPS 22 Jul 2025 Update 4, units real, periodic, pair_style zero 6,
    // hybrid styles in the order below, IDs 17 and 900000001 mapped to 1 and 2.
    // run 0, thermo_modify norm no, then repeat with z reflected about 9.
    struct Pin
    {
        std::array<double, 5> energy;                // pe ebond eangle edihed eimp
        std::array<double, 8> terms;                 // compute bond/angle/dihedral/improper [1],[2]
        std::array<std::array<double, 3>, 8> forces; // gather_atoms f, in tag order
        std::array<double, 6> virial;                // P * volume / nktv2p, xx yy zz xy xz yz
        void read(atv_test::Reference& in) { in(energy, terms, forces, virial); }
    };
    const auto pins = atv_test::Reference::load<std::array<Pin, 2>>("hybrid_bonded");
    const auto check = [](double value, double expected) { EXPECT_NEAR(value, expected, 1e-8 * std::abs(expected)); };
    constexpr std::array<std::array<double, 3>, 8> xyz{{{15.43, 3.21, 4.37},
                                                        {0.65, 3.51, 4.17},
                                                        {1.32, 4.62, 4.58},
                                                        {2.43, 4.25, 5.36},
                                                        {3.37, 5.29, 5.09},
                                                        {4.24, 5.07, 3.94},
                                                        {5.28, 6.04, 4.27},
                                                        {10, 12, 13}}};
    constexpr int sparse = 900000001;
    constexpr double rad = std::numbers::pi / 180;
    for (std::size_t reflection = 0; reflection < pins.size(); ++reflection)
    {
        SCOPED_TRACE(reflection);
        const auto& pin = pins[reflection];
        cpu::Frame frame(8);
        frame.box = cpu::Box::orthorhombic(16, 17, 18);
        for (std::size_t i = 0; i < xyz.size(); ++i)
        {
            const auto [x, y, z] = xyz[i];
            frame.span(kAtom_tag)[i] = static_cast<TagInt>(i + 1);
            frame.span(kAtom_type)[i] = 0;
            frame.span(kAtom_mass)[i] = 12;
            frame.span(kAtom_x)[i] = x;
            frame.span(kAtom_y)[i] = y;
            frame.span(kAtom_z)[i] = reflection == 0 ? z : 18 - z;
        }
        frame.rebuild_tag_index(0, 8);
        // The last atom has no interactions and must retain exactly zero force.
        for (int i = 1; i <= 6; ++i)
        {
            const int type = i % 2 == 1 ? 17 : sparse;
            frame.add_bond(i, i + 1, type);
            if (i <= 5)
                frame.add_angle(i, i + 1, i + 2, type);
            if (i <= 4)
            {
                frame.add_dihedral(i, i + 1, i + 2, i + 3, type);
                frame.add_improper(i + 2, i + 1, i, i + 3, type);
            }
        }
        frame.build_special_list();

        cpu::Evaluate combined;
        combined.set_units("real");
        using Types = cpu::internal::BondedTypes;
        const auto attach = [&](auto first, auto second, int key, std::size_t offset) {
            auto types = std::make_shared<Types>(std::vector<std::array<int, 3>>{{17, 0, 0}, {sparse, 1, key}});
            Types::assign(types, first, 0);
            Types::assign(types, second, 1);
            for (cpu::Potential* term : std::array<cpu::Potential*, 2>{&first, &second})
            {
                SCOPED_TRACE(term->name());
                cpu::Frame isolated(frame);
                cpu::Evaluate single;
                single.set_units("real");
                single.set_evaluator_ref(*term);
                single.run(isolated);
                check(isolated.meta.get(kEnergy), pin.terms[offset++]);
            }
            combined.set_evaluator(std::move(first));
            combined.set_evaluator(std::move(second));
        };
        attach(cpu::BondHarmonic{{42}, {1.19}}, cpu::BondClass2{{{sparse, 1.34, 32, -2, 1.5}}}, sparse, 0);
        attach(cpu::AngleHarmonic{{8}, {106 * rad}},
               cpu::AngleClass2{{{sparse, 111 * rad, 11, -1, 0.7, 1.2, 1.21, 1.38, 0.8, -0.35, 1.24, 1.32}}}, sparse,
               2);
        attach(cpu::DihedralMultiHarmonic{{{0.3, -0.8, 0.25, 0.5, -0.11}}},
               cpu::DihedralFourier{{{{0.72, 3, 37 * rad}}}}, 0, 4);
        attach(cpu::ImproperHarmonic{{0.83}, {0}}, cpu::ImproperCvff{{0.41}, {-1}, {2}}, 0, 6);

        for (int pass = 0; pass < 2; ++pass)
        {
            SCOPED_TRACE(pass);
            combined.run(frame);
            check(frame.meta.get(kEnergy), pin.energy[0]);
            check(frame.meta.get(kEnergyBond), pin.energy[1]);
            check(frame.meta.get(kEnergyAngle), pin.energy[2]);
            check(frame.meta.get(kEnergyDihedral), pin.energy[3]);
            check(frame.meta.get(kEnergyImproper), pin.energy[4]);
            for (int i = 0; i < frame.nlocal(); ++i)
            {
                const auto tag = frame.span(kAtom_tag)[i];
                SCOPED_TRACE(tag);
                const auto& force = pin.forces.at(tag - 1);
                check(frame.span(kAtom_fx)[i], force[0]);
                check(frame.span(kAtom_fy)[i], force[1]);
                check(frame.span(kAtom_fz)[i], force[2]);
            }
            for (std::size_t i = 0; i < pin.virial.size(); ++i)
                check(frame.meta.get(kStress)[i], pin.virial[i]);
        }
    }
}
#endif

#if defined(ATV_HAS_POTENTIALS) && defined(ATV_HAS_NEIGHBOR)
TEST(Evaluate, RunSeparatesBondedFeneCoreFromNonbondedRepulsion)
{
    for (const auto& pin : atv_test::Reference::load<std::array<FenePin, 6>>("bond_fene_wca"))
    {
        SCOPED_TRACE(pin.name);
        ASSERT_EQ(pin.xyz.size(), pin.forces.size());
        cpu::Frame frame(static_cast<int>(pin.xyz.size()));
        frame.box = cpu::Box::orthorhombic(12, 13, 14);
        for (int i = 0; i < frame.nlocal(); ++i)
        {
            frame.span(kAtom_tag)[i] = i;
            frame.span(kAtom_type)[i] = 0;
            frame.span(kAtom_mass)[i] = 1;
            frame.span(kAtom_x)[i] = pin.xyz[i][0];
            frame.span(kAtom_y)[i] = pin.xyz[i][1];
            frame.span(kAtom_z)[i] = pin.xyz[i][2];
        }
        frame.rebuild_tag_index(0, frame.nlocal());
        for (int i = 0; i < static_cast<int>(pin.stiffness.size()); ++i)
            frame.add_bond(i, i + 1, i);
        frame.build_special_list();

        cpu::Evaluate eval;
        eval.set_units("lj");
        eval.set_neighbor(cpu::NeighborList<>{2.5, 0.3});
        eval.set_evaluator(cpu::BondFeneExpand{pin.stiffness, pin.extension, pin.epsilon, pin.sigma});
        if (pin.with_pair)
        {
            // Only 1–3 and 4–5 contribute, even with all bonded epsilons zero.
            cpu::PairLJCut pair{0.35, 1.1, std::pow(2., 1. / 6) * 1.1};
            pair.set_special_bonds(0, 1, 1);
            pair.set_energy_shift(true);
            eval.set_evaluator(std::move(pair));
        }
        eval.build();
        eval.run(frame);

        // Pure relative tolerance requires exact zeros on the axis and free atom.
        EXPECT_NEAR(frame.meta.get(kEnergy), pin.energy, 1e-8 * std::abs(pin.energy));
        EXPECT_NEAR(frame.meta.get(kEnergyBond), pin.bond, 1e-8 * std::abs(pin.bond));
        EXPECT_NEAR(frame.meta.get(kEnergyPair), pin.pair, 1e-8 * std::abs(pin.pair));
        ASSERT_EQ(static_cast<std::size_t>(frame.nlocal()), pin.forces.size());
        for (int i = 0; i < frame.nlocal(); ++i)
        {
            const auto& force = pin.forces.at(frame.span(kAtom_tag)[i]);
            int axis = 0;
            for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
            {
                const double expected = force[axis++];
                EXPECT_NEAR(frame.span(key)[i], expected, 1e-8 * std::abs(expected)) << "atom " << i << " " << key.key;
            }
        }
        for (int d = 0; d < 6; ++d)
            EXPECT_NEAR(frame.meta.get(kStress)[d], pin.virial[d], 1e-8 * std::abs(pin.virial[d])) << d;
    }
}
#endif

TEST(Evaluate, RunEnergyIsIndependentOfBindingOrder)
{
    double results[2] = {0.0, 0.0};

    for (int variant = 0; variant < 2; ++variant)
    {
        cpu::Frame frame = make_h2();
        AccumulatingStub a{kStubEnergy, "a"};
        AccumulatingStub b{2.0 * kStubEnergy, "b"};

        cpu::Evaluate eval;
        const int a_order = (variant == 0) ? 0 : 10;
        const int b_order = (variant == 0) ? 10 : 0;
        eval.on(evaluate::Phase::evaluate).add_ref(a, a_order);
        eval.on(evaluate::Phase::evaluate).add_ref(b, b_order);
        eval.set_threads(1);
        eval.build();
        eval.run(frame);
        results[variant] = static_cast<double>(frame.meta.get(kEnergy));
    }

    EXPECT_NEAR(results[0], results[1], kEnergyTol);
    EXPECT_NEAR(results[0], 3.0 * kStubEnergy, kEnergyTol);
}

#ifdef ATV_HAS_HF
TEST(Evaluate, RunPublishesNestedMethodDriverEnergy)
{
    auto frame = make_h2();
    cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
    rhf.set_compute_force(false);

    cpu::Evaluate eval;
    eval.set_units("metal");
    eval.on(evaluate::Phase::evaluate).add(std::move(rhf));
    EXPECT_NO_THROW({
        eval.build();
        eval.run(frame);
    });
    EXPECT_LT(frame.meta.get(kEnergy), 0.0);
}
#endif

#if defined(ATV_HAS_IO) && defined(ATV_HAS_MINIMIZER) && defined(ATV_HAS_POTENTIALS) && defined(ATV_HAS_NEIGHBOR)
/// One pass is LAMMPS `run 0`: recorders and thermo see the state as step 0.
TEST(Evaluate, RunWritesItsStateAsStepZero)
{
    namespace mo = atv_test::minimize_output;
    const std::string path = atv_test::fresh_tmp_store("atv_eval_xyz.xyz");
    mo::LogCapture capture;
    {
        cpu::Frame frame = mo::make_frame();
        cpu::Evaluate eval;
        eval.set_neighbor(cpu::NeighborList<>{mo::kCutoff, mo::kSkin});
        eval.set_evaluator(cpu::PairLJCut{mo::kEps, mo::kSigma, mo::kCutoff});
        eval.on(ATV::evaluate::Phase::finalize).add(cpu::XyzRecorder{path, /*freq=*/3}, +10);
        eval.set_thermo(0, {"step", "pe"});
        eval.build();
        eval.run(frame);
    }
    const auto frames = mo::read_xyz(path);
    ASSERT_EQ(frames.size(), 1u);
    EXPECT_EQ(frames[0].step, 0);
    mo::expect_positions_are(frames[0].pos, mo::make_frame());
    const auto rows = mo::thermo_rows(capture.text());
    ASSERT_EQ(rows.size(), 1u);
    EXPECT_EQ(rows[0].first, 0);
    EXPECT_NEAR(rows[0].second, mo::energy_after(0), 1e-7 * std::abs(mo::energy_after(0)));
    std::error_code ec;
    std::filesystem::remove(path, ec);
}
#endif

#if defined(ATV_HAS_MOLPY) && defined(ATV_HAS_POTENTIALS) && defined(ATV_HAS_NEIGHBOR)

TEST(Evaluate, RunPreservesMolpyRowsAcrossSpatialSort)
{
    auto frame = molrs::frame_new();
    molrs::KeyedMetaValue units{};
    units.key = "units_style";
    units.dtype = molrs::MetaType::String;
    units.string_value = "real";
    molrs::frame_set_meta(*frame, std::move(units));
    const double box[]{30, 0, 0, 0, 30, 0, 0, 0, 30};
    const double origin[3]{};
    const bool periodic[]{true, true, true};
    molrs::frame_set_box(*frame, {box, 9}, {origin, 3}, {periodic, 3});
    const double xyz[]{24, 2, 6};
    const double q[]{0.1, -0.2, 0.3};
    const std::int32_t tags[]{17, 91, 4};
    const std::uint64_t types[]{1, 0, 1};
    for (const auto* axis : {"x", "y", "z"})
        molrs::frame_set_column_f64(*frame, "atoms", axis, {xyz, 3});
    molrs::frame_set_column_f64(*frame, "atoms", "charge", {q, 3});
    molrs::frame_set_column_i32(*frame, "atoms", "tag", {tags, 3});
    molrs::frame_set_column_u64(*frame, "atoms", "type_id", {types, 3});
    cpu::GbObc2 gb({1.5, 1.7}, {0.8, 0.9}, cpu::GbObc2::Mode::CutoffPeriodic, 8);
    cpu::Evaluate eval;
    eval.set_units("real");
    eval.set_neighbor(cpu::NeighborList<>{8, 0.5});
    eval.set_evaluator_ref(gb);
    eval.build();
    for (int pass = 0; pass < 2; ++pass)
    {
        eval.run(*frame);
        if (pass == 0)
        {
            EXPECT_FALSE(std::ranges::equal(gb.radius_tags(), tags));
        }
        EXPECT_TRUE(std::ranges::equal(molrs::frame_column_i32(*frame, "atoms", "tag"), tags));
        EXPECT_TRUE(std::ranges::equal(molrs::frame_column_u64(*frame, "atoms", "type_id"), types));
        EXPECT_TRUE(std::ranges::equal(molrs::frame_column_f64(*frame, "atoms", "x"), xyz));
    }
}

TEST(Evaluate, RunRejectsChangedMolpyIdentityBeforeWriteback)
{
    struct Retag final : cpu::Potential
    {
        [[nodiscard]] std::string name() const override { return "retag"; }
        void launch(const cpu::LaunchContext& ctx) override { ctx.frame.span(kAtom_tag)[0] = 42; }
    };
    const double xyz[]{1, 2};
    const std::int32_t tags[]{17, 42};
    cpu::Evaluate eval;
    eval.set_units("real");
    eval.set_evaluator(Retag{});
    eval.build();
    for (std::size_t count : {1, 2})
    {
        auto frame = molrs::frame_new();
        molrs::KeyedMetaValue units{};
        units.key = "units_style";
        units.dtype = molrs::MetaType::String;
        units.string_value = "real";
        molrs::frame_set_meta(*frame, std::move(units));
        for (const auto* axis : {"x", "y", "z"})
            molrs::frame_set_column_f64(*frame, "atoms", axis, {xyz, count});
        molrs::frame_set_column_i32(*frame, "atoms", "tag", {tags, count});
        EXPECT_THROW(eval.run(*frame), std::runtime_error);
        EXPECT_EQ(molrs::frame_column_i32(*frame, "atoms", "tag")[0], 17);
    }
}
#endif
