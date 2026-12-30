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

#if defined(ATV_HAS_POTENTIALS) && defined(ATV_HAS_NEIGHBOR)
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/bond_fene_expand.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"
#include "support/reference.h"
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
