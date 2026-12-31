/// @file tests/cpu/dynamics/test_md_hybrid.cpp
/// @brief Unit tests of `cpu::md::MD` (cpu/dynamics/md.h) with components of
///        other domains: `build()` with continuum solids, and with an SCF
///        method nested at the force phase.

#include <gtest/gtest.h>

#include <stdexcept>
#include <string>
#include <utility>

#include "atomiverse/core/respa.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"

#ifdef ATV_HAS_FEM
#include "atomiverse/cpu/dynamics/berendsen.h"
#include "atomiverse/cpu/dynamics/deform.h"
#include "atomiverse/cpu/dynamics/fix_addforce.h"
#include "atomiverse/cpu/dynamics/nve_limit.h"
#include "atomiverse/cpu/multiscale/continuum_contact.h"
#include "atomiverse/cpu/multiscale/continuum_tie.h"
#include "atomiverse/cpu/multiscale/elastic_solid.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"
#include "cpu/driver/driver_test_helpers.h"
#endif
#ifdef ATV_HAS_HF
#include "atomiverse/cpu/scf/methods.h"
#endif

#ifdef ATV_HAS_FEM
using atv_test::NoOpForce;

namespace
{

constexpr double kCutoff = 6.0;
constexpr double kEps = 0.0104;
constexpr double kSigma = 3.4;
constexpr double kSkin = 0.3;
constexpr double kDt = 1.0;
constexpr double kT = 300.0;

} // namespace

TEST(MD, BuildAllowsMassProjectionWithForcesAndRecorders)
{
    using namespace ATV;
    cpu::md::MD sim;
    sim.set_observer(cpu::ElasticSolid{1, cpu::SolidCoupling::MassProjection});
    sim.set_integrator(cpu::md::VelocityVerlet{kDt});
    sim.set_observer(cpu::md::InitVelocity{kT, 123});
    sim.set_evaluator(cpu::PairLJCut{kEps, kSigma, kCutoff});
    sim.set_neighbor(cpu::NeighborList<>{kCutoff, kSkin});
    sim.set_thermo(10);
    EXPECT_NO_THROW(sim.build());
}

TEST(MD, BuildKeepsOrdinarySolidWithTieAndThermostat)
{
    using namespace ATV;
    cpu::md::MD sim;
    sim.set_integrator(cpu::md::VelocityVerlet{kDt});
    sim.set_observer(cpu::ElasticSolid{1});
    sim.set_observer(cpu::ContinuumTie{1});
    sim.set_thermostat(cpu::md::Berendsen{kT, 10, kDt});
    EXPECT_NO_THROW(sim.build());
}

TEST(MD, BuildRejectsConflictingMassProjectionUpdates)
{
    using namespace ATV;
    const auto conflict = [](auto other) {
        cpu::md::MD sim;
        sim.set_integrator(cpu::md::VelocityVerlet{kDt});
        sim.set_observer(cpu::ElasticSolid{1, cpu::SolidCoupling::MassProjection});
        sim.set_observer(std::move(other));
        EXPECT_THROW(sim.build(), std::invalid_argument);
    };
    conflict(cpu::ElasticSolid{1});
    conflict(cpu::ElasticSolid{1, cpu::SolidCoupling::MassProjection});
    conflict(cpu::ContinuumTie{1});
    conflict(cpu::ContinuumContact{1});
    conflict(cpu::md::Deform{cpu::md::Deform::Mode::erate, 0.01, kDt});
    conflict(cpu::md::FixAddForce{1, 0, 0, 1});
    conflict(cpu::md::ZeroMomentum{});
    conflict(cpu::md::Berendsen{kT, 10, kDt});
}

TEST(MD, BuildChecksNodalForcesByContractInTheForceSlot)
{
    using namespace ATV;
    struct Contact : cpu::ContinuumContact
    {
        using ContinuumContact::ContinuumContact;
        [[nodiscard]] std::string name() const override { return "other_contact"; }
    };
    struct AtomicForce : NoOpForce
    {
        [[nodiscard]] std::string name() const override { return "continuum_contact"; }
    };
    const auto build = [](cpu::Component& force) {
        cpu::md::MD sim;
        sim.set_integrator(cpu::md::VelocityVerlet{kDt});
        sim.set_observer(cpu::ElasticSolid{1, cpu::SolidCoupling::MassProjection});
        sim.on(md::Phase::force).add_ref(force);
        sim.build();
    };
    Contact contact{1};
    AtomicForce atomic;
    EXPECT_THROW(build(contact), std::invalid_argument);
    EXPECT_NO_THROW(build(atomic));
}

TEST(MD, BuildRequiresOrdinaryVerletForMassProjection)
{
    using namespace ATV;
    cpu::ElasticSolid solid{1, cpu::SolidCoupling::MassProjection};
    cpu::md::MD capped;
    capped.set_integrator(cpu::md::NVELimit{kDt, 0.1});
    capped.set_observer_ref(solid);
    EXPECT_THROW(capped.build(), std::invalid_argument);

    cpu::md::MD multirate;
    multirate.set_integrator(cpu::md::VelocityVerlet{kDt});
    multirate.set_respa(md::Respa({2}));
    multirate.set_observer_ref(solid);
    EXPECT_THROW(multirate.build(), std::invalid_argument);
}

TEST(MD, BuildChecksActualMassProjectionBindings)
{
    using namespace ATV;
    using md::Phase;
    cpu::ElasticSolid solid{1, cpu::SolidCoupling::MassProjection};
    cpu::md::MD missing;
    missing.set_integrator(cpu::md::VelocityVerlet{kDt});
    missing.set_evaluator_ref(solid);
    EXPECT_THROW(missing.build(), std::invalid_argument);

    cpu::md::MD duplicate;
    duplicate.set_integrator(cpu::md::VelocityVerlet{kDt});
    duplicate.set_observer_ref(solid);
    duplicate.on(Phase::post_force).add_ref(solid);
    EXPECT_THROW(duplicate.build(), std::invalid_argument);

    cpu::md::VelocityVerlet verlet{kDt};
    cpu::md::MD reversed;
    reversed.set_observer_ref(solid);
    reversed.on(Phase::initial_integrate).add_ref(verlet, 20);
    reversed.on(Phase::final_integrate).add_ref(verlet);
    EXPECT_THROW(reversed.build(), std::invalid_argument);

    cpu::md::MD incomplete;
    incomplete.set_observer_ref(solid);
    incomplete.on(Phase::initial_integrate).add_ref(verlet);
    EXPECT_THROW(incomplete.build(), std::invalid_argument);
}
#endif

#ifdef ATV_HAS_HF
TEST(MD, BuildAcceptsNestedRhfMethodDriverAtForcePhase)
{
    using namespace ATV;
    cpu::md::MD sim;
    sim.set_integrator(cpu::md::VelocityVerlet{0.5});
    sim.on(md::Phase::force).add(cpu::scf::RHF{cpu::scf::BasisSet::STO3G});
    EXPECT_NO_THROW(sim.build());
}
#endif
