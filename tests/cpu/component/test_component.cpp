/// @file tests/cpu/component/test_component.cpp
/// @brief Unit tests of cpu/component/component.h: the capabilities every
///        component base class and every method declares, the `LaunchContext`
///        defaults, and the copy semantics of `ComponentLifetime`.

#include <gtest/gtest.h>

#include <memory>
#include <string>

#include "atomiverse/cpu/component/barostat.h"
#include "atomiverse/cpu/component/bias.h"
#include "atomiverse/cpu/component/component.h"
#include "atomiverse/cpu/component/constraint.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/component/gpw.h"
#include "atomiverse/cpu/component/hf.h"
#include "atomiverse/cpu/component/integrator.h"
#include "atomiverse/cpu/component/mover.h"
#include "atomiverse/cpu/component/neighbor_protocol.h"
#include "atomiverse/cpu/component/observer.h"
#include "atomiverse/cpu/component/optimizer.h"
#include "atomiverse/cpu/component/path_coupling.h"
#include "atomiverse/cpu/component/plane_wave.h"
#include "atomiverse/cpu/component/potential.h"
#include "atomiverse/cpu/component/recorder.h"
#include "atomiverse/cpu/component/semiempirical.h"
#include "atomiverse/cpu/component/thermostat.h"
#include "atomiverse/cpu/frame/frame.h"

#include "cpu/component/component_test_helpers.h"

#ifdef ATV_HAS_MD
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/dynamics/fix_langevin.h"
#include "atomiverse/cpu/dynamics/md.h"

#include "cpu/driver/driver_test_helpers.h"
#endif
#ifdef ATV_HAS_HF
#include "atomiverse/cpu/scf/complex_ghf.h"
#include "atomiverse/cpu/scf/dhf.h"
#include "atomiverse/cpu/scf/krhf.h"
#include "atomiverse/cpu/scf/kuhf.h"
#include "atomiverse/cpu/scf/post_hf.h"
#include "atomiverse/cpu/scf/rhf.h"
#endif
#ifdef ATV_HAS_SEMIEMPIRICAL
#include "atomiverse/cpu/semiempirical/dftb0.h"
#include "atomiverse/cpu/semiempirical/dftb2.h"
#include "atomiverse/cpu/semiempirical/gfn1.h"
#include "atomiverse/cpu/semiempirical/ipea.h"
#endif
#ifdef ATV_HAS_PW
#include "atomiverse/cpu/planewave/norm_conserving_potential.h"
#include "atomiverse/cpu/planewave/pw_solver.h"
#ifdef ATV_HAS_GPW
#include "atomiverse/cpu/gpw/gpw_solver.h"
#endif
#endif

using namespace ATV;

namespace {

using atv_test::component::ProbeStub;
using PlainComponent = ProbeStub<cpu::Component>;
struct HfTag : cpu::HF {};

/// @brief Check the energy and force capability a parent driver reads.
void expect_provides(const char* name, const auto& node, bool energy,
                     bool force) {
    SCOPED_TRACE(name);
    EXPECT_EQ(node.provides_energy(), energy);
    EXPECT_EQ(node.provides_force(), force);
}

#ifdef ATV_HAS_MD
/// Observer that records destroy() into a counter it does not own.
class DestroyCounter : public cpu::Component {
  public:
    explicit DestroyCounter(int& destroys) : destroys_(destroys) {}
    std::string name() const override { return "destroy_counter"; }
    void launch(const cpu::LaunchContext&) override {}
    void destroy(const cpu::DestroyContext&) override { ++destroys_; }

  private:
    int& destroys_;
};
#endif

} // namespace

// ── Component ──────────────────────────────────────────────────────────────

TEST(Component, ProvidesEnergyAndForceMatchesTheClass) {
    expect_provides("Component", PlainComponent{}, false, false);
    expect_provides("Potential", ProbeStub<cpu::Potential>{}, true, true);
    expect_provides("Bias", ProbeStub<cpu::Bias>{}, true, true);
    expect_provides("PathCoupling", ProbeStub<cpu::PathCoupling>{}, true, true);
    expect_provides("Semiempirical", ProbeStub<cpu::Semiempirical>{}, true,
                    true);
    expect_provides("PlaneWave", ProbeStub<cpu::PlaneWave>{}, true, true);
    expect_provides("GPW", ProbeStub<cpu::GPW>{}, true, true);
    expect_provides("HF", HfTag{}, true, true);
#ifdef ATV_HAS_MD
    // A pure Langevin run needs no other force source.
    expect_provides("FixLangevin",
                    cpu::md::FixLangevin{300.0, 300.0, 100.0, 1.0, 1}, false,
                    true);
#endif
#ifdef ATV_HAS_SEMIEMPIRICAL
    using namespace cpu::semiempirical;
    expect_provides("DFTB0", DFTB0{}, true, true);
    expect_provides("DFTB2", DFTB2{DftbSkSet::MioSketch}, true, true);
    expect_provides("GFN1", GFN1{}, true, true);
    expect_provides("IPEA", IPEA{}, true, true);
#endif
#ifdef ATV_HAS_PW
    expect_provides("PW",
                    cpu::pw::PW{{std::make_shared<cpu::pw::GthPseudopotential>(
                                    molrs::Element::H, "GTH-PBE-q1")},
                                30.0,
                                4},
                    true, true);
#ifdef ATV_HAS_GPW
    expect_provides("GpwDft",
                    cpu::gpw::GpwDft{std::vector<cpu::gpw::Kind>{}, 300.0,
                                     cpu::xc::XCType::PADE},
                    true, true);
#endif
#endif
#ifdef ATV_HAS_HF
    using namespace cpu::scf;
    constexpr auto basis = BasisSet::STO3G;
    RHF rhf{basis};
    expect_provides("KRHF", KRHF{basis, {2, 1, 1}, 0, 1e-9, 40}, true, false);
    expect_provides("KUHF", KUHF{basis, {2, 1, 1}, 3, 1, 0, 1e-9, 40}, true,
                    false);
    expect_provides("DHF", DHF{basis, 0, 1e-10, 80}, true, false);
    expect_provides("ComplexGHF", ComplexGHF{basis, 0, 1e-10, 80, true}, true,
                    false);
    expect_provides("CASSCF", CASSCF<RHF>{rhf, 2, 4, 1e-6, 12}, true, false);
    expect_provides("CCSD", CCSD<RHF>{rhf, false, 1, 1e-8, 40}, true, true);
    expect_provides("CC2", CC2<RHF>{rhf, false, 1e-8, 40}, true, false);
#endif
}

/// An electronic solve cannot run on one domain of a decomposed frame.
TEST(Component, RequiresFullFrameMatchesTheClass) {
    EXPECT_FALSE(PlainComponent{}.requires_full_frame());
    EXPECT_FALSE(ProbeStub<cpu::Potential>{}.requires_full_frame());
    EXPECT_TRUE(ProbeStub<cpu::Semiempirical>{}.requires_full_frame());
    EXPECT_TRUE(ProbeStub<cpu::PlaneWave>{}.requires_full_frame());
    EXPECT_TRUE(ProbeStub<cpu::GPW>{}.requires_full_frame());
#ifdef ATV_HAS_HF
    using namespace cpu::scf;
    constexpr auto basis = BasisSet::STO3G;
    RHF rhf{basis};
    EXPECT_TRUE((KRHF{basis, {2, 1, 1}}.requires_full_frame()));
    EXPECT_TRUE((KUHF{basis, {2, 1, 1}, 3, 1}.requires_full_frame()));
    EXPECT_TRUE(DHF{basis}.requires_full_frame());
    EXPECT_TRUE(ComplexGHF{basis}.requires_full_frame());
    EXPECT_TRUE((CASSCF<RHF>{rhf, 2, 4}.requires_full_frame()));
    EXPECT_TRUE(CCSD<RHF>{rhf}.requires_full_frame());
    EXPECT_TRUE(CC2<RHF>{rhf}.requires_full_frame());
#endif
}

TEST(Component, ProfileCategoryMatchesTheBaseClass) {
    const auto category = []<class Base>() {
        return ProbeStub<Base>{}.profile_category();
    };
    using enum ProfileCategory;
    EXPECT_EQ(category.operator()<cpu::Component>(), other);
    EXPECT_EQ(category.operator()<cpu::Potential>(), pair);
    EXPECT_EQ(category.operator()<cpu::Semiempirical>(), electronic);
    EXPECT_EQ(category.operator()<cpu::PlaneWave>(), electronic);
    EXPECT_EQ(category.operator()<cpu::GPW>(), electronic);
    EXPECT_EQ(category.operator()<cpu::Recorder>(), output);
    EXPECT_EQ(category.operator()<cpu::Bias>(), modify);
    EXPECT_EQ(category.operator()<cpu::PathCoupling>(), modify);
    EXPECT_EQ(category.operator()<cpu::Integrator>(), modify);
    EXPECT_EQ(category.operator()<cpu::Thermostat>(), modify);
    EXPECT_EQ(category.operator()<cpu::Barostat>(), modify);
    EXPECT_EQ(category.operator()<cpu::Constraint>(), modify);
    EXPECT_EQ(category.operator()<cpu::Mover>(), modify);
    EXPECT_EQ(category.operator()<cpu::Observer>(), modify);
    EXPECT_EQ(category.operator()<cpu::Optimizer>(), modify);
}

TEST(Component, ProvidesHessianDefaultsFalse) {
    EXPECT_FALSE(PlainComponent{}.provides_hessian());
}

TEST(Component, UpdatesOwnedChargesDefaultsFalse) {
    EXPECT_FALSE(PlainComponent{}.updates_owned_charges());
}

TEST(Component, RequiresSystemStressDefaultsFalse) {
    EXPECT_FALSE(PlainComponent{}.requires_system_stress());
}

TEST(Component, ProvidesSystemStressDefaultsFalse) {
    EXPECT_FALSE(PlainComponent{}.provides_system_stress());
}

/// The neighbor contract is opt-in.
TEST(Component, AsNeighborConsumerDefaultsToNull) {
    PlainComponent c;
    EXPECT_EQ(c.as_neighbor_consumer(), nullptr);
}

TEST(Component, AsNeighborProviderDefaultsToNull) {
    PlainComponent c;
    EXPECT_EQ(c.as_neighbor_provider(), nullptr);
}

// ── LaunchContext ──────────────────────────────────────────────────────────

/// A force consumer never told otherwise keeps assembling forces.
TEST(LaunchContext, ConstructorRequestsForcesByDefault) {
    cpu::Frame frame(1);
    cpu::Context runtime_ctx;
    const cpu::LaunchContext lc{runtime_ctx, frame, /*stage=*/0, /*step=*/0};
    EXPECT_TRUE(lc.forces_requested);
}

// ── ComponentLifetime ──────────────────────────────────────────────────────

#ifdef ATV_HAS_MD
/// A copy gets a fresh alive flag: destroying a copy does not mark the
/// borrowed original dead, and the Runtime still destroys the original once.
TEST(ComponentLifetime, CopyConstructorGivesCopyItsOwnFlag) {
    int destroys = 0;
    atv_test::StubIntegrator integ;
    atv_test::StubProbeForce force;
    auto frame = atv_test::make_trivial_frame();
    DestroyCounter original(destroys);
    {
        ATV::cpu::md::MD md;
        auto copy = std::make_unique<DestroyCounter>(original);
        md.on(ATV::md::Phase::initial_integrate).add_ref(integ);
        md.on(ATV::md::Phase::force).add_ref(force);
        md.on(ATV::md::Phase::end_of_step).add_ref(original);
        md.build();
        md.run(frame, 1);
        copy.reset(); // destroying a copy must not mark the original dead
    }
    EXPECT_EQ(destroys, 1);
}
#endif
