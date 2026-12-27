#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/semiempirical/dftb0.h"
#include "atomiverse/cuda/semiempirical/dftb0.cuh"
#include "cpu/semiempirical/qm_molecule_helpers.h"

using namespace ATV;
using ATV::cuda::semiempirical::DFTB0;
namespace qm = atv_test::semiempirical;

TEST(DFTB0, ForcesMatchCpuForDirectedSpAndPp) {
    auto compare = [](cpu::Frame& f) {
        // The single-precision Frame has no coordinate correction. Round once
        // before either solve so both methods see the same bond lengths.
        if constexpr (sizeof(ATV::cuda::mixed_t) == sizeof(float))
            for (auto key : {kAtom_x, kAtom_y, kAtom_z})
                for (int i = 0; i < f.nlocal(); ++i)
                    f.span(key)[i] = static_cast<float>(f.span(key)[i]);
        auto ref = f;
        cpu::semiempirical::DFTB0{}.forces(ref);
        DFTB0 method;
        method.forces(f);
        constexpr double tol = sizeof(ATV::cuda::force_t) == 8 ? 1e-9 : 1e-4;
        EXPECT_NEAR(f.meta.get(kEnergy), ref.meta.get(kEnergy),
                    tol * std::abs(ref.meta.get(kEnergy)));
        EXPECT_EQ(f.meta.get(kEnergyElectronic), method.last_energy());
        for (int i = 0; i < f.nlocal(); i++) {
            auto check = [&](auto key, const char* component) {
                double want = ref.span(key)[i];
                const double got = f.span(key)[i];
                const double bound =
                    tol * (std::abs(want) < 1e-10 ? 1 : std::abs(want));
                EXPECT_TRUE(std::isfinite(want) && std::isfinite(got)
                            && std::abs(got - want) <= bound)
                    << "atoms=" << f.nlocal() << " atom=" << i
                    << " component=" << component << " reference=" << want
                    << " actual=" << got << " error=" << std::abs(got - want)
                    << " bound=" << bound;
            };
            check(kAtom_charge, "charge");
            check(kAtom_fx, "fx");
            check(kAtom_fy, "fy");
            check(kAtom_fz, "fz");
        }
    };
    // 36 and 42 orbitals exercise an absent and a partial four-column panel.
    for (int count : {1, 6, 7}) {
        auto water = qm::make_water();
        cpu::Frame f(count * 3);
        f.box = cpu::Box::cubic(30);
        for (int i = 0; i < 3 * count; i++) {
            f.span(kAtom_atomic_number)[i] =
                water.span(kAtom_atomic_number)[i % 3];
            f.span(kAtom_mass)[i] = water.span(kAtom_mass)[i % 3];
            f.span(kAtom_tag)[i] = i + 1;
            f.span(kAtom_x)[i] = water.span(kAtom_x)[i % 3];
            f.span(kAtom_y)[i] = water.span(kAtom_y)[i % 3];
            f.span(kAtom_z)[i] = 3.1 * (i / 3);
        }
        compare(f);
    }

    // One urea from the CHNO comparison. Rounding the N-H distance
    // differently by one ulp changes the small residual y force on H6.
    constexpr double scale = units::kBohrInAngstrom / 0.529177249;
    constexpr int z[] = {6, 8, 7, 7, 1, 1, 1, 1};
    constexpr double xyz[][3] = {{17, 17, 5},
                                 {17, 18.23, 5.01},
                                 {16.072, 16.32, 4.324},
                                 {17.928, 16.32, 5.726},
                                 {15.376, 16.83, 3.822},
                                 {16.072, 15.31, 4.354},
                                 {18.624, 16.83, 6.278},
                                 {17.928, 15.31, 5.766}};
    cpu::Frame urea(8);
    urea.box = cpu::Box::cubic(80);
    for (int i = 0; i < urea.nlocal(); ++i) {
        urea.span(kAtom_atomic_number)[i] = z[i];
        urea.span(kAtom_mass)[i] = 1;
        urea.span(kAtom_tag)[i] = i + 1;
        urea.span(kAtom_x)[i] = scale * xyz[i][0];
        urea.span(kAtom_y)[i] = scale * xyz[i][1];
        urea.span(kAtom_z)[i] = scale * xyz[i][2];
    }
    compare(urea);
}

TEST(DFTB0, RunPreservesForcesAndMatchesCpu) {
    auto f = qm::make_water();
    f.span(kAtom_fx)[0] = 17;
    cpu::semiempirical::DFTB0 ref;
    ref.run(std::as_const(f));
    DFTB0 method;
    method.run(f);
    EXPECT_NEAR(method.last_energy(), ref.last_energy(),
                sizeof(ATV::cuda::force_t) == 8 ? 1e-9 : 1e-4);
    EXPECT_EQ(f.span(kAtom_fx)[0], 17);
    ASSERT_EQ(method.last_charges().size(), 3);
}

TEST(DFTB0, RunRejectsInvalidGeometryAndBasis) {
    auto f = qm::make_water();
    DFTB0 method;
    f.span(kAtom_x)[1] = 0;
    EXPECT_THROW(method.run(f), std::invalid_argument);
    f.span(kAtom_atomic_number)[0] = 9;
    EXPECT_THROW(method.run(f), std::runtime_error);
    f.span(kAtom_atomic_number)[0] = 7;
    EXPECT_THROW(method.run(f), std::invalid_argument);
}

TEST(DFTB0, ForcesRejectSingularOverlapWithoutPublishing) {
    // Above 32 AOs the cyclic solver ranks eigenvalues on device. The first
    // two H sites have unit mio overlap despite their nonzero separation.
    cpu::Frame f(34);
    f.box = cpu::Box::cubic(80);
    for (int i = 0; i < f.nlocal(); ++i) {
        f.span(kAtom_atomic_number)[i] = 1;
        f.span(kAtom_mass)[i] = 1.008;
        f.span(kAtom_tag)[i] = i + 1;
        f.span(kAtom_x)[i] = i == 1 ? 0.001 : double(i);
        f.span(kAtom_y)[i] = f.span(kAtom_z)[i] = 0;
    }
    f.meta.get(kEnergy) = 42;
    f.span(kAtom_charge)[0] = 3;
    f.span(kAtom_fx)[1] = 7;
    DFTB0 method;
    EXPECT_THROW(method.forces(f), std::runtime_error);
    EXPECT_EQ(f.meta.get(kEnergy), 42);
    EXPECT_EQ(f.span(kAtom_charge)[0], 3);
    EXPECT_EQ(f.span(kAtom_fx)[1], 7);
    EXPECT_TRUE(method.last_charges().empty());
    EXPECT_TRUE(std::isnan(method.last_energy()));
    f.span(kAtom_x)[1] = 1;
    method.forces(f);
    EXPECT_TRUE(std::isfinite(method.last_energy()));
    EXPECT_EQ(method.last_charges().size(), 34);
}
