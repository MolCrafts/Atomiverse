#include "atomiverse/cpu/semiempirical/dftb0.h"
#include "atomiverse/cuda/semiempirical/dftb0.cuh"
#include "cpu/semiempirical/qm_molecule_helpers.h"

using namespace ATV;
using ATV::cuda::semiempirical::DFTB0;
namespace qm = atv_test::semiempirical;

TEST(DFTB0, ForcesMatchCpuForDirectedSpAndPp) {
    for (int count : {1, 6}) {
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
        for (int i = 0; i < 3 * count; i++) {
            auto check = [&](auto key) {
                double want = ref.span(key)[i];
                EXPECT_NEAR(f.span(key)[i], want,
                            tol * (std::abs(want) < 1e-10 ? 1 : std::abs(want)))
                    << i;
            };
            check(kAtom_charge);
            check(kAtom_fx);
            check(kAtom_fy);
            check(kAtom_fz);
        }
    }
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
