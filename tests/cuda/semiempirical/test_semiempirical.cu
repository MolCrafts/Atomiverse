/// @file tests/cuda/semiempirical/test_semiempirical.cu
/// @brief Unit tests of the standalone entries and last results of
///        `cuda::Semiempirical` (src/cuda/semiempirical/semiempirical.cu).
#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/units/frame.h"
#include "atomiverse/cuda/semiempirical/dftb0.cuh"
#include "atomiverse/cuda/semiempirical/gfn0.cuh"
#include "atomiverse/cuda/semiempirical/gfn1.cuh"
#include "cpu/semiempirical/qm_molecule_helpers.h"

namespace qm = atv_test::semiempirical;
using namespace ATV;
using namespace ATV::cuda::semiempirical;

namespace {
/// Each method shares the base class, not the retrieval of its results.
template <class Check>
void for_each_method(Check check) {
    {
        SCOPED_TRACE("DFTB0");
        check(DFTB0{});
    }
    {
        SCOPED_TRACE("GFN0");
        check(GFN0{});
    }
    SCOPED_TRACE("GFN1");
    check(GFN1{});
}

TEST(Semiempirical, RunKeepsForcesAndOverwritesEnergyAndCharges) {
    for_each_method([](auto method) {
        auto frame = qm::make_water();
        for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz, kAtom_charge})
            for (int i = 0; i < 3; ++i)
                frame.span(key)[i] = 7;
        frame.meta.get(kEnergy) = frame.meta.get(kEnergyElectronic) = 42;
        method.calc_energy(frame);
        EXPECT_DOUBLE_EQ(frame.meta.get(kEnergy), method.last_energy());
        EXPECT_DOUBLE_EQ(frame.meta.get(kEnergyElectronic),
                         method.last_energy());
        ASSERT_EQ(method.last_charges().size(), 3u);
        for (int i = 0; i < 3; ++i) {
            EXPECT_EQ(frame.span(kAtom_charge)[i],
                      static_cast<StorageReal>(method.last_charges()[i]));
            for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
                EXPECT_EQ(frame.span(key)[i], 7);
        }
    });
}

TEST(Semiempirical, ForcesConvertToFrameUnits) {
    for_each_method([](auto method) {
        auto metal = qm::make_water();
        units::annotate(metal, "metal");
        auto real = units::convert(metal, "real");
        method.calc_forces(metal);
        const double ev = method.last_energy();
        method.calc_forces(real);
        EXPECT_DOUBLE_EQ(real.meta.get(kEnergy), method.last_energy());
        const double scale = units::convert(
            1., units::PhysicalUnits::from_style("metal").energy(),
            units::PhysicalUnits::from_style("real").energy());
        EXPECT_NEAR(method.last_energy(), ev * scale,
                    1e-9 * std::abs(ev * scale));
        EXPECT_GT(std::abs(metal.span(kAtom_fx)[1]), 1e-3);
        for (int i = 0; i < 3; ++i)
            EXPECT_NEAR(real.span(kAtom_fx)[i], metal.span(kAtom_fx)[i] * scale,
                        1e-6 * scale);
    });
}

TEST(Semiempirical, FailedRunClearsResultsAndKeepsTheFrame) {
    for_each_method([](auto method) {
        auto frame = qm::make_water();
        EXPECT_TRUE(std::isnan(method.last_energy()));
        EXPECT_TRUE(method.last_charges().empty());
        method.calc_energy(frame);
        EXPECT_TRUE(std::isfinite(method.last_energy()));
        auto fluorine = qm::make_fluorine_atom();
        fluorine.meta.get(kEnergy) = 42;
        EXPECT_ANY_THROW(method.calc_energy(fluorine));
        EXPECT_TRUE(std::isnan(method.last_energy()));
        EXPECT_TRUE(method.last_charges().empty());
        EXPECT_EQ(fluorine.meta.get(kEnergy), 42);
    });
}
} // namespace
