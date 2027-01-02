/// @file tests/cuda/semiempirical/test_nddo_method.cu
/// @brief `cuda::semiempirical::NddoMethod`: the shared constructor guards.
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/units/frame.h"
#include "atomiverse/cuda/frame/types.cuh"
#include "atomiverse/cuda/semiempirical/mndo.cuh"
#include "atomiverse/cuda/semiempirical/pm3.cuh"
#include "atomiverse/cuda/semiempirical/rm1.cuh"
#include "cpu/semiempirical/qm_molecule_helpers.h"
#include <cmath>
#include <gtest/gtest.h>
#include <stdexcept>
#include <type_traits>

namespace
{
using namespace ATV::cuda::semiempirical;

template <class Method>
void expect_closed_shell_only()
{
    EXPECT_NO_THROW(Method());
    EXPECT_THROW(Method(1), std::invalid_argument);
    EXPECT_THROW(Method(0, 2), std::invalid_argument);
}

TEST(NddoMethod, ConstructorRejectsChargeAndOpenShell)
{
    expect_closed_shell_only<RM1>();
    expect_closed_shell_only<MNDO>();
    expect_closed_shell_only<PM3>();
}

TEST(NddoMethod, BuildOnRequiresRegisteredMolecularNeighbors)
{
    auto water = atv_test::semiempirical::make_water();
    water.box = {};
    ATV::cuda::Backend backend;
    backend.init();
    backend.materialize(water);
    PM3 method;
    EXPECT_THROW(method.build_on(backend.context(), backend.frame()), std::invalid_argument);
    method.destroy_on(backend.context(), backend.frame());
    backend.shutdown();
}

TEST(NddoMethod, LastResultsAreEmptyBeforeASolve)
{
    const PM3 method;
    EXPECT_TRUE(std::isnan(method.last_energy()));
    EXPECT_TRUE(std::isnan(method.last_heat_of_formation()));
    EXPECT_TRUE(method.last_charges().empty());
    EXPECT_EQ(method.last_scc_iterations(), 0);
}

TEST(NddoMethod, LastEnergyUsesFrameUnitsOrCalcEnergyRefusesReducedStorage)
{
    auto metal = atv_test::semiempirical::make_water();
    metal.box = {}; // the CUDA methods take isolated molecules only
    ATV::units::annotate(metal, "metal");
    auto real = ATV::units::convert(metal, "real");
    PM3 method;
    if constexpr (ATV::cuda::kPrecisionMode != ATV::cuda::PrecisionMode::Double ||
                  !std::is_same_v<ATV::StorageReal, double>)
    {
        EXPECT_THROW(method.calc_energy(metal), std::invalid_argument);
        return;
    }
    method.calc_energy(metal);
    const double ev = method.last_energy();
    EXPECT_DOUBLE_EQ(ev, metal.meta.get(ATV::kEnergy));
    method.calc_energy(real);
    EXPECT_NEAR(method.last_energy(), real.meta.get(ATV::kEnergy), 1e-12 * std::abs(method.last_energy()));
    EXPECT_GT(std::abs(method.last_energy() / ev), 20);
    ASSERT_EQ(method.last_charges().size(), 3u);
    EXPECT_GT(method.last_scc_iterations(), 0);
    EXPECT_LE(method.last_scc_residual(), method.density_tol());
}
} // namespace
