/// @file tests/cpu/semiempirical/test_slater_koster_set.cpp
#include "atomiverse/core/internal/scope_exit.h"
#include "atomiverse/cpu/neighbor/frame_pairs.h"
#include "atomiverse/cpu/semiempirical/slater_koster_set.h"
#include "cpu/semiempirical/dftb2_predictor_probe.h"
#include "cpu/semiempirical/qm_molecule_helpers.h"
#include "support/data_path.h"

#include <array>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <string>
#include <string_view>
#include <unistd.h>

using namespace ATV;
using namespace ATV::cpu::semiempirical;

namespace
{
void check_hydrogen_grid(std::string_view row, bool supported)
{
    SCOPED_TRACE(std::string(row));
    const auto dir = std::filesystem::temp_directory_path() / ("atv_skf_" + std::to_string(::getpid()));
    ASSERT_TRUE(std::filesystem::create_directory(dir));
    const ATV::detail::ScopeExit cleanup([&] {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    });
    std::ofstream file(dir / "H-H.skf");
    file << "0.4, 12, 1\n0 0 -0.25 0 0 0 0.4 0 0 1\n20*0\n";
    for (int i = 0; i < 12; ++i)
        file << (i == 4 ? row : "20*0") << '\n';
    file << "Spline\n1 4.0\n2 1 0\n1 4 6*0\n";
    file.close();
    ASSERT_TRUE(file.good());
    if (supported)
    {
        EXPECT_NO_THROW((void)SlaterKosterSet(dir));
    }
    else
    {
        EXPECT_THROW((void)SlaterKosterSet(dir), std::invalid_argument);
    }
}
} // namespace

TEST(SlaterKosterSet, ConstructorRejectsMalformedGridNumbers)
{
    check_hydrogen_grid("9*0 -2.2d-1 9*0 +2.2D-1", true);
    check_hydrogen_grid("9*+0 1*-2.2E-1 9*0 +0.22,", true);
    check_hydrogen_grid("9*0 +-0.22 9*0 .22", false);
    check_hydrogen_grid("9*0 1*+-2.2D-1 9*0 .22", false);
    check_hydrogen_grid("9*0 --0.22 9*0 .22", false);
    check_hydrogen_grid("9*0 -0.22 9*0 ++.22", false);
    check_hydrogen_grid("9*0 -0.22,,9*0 .22", false);
}

TEST(SlaterKosterSet, ConstructorRejectsHydrogenPairChannelsOutsideSS)
{
    // H-H has only ss in both the Hamiltonian and the overlap block.
    check_hydrogen_grid("9*0 -0.2 9*0 0.2", true);
    for (int column = 0; column < 20; ++column)
    {
        SCOPED_TRACE(column);
        std::string row;
        for (int i = 0; i < 20; ++i)
            row += i == column ? "0.1 " : "0 ";
        check_hydrogen_grid(row, column == 9 || column == 19);
    }
}

TEST(SlaterKosterSet, ConstructorImportsBothBondDirectionsInOneSccStep)
{
    // DFTB+ 26.1 results.tag, Type2FileNames tests/data/skf/{a,b}, H(s) O(p),
    // neutral water O(0,0,0) H(.96,0,0) H(-.24,.93,0) Angstrom in Bohr,
    // 0 K, SCC 1e-10 e. mermin_energy [Ha], gross_atomic_charges [e],
    // forces [Ha/Bohr]. Seed the converged population to test one update.
    struct Pin
    {
        const char* directory;
        double energy;
        std::array<double, 3> charges;
        std::array<double, 6> xy;
    };
    constexpr Pin pins[] = {{"skf/a",
                             -3.67380645086776,
                             {-.434849089393235, .217461144662533, .217387944730704},
                             {-.0145317095428817, -.0187383638305731, .0146811137894678, .00363188454482376,
                              -.000149404246586059, .0151064792857494}},
                            {"skf/b",
                             -3.66988793115220,
                             {-.601546635507261, .300821048024577, .300725587482681},
                             {-.0124187310282386, -.0160128440918350, .0163961610835084, .000120060582825569,
                              -.00397743005526983, .0158927835090094}}};
    for (const auto& pin : pins)
    {
        SCOPED_TRACE(pin.directory);
        auto frame = atv_test::semiempirical::make_water();
        DFTB2 method{SlaterKosterSet(atv_test::data_path(pin.directory)), DftbBoundary::cluster};
        method.set_convergence(1e-10);
        method.set_predictor(0);
        method.set_max_iter(1);
        auto q = pin.charges;
        for (int oxygen : {0, 2})
        {
            if (oxygen == 2)
            {
                std::swap(q[0], q[2]);
                std::swap(frame.span(kAtom_atomic_number)[0], frame.span(kAtom_atomic_number)[2]);
                for (auto key : {kAtom_x, kAtom_y})
                    std::swap(frame.span(key)[0], frame.span(key)[2]);
            }
            internal::Dftb2PredictorProbe::seed(method, frame, q);
            method.calc_forces(frame);
            ASSERT_EQ(method.last_scc_iterations(), 1);
            EXPECT_NEAR(method.last_energy(), pin.energy * units::kHartreeInEv, 1e-5);
            for (int i = 0; i < 3; ++i)
            {
                const auto j = static_cast<std::size_t>(oxygen == 0 ? i : 2 - i);
                EXPECT_NEAR(method.last_charges()[i], q[i], 1e-5);
                EXPECT_NEAR(frame.span(kAtom_fx)[i], pin.xy[2 * j] * units::kHartreePerBohrInEvPerAngstrom, 1e-4);
                EXPECT_NEAR(frame.span(kAtom_fy)[i], pin.xy[2 * j + 1] * units::kHartreePerBohrInEvPerAngstrom, 1e-4);
                EXPECT_NEAR(frame.span(kAtom_fz)[i], 0., 1e-4);
            }
        }
    }
}

TEST(SlaterKosterSet, LaunchRequiresFullMolecularCoverage)
{
    auto frame = atv_test::semiempirical::make_h2(.74);
    DFTB2 method{SlaterKosterSet(atv_test::data_path("skf/a")), DftbBoundary::cluster};
    cpu::Context context;
    EXPECT_THROW(method.build({context, frame}), std::invalid_argument);
    cpu::FramePairs short_list(frame, .5, cpu::NeighborListMode::Full);
    EXPECT_THROW(method.launch({short_list.context().runtime, frame}), std::runtime_error);
    EXPECT_EQ(method.last_scc_iterations(), 0);
    cpu::FramePairs full_list(frame, 1., cpu::NeighborListMode::Full);
    method.launch({full_list.context().runtime, frame});
    EXPECT_EQ(method.last_scc_iterations(), 1);
}
