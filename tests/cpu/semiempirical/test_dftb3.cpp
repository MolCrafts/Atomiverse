/// @file tests/cpu/semiempirical/test_dftb3.cpp
/// @brief Unit tests of `cpu::semiempirical::DFTB3` (cpu/semiempirical/dftb3.h):
///        the force capability switch and the refusals and warning of
///        `launch()` for the SK set and the Hubbard derivatives U^d.
///        Table pins: basis_data/test_dftb_3ob_hubbard_derivs.cpp.

#include <cmath>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>

#include <gtest/gtest.h>

#include "atomiverse/core/log.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/semiempirical/basis_data/dftb_3ob_hubbard_derivs.h"
#include "atomiverse/cpu/semiempirical/dftb3.h"

#include "cpu/semiempirical/qm_molecule_helpers.h"

using namespace ATV;
using namespace ATV::cpu::semiempirical;

namespace qm = atv_test::semiempirical;

namespace {

int count_substr(const std::string& hay, const std::string& needle) {
    int n = 0;
    for (std::size_t p = 0; (p = hay.find(needle, p)) != std::string::npos;
         p += needle.size())
        ++n;
    return n;
}

} // namespace

TEST(DFTB3, BuildRejectsOddMolecularOccupation) {
    auto frame = qm::make_h2();
    frame.span(kAtom_atomic_number)[0] = 8;
    cpu::Context ctx;
    DFTB3 method{DftbSkSet::ThreeOb};
    method.hubbard_du_ha = basis_data::k3obHubbardDerivsHa;
    qm::expect_throw_has<std::invalid_argument>(
        [&] { method.build({ctx, frame}); }, {"even electron count"});
}

TEST(DFTB3, ProvidesForceFollowsWithForces) {
    DFTB3 three{DftbSkSet::Unset};
    EXPECT_TRUE(three.provides_force());
    three.with_forces = false;
    EXPECT_FALSE(three.provides_force());
}

// ── launch(): Hubbard derivatives ──────────────────────────────────────

TEST(DFTB3, LaunchRejectsUnsetHubbardDerivatives) {
    auto f = qm::make_water();
    cpu::Context ctx;
    DFTB3 d3{DftbSkSet::MioSketch};
    d3.with_forces = false;
    d3.build({ctx, f});
    qm::expect_throw_has<std::invalid_argument>(
        [&] { d3.launch({ctx, f, 0, 0}); },
        {"hubbard_du_ha",
         "d3.hubbard_du_ha = basis_data::k3obHubbardDerivsHa;"});
}

TEST(DFTB3, LaunchRejectsHubbardDerivativesMissingElement) {
    auto f = qm::make_fluorine_atom();
    cpu::Context ctx;
    DFTB3 d3{DftbSkSet::MioSketch};
    d3.hubbard_du_ha = basis_data::k3obHubbardDerivsHa;
    d3.with_forces = false;
    d3.build({ctx, f});
    qm::expect_throw_has<std::invalid_argument>(
        [&] { d3.launch({ctx, f, 0, 0}); }, {"hubbard_du_ha"});
}

// ── launch(): SK selector (Unset / ThreeOb / MioSketch-warn) ───────────

TEST(DFTB3, LaunchRejectsUnsetSkSet) {
    auto f = qm::make_h2();
    cpu::Context ctx;
    DFTB3 d3{DftbSkSet::Unset};
    EXPECT_EQ(d3.sk_set, DftbSkSet::Unset);
    d3.hubbard_du_ha = basis_data::k3obHubbardDerivsHa;
    d3.with_forces = false;
    d3.build({ctx, f});
    qm::expect_throw_has<std::invalid_argument>(
        [&] { d3.launch({ctx, f, 0, 0}); },
        {"sk_set", "DFTB3{cpu::semiempirical::DftbSkSet::MioSketch}"});
}

TEST(DFTB3, LaunchChecksSkSetBeforeHubbardDerivatives) {
    auto f = qm::make_h2();
    cpu::Context ctx;
    DFTB3 d3{DftbSkSet::Unset};
    EXPECT_EQ(d3.sk_set, DftbSkSet::Unset);
    d3.with_forces = false;
    d3.build({ctx, f});
    qm::expect_throw_has<std::invalid_argument>(
        [&] { d3.launch({ctx, f, 0, 0}); },
        {"sk_set", "DFTB3{cpu::semiempirical::DftbSkSet::MioSketch}"});
}

TEST(DFTB3, RunRejectsNonfiniteThreeObDerivative) {
    auto f = qm::make_h2();
    DFTB3 d3{DftbSkSet::ThreeOb};
    d3.hubbard_du_ha = basis_data::k3obHubbardDerivsHa;
    d3.hubbard_du_ha[1] = std::numeric_limits<double>::infinity();
    qm::expect_throw_has<std::invalid_argument>([&] { d3.run(f); },
                                                {"hubbard_du_ha"});
}

TEST(DFTB3, LaunchWarnsOnceForMioSketchAndReturnsEnergy) {
    auto f = qm::make_h2();
    cpu::Context ctx;
    DFTB3 d3{DftbSkSet::MioSketch};
    d3.hubbard_du_ha = basis_data::k3obHubbardDerivsHa;
    d3.with_forces = false;

    const std::string path = "atv_test_dftb3_sk_set.log";
    std::remove(path.c_str());
    LogConfig lc;
    lc.console = false;
    lc.logfile = path;
    log_init(lc);

    d3.build({ctx, f});
    d3.launch({ctx, f, 0, 0});
    const double e1 = d3.last_energy();
    EXPECT_TRUE(std::isfinite(e1));
    d3.launch({ctx, f, 0, 0});
    EXPECT_TRUE(std::isfinite(d3.last_energy()));
    logger().flush();

    std::ifstream in(path);
    ASSERT_TRUE(in.good());
    const std::string content((std::istreambuf_iterator<char>(in)),
                              std::istreambuf_iterator<char>());
    EXPECT_EQ(count_substr(content, "supersedes the MIO parameter set"), 1);
    std::remove(path.c_str());
}
