/// @file tests/cpu/planewave/internal/test_gth_radial.cpp
/// @brief Unit tests of `internal::sample_gth` (cpu/planewave/internal/
///        gth_radial.h) — analytic GTH evaluated onto UPF radial tables,
///        checked against the closed-form G-space expression `gth_vloc_gspace`.
///        `gth_local_r` is exercised through `GthPseudopotential::local_r` in
///        tests/cpu/planewave/test_norm_conserving_potential.cpp.
///
/// The two routes are genuinely independent: `sample_gth` builds V_loc(r)
/// on a log mesh and `nc_vloc_to_gspace` transforms it by radial quadrature,
/// while `gth_vloc_gspace` is Goedecker et al. (1996) Eq. 5 evaluated
/// directly. Agreement therefore tests the radial synthesis, the unit
/// conventions (v_loc in Ha, d_ij in Ha, beta = r p(r)) and the adequacy of
/// the mesh at once.
#include "atomiverse/cpu/gpw/gth_potential.h"
#include "atomiverse/cpu/planewave/internal/g_vector.h"
#include "atomiverse/cpu/planewave/internal/gth_radial.h"
#include "atomiverse/cpu/planewave/internal/pw_setup.h"

#include <algorithm>
#include <cmath>
#include <gtest/gtest.h>
#include <limits>
#include <stdexcept>

using namespace ATV;
using namespace ATV::cpu::pw::internal;

namespace {

/// Cubic cell of side `a` [Bohr].
cpu::Box cubic_bohr(double a) {
    cpu::Box b;
    Mat3 c;
    c(0, 0) = a;
    c(0, 1) = 0;
    c(0, 2) = 0;
    c(1, 0) = 0;
    c(1, 1) = a;
    c(1, 2) = 0;
    c(2, 0) = 0;
    c(2, 1) = 0;
    c(2, 2) = a;
    b.set_cell(c);
    return b;
}

/// Compare the quadrature route against the closed form for one potential.
void expect_vloc_matches_closed_form(molrs::Element el, const char* name,
                                     double tol_abs) {
    const cpu::gpw::GthPotential pot(el, name);
    const NcPotentialData upf = sample_gth(pot);

    const double a = 12.0; // Bohr
    const auto box = cubic_bohr(a);
    const double omega = a * a * a;
    const auto gv = enumerate_g_vectors(box, /*ecut_ht=*/8.0, Vec3::zeros());

    const auto vg = nc_vloc_to_gspace(upf, gv, omega);
    ASSERT_EQ(static_cast<int>(vg.size()), gv.count());

    double worst = 0.0;
    for (int ig = 0; ig < gv.count(); ++ig) {
        const double g = std::sqrt(gv.g[ig].norm_squared());
        const double ref = gth_vloc_gspace(pot, g, omega);
        worst = std::max(worst, std::abs(vg[ig] - ref));
    }
    EXPECT_LT(worst, tol_abs)
        << name << ": radial-quadrature V_loc(G) departs from the closed form "
        << "by " << worst << " Hartree";
}

} // namespace

TEST(GthRadial, SampleGthLocalPotentialMatchesClosedFormGSpace) {
    // H GTH-PBE-q1 has no nonlocal channels: pure local test.
    expect_vloc_matches_closed_form(molrs::Element::H, "GTH-PBE-q1", 1e-4);
    expect_vloc_matches_closed_form(molrs::Element::Si, "GTH-PBE-q4", 1e-4);
    expect_vloc_matches_closed_form(molrs::Element::O, "GTH-PBE-q6", 1e-4);
}

TEST(GthRadial, SampleGthNormalizesProjectors) {
    // p_i^l is normalized as \int p^2 r^2 dr = 1; beta holds r p(r), so the
    // same integral is \int beta^2 dr. Independent of the local part.
    const cpu::gpw::GthPotential pot(molrs::Element::Si, "GTH-PBE-q4");
    const NcPotentialData upf = sample_gth(pot);
    ASSERT_GT(upf.n_proj(), 0);

    for (const auto& kb : upf.kb) {
        std::vector<AccReal> density(upf.r.size());
        for (std::size_t ir = 0; ir < upf.r.size(); ++ir)
            density[ir] = kb.beta[ir] * kb.beta[ir];
        const double norm = upf.integrate_radial(density);
        EXPECT_NEAR(norm, 1.0, 1e-4)
            << "GTH projector l=" << kb.l << " is not unit-normalized";
    }
}

TEST(GthRadial, SampleGthCarriesChemicalIdentityAndValence) {
    const cpu::gpw::GthPotential pot(molrs::Element::O, "GTH-PBE-q6");
    const NcPotentialData upf = sample_gth(pot);
    EXPECT_EQ(upf.z_val, 6);
    EXPECT_EQ(upf.atomic_number, 8);
    EXPECT_TRUE(upf.rho_atom.empty()); // GTH supplies no atomic density
}

TEST(GthRadial, SampleGthRejectsMalformedAnalyticData) {
    const cpu::gpw::GthPotential original(molrs::Element::Si, "GTH-PBE-q4");
    auto malformed = original;
    malformed.channels[0].h.pop_back();
    EXPECT_THROW(sample_gth(malformed), std::invalid_argument);
    malformed = original;
    malformed.rloc = std::numeric_limits<double>::infinity();
    EXPECT_THROW(sample_gth(malformed), std::invalid_argument);
    malformed = original;
    malformed.channels[0].nproj = -1;
    EXPECT_THROW(sample_gth(malformed), std::invalid_argument);
    malformed = original;
    malformed.cloc[0] = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(sample_gth(malformed), std::invalid_argument);
    malformed = original;
    malformed.channels[0].l = 3;
    EXPECT_THROW(sample_gth(malformed), std::invalid_argument);
}
