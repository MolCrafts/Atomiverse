/// @file tests/cpu/planewave/internal/test_frozen_operator_virial.cpp
/// @brief Unit tests of the frozen-operator strain derivatives of
///        cpu/planewave/internal/frozen_operator_virial.h
///        (`kinetic_frozen_virial`, `hartree_frozen_virial`,
///        `local_potential_frozen_virial`, `nonlocal_frozen_virial`) against
///        independent primal energies under affine strain and rotation.
#include "atomiverse/cpu/planewave/internal/frozen_operator_virial.h"
#include "atomiverse/cpu/planewave/internal/poisson.h"
#include "atomiverse/cpu/planewave/internal/pw_setup.h"

#include "cpu/planewave/internal/frozen_virial_helpers.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <gtest/gtest.h>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

using namespace ATV;
using namespace ATV::cpu::pw::internal;
namespace {
namespace pwt = atv_test::planewave;
using C = std::complex<AccReal>;
constexpr AccReal pi = 3.14159265358979323846;
void close(AccReal actual, AccReal expected, const char* why) {
    EXPECT_TRUE(std::isfinite(actual)) << why;
    EXPECT_NEAR(actual, expected, 1e-8 + 1e-7 * std::abs(expected)) << why;
}
/// Absolute slack [Ha] of a strain derivative of a radially tabulated term:
/// the analytic virial interpolates tabulated slopes, the finite difference
/// differentiates the interpolated values, and the two differ by the
/// four-point table error on dq = 0.01 Bohr^-1 (radial_table.h).
constexpr AccReal kRadialSlopeSlackHa = 1e-7;
NcPotentialData data() {
    NcPotentialData d;
    d.atomic_number = 1;
    d.z_val = 1;
    d.l_max = 3;
    const int n = 2001;
    const double dr = .004, s = .4;
    d.r.resize(n);
    d.rab.assign(n, dr);
    d.v_loc.resize(n);
    for (int i = 0; i < n; ++i) {
        const double r = i * dr;
        d.r[i] = r;
        d.v_loc[i] = i ? -std::erf(r / (std::sqrt(2.) * s)) / r
                       : -std::sqrt(2. / pi) / s;
    }
    for (int ell = 0; ell <= 3; ++ell)
        for (double alpha : {.7, 1.1}) {
            NcPotentialData::KBProjector p;
            p.l = ell;
            p.radial_points = n;
            p.beta.resize(n);
            for (int i = 0; i < n; ++i)
                p.beta[i] = std::pow(d.r[i], ell + 1)
                            * std::exp(-alpha * d.r[i] * d.r[i]);
            d.kb.push_back(p);
        }
    d.d_ij.assign(64, 0);
    for (int ell = 0; ell <= 3; ++ell) {
        const int p = 2 * ell;
        d.d_ij[8 * p + p] = .7;
        d.d_ij[8 * (p + 1) + p + 1] = -.4;
        d.d_ij[8 * p + p + 1] = d.d_ij[8 * (p + 1) + p] = -.21;
    }
    d.validate();
    return d;
}
GVectorList modes() {
    GVectorList g;
    g.g = {{0, 0, 0},      {.3, -.2, .4},          {-.3, .2, -.4},
           {1.1, .4, -.7}, {-1.1, -.4, .7},        {-.7, .8, .2},
           {.7, -.8, -.2}, {1e-12, -2e-12, 3e-12}, {-1e-12, 2e-12, -3e-12}};
    g.nx = g.ny = g.nz = 8;
    for (int i = 0; i < g.count(); ++i) {
        g.h.push_back(i);
        g.k.push_back(0);
        g.l.push_back(0);
        g.ekin.push_back(.5 * g.g[i].norm_squared());
    }
    return g;
}
std::vector<C> wave(const GVectorList& g) {
    std::vector<C> c(3 * g.count());
    for (int b = 0; b < 3; ++b) {
        double norm = 0;
        for (int i = 0; i < g.count(); ++i) {
            c[b * g.count() + i] = {std::sin(.37 * (i + 1) * (b + 1)),
                                    std::cos(.29 * (i + 2) * (b + 2))};
            norm += std::norm(c[b * g.count() + i]);
        }
        for (int i = 0; i < g.count(); ++i)
            c[b * g.count() + i] /= std::sqrt(norm);
    }
    return c;
}
std::vector<C> density() {
    return {{.019, 0},      {.001, .002},    {.001, -.002},
            {-.002, .0007}, {-.002, -.0007}, {.0005, -.001},
            {.0005, .001},  {7e-28, 1e-28},  {7e-28, -1e-28}};
}
Mat3 identity() {
    Mat3 f;
    for (int a = 0; a < 3; ++a)
        f(a, a) = 1;
    return f;
}
GVectorList transform(const GVectorList& g, const Mat3& f) {
    auto out = g;
    const auto reciprocal = f.inverse().transpose();
    for (auto& q : out.g)
        q = reciprocal * q;
    out.kvec = reciprocal * g.kvec;
    for (int i = 0; i < out.count(); ++i)
        out.ekin[i] = .5 * (out.g[i] + out.kvec).norm_squared();
    return out;
}
std::vector<Vec3> transform(std::span<const Vec3> r, const Mat3& f) {
    std::vector<Vec3> out;
    for (const auto& q : r)
        out.push_back(f * q);
    return out;
}
struct Model {
    NcPotentialData d = data();
    GVectorList g = modes();
    std::vector<C> c;
    std::vector<C> rho = density();
    const std::vector<Vec3> atoms = {{.2, .4, .7}, {1.1, -.3, .5}};
    const AccReal volume = 125;
    const std::array<AccReal, 3> occupations = {2., -.17, .43};
    Model(bool unequal, bool shifted) {
        if (unequal) {
            d.kb[1].radial_points = 578;
            d.kb[3].radial_points = 733;
            d.kb[5].radial_points = 888;
        }
        if (shifted)
            g.kvec = {.11, -.07, .03};
        c = wave(g);
    }
    FrozenBandView orbitals() const { return {c, occupations, .73}; }
};
// Term index: 0 kinetic, 1 Hartree, 2 local, 3 nonlocal.
constexpr int kOpKinetic = 0, kOpHartree = 1, kOpLocal = 2, kOpNonlocal = 3;
// Full and unequal projector prefixes, at Gamma and at nonzero k.
constexpr std::array<std::pair<bool, bool>, 4> kModels = {
    {{false, false}, {false, true}, {true, false}, {true, true}}};

/// Production virial of one term at the given metric and positions.
FrozenOperatorVirial term_virial(int term, const Model& model,
                                 const GVectorList& g,
                                 std::span<const Vec3> atoms) {
    switch (term) {
    case kOpKinetic:
        return kinetic_frozen_virial(g, model.orbitals());
    case kOpHartree:
        return hartree_frozen_virial(g, model.rho, model.volume);
    case kOpLocal:
        return local_potential_frozen_virial(model.d, g, atoms, model.rho,
                                             model.volume);
    default:
        return nonlocal_frozen_virial(model.d, g, atoms, model.orbitals(),
                                      model.volume);
    }
}

/// Independent primal energy of one term (frozen_virial_helpers.h).
double term_value(int term, const NcPotentialData& d, const GVectorList& g,
                  std::span<const Vec3> r, std::span<const C> rho,
                  FrozenBandView o, double volume) {
    switch (term) {
    case kOpKinetic:
        return pwt::value_t(g, o);
    case kOpHartree:
        return pwt::value_h(g, rho, volume);
    case kOpLocal:
        return pwt::value_local(d, g, r, rho, volume);
    default:
        return pwt::value_nl(d, g, r, o, volume);
    }
}

/// Energy matches the independent value transform and all nine W_ab match
/// central differences of that value under the affine strain F=1+h e_ab.
void expect_matches_affine_derivatives(int term) {
    for (const auto& [unequal, shifted] : kModels) {
        SCOPED_TRACE(::testing::Message()
                     << "unequal=" << unequal << " shifted=" << shifted);
        const Model model(unequal, shifted);
        const auto result = term_virial(term, model, model.g, model.atoms);
        const auto& g = model.g;
        const auto& d = model.d;
        const auto& r = model.atoms;
        const auto& rho = model.rho;
        const auto o = model.orbitals();
        const auto volume = model.volume;
        close(result.energy_ha, term_value(term, d, g, r, rho, o, volume),
              "independent production value transform");
        for (AccReal h : {1e-5, 3e-6})
            for (int a = 0; a < 3; ++a)
                for (int b = 0; b < 3; ++b) {
                    SCOPED_TRACE(::testing::Message()
                                 << "h=" << h << " a=" << a << " b=" << b);
                    std::array<AccReal, 2> e{};
                    for (int sign = 0; sign < 2; ++sign) {
                        auto f = identity();
                        f(a, b) += sign == 0 ? h : -h;
                        auto gs = transform(g, f);
                        auto rs = transform(r, f);
                        auto rh = rho;
                        for (auto& v : rh)
                            v /= f.det();
                        const auto vs = volume * f.det();
                        e[sign] = term_value(term, d, gs, rs, rh, o, vs);
                        for (int ig = 0; ig < g.count(); ++ig)
                            for (std::size_t site = 0; site < r.size(); ++site)
                                close((gs.g[ig] + gs.kvec).dot(rs[site]),
                                      (g.g[ig] + g.kvec).dot(r[site]),
                                      "affine phase cancellation");
                    }
                    const AccReal fd = -(e[0] - e[1]) / (2 * h);
                    const AccReal want = result.virial_ha[3 * a + b];
                    const bool radial = term == kOpLocal || term == kOpNonlocal;
                    EXPECT_NEAR(fd, want,
                                (radial ? kRadialSlopeSlackHa : 1e-8)
                                    + 1e-7 * std::abs(want))
                        << "frozen operator strain derivative";
                }
    }
}

/// A rigid rotation leaves the energy unchanged and rotates the unprojected
/// tensor, which is symmetric for these rotation-invariant terms.
void expect_rotation_covariant(int term) {
    for (const auto& [unequal, shifted] : kModels) {
        SCOPED_TRACE(::testing::Message()
                     << "unequal=" << unequal << " shifted=" << shifted);
        const Model model(unequal, shifted);
        const auto result = term_virial(term, model, model.g, model.atoms);
        auto rot = identity();
        const AccReal angle = .31;
        rot(0, 0) = rot(1, 1) = std::cos(angle);
        rot(0, 1) = -std::sin(angle);
        rot(1, 0) = std::sin(angle);
        const auto gr = transform(model.g, rot);
        const auto rr = transform(model.atoms, rot);
        const auto rotated = term_virial(term, model, gr, rr);
        close(rotated.energy_ha, result.energy_ha, "rotated energy");
        Mat3 tensor;
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) {
                tensor(a, b) = result.virial_ha[3 * a + b];
                close(result.virial_ha[3 * a + b], result.virial_ha[3 * b + a],
                      "unprojected antisymmetry");
            }
        const auto want = rot * tensor * rot.transpose();
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b)
                close(rotated.virial_ha[3 * a + b], want(a, b),
                      "rotated tensor");
    }
}
} // namespace

TEST(FrozenOperatorVirial, KineticFrozenVirialMatchesAffineStrainDerivative) {
    expect_matches_affine_derivatives(kOpKinetic);
}
TEST(FrozenOperatorVirial, HartreeFrozenVirialMatchesAffineStrainDerivative) {
    expect_matches_affine_derivatives(kOpHartree);
}
TEST(FrozenOperatorVirial,
     LocalPotentialFrozenVirialMatchesAffineStrainDerivative) {
    expect_matches_affine_derivatives(kOpLocal);
}
TEST(FrozenOperatorVirial, NonlocalFrozenVirialMatchesAffineStrainDerivative) {
    expect_matches_affine_derivatives(kOpNonlocal);
}

TEST(FrozenOperatorVirial, KineticFrozenVirialIsRotationCovariant) {
    expect_rotation_covariant(kOpKinetic);
}
TEST(FrozenOperatorVirial, HartreeFrozenVirialIsRotationCovariant) {
    expect_rotation_covariant(kOpHartree);
}
TEST(FrozenOperatorVirial, LocalPotentialFrozenVirialIsRotationCovariant) {
    expect_rotation_covariant(kOpLocal);
}
TEST(FrozenOperatorVirial, NonlocalFrozenVirialIsRotationCovariant) {
    expect_rotation_covariant(kOpNonlocal);
}

TEST(FrozenOperatorVirial, KineticFrozenVirialKeepsSignedOccupations) {
    for (const auto& [unequal, shifted] : kModels) {
        const Model model(unequal, shifted);
        const auto full = kinetic_frozen_virial(model.g, model.orbitals());
        auto clipped = model.occupations;
        for (auto& f : clipped)
            f = std::max(f, AccReal(0));
        const FrozenBandView positive{model.c, clipped, .73};
        EXPECT_GT(std::abs(kinetic_frozen_virial(model.g, positive).energy_ha
                           - full.energy_ha),
                  1e-4);
    }
}

TEST(FrozenOperatorVirial,
     NonlocalFrozenVirialKeepsCompleteCouplingAndSignedOccupations) {
    for (const auto& [unequal, shifted] : kModels) {
        const Model model(unequal, shifted);
        const auto full = nonlocal_frozen_virial(
            model.d, model.g, model.atoms, model.orbitals(), model.volume);
        auto dropped = model.d;
        for (int i = 0; i < 8; ++i)
            for (int j = 0; j < 8; ++j)
                if (i != j)
                    dropped.d_ij[8 * i + j] = 0;
        EXPECT_GT(
            std::abs(nonlocal_frozen_virial(dropped, model.g, model.atoms,
                                            model.orbitals(), model.volume)
                         .energy_ha
                     - full.energy_ha),
            1e-5);
        auto clipped = model.occupations;
        for (auto& f : clipped)
            f = std::max(f, AccReal(0));
        const FrozenBandView positive{model.c, clipped, .73};
        EXPECT_GT(std::abs(nonlocal_frozen_virial(model.d, model.g, model.atoms,
                                                  positive, model.volume)
                               .energy_ha
                           - full.energy_ha),
                  1e-5);
    }
}

TEST(FrozenOperatorVirial, NonlocalFrozenVirialBatchesSignedBandsAtNonzeroK) {
    const Model model(true, true);
    const auto view = model.orbitals();
    const auto count = model.g.g.size();
    const auto batch = nonlocal_frozen_virial(model.d, model.g, model.atoms,
                                              view, model.volume);
    FrozenOperatorVirial separate;
    for (std::size_t band = 0; band < view.occupations.size(); ++band) {
        const FrozenBandView single{
            view.coefficients.subspan(band * count, count),
            view.occupations.subspan(band, 1), view.k_weight};
        const auto term = nonlocal_frozen_virial(model.d, model.g, model.atoms,
                                                 single, model.volume);
        separate.energy_ha += term.energy_ha;
        for (int lane = 0; lane < 9; ++lane)
            separate.virial_ha[lane] += term.virial_ha[lane];
    }
    EXPECT_NEAR(batch.energy_ha, separate.energy_ha, 1e-12);
    for (int lane = 0; lane < 9; ++lane)
        EXPECT_NEAR(batch.virial_ha[lane], separate.virial_ha[lane], 1e-12);
}

TEST(FrozenOperatorVirial, NonlocalFrozenVirialIgnoresUnusedProjectorSuffix) {
    Model model(true, false);
    const auto before = term_virial(kOpNonlocal, model, model.g, model.atoms);
    for (auto& p : model.d.kb)
        for (std::size_t i = p.radial_points; i < p.beta.size(); ++i)
            p.beta[i] = 1e20;
    const auto after = term_virial(kOpNonlocal, model, model.g, model.atoms);
    EXPECT_DOUBLE_EQ(before.energy_ha, after.energy_ha);
    for (int ab = 0; ab < 9; ++ab)
        EXPECT_DOUBLE_EQ(before.virial_ha[ab], after.virial_ha[ab]);
}

namespace {
GVectorList uniform_mode_only() {
    GVectorList zero;
    zero.g = {{0, 0, 0}};
    zero.h = {0};
    zero.k = {0};
    zero.l = {0};
    zero.ekin = {0};
    return zero;
}
} // namespace

TEST(FrozenOperatorVirial, HartreeFrozenVirialOmitsUniformMode) {
    const Model model(false, false);
    const auto zero = uniform_mode_only();
    const std::array<C, 1> rho = {C{.019, 0}};
    const auto h = hartree_frozen_virial(zero, rho, model.volume);
    EXPECT_EQ(h.energy_ha, 0);
    for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b)
            EXPECT_EQ(h.virial_ha[3 * a + b], 0);
}

TEST(FrozenOperatorVirial,
     LocalPotentialFrozenVirialGivesOnlyVolumeTermForUniformMode) {
    const Model model(false, false);
    const auto zero = uniform_mode_only();
    const std::array<C, 1> rho = {C{.019, 0}};
    const auto local = local_potential_frozen_virial(model.d, zero, model.atoms,
                                                     rho, model.volume);
    EXPECT_GT(std::abs(local.energy_ha), 1e-4);
    for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b)
            EXPECT_DOUBLE_EQ(local.virial_ha[3 * a + b],
                             a == b ? local.energy_ha : 0);
}

TEST(FrozenOperatorVirial, KineticFrozenVirialRejectsMismatchedShape) {
    const Model model(false, false);
    const std::array<C, 1> wrong = {C{0, 0}};
    const FrozenBandView bad{wrong, model.occupations, .73};
    EXPECT_THROW(kinetic_frozen_virial(model.g, bad), std::invalid_argument);
}

TEST(FrozenOperatorVirial,
     HartreeFrozenVirialRejectsMismatchedShapeAndNonpositiveVolume) {
    const Model model(false, false);
    const std::array<C, 1> wrong = {C{0, 0}};
    EXPECT_THROW(hartree_frozen_virial(model.g, wrong, model.volume),
                 std::invalid_argument);
    for (AccReal volume : {0., -1.})
        EXPECT_THROW(hartree_frozen_virial(model.g, model.rho, volume),
                     std::invalid_argument);
}

TEST(FrozenOperatorVirial,
     LocalPotentialFrozenVirialRejectsMismatchedShapeAndNonpositiveVolume) {
    const Model model(false, false);
    const std::array<C, 1> wrong = {C{0, 0}};
    EXPECT_THROW(local_potential_frozen_virial(model.d, model.g, model.atoms,
                                               wrong, model.volume),
                 std::invalid_argument);
    for (AccReal volume : {0., -1.})
        EXPECT_THROW(local_potential_frozen_virial(
                         model.d, model.g, model.atoms, model.rho, volume),
                     std::invalid_argument);
}

TEST(FrozenOperatorVirial,
     NonlocalFrozenVirialRejectsMismatchedShapeAndNonpositiveVolume) {
    const Model model(false, false);
    const std::array<C, 1> wrong = {C{0, 0}};
    const FrozenBandView bad{wrong, model.occupations, .73};
    EXPECT_THROW(nonlocal_frozen_virial(model.d, model.g, model.atoms, bad,
                                        model.volume),
                 std::invalid_argument);
    for (AccReal volume : {0., -1.})
        EXPECT_THROW(nonlocal_frozen_virial(model.d, model.g, model.atoms,
                                            model.orbitals(), volume),
                     std::invalid_argument);
}
