/// @file tests/cpu/gpw/test_gpw.cpp
/// @brief Unit tests of `cpu::gpw::GpwDft` (cpu/gpw/gpw.h): constructor
///        defaults, the admission guards of `build()`, `calc_energy()`, `calc_stress()`
///        and `build_on()`, and the identity of the Γ-real and k={Γ} paths.
///
/// Γ / k identity: at k = Γ the Bloch problem reduces exactly to the real Γ
/// problem, so at the SAME input density both paths must produce the same S,
/// the same H_KS = ∂E/∂P, and the same energy terms — to numerical precision,
/// not to a physics tolerance. A fixed-density evaluation (max_iter == 0)
/// probes the operators in one KS build with no SCF anywhere.
///
/// The comparison also guards the pruned-CSR image coalescing: duplicate
/// per-image (point, function) entries break the KS-integrate triangle's
/// diagonal (cross-image χ_u^{T1}·χ_u^{T2} counted once, not twice) and shift
/// the Γ H_KS by ~5e-7 from the k={Γ} one.

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <gtest/gtest.h>

#include "atomiverse/cpu/driver/driver.h"
#include "atomiverse/cpu/driver/runtime.h"
#include "atomiverse/cpu/gpw/gaussian_basis.h"
#include "atomiverse/cpu/gpw/gpw.h"
#include "atomiverse/cpu/gpw/gth_potential.h"
#include "atomiverse/cpu/gpw/internal/gpw_forces.h"
#include "atomiverse/cpu/linalg/density.h"
#include "support/log_capture.h"

using namespace ATV::cpu::gpw;
using ATV::cpu::gpw::internal::GpwAtom;
using ATV::cpu::gpw::internal::GpwDftAccess;
using ATV::cpu::linalg::CplxMatrix;
using ATV::cpu::linalg::RealMatrix;

namespace
{

TEST(GpwDft, CalcEnergyRejectsFrozenProjectionBeforeBuild)
{
    GpwDft method{{}, 80., ATV::cpu::xc::XCType::PBE, {}, GpwDft::DensityTreatment::GAPW};
    method.set_gapw_augmentation({{1, {{0, 0.5}}, 0, 1, 4, 0}});
    const ATV::cpu::Frame frame(1);
    EXPECT_THROW(method.calc_energy(frame), std::logic_error);
}

TEST(GpwResult, FixedRksColumnsUsesAORowsAfterRankReduction)
{
    GpwResult result;
    result.eps_k = {{-1, 0}};
    result.C_k.emplace_back(CplxMatrix::from_shape({3, 2}));
    result.C_occ_k.resize(1);
    result.C_occ_k.front().resize(3);
    EXPECT_EQ(result.fixed_rks_columns(), std::vector<std::size_t>{1});
    result.C_occ_k.front().resize(4);
    EXPECT_THROW((void)result.fixed_rks_columns(), std::logic_error);
    result.C_occ_k.front().resize(9);
    EXPECT_THROW((void)result.fixed_rks_columns(), std::logic_error);
    result.f_k = {{1.5, 0.5}};
    EXPECT_TRUE(result.fixed_rks_columns().empty());
}

// ── Frames for the admission guards ───────────────────────────────────────

ATV::cpu::Frame stress_guard_frame()
{
    using namespace ATV;
    cpu::Frame frame(2);
    frame.box = cpu::Box::cubic(8);
    frame.meta.get(kEnergy) = 17.5;
    frame.meta.get(kStress) = {1, 2, 3, 4, 5, 6};
    for (int i = 0; i < 2; ++i)
    {
        frame.span(kAtom_atomic_number)[i] = 1;
        frame.span(kAtom_x)[i] = 3.5 + i;
        frame.span(kAtom_y)[i] = frame.span(kAtom_z)[i] = 4;
        frame.span(kAtom_fx)[i] = 3 + i;
        frame.span(kAtom_fy)[i] = 5 + i;
        frame.span(kAtom_fz)[i] = 7 + i;
    }
    return frame;
}

void expect_stress_frame_preserved(const ATV::cpu::Frame& frame)
{
    using namespace ATV;
    EXPECT_DOUBLE_EQ(frame.meta.get(kEnergy), 17.5);
    const MetaF64x6 virial = {1, 2, 3, 4, 5, 6};
    EXPECT_EQ(frame.meta.get(kStress), virial);
    for (int i = 0; i < 2; ++i)
    {
        EXPECT_DOUBLE_EQ(frame.span(kAtom_fx)[i], 3 + i);
        EXPECT_DOUBLE_EQ(frame.span(kAtom_fy)[i], 5 + i);
        EXPECT_DOUBLE_EQ(frame.span(kAtom_fz)[i], 7 + i);
    }
}

// ── Fixed-density Γ / k={Γ} comparison ────────────────────────────────────

std::vector<GpwAtom> h2_atoms()
{
    const auto basis = GaussianBasis(molrs::Element::H, "DZV-GTH-PADE");
    const auto pot = GthPotential(molrs::Element::H, "GTH-PADE-q1");
    const double rA[3] = {5.5, 6.0, 6.0};
    const double rB[3] = {6.5, 6.0, 6.0};
    return {GpwAtom(rA, basis, pot, 1), GpwAtom(rB, basis, pot, 1)};
}

// The 12-Bohr cell with the DZV basis is the sharp configuration: the
// Gaussian tail radius at eps 1e-8 exceeds L/2, so basis functions reach
// the grid through more than one lattice image.
GpwDft fixed_density_cfg()
{
    GpwDft m{std::vector<Kind>{}, /*cutoff_ry=*/100.0, ATV::cpu::xc::XCType::PADE};
    GpwDftAccess::set_cell(m, {12.0, 12.0, 12.0});
    m.set_spin(2, 0);
    m.set_max_iter(0); // fixed-density: one collocate→Poisson→XC→integrate
    return m;
}

// Synthetic symmetric trial density — any symmetric P probes the operator
// identity; no SCF is needed (or wanted) here.
RealMatrix trial_P(std::size_t nb, double scale)
{
    RealMatrix P = xt::zeros<double>({nb, nb});
    for (std::size_t i = 0; i < nb; ++i)
    {
        P(i, i) = scale;
        for (std::size_t j = i + 1; j < nb; ++j)
            P(i, j) = P(j, i) = scale * 0.1 / static_cast<double>(1 + i + j);
    }
    return P;
}

CplxMatrix to_cplx(const RealMatrix& A)
{
    CplxMatrix M = xt::zeros<std::complex<double>>({A.shape(0), A.shape(1)});
    for (std::size_t i = 0; i < A.shape(0); ++i)
    {
        for (std::size_t j = 0; j < A.shape(1); ++j)
            M(i, j) = A(i, j);
    }
    return M;
}

double max_abs_diff_rc(const RealMatrix& A, const CplxMatrix& B)
{
    double m = 0.0;
    for (std::size_t i = 0; i < A.shape(0); ++i)
    {
        for (std::size_t j = 0; j < A.shape(1); ++j)
            m = std::max(m, std::abs(A(i, j) - B(i, j).real()));
    }
    return m;
}

double max_im(const CplxMatrix& B)
{
    double m = 0.0;
    for (std::size_t i = 0; i < B.shape(0); ++i)
    {
        for (std::size_t j = 0; j < B.shape(1); ++j)
            m = std::max(m, std::abs(B(i, j).imag()));
    }
    return m;
}

} // namespace

// ── Constructor ───────────────────────────────────────────────────────────

TEST(GpwDft, ConstructorWithoutCutoffUsesCp2kMultigridDefaults)
{
    using namespace ATV;
    const cpu::gpw::Kind hydrogen{molrs::Element::H, cpu::gpw::GaussianBasis(molrs::Element::H, "DZV-GTH-PADE"),
                                  cpu::gpw::GthPotential(molrs::Element::H, "GTH-PBE-q1")};
    cpu::gpw::GpwDft method{{hydrogen}, cpu::xc::XCType::PBE};
    EXPECT_DOUBLE_EQ(method.cutoff_ry(), 280.0);
    EXPECT_EQ(method.ngrids(), 4);
    EXPECT_DOUBLE_EQ(method.progression_factor(), 3.0);
    EXPECT_DOUBLE_EQ(method.rel_cutoff(), 40.0);
}

// ── build ─────────────────────────────────────────────────────────────────

TEST(GpwDft, BuildRejectsUnsupportedNetMullikenSelections)
{
    auto method = fixed_density_cfg();
    const auto atoms = h2_atoms();
    const PlusU net{molrs::Element::H, 0, 1.0, PlusUProjector::NetMulliken};
    method.set_plus_u({net});
    EXPECT_NO_THROW(GpwDftAccess::build(method, atoms));
    method.set_k_points(ATV::electronic::MonkhorstPack{{2, 1, 1}});
    EXPECT_THROW(GpwDftAccess::build(method, atoms), std::invalid_argument);
    method.set_k_points(ATV::electronic::MonkhorstPack{});
    method.set_plus_u({{molrs::Element::H, 1, 1.0, PlusUProjector::NetMulliken}});
    EXPECT_THROW(GpwDftAccess::build(method, atoms), std::invalid_argument);
}

TEST(GpwDft, BuildRejectsOrbitalTransformationWithSmearing)
{
    auto method = fixed_density_cfg();
    const auto atoms = h2_atoms();
    method.set_k_points(ATV::electronic::MonkhorstPack{{2, 1, 1}});
    method.set_smearing(ATV::electronic::Smearing::fermi_dirac);
    EXPECT_NO_THROW(GpwDftAccess::build(method, atoms));
    method.set_orbital_transformation(true);
    EXPECT_THROW(GpwDftAccess::build(method, atoms), std::invalid_argument);
    method.set_smearing(ATV::electronic::Smearing::none);
    EXPECT_NO_THROW(GpwDftAccess::build(method, atoms));
}

TEST(GpwDft, RunPublishesNetMullikenBlocksAfterOneUnconvergedStep)
{
    auto frame = stress_guard_frame();
    const auto h = molrs::Element::H;
    GpwDft method{
        {{h, GaussianBasis(h, "DZV-GTH-PADE"), GthPotential(h, "GTH-PADE-q1")}}, 100.0, ATV::cpu::xc::XCType::PADE};
    method.set_spin(1, 1);
    method.set_max_iter(1);
    method.set_plus_u({{h, 0, 1.0, PlusUProjector::NetMulliken}});
    method.build(frame);
    const auto& result = method.calc_energy(frame);
    EXPECT_FALSE(result.converged);
    ASSERT_EQ(result.plus_u_occupations.size(), 2u);
    for (const auto& q : result.plus_u_occupations)
    {
        // Two s contractions per H in DZV.
        for (int a = 0; a < 2; ++a)
        {
            for (int b = 0; b < 2; ++b)
            {
                const int i = 2 * q.atom + a;
                const int j = 2 * q.atom + b;
                EXPECT_DOUBLE_EQ(q.alpha(a, b), result.P(i, j) * result.S(i, j));
                EXPECT_DOUBLE_EQ(q.beta(a, b), result.P_beta(i, j) * result.S(i, j));
            }
        }
    }
}

// The parent asks for the energy alone, as a Monte Carlo step does.
TEST(GpwDft, RunNestedRejectsUnconvergedEnergyUnlessBudgetIsSmaller)
{
    const auto h = molrs::Element::H;
    for (const int budget : {2, 1})
    {
        auto frame = stress_guard_frame();
        ATV::cpu::Runtime runtime; // outlives the driver that is built on it
        GpwDft method{
            {{h, GaussianBasis(h, "DZV-GTH-PADE"), GthPotential(h, "GTH-PADE-q1")}}, 60.0, ATV::cpu::xc::XCType::PADE};
        method.set_max_iter(2);
        method.build(frame);
        runtime.init();
        runtime.set_frame(frame);
        method.build_on(runtime);
        auto& context = runtime.context();
        context.exec.forces_requested = false;
        if (budget == method.max_iter())
        {
            EXPECT_THROW(method.run_nested_erased(context, frame, budget), std::runtime_error);
            expect_stress_frame_preserved(frame);
        }
        else
        {
            EXPECT_EQ(method.run_nested_erased(context, frame, budget), 1);
            EXPECT_NE(frame.meta.get(ATV::kEnergy), 17.5);
        }
    }
}

TEST(GpwDft, StressRejectsNetMullikenBeforeChangingFrame)
{
    auto method = fixed_density_cfg();
    method.set_plus_u({{molrs::Element::H, 0, 1.0, PlusUProjector::NetMulliken}});
    auto frame = stress_guard_frame();
    EXPECT_THROW(method.calc_stress(frame), std::invalid_argument);
    expect_stress_frame_preserved(frame);
}

// ── build_on (nested Born–Oppenheimer mount) ──────────────────────────────

TEST(GpwDft, BuildOnRejectsRuntimeWithoutBoundFrame)
{
    GpwDft method{std::vector<ATV::cpu::gpw::Kind>{}, /*cutoff_ry=*/300.0, ATV::cpu::xc::XCType::PADE};
    ATV::cpu::Runtime runtime;
    ATV::cpu::DriverNode& node = method;
    // No Frame bound on the parent: refuse with a how-to, never dereference.
    EXPECT_THROW(node.build_on(runtime), std::logic_error);
}

TEST(GpwDft, NameIsGpw)
{
    GpwDft method{std::vector<ATV::cpu::gpw::Kind>{}, /*cutoff_ry=*/300.0, ATV::cpu::xc::XCType::PADE};
    EXPECT_EQ(method.name(), "gpw");
}

// ── stress ────────────────────────────────────────────────────────────────

// ── run ───────────────────────────────────────────────────────────────────

TEST(GpwDft, RunBuildsIdenticalOperatorsOnGammaAndSingleKPointPaths)
{
    auto atoms = h2_atoms();
    std::size_t nb = 0;
    for (const auto& at : atoms)
        nb += at.basis.size();
    const RealMatrix Pa = trial_P(nb, 0.5);
    const RealMatrix Pb = trial_P(nb, 0.2);

    GpwDft fg = fixed_density_cfg();
    GpwDftAccess::build(fg, atoms);
    const GpwResult& eg = GpwDftAccess::run(fg, atoms, nullptr, &Pa, &Pb);

    GpwDft fk = fixed_density_cfg();
    fk.set_k_points(ATV::electronic::KPointList{{{0.0, 0.0, 0.0}}, {1.0}});
    GpwDftAccess::build(fk, atoms);
    std::vector<CplxMatrix> Pk_a = {to_cplx(Pa)};
    std::vector<CplxMatrix> Pk_b = {to_cplx(Pb)};
    const GpwResult& ek = GpwDftAccess::run(fk, atoms, nullptr, nullptr, nullptr, &Pk_a, &Pk_b);

    // Same functional: every energy term identical.
    EXPECT_NEAR(eg.energy_ha, ek.energy_ha, 1e-12);
    EXPECT_NEAR(eg.e_kinetic, ek.e_kinetic, 1e-12);
    EXPECT_NEAR(eg.e_loc_sr, ek.e_loc_sr, 1e-12);
    EXPECT_NEAR(eg.e_es, ek.e_es, 1e-12);
    EXPECT_NEAR(eg.e_xc, ek.e_xc, 1e-12);

    // Same operators: S and both spin KS matrices, element-wise.
    ASSERT_GT(eg.S.shape(0), 0u);
    ASSERT_FALSE(ek.S_k.empty());
    EXPECT_LT(max_abs_diff_rc(eg.S, ek.S_k[0]), 1e-13);
    ASSERT_GT(eg.H_ks.shape(0), 0u);
    ASSERT_FALSE(ek.H_ks_k.empty());
    EXPECT_LT(max_abs_diff_rc(eg.H_ks, ek.H_ks_k[0]), 1e-12);
    EXPECT_LT(max_im(ek.H_ks_k[0]), 1e-14);
    ASSERT_GT(eg.H_ks_beta.shape(0), 0u);
    ASSERT_FALSE(ek.H_ks_k_beta.empty());
    EXPECT_LT(max_abs_diff_rc(eg.H_ks_beta, ek.H_ks_k_beta[0]), 1e-12);
    EXPECT_LT(max_im(ek.H_ks_k_beta[0]), 1e-14);
}

TEST(GpwDft, MoveKeepsParameters)
{
    using namespace ATV;
    cpu::gpw::GpwDft original{{}, cpu::xc::XCType::PBE};
    original.set_dispersion(pw::D2{0.75, 16, {}});
    const auto moved = std::move(original);
    ASSERT_TRUE(std::holds_alternative<pw::D2>(moved.dispersion()));
    EXPECT_EQ(std::get<pw::D2>(moved.dispersion()).cutoff_bohr, 16);
    EXPECT_EQ(moved.ngrids(), 4);
}

TEST(GpwDft, BuildRejectsNonperiodicD2)
{
    using namespace ATV;
    const cpu::gpw::Kind hydrogen{molrs::Element::H, cpu::gpw::GaussianBasis(molrs::Element::H, "DZV-GTH-PADE"),
                                  cpu::gpw::GthPotential(molrs::Element::H, "GTH-PBE-q1")};
    cpu::gpw::GpwDft method{{hydrogen}, 80, cpu::xc::XCType::PBE};
    auto frame = stress_guard_frame();
    method.set_dispersion(pw::D2{0.75, 16, {}});
    method.set_nonperiodic(true);
    EXPECT_THROW(method.build(frame), std::invalid_argument);
    method.set_nonperiodic(false);
    EXPECT_NO_THROW(method.build(frame));
}

TEST(GpwDft, BuildDerivesClosedShellOccupationFromEveryFrame)
{
    const auto h = molrs::Element::H;
    const auto o = molrs::Element::O;
    GpwDft method{{{h, GaussianBasis(h, "DZV-GTH-PADE"), GthPotential(h, "GTH-PADE-q1")},
                   {o, GaussianBasis(o, "SZV-GTH-PADE"), GthPotential(o, "GTH-PADE-q6")}},
                  60.0,
                  ATV::cpu::xc::XCType::PADE};
    auto frame = stress_guard_frame();
    method.build(frame);
    EXPECT_EQ(method.n_occ(), 1);
    frame.span(ATV::kAtom_atomic_number)[0] = frame.span(ATV::kAtom_atomic_number)[1] = 8;
    method.build(frame);
    EXPECT_EQ(method.n_occ(), 6);
    // Seven electrons are no closed shell.
    frame.span(ATV::kAtom_atomic_number)[0] = 1;
    EXPECT_THROW(method.build(frame), std::invalid_argument);
}

TEST(GpwDft, BuildRejectsInvalidChargedElectronCounts)
{
    const auto h = molrs::Element::H;
    GpwDft method{
        {{h, GaussianBasis(h, "DZV-GTH-PADE"), GthPotential(h, "GTH-PADE-q1")}}, 60.0, ATV::cpu::xc::XCType::PADE};
    const auto frame = stress_guard_frame();
    for (int charge : {1, 2, 3, std::numeric_limits<int>::min()})
    {
        method.set_charge(charge);
        EXPECT_THROW(method.build(frame), std::invalid_argument) << charge;
    }
    method.set_charge(-2);
    method.build(frame);
    EXPECT_EQ(method.n_occ(), 2);
    method.set_charge(0);
    EXPECT_EQ(method.n_occ(), 0);
    method.build(frame);
    EXPECT_EQ(method.n_occ(), 1);
}

TEST(GpwDft, BuildRejectsChargedIsolatedCellAndD4)
{
    auto method = fixed_density_cfg();
    const auto atoms = h2_atoms();
    method.set_charge(1);
    method.set_spin(1, 0);
    EXPECT_NO_THROW(GpwDftAccess::build(method, atoms));
    method.set_nonperiodic(true);
    EXPECT_THROW(GpwDftAccess::build(method, atoms), std::invalid_argument);
    method.set_nonperiodic(false);
    method.set_dispersion(ATV::gpw::D4{});
    EXPECT_THROW(GpwDftAccess::build(method, atoms), std::invalid_argument);
}

TEST(GpwDft, CalcEnergyRechecksSpinCountsAfterChargeChange)
{
    const auto h = molrs::Element::H;
    GpwDft method{
        {{h, GaussianBasis(h, "DZV-GTH-PADE"), GthPotential(h, "GTH-PADE-q1")}}, 60.0, ATV::cpu::xc::XCType::PADE};
    auto frame = stress_guard_frame();
    method.set_charge(1);
    method.set_spin(1, 0);
    method.build(frame);
    method.set_spin(1, 1);
    EXPECT_THROW((void)method.calc_energy(frame), std::invalid_argument);
    method.set_k_points(ATV::electronic::MonkhorstPack{{2, 1, 1}});
    EXPECT_THROW(method.build(frame), std::invalid_argument);
    method.set_charge(0);
    method.build(frame);
    method.set_charge(1);
    EXPECT_THROW((void)method.calc_energy(frame), std::invalid_argument);
}

namespace
{
// CP2K Quickstep 2026.2 (9e9476c), ENERGY_FORCE, XYZ periodic, Gamma singlet.
// DZV-GTH-PADE / GTH-PBE-q1, PBE, analytic CORE_PPL, EPS_DEFAULT 1e-12,
// one grid at 600 Ry (relative 60 Ry), 96^3 and 120^3. Atomic guess,
// standard diagonalization, ADDED_MOS -1, EPS_SCF 1e-10, MAX_SCF 200.
// ENERGY| Total FORCE_EVAL [Ha] and FORCES| Atomic forces [Ha/Bohr].
// The occupied columns are the final MO| spherical eigenvectors (NDIGITS 14),
// with the 1s and 2s rows of each H in atom order. At this stationary density
// the fixed-density Pulay term uses C^T H C in place of the orbital energies.
void expect_charged_h3(int charge, double edge_bohr, const RealMatrix& occupied, double energy_ha,
                       const std::array<std::array<double, 3>, 3>& forces_ha_bohr)
{
    constexpr std::array xyz_bohr{std::array{4.2, 5.1, 5.3}, std::array{5.61, 5.22, 5.46},
                                  std::array{7.74, 5.92, 5.05}};
    const auto h = molrs::Element::H;
    const GaussianBasis basis(h, "DZV-GTH-PADE");
    const GthPotential potential(h, "GTH-PBE-q1");
    std::vector<GpwAtom> atoms;
    atoms.reserve(xyz_bohr.size());
    for (const auto& xyz : xyz_bohr)
        atoms.emplace_back(xyz.data(), basis, potential, 1);

    GpwDft method{std::vector<Kind>{}, 600.0, ATV::cpu::xc::XCType::PBE};
    GpwDftAccess::set_cell(method, {edge_bohr, edge_bohr, edge_bohr});
    method.set_charge(charge);
    method.set_grid(1, 60);
    method.set_local_pp_on_grid(false);
    method.set_eps_default(1e-12);
    method.set_max_iter(0);
    GpwDftAccess::build(method, atoms);
    ASSERT_EQ(method.n_occ(), (3 - charge) / 2);
    ASSERT_EQ(occupied.shape(1), static_cast<std::size_t>(method.n_occ()));

    const RealMatrix density = ATV::cpu::linalg::build_density_matrix(occupied, method.n_occ(), 6, 2.0);
    const auto& result = GpwDftAccess::run(method, atoms, nullptr, &density);
    ASSERT_EQ(result.iterations, 0);
    EXPECT_NEAR(result.energy_ha, energy_ha, 1e-5);
    const auto forces = internal::gpw_forces_at_density(GpwDftAccess::geometry(method), method, result.P, occupied,
                                                        result.H_ks, &result, &GpwDftAccess::workspace(method));
    ASSERT_EQ(forces.size(), forces_ha_bohr.size());
    for (std::size_t axis = 0; axis < 3; ++axis)
    {
        SCOPED_TRACE(axis);
        double net = 0;
        for (std::size_t i = 0; i < forces_ha_bohr.size(); ++i)
        {
            const double force = forces[i][axis];
            EXPECT_NEAR(force, forces_ha_bohr[i][axis], 1e-5) << "atom " << i;
            net += force;
        }
        EXPECT_NEAR(net, 0, 1e-5);
    }
}
} // namespace

TEST(GpwDft, RunAtFixedDensityChargedPeriodicH3CationIn12BohrCell)
{
    const RealMatrix occupied = {{-0.80926784730638}, {-0.49173998933457}, {-0.96524179975633},
                                 {-0.39389581666481}, {-0.57196271496333}, {-0.28712407990500}};
    expect_charged_h3(1, 12, occupied, -1.359751231854113,
                      {{{-0.0329358899120635, -0.000941035175537994, -0.00652269691884011},
                        {0.0775865532982256, 0.0136525657448664, -0.000014192737054039},
                        {-0.0446504567083368, -0.0127114577874742, 0.00653686434368022}}});
}

TEST(GpwDft, RunAtFixedDensityChargedPeriodicH3CationIn15BohrCell)
{
    const RealMatrix occupied = {{-0.80909299817431}, {-0.49745422167433}, {-0.96783050259043},
                                 {-0.39018230332502}, {-0.57399184716088}, {-0.29095972233691}};
    expect_charged_h3(1, 15, occupied, -1.336584399242715,
                      {{{-0.0340770456449271, -0.00104818628904665, -0.00634264896679979},
                        {0.0778277005692896, 0.0139534891363953, -0.000366338454745874},
                        {-0.0437504446086798, -0.0129052302265272, 0.0067089618214454}}});
}

TEST(GpwDft, RunAtFixedDensityChargedPeriodicH3AnionIn12BohrCell)
{
    const RealMatrix occupied = {{-0.74950743177650, -0.52538795377659}, {-0.26278752625378, 0.16428486071905},
                                 {-0.83611369212332, -0.02539848486871}, {-0.35046568843137, -0.16529248911360},
                                 {-0.25517110300438, 0.70174781503583},  {-0.07779014580818, -0.21770894188742}};
    expect_charged_h3(-1, 12, occupied, -1.712964929676235,
                      {{{-0.0815883762850995, -0.0182674883788546, 0.0034618033602437},
                        {0.0507085392746134, 0.0130857556254165, -0.00518849163819671},
                        {0.030879948474437, 0.00518183557614433, 0.00172669187412865}}});
}

TEST(GpwDft, RunAtFixedDensityChargedPeriodicH3AnionIn15BohrCell)
{
    const RealMatrix occupied = {{-0.74918901993564, -0.50966707372850}, {-0.25662632426904, 0.19192674595906},
                                 {-0.83348269133044, -0.01822297882026}, {-0.35330049053978, -0.17486979035863},
                                 {-0.25621533558097, 0.69419176783073},  {-0.07853692989669, -0.21889657936907}};
    expect_charged_h3(-1, 15, occupied, -1.701287090683175,
                      {{{-0.0863326675123954, -0.0177362563866037, 0.00306981221654586},
                        {0.0534806877436233, 0.0135115916479831, -0.0051738257578274},
                        {0.0328520749760385, 0.00422476704108254, 0.00210402013193864}}});
}

TEST(GpwDft, Mp2RejectsNonfiniteScalesBeforeOrbitalAssembly)
{
    auto frame = stress_guard_frame();
    const auto h = molrs::Element::H;
    GpwDft method{
        {{h, GaussianBasis(h, "DZV-GTH-PADE"), GthPotential(h, "GTH-PADE-q1")}}, 40.0, ATV::cpu::xc::XCType::PADE};
    method.build(frame);
    EXPECT_THROW((void)method.mp2(1, true, std::numeric_limits<double>::quiet_NaN(), 0.0), std::invalid_argument);
    EXPECT_THROW((void)method.mp2(1, true, 0.0, std::numeric_limits<double>::infinity()), std::invalid_argument);
    EXPECT_THROW((void)method.mp2(1, true, 0.0, 0.0), std::logic_error);
}

TEST(GpwDft, Mp2RejectsReferenceOfOtherParameters)
{
    auto frame = stress_guard_frame();
    const auto h = molrs::Element::H;
    GpwDft method{
        {{h, GaussianBasis(h, "DZV-GTH-PADE"), GthPotential(h, "GTH-PADE-q1")}}, 40.0, ATV::cpu::xc::XCType::PADE};
    method.set_convergence(1e-4);
    method.build(frame);
    ASSERT_TRUE(method.calc_energy(frame).converged);
    EXPECT_NO_THROW((void)method.mp2(1));
    method.set_spin(2, 0);
    EXPECT_THROW((void)method.mp2(1), std::exception);
}

TEST(GpwDft, CalcEnergyScalesFirstBlochDensityToCellCharge)
{
    // A normalized Cartesian s or p Gaussian has T = (l + 3/2) alpha.
    // Images at 12 Bohr contribute O(exp(-72)). The neutral atom puts
    // two electrons in the first s and one in the p shell, then Q=+1
    // scales both populations by 2/3. The second s stays empty.
    std::vector<GpwAtom> atoms(1);
    auto& atom = atoms.front();
    atom.z_val = 3;
    atom.rloc = 0.4;
    atom.basis_l = {0, 0, 1, 1, 1};
    atom.basis = {
        {{1.0, {}, {}, 2.0}}, {{3.0, {}, {}}}, {{2.0, {}, {1, 0, 0}}}, {{2.0, {}, {0, 1, 0}}}, {{2.0, {}, {0, 0, 1}}}};
    GpwDft method{std::vector<Kind>{}, 40.0, ATV::cpu::xc::XCType::PADE};
    GpwDftAccess::set_cell(method, {12.0, 12.0, 12.0});
    method.set_charge(1);
    method.set_max_iter(1);
    method.set_k_points(ATV::electronic::MonkhorstPack{{2, 1, 1}});
    GpwDftAccess::build(method, atoms);
    const auto& result = GpwDftAccess::run(method, atoms);
    EXPECT_NEAR(result.e_kinetic, (2 * 1.5 + 2.5 * 2) * (2.0 / 3), 1e-12);
}

TEST(GpwDft, RunIncludesThermalEntropyInFirstBlochEnergy)
{
    auto frame = stress_guard_frame();
    const auto h = molrs::Element::H;
    GpwDft method{
        {{h, GaussianBasis(h, "DZV-GTH-PADE"), GthPotential(h, "GTH-PADE-q1")}}, 100.0, ATV::cpu::xc::XCType::PADE};
    method.set_max_iter(1);
    method.set_k_points(ATV::electronic::MonkhorstPack{{2, 1, 1}});
    method.set_smearing(ATV::electronic::Smearing::fermi_dirac, 0.5);
    method.build(frame);
    const auto& r = method.calc_energy(frame);
    EXPECT_FALSE(r.converged);
    EXPECT_LT(r.energy_ha, r.e_kinetic + r.e_loc_sr + r.e_es + r.e_xc);
}

TEST(GpwDft, CalcEnergyWithOrbitalTransformationLeavesAStationaryExcitedState)
{
    // The k points keep the mirror plane between the two atoms. The gradient
    // of the odd orbital has no even part there, so only the occupation of the
    // lowest orbital tells this stationary state from the minimum.
    const auto atoms = h2_atoms();
    const auto solve = [&](bool transformation, const std::vector<CplxMatrix>* guess) {
        GpwDft method{std::vector<Kind>{}, /*cutoff_ry=*/40.0, ATV::cpu::xc::XCType::PADE};
        GpwDftAccess::set_cell(method, {8.0, 8.0, 8.0});
        method.set_orbital_transformation(transformation);
        method.set_convergence(1e-8);
        method.set_k_points(ATV::electronic::MonkhorstPack{{1, 1, 2}});
        GpwDftAccess::build(method, atoms);
        return GpwDftAccess::run(method, atoms, nullptr, nullptr, nullptr, guess);
    };
    const GpwResult ground = solve(false, nullptr);
    ASSERT_TRUE(ground.converged);
    std::vector<CplxMatrix> odd;
    for (const CplxMatrix& C : ground.C_k)
    {
        CplxMatrix P = CplxMatrix::from_shape({C.shape(0), C.shape(0)});
        for (std::size_t mu = 0; mu < C.shape(0); ++mu)
        {
            for (std::size_t nu = 0; nu < C.shape(0); ++nu)
                P(mu, nu) = 2.0 * C(mu, 1) * std::conj(C(nu, 1));
        }
        odd.push_back(std::move(P));
    }
    const GpwResult result = solve(true, &odd);
    EXPECT_TRUE(result.converged);
    EXPECT_NEAR(result.energy_ha, ground.energy_ha, 1e-7);
}

namespace
{

/// Triplet O2 in a minimal basis.
GpwResult oxygen(bool transformation, double u_ev, const ATV::electronic::MonkhorstPack& k_points, int max_iter)
{
    using namespace ATV;
    cpu::Frame frame(2);
    frame.box = cpu::Box::cubic(4);
    for (int i = 0; i < 2; ++i)
    {
        frame.span(kAtom_atomic_number)[i] = 8;
        frame.span(kAtom_x)[i] = 1.0 + 1.2 * i;
        frame.span(kAtom_y)[i] = 1.5 + 0.1 * i;
        frame.span(kAtom_z)[i] = 1.5;
    }
    const auto o = molrs::Element::O;
    GpwDft method{{{o, GaussianBasis(o, "SZV-GTH-PADE"), GthPotential(o, "GTH-PADE-q6")}}, 60.0, cpu::xc::XCType::PADE};
    method.set_spin(7, 5);
    method.set_plus_u({{o, 1, u_ev}});
    method.set_k_points(k_points);
    method.set_convergence(1e-8);
    method.set_max_iter(max_iter);
    method.set_orbital_transformation(transformation);
    method.build(frame);
    return method.calc_energy(frame);
}

} // namespace

TEST(GpwDft, CalcEnergyWithOrbitalTransformationAgreesWithDiagonalizationForTwoSpins)
{
    const ATV::electronic::MonkhorstPack gamma;
    for (const double u : {0.0, 2.0})
    {
        const GpwResult diagonalized = oxygen(false, u, gamma, 100);
        const GpwResult minimized = oxygen(true, u, gamma, 100);
        ASSERT_TRUE(diagonalized.converged) << u;
        EXPECT_TRUE(minimized.converged) << u;
        EXPECT_NEAR(minimized.energy_ha, diagonalized.energy_ha, 2e-8) << u;
    }
}

TEST(GpwDft, CalcEnergyWithOrbitalTransformationMinimizesTheEnergyWithPlusUAtKPoints)
{
    const ATV::electronic::MonkhorstPack mesh{{2, 1, 1}};
    const GpwResult diagonalized = oxygen(false, 2.0, mesh, 100);
    const GpwResult minimized = oxygen(true, 2.0, mesh, 40);
    ASSERT_TRUE(diagonalized.converged);
    EXPECT_TRUE(minimized.converged);
    EXPECT_NEAR(minimized.energy_ha, diagonalized.energy_ha, 2e-8);
    EXPECT_NEAR(minimized.e_dftu, diagonalized.e_dftu, 1e-6);
}

TEST(GpwDft, CalcEnergyWarnsAboutUnphysicalFillingsOfAPlusUShell)
{
    constexpr const char* kWarning = "has fillings far outside 0 to 1";
    const auto h = molrs::Element::H;
    for (const int nz : {1, 2})
    {
        const ATV::electronic::MonkhorstPack mesh{{1, 1, nz}};
        atv_test::LogCapture log;
        ASSERT_TRUE(oxygen(false, 2.0, mesh, 100).converged);
        EXPECT_EQ(log.text().find(kWarning), std::string::npos) << nz;
        // The two s functions of a hydrogen atom reach over the other atom.
        auto frame = stress_guard_frame();
        GpwDft method{
            {{h, GaussianBasis(h, "DZV-GTH-PADE"), GthPotential(h, "GTH-PADE-q1")}}, 60.0, ATV::cpu::xc::XCType::PADE};
        method.set_spin(1, 1);
        method.set_plus_u({{h, 0, 4.0}});
        method.set_k_points(mesh);
        method.set_orbital_transformation(true);
        method.build(frame);
        ASSERT_TRUE(method.calc_energy(frame).converged) << nz;
        EXPECT_NE(log.text().find(kWarning), std::string::npos) << nz;
    }
}
