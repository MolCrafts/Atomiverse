/// @file tests/cpu/planewave/internal/test_frozen_functional_virial.cpp
/// @brief Unit tests of `assemble_frozen_functional_virial`
///        (cpu/planewave/internal/frozen_functional_virial.h): prepared-operator
///        functional assembly from one unstrained band sweep, no SCF, checked
///        against frozen primal energy differences and reference stresses.
///        Each test needs the whole unit timeout: registered SERIAL.
#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/planewave/internal/ewald.h"
#include "atomiverse/cpu/planewave/internal/frozen_functional_virial.h"
#include "atomiverse/cpu/planewave/internal/frozen_operator_virial.h"
#include "atomiverse/cpu/planewave/internal/poisson.h"
#include "atomiverse/cpu/planewave/internal/pw_final_state.h"
#include "atomiverse/cpu/planewave/internal/pw_setup.h"
#include "atomiverse/cpu/planewave/internal/xc_builder.h"

#include "cpu/planewave/internal/frozen_virial_helpers.h"
#include "support/reference.h"

#include <algorithm>
#include <array>
#include <complex>
#include <cstdio>
#include <gtest/gtest.h>
#include <map>
using namespace ATV;
using namespace ATV::cpu::pw::internal;
namespace
{
namespace pwt = atv_test::planewave;
using C = std::complex<AccReal>;
cpu::Frame silicon()
{
    cpu::Frame frame(2);
    Mat3 h;
    h(0, 0) = .10;
    h(1, 0) = 2.70;
    h(2, 0) = 2.65;
    h(0, 1) = 2.75;
    h(1, 1) = .05;
    h(2, 1) = 2.70;
    h(0, 2) = 2.65;
    h(1, 2) = 2.75;
    h(2, 2) = .15;
    frame.box.set_cell(h);
    constexpr double p[2][3] = {{.2, .3, .4}, {1.57, 1.66, 1.75}};
    for (int i = 0; i < 2; ++i)
    {
        frame.span(kAtom_atomic_number)[i] = 14;
        frame.span(kAtom_tag)[i] = i + 1;
        frame.span(kAtom_mass)[i] = 28.0855;
        frame.span(kAtom_x)[i] = p[i][0];
        frame.span(kAtom_y)[i] = p[i][1];
        frame.span(kAtom_z)[i] = p[i][2];
    }
    return frame;
}
constexpr double kCutoffRy = 8;

void require(bool x, const char* m)
{
    if (!x)
        throw std::runtime_error(m);
}
void close(double x, double y, double gate, const char* m)
{
    if (!std::isfinite(x) || std::abs(x - y) > gate)
    {
        std::fprintf(stderr, "GATE %s got=%.17g expected=%.17g bound=%.17g\n", m, x, y, gate);
        throw std::runtime_error(m);
    }
}
std::vector<C> snapshot(const PWWorkspace& w)
{
    std::vector<C> v;
    auto add = [&](const auto& a) {
        for (auto x : a)
            v.emplace_back(x);
    };
    add(w.rho_G);
    add(w.rho_G_old);
    add(w.V_H_G);
    add(w.V_xc_G);
    add(w.V_eff_G);
    add(w.V_loc_G);
    add(w.wfc);
    add(w.eigenvalues);
    for (const auto& c : w.rho_spin_G)
        add(c);
    return v;
}
Mat3 identity()
{
    Mat3 F;
    for (int a = 0; a < 3; ++a)
        F(a, a) = 1;
    return F;
}
cpu::Frame deform(cpu::Frame f, const Mat3& F)
{
    f.box.set_cell(F * f.box.cell());
    for (int i = 0; i < f.nlocal(); ++i)
    {
        auto r = F * Vec3{f.span(kAtom_x)[i], f.span(kAtom_y)[i], f.span(kAtom_z)[i]};
        f.span(kAtom_x)[i] = r[0];
        f.span(kAtom_y)[i] = r[1];
        f.span(kAtom_z)[i] = r[2];
    }
    return f;
}
using Energies = std::array<double, 7>;
Energies primal(const cpu::Frame& f, const PWSetup& ref, const FinalBandState& s, bool spin, double scale,
                XCBuilder& xc, cpu::xc::XCType functional)
{
    PWSetup p;
    PWWorkspace ws;
    setup_pw_problem_fixed_basis(f, ref.strain_reference(), kCutoffRy, p, ws);
    auto& w = ws;
    require(p.gv0.h == ref.gv0.h && p.gv0.k == ref.gv0.k && p.gv0.l == ref.gv0.l && w.fft_nx == ref.gv0.nx &&
                w.fft_ny == ref.gv0.ny && w.fft_nz == ref.gv0.nz,
            "fixed ordered density modes and FFT");
    for (std::size_t g = 0; g < s.orbital_density_G.size(); ++g)
        w.rho_G[g] = s.orbital_density_G[g] * scale;
    if (spin)
    {
        w.nspin = 2;
        w.rho_spin_G.resize(2);
        for (int c = 0; c < 2; ++c)
        {
            w.rho_spin_G[c].resize({s.orbital_density_G.size()});
            for (std::size_t g = 0; g < s.orbital_density_G.size(); ++g)
                w.rho_spin_G[c][g] = s.orbital_spin_density_G[c][g] * scale;
        }
    }
    xc.prepare(w);
    if (spin)
    {
        xc.step_spin(w, functional);
    }
    else
    {
        xc.step(w, functional);
    }
    double kinetic = 0;
    double nonlocal = 0;
    for (const auto& b : s.local_blocks)
    {
        FrozenBandView v{{b.coefficients.data(), b.coefficients.size()}, b.occupations, b.k_weight};
        kinetic += pwt::value_t(p.mesh.gv_k[b.ik], v);
        nonlocal += pwt::value_nl(*p.ions.species.front(), p.mesh.gv_k[b.ik], w.atom_pos_bohr, v, w.omega);
    }
    const auto rho = std::span<const C>{w.rho_G.data(), w.rho_G.size()};
    const double hartree = pwt::value_h(p.gv0, rho, w.omega);
    const double local = pwt::value_local(*p.ions.species.front(), p.gv0, w.atom_pos_bohr, rho, w.omega);
    return {kinetic,
            nonlocal,
            hartree,
            local,
            w.E_xc,
            p.ions.ew_total,
            kinetic + nonlocal + hartree + local + w.E_xc + p.ions.ew_total};
}
/// Every energy term's virial against its two central strain differences.
template <class Primal>
void expect_affine_derivatives(const FrozenFunctionalVirial& result, Primal energies)
{
    const FrozenOperatorVirial* terms[] = {&result.kinetic, &result.nonlocal, &result.hartree, &result.local,
                                           &result.xc,      &result.ionic,    &result.total};
    for (int entry = 0; entry < 9; ++entry)
    {
        Energies coarse{};
        constexpr double steps[] = {3e-5, 1e-5};
        for (int level = 0; level < 2; ++level)
        {
            const double step = steps[level];
            Energies samples[2];
            for (int sign = 0; sign < 2; ++sign)
            {
                auto F = identity();
                F(entry / 3, entry % 3) += sign == 0 ? step : -step;
                samples[sign] = energies(F);
            }
            for (std::size_t term = 0; term < coarse.size(); ++term)
            {
                SCOPED_TRACE(::testing::Message() << entry << ":" << term);
                const double derivative = (samples[1][term] - samples[0][term]) / (2 * step);
                const double want = terms[term]->virial_ha[entry];
                const double tolerance = 1e-8 + 1e-7 * std::abs(want);
                EXPECT_NEAR(derivative, want, tolerance);
                if (level == 0)
                {
                    coarse[term] = derivative;
                }
                else
                {
                    EXPECT_NEAR(derivative, coarse[term], tolerance);
                }
            }
        }
    }
}
/// Band states whose shape or spin content the assembly must refuse.
std::vector<FinalBandState> invalid_states(const FinalBandState& bands, bool empty_beta)
{
    std::vector<FinalBandState> out(1, bands);
    out.back().local_blocks[0].epsilon_ha.pop_back();
    if (bands.orbital_spin_density_G.empty())
        return out;
    out.push_back(bands);
    out.back().orbital_spin_density_G.pop_back();
    out.push_back(bands);
    out.back().local_blocks[1].spin = 0;
    if (!empty_beta)
        return out;
    // A missing beta block and a finite tail in an exactly empty channel are
    // both rejected, never treated as the zero-density tangent.
    EXPECT_EQ(bands.local_blocks.back().coefficients.shape(0), 0u);
    out.push_back(bands);
    out.back().local_blocks.pop_back();
    out.push_back(bands);
    out.back().orbital_spin_density_G[1].back() = 1e-40;
    return out;
}
void run(bool spin, bool mp = false, bool empty = false, cpu::xc::XCType functional = cpu::xc::XCType::PBEsol)
{
    auto f = silicon();
    auto potential = std::make_shared<cpu::pw::GthPseudopotential>(molrs::Element::Si, "GTH-PBE-q4");
    cpu::pw::PW m{{potential}, kCutoffRy, functional};
    m.set_convergence(1e-10);
    // empty: all eight valence electrons in alpha, a canonical empty beta.
    m.set_spin(spin, empty ? 9 : 1);
    const bool blyp = functional == cpu::xc::XCType::BLYP;
    m.set_smearing((spin && !empty) || blyp ? electronic::Smearing::fermi_dirac : electronic::Smearing::none, .08);
    if (mp)
        m.set_smearing(electronic::Smearing::methfessel_paxton, .08);
    m.set_extra_bands(2);
    PWSetup p;
    PWWorkspace ws;
    setup_pw_problem(f, m.potentials(), kCutoffRy, m.k_points(), p, ws);
    if (spin)
    {
        ws.nspin = 2;
        ws.rho_spin_G = {.65 * ws.rho_G, .35 * ws.rho_G};
        if (empty)
        {
            ws.rho_spin_G[0] = ws.rho_G;
            ws.rho_spin_G[1].fill(C{});
        }
    }
    ws.V_H_G.fill(7);
    ws.V_xc_G.fill(-5);
    // Prepared state has no accepted SCF caches; define all audited stale
    // buffers so unchanged-input comparisons never read indeterminate values.
    ws.rho_G_old.fill(2);
    ws.V_eff_G.fill(-3);
    ws.eigenvalues = xt::ones<AccReal>({static_cast<std::size_t>(1)});
    ws.wfc = xt::ones<C>({static_cast<std::size_t>(1), static_cast<std::size_t>(1)});
    cpu::pw::PWResult reference;
    reference.energy = 17;
    reference.energy_ha = 8.5;
    reference.converged = false;
    reference.iterations = 7;
    reference.e_fermi = .2;
    reference.e_entropy = -.4;
    const auto before = snapshot(ws);
    const auto* fft = ws.fft.get();
    const auto* binding = ws.gvec;
    const auto bands = extract_final_bands(p.grid(), p.ions, p.mesh, ws.density(), ws.wfc, m, reference, empty ? 8 : 6);
    require(bands.density_mismatch_l2 > 1e-6, "must distinguish rhoorb from rhoref");
    std::vector<Vec3> positions;
    positions.reserve(f.nlocal());
    for (int i = 0; i < f.nlocal(); ++i)
        positions.emplace_back(f.span(kAtom_x)[i], f.span(kAtom_y)[i], f.span(kAtom_z)[i]);
    EwaldSummation ew(positions, std::vector<AccReal>(positions.size(), 4), f.box);
    XCBuilder scratch;
    const auto result = assemble_frozen_functional_virial(p.ions, p.gv0, p.mesh.gv_k, p.mesh.kg.weights, ws.density(),
                                                          bands, m.xc(), ew, scratch);
    require(result.max_antisymmetric_ha < 1e-9, "unprojected W9");
    require(std::abs(result.nonlocal.energy_ha) > 1e-3, "nontrivial Si nonlocal");
    close(primal(f, p, bands, spin, 1, scratch, m.xc()).back(), result.total.energy_ha, 1e-11,
          "internal functional energy primal");
    auto metadata = bands;
    if (!empty) // a fixed declaration admits no entropy
        metadata.auxiliary_entropy += 2.75;
    metadata.auxiliary_mu_ha = 72;
    metadata.reference_result.energy = 1000;
    metadata.reference_result.energy_ha = 500;
    metadata.reference_result.e_entropy = -3;
    metadata.reference_result.iterations = 1984;
    const auto invariant = assemble_frozen_functional_virial(p.ions, p.gv0, p.mesh.gv_k, p.mesh.kg.weights,
                                                             ws.density(), metadata, m.xc(), ew, scratch);
    require(invariant.total.energy_ha == result.total.energy_ha && invariant.total.virial_ha == result.total.virial_ha,
            "functional independent of entropy/mu/reference bookkeeping");
    const auto assemble = [&](const FinalBandState& state) {
        return assemble_frozen_functional_virial(p.ions, p.gv0, p.mesh.gv_k, p.mesh.kg.weights, ws.density(), state,
                                                 m.xc(), ew, scratch);
    };
    for (const auto& bad : invalid_states(bands, empty))
        EXPECT_THROW(assemble(bad), std::invalid_argument);
    expect_affine_derivatives(
        result, [&](const Mat3& F) { return primal(deform(f, F), p, bands, spin, 1 / F.det(), scratch, m.xc()); });
    require(before == snapshot(ws) && fft == ws.fft.get() && binding == ws.gvec,
            "reference arrays/cache/bindings unchanged on success/rejection/FD");
    require(reference.energy == 17 && reference.energy_ha == 8.5 && !reference.converged && reference.iterations == 7,
            "reference result untouched");
}

// Expand each real Gamma field from its stored half-sphere, f(-G) = conj(f(G)).
// Match Miller indices because the two bases can order equal-length modes differently.
xt::xarray<C> expand_gamma(const GVectorList& gv, const xt::xarray<double>& data, std::size_t fields)
{
    require(data.shape(1) == 3 + 2 * fields, "Gamma field count");
    require(2 * data.shape(0) - 1 == gv.g.size(), "Gamma mode count");
    std::map<std::array<int, 3>, int> rows;
    for (int i = 0; i < gv.count(); ++i)
        rows[{gv.h[i], gv.k[i], gv.l[i]}] = i;
    auto result = xt::xarray<C>::from_shape({fields, gv.g.size()});
    for (std::size_t i = 0; i < data.shape(0); ++i)
    {
        const int h = static_cast<int>(data(i, 0));
        const int k = static_cast<int>(data(i, 1));
        const int l = static_cast<int>(data(i, 2));
        const auto plus = rows.at({h, k, l});
        const auto minus = rows.at({-h, -k, -l});
        for (std::size_t j = 0; j < fields; ++j)
        {
            const C value{data(i, 3 + 2 * j), data(i, 4 + 2 * j)};
            result(j, plus) = value;
            result(j, minus) = std::conj(value);
        }
        rows.erase({h, k, l});
        rows.erase({-h, -k, -l});
    }
    require(rows.empty(), "incomplete Gamma data");
    return result;
}
} // namespace
TEST(FrozenFunctionalVirial, AssembleFrozenFunctionalVirialMatchesEmptyBetaAffineTangent)
{
    EXPECT_NO_THROW(run(true, false, true));
}
TEST(FrozenFunctionalVirial, AssembleFrozenFunctionalVirialMatchesFrozenPrimalForRksFixedPbeSol)
{
    EXPECT_NO_THROW(run(false));
}
TEST(FrozenFunctionalVirial, AssembleFrozenFunctionalVirialMatchesFrozenPrimalForUksFermiDiracPbeSol)
{
    EXPECT_NO_THROW(run(true));
}
TEST(FrozenFunctionalVirial, AssembleFrozenFunctionalVirialMatchesFrozenPrimalForUksMp1PbeSol)
{
    EXPECT_NO_THROW(run(true, true));
}

TEST(FrozenFunctionalVirial, AssembleFrozenFunctionalVirialMatchesFrozenPrimalForRksFixedPz81)
{
    EXPECT_NO_THROW(run(false, false, false, cpu::xc::XCType::PZ81));
}

TEST(FrozenFunctionalVirial, AssembleFrozenFunctionalVirialMatchesFrozenPrimalForRksFixedSlaterPw92)
{
    EXPECT_NO_THROW(run(false, false, false, cpu::xc::XCType::SlaterPW92));
}

TEST(FrozenFunctionalVirial, AssembleFrozenFunctionalVirialMatchesFrozenPrimalForRksFermiDiracBlyp)
{
    EXPECT_NO_THROW(run(false, false, false, cpu::xc::XCType::BLYP));
}

TEST(FrozenFunctionalVirial, AssembleFrozenFunctionalVirialMatchesFrozenPrimalForUksFermiDiracBlyp)
{
    EXPECT_NO_THROW(run(true, false, false, cpu::xc::XCType::BLYP));
}

// Quantum ESPRESSO 7.6 pw.x, BLYP SCF, Gamma, native GTH-PBE, nosym/noinv,
// conv_thr=diago_thr_init=1e-12, ecutrho=4*ecutwfc, same dense and smooth grids.
// Si2 has 4/6 bands and H3 has 2/5 per spin (fixed/smeared). H3 uses
// tot_magnetization=1 for fixed and starting_magnetization=(mult-1)/3 otherwise.
// One final band sweep at each converged density avoids an SCF loop in the test.
TEST(FrozenFunctionalVirial, AssembleFrozenFunctionalVirialMatchesBlypStress)
{
    using electronic::Smearing;
    struct Pin
    {
        int mult;
        Smearing filling;
        double energy_ha;             // ! total energy / 2
        double minus_ts_ry;           // smearing contrib. (-TS)
        double moment;                // total magnetization
        std::array<double, 6> stress; // total stress [Ry/bohr³] converted to eV/Å³ (xx yy zz xy xz yz)
    };
    constexpr std::array<double, 6> h3{-0.05095316, 0.01503391, -0.04492913, 0.01593554, 0.00644363, 0.02358196};
    constexpr Pin pins[] = {
        {1,
         Smearing::none,
         -7.47413885,
         0,
         0,
         {0.06992781, 0.02590674, -0.04650744, 0.03274334, 0.00811743, -0.01203797}},
        {1,
         Smearing::gaussian,
         -7.55831571,
         -0.02196774,
         0,
         {-0.01629363, -0.01257509, -0.01119142, -0.00590284, -0.00525186, -0.00511506}},
        {1,
         Smearing::methfessel_paxton,
         -7.55279291,
         -0.00987312,
         0,
         {-0.01659111, -0.01255489, -0.01101973, -0.00574491, -0.00513067, -0.00499294}},
        {1,
         Smearing::fermi_dirac,
         -7.57656846,
         -0.06718591,
         0,
         {-0.01595758, -0.01250255, -0.01129609, -0.00680630, -0.00596160, -0.00555118}},
        {2, Smearing::none, -1.44714817, 0, 1, h3},
        {2, Smearing::gaussian, -1.44714817, 0, 1, h3},
        {2, Smearing::methfessel_paxton, -1.44714817, 0, 1, h3},
        {2,
         Smearing::fermi_dirac,
         -1.447478385,
         -0.00374947,
         0.97,
         {-0.05073188, 0.01475020, -0.04496769, 0.01572070, 0.00630591, 0.02338915}},
        {4, Smearing::methfessel_paxton, -1.44714817, 0, 1, h3},
    };
    // charge-density.hdf5 in pin order, one Gamma half-sphere per case.
    // MillerIndices, then real/imaginary parts of rhotot_g and rhodiff_g (zero for Si).
    using Tables = std::vector<xt::xarray<double>>;
    const auto densities = atv_test::Reference::load<Tables>("pw_blyp_density");
    ASSERT_EQ(densities.size(), std::size(pins));
    // Si2 needs the SCF trial orbitals for the final solve. Each wfc1.hdf5 row
    // holds MillerIndices followed by the real and imaginary parts of evc for each band.
    const auto trials = atv_test::Reference::load<Tables>("pw_blyp_trials");
    for (std::size_t index = 0; index < densities.size(); ++index)
    {
        SCOPED_TRACE(index);
        const auto& pin = pins[index];
        const bool spin = pin.mult != 1;
        const std::vector<Vec3> positions = spin ? std::vector<Vec3>{{1.2, 1.1, 1.0}, {2.1, 1.6, 1.3}, {1.6, 2.25, 1.8}}
                                                 : std::vector<Vec3>{{2., 2., 2.}, {3.8, 3.2, 3.}};
        cpu::Frame frame(spin ? 3 : 2);
        for (int i = 0; i < frame.nlocal(); ++i)
        {
            frame.span(kAtom_atomic_number)[i] = spin ? 1 : 14;
            frame.span(kAtom_x)[i] = positions[i][0];
            frame.span(kAtom_y)[i] = positions[i][1];
            frame.span(kAtom_z)[i] = positions[i][2];
        }
        auto cell = spin ? Mat3::diagonal(4.2, 4., 3.8) : Mat3::cubic(pin.filling == Smearing::none ? 4.2 : 6.);
        cell(0, 1) = 0.3;
        cell(0, 2) = 0.2;
        cell(1, 2) = 0.1;
        frame.box.set_cell(cell);
        auto potential = std::make_shared<cpu::pw::GthPseudopotential>(spin ? molrs::Element::H : molrs::Element::Si,
                                                                       spin ? "GTH-PBE-q1" : "GTH-PBE-q4");
        cpu::pw::PW method{{potential}, spin ? 6. : 12., cpu::xc::XCType::BLYP};
        method.set_convergence(1e-9);
        method.set_spin(spin, pin.mult);
        method.set_smearing(pin.filling, 0.02, 1);
        method.set_extra_bands(spin ? 3 : 2);
        const int grid = spin ? 72 : 40;
        PWSetup p;
        PWWorkspace ws;
        setup_pw_problem(frame, method.potentials(), method.ecut_ry(), method.k_points(), p, ws, {grid, grid, grid});
        const auto fields = expand_gamma(p.gv0, densities[index], 2);
        std::copy_n(fields.data(), p.gv0.g.size(), ws.rho_G.begin());
        if (spin)
        {
            ws.nspin = 2;
            ws.rho_spin_G = {ws.rho_G, ws.rho_G};
            for (int i = 0; i < p.gv0.count(); ++i)
            {
                ws.rho_spin_G[0][i] = (fields(0, i) + fields(1, i)) * 0.5;
                ws.rho_spin_G[1][i] = (fields(0, i) - fields(1, i)) * 0.5;
            }
        }
        else
        {
            const std::size_t count = pin.filling == Smearing::none ? 4 : 6;
            ws.wfc = expand_gamma(p.mesh.gv_k.front(), trials.at(index), count);
        }
        const auto bands = extract_final_bands(p.grid(), p.ions, p.mesh, ws.density(), ws.wfc, method, {});
        const EwaldSummation ionic(positions, p.ions.ionic_charges, frame.box);
        XCBuilder scratch;
        scratch.configure_spin(method);
        const auto tensor = assemble_frozen_functional_virial(p.ions, p.gv0, p.mesh.gv_k, p.mesh.kg.weights,
                                                              ws.density(), bands, method.xc(), ionic, scratch);
        const double minus_ts_ry = -method.degauss() * bands.auxiliary_entropy;
        EXPECT_NEAR(tensor.total.energy_ha + 0.5 * minus_ts_ry, pin.energy_ha, 1e-5);
        EXPECT_NEAR(minus_ts_ry, pin.minus_ts_ry, 1e-5);
        EXPECT_NEAR(bands.auxiliary_magnetization, pin.moment, 0.005);
        if (spin && pin.filling == Smearing::methfessel_paxton)
        {
            ASSERT_FALSE(bands.occupations.empty());
            EXPECT_LT(std::ranges::min(bands.occupations), 0);
            EXPECT_GT(std::ranges::max(bands.occupations), 1);
        }
        EXPECT_LE(tensor.max_antisymmetric_ha, 1e-9);
        constexpr std::array<int, 6> voigt{0, 4, 8, 1, 2, 5};
        for (std::size_t i = 0; i < voigt.size(); ++i)
        {
            const double stress = tensor.total.virial_ha[voigt[i]] * units::kHartreeInEv / frame.box.volume();
            EXPECT_NEAR(stress, pin.stress[i], 2e-3) << i;
            if (i >= 3)
            {
                ASSERT_GT(std::abs(pin.stress[i]), 2e-3);
                EXPECT_GT(stress * pin.stress[i], 0);
            }
        }
    }
}
