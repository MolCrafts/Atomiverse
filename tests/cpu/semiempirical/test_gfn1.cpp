/// @file tests/cpu/semiempirical/test_gfn1.cpp
/// @brief Unit tests of `cpu::semiempirical::GFN1` (cpu/semiempirical/gfn1.h):
///        the refusals of `launch()` (unsupported element,
///        incompatible spin) and its published energy.
///        Table pins in basis_data/test_gfn1_tables.cpp.

#include <algorithm>
#include <array>
#include <cmath>
#include <initializer_list>
#include <limits>
#include <numbers>
#include <stdexcept>

#include <gtest/gtest.h>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/neighbor/frame_pairs.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/semiempirical/gfn1.h"

#include "../../../src/cpu/semiempirical/gfn1_geometry.h"
#include "../../../src/cpu/semiempirical/gfn_born.h"
#include "cpu/semiempirical/qm_molecule_helpers.h"

using namespace ATV;
using namespace ATV::cpu::semiempirical;

namespace qm = atv_test::semiempirical;

TEST(GFN1, ConstructorRejectsInvalidTemperature)
{
    for (double t : {-1., std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
        EXPECT_THROW((GFN1{0, 1, t}), std::invalid_argument);
}

TEST(GFN1, ConstructorStartsColdWithEmptyDiagnostics)
{
    const GFN1 g;
    EXPECT_EQ(g.electronic_temperature(), 0.);
    EXPECT_TRUE(g.last_occupations().empty());
    EXPECT_TRUE(g.last_orbital_energies().empty());
    EXPECT_TRUE(std::isnan(g.last_homo_lumo_gap()));
    EXPECT_TRUE(g.last_charges().empty());
    EXPECT_EQ(g.last_electron_count(), 0.);
    EXPECT_EQ(g.last_entropy(), 0.);
    EXPECT_TRUE(std::isnan(g.last_internal_energy()));
    EXPECT_TRUE(std::isnan(g.last_energy()));
}

namespace
{
constexpr std::array kFormamideZ{6, 8, 1, 7, 1, 1};
constexpr std::array<std::array<double, 3>, 6> kFormamideAngstrom{
    {{0, 0, 0}, {1.22, .04, -.03}, {-.51, -.976, .08}, {-.736, 1.12, .02}, {-.205, 1.98, -.12}, {-1.732, 1.04, .06}}};

// xtb 6.8.0 --gfn 1 --alpb <solvent> --grad --acc 0.01 --etemp 300
// --chrg <charge>, XYZ in Angstrom, 1 M gas and solution. Freeze the
// Mulliken charges from "charges" to test Gsolv without a second SCC solve.
// At 2e-7 e SCF convergence and eight charge decimals, the acceptance
// limit of 1e-4 eV covers both the charge and printed energy precision.
template <std::size_t N>
void check_solvent(const std::array<int, N>& z, const std::array<std::array<double, 3>, N>& xyz, int charge,
                   std::string_view solvent, const std::array<double, N>& mulliken, double gsolv)
{
    cpu::Frame frame(N);
    std::array<double, N> excess{};
    for (std::size_t i = 0; i < N; ++i)
    {
        frame.span(kAtom_x)[i] = xyz[i][0];
        frame.span(kAtom_y)[i] = xyz[i][1];
        frame.span(kAtom_z)[i] = xyz[i][2];
        excess[i] = -mulliken[i];
    }
    cpu::semiempirical::internal::Gfn1System sys;
    cpu::semiempirical::internal::prepare_basis(sys, z.data(), N, charge, 1);
    cpu::NeighborList<> list(5., .01);
    cpu::FramePairs pairs(frame, list);
    cpu::semiempirical::internal::update_geometry(sys, pairs.context(), frame.span(kAtom_x), frame.span(kAtom_y),
                                                  frame.span(kAtom_z), z.data(), 1.);
    cpu::semiempirical::internal::GfnBorn model(cpu::semiempirical::internal::AlpbFit::gfn1, solvent, N);
    model.update(pairs.context(), z, sys.xyz, false);
    EXPECT_NEAR(model.energy(excess) * units::kHartreeInEv, gsolv * units::kHartreeInEv, 1e-4);
}
} // namespace

TEST(Gfn1Alpb, EnergyIncludesCm5SurfaceAndHydrogenBondingOnFormamide)
{
    check_solvent(kFormamideZ, kFormamideAngstrom, 0, "water",
                  {.46677871, -.60632410, .02539414, -.45024823, .28429114, .28010833}, -.020691703253);
}

TEST(Gfn1Alpb, EnergyUsesPhosphorusAndSulfurSolventColumns)
{
    // Same reference command as above with --acc 0.0001.
    check_solvent<5>({15, 16, 1, 1, 1},
                     {{{0, 0, 0}, {.12, -.08, 1.94}, {1.31, .03, -.53}, {-.62, 1.18, -.44}, {-.71, -1.11, -.48}}}, 0,
                     "water", {.08725721, -.29108045, .06374902, .06649330, .07358091}, -.004678031085);
}

TEST(Gfn1Alpb, EnergyIncludesShapeTermOnHydronium)
{
    constexpr std::array<std::array<double, 3>, 4> xyz{
        {{0, 0, .12}, {.98, .04, -.18}, {-.55, .822, -.16}, {-.50, -.806, -.22}}};
    check_solvent<4>({8, 1, 1, 1}, xyz, 1, "water", {-.57409585, .53007582, .52318079, .52083924}, -.138601895051);
    check_solvent<4>({8, 1, 1, 1}, xyz, 1, "acetone", {-.59000943, .53579123, .52830539, .52591282}, -.143078071749);
}

TEST(GFN1, LastBondOrdersResolvesAllBenzeneSeparations)
{
    // tblite 0.8.0, GFN1-xTB, neutral singlet at 300 K, accuracy 0.0001,
    // xyz [Angstrom] below divided by 0.529177210903. The first carbon
    // and hydrogen rows of bond-orders give the four angular separations
    // of each block. Keep even the entries omitted by xtb 6.8.0 --wbo.
    constexpr std::array cc{0., 1.441817570461083, 0.000765881038672, 0.113991759811031};
    constexpr std::array ch{0.975087275062890, 0.001394014080132, 0.009362050186689, 0.000130406647444};
    constexpr std::array hh{0., 0.002814762845595, 0.000497242212191, 0.000313454366002};
    cpu::Frame frame(12);
    for (int i = 0; i < 12; ++i)
    {
        const double angle = (i % 6) * std::numbers::pi / 3;
        const double radius = i < 6 ? 1.397 : 2.48;
        frame.span(kAtom_atomic_number)[i] = i < 6 ? 6 : 1;
        frame.span(kAtom_x)[i] = radius * std::cos(angle);
        frame.span(kAtom_y)[i] = radius * std::sin(angle);
        frame.span(kAtom_z)[i] = 0.;
    }
    GFN1 method(0, 1, 300);
    method.set_convergence(2e-9);
    method.calc_energy(frame);
    const auto orders = method.last_bond_orders();
    ASSERT_EQ(orders.size(), 144U);
    EXPECT_NEAR(method.last_energy(), -15.894223955150906 * units::kHartreeInEv, 1e-4);
    const auto occupancy = method.last_occupations();
    ASSERT_EQ(occupancy.size(), 36U);
    for (std::size_t i = 0; i < occupancy.size(); ++i)
        EXPECT_NEAR(occupancy[i], i < 15 ? 2. : 0., 1e-6);
    for (int i = 0; i < 12; ++i)
    {
        EXPECT_NEAR(method.last_charges()[i], i < 6 ? -0.029092635049685 : 0.029092635049685, 1e-4);
        for (int j = 0; j < 12; ++j)
        {
            const int d = std::abs(i % 6 - j % 6);
            const auto& row = (i < 6) != (j < 6) ? ch : (i < 6 ? cc : hh);
            EXPECT_NEAR(orders[i * 12 + j], row[std::min(d, 6 - d)], 1e-5);
            EXPECT_EQ(orders[i * 12 + j], orders[j * 12 + i]);
        }
    }
}

TEST(GFN1, LastBondOrdersUsesThermalOccupations)
{
    // tblite 0.8.0 GFN1-xTB, neutral make_water() in Angstrom divided by
    // 0.529177210903, accuracy 0.0001, 10000 K with SI kB / 27.211386245988
    // in Eh/K. The absolute 1e-5 limit includes the 2e-9 e SCC uncertainty.
    auto frame = qm::make_water();
    GFN1 method(0, 1, 10000);
    method.set_convergence(2e-9);
    method.calc_energy(frame);
    const auto orders = method.last_bond_orders();
    ASSERT_EQ(orders.size(), 9U);
    EXPECT_NEAR(method.last_occupations()[4], 0.009681445232644, 1e-6);
    EXPECT_NEAR(method.last_energy(), -5.769281989371814 * units::kHartreeInEv, 1e-4);
    constexpr std::array charges{-0.662849829822169, 0.331454319342680, 0.331395510481290};
    for (int i = 0; i < 3; ++i)
        EXPECT_NEAR(method.last_charges()[i], charges[i], 1e-4);
    EXPECT_NEAR(orders[1], 0.892154736386081, 1e-5);
    EXPECT_NEAR(orders[2], 0.892199239654195, 1e-5);
    EXPECT_NEAR(orders[5], 0.000476687153883, 1e-5);
}

TEST(GFN1, LastBondOrdersIncludesTripletSpinDensity)
{
    // xtb 6.8.0 --gfn 1 --wbo --uhf 2 --acc 0.0001 --etemp 0, 300 or 10000 K,
    // neutral O2 along x, 1.21 Angstrom. wbo entry 1,2 includes both spins.
    auto frame = qm::make_h2(1.21);
    frame.span(kAtom_atomic_number)[0] = frame.span(kAtom_atomic_number)[1] = 8;
    for (double temperature : {0., 300., 10000.})
    {
        GFN1 method(0, 3, temperature);
        method.set_convergence(2e-9);
        method.calc_forces(frame);
        ASSERT_EQ(method.last_bond_orders().size(), 4U);
        EXPECT_NEAR(method.last_bond_orders()[1], temperature == 10000. ? 1.901150346873672 : 2., 1e-5);
    }
}

namespace
{
// xtb 6.8.0 (103e542), neutral singlets, XYZ in Angstrom below.
// --gfn 1 --grad --etemp 300 --json --acc 0.0001 --iterations 500 --norestart.
// TOTAL ENERGY [Eh], charges [e] and gradient [Eh/Bohr]. Convert the
// negative gradient to signed forces before applying the absolute limits.
struct HalideSite
{
    int z;
    std::array<double, 3> xyz;
    double charge;
    std::array<double, 3> gradient;
};

void check_halide(int electrons, double energy, std::initializer_list<HalideSite> sites)
{
    cpu::Frame frame(static_cast<int>(sites.size()));
    frame.box = cpu::Box::cubic(30.);
    int i = 0;
    for (const auto& site : sites)
    {
        frame.span(kAtom_tag)[i] = i + 1;
        frame.span(kAtom_atomic_number)[i] = site.z;
        frame.span(kAtom_x)[i] = site.xyz[0];
        frame.span(kAtom_y)[i] = site.xyz[1];
        frame.span(kAtom_z)[i] = site.xyz[2];
        ++i;
    }
    GFN1 method(0, 1, 300);
    method.set_convergence(2e-9);
    method.set_max_iter(500);
    method.calc_forces(frame);
    EXPECT_NEAR(method.last_energy(), energy * units::kHartreeInEv, 1e-4);
    EXPECT_NEAR(method.last_electron_count(), electrons, 1e-9);
    ASSERT_EQ(method.last_charges().size(), sites.size());
    i = 0;
    for (const auto& site : sites)
    {
        SCOPED_TRACE(i);
        EXPECT_NEAR(method.last_charges()[i], site.charge, 1e-4);
        int k = 0;
        for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
        {
            EXPECT_NEAR(frame.span(key)[i], -site.gradient[k] * units::kHartreePerBohrInEvPerAngstrom, 1e-3);
            ++k;
        }
        ++i;
    }
}
} // namespace

TEST(GFN1, CalcForcesMatchesMethylBromide)
{
    check_halide(
        14, -7.603279902913,
        {
            {6, {0, 0, 0}, -0.01050683, {-6.6189335061855E-03, -3.7654979978990E-03, 3.7497533335272E-04}},
            {35, {0.07, -0.05, 1.96}, -0.08767628, {2.3633726226645E-03, 6.1333532605733E-04, 5.8266697840369E-03}},
            {1, {1.03, 0.02, -0.36}, 0.03188602, {3.2611293082624E-03, -8.7613067754782E-04, -3.5814902050243E-04}},
            {1, {-0.52, 0.9, -0.33}, 0.03282158, {-1.1189514548077E-03, 2.8811518167364E-03, -2.6606025422717E-03}},
            {1, {-0.49, -0.88, -0.4}, 0.03347551, {2.1133830300663E-03, 1.1471415326532E-03, -3.1828935546155E-03}},
        });
}

TEST(GFN1, CalcForcesMatchesMethylIodide)
{
    check_halide(
        14, -7.668846705078,
        {
            {6, {0, 0, 0}, -0.05498896, {-5.8103913283310E-03, -3.8349041130657E-03, 3.8031178361210E-03}},
            {53, {0.07, -0.05, 2.15}, -0.03153788, {1.5975383444895E-03, 8.1853784192488E-04, -2.6590029729390E-03}},
            {1, {1.03, 0.02, -0.36}, 0.02803381, {4.3018856919106E-03, -9.1057074755701E-04, 9.2695583543225E-04}},
            {1, {-0.52, 0.9, -0.33}, 0.02886864, {-1.6866140362796E-03, 3.7624681550742E-03, -6.7065825140521E-04}},
            {1, {-0.49, -0.88, -0.4}, 0.02962439, {1.5975813282104E-03, 1.6446886362371E-04, -1.4004124472091E-03}},
        });
}

TEST(GFN1, CalcForcesMatchesBromoiodomethane)
{
    check_halide(
        20, -11.000022331010,
        {
            {6, {0, 0, 0}, 0.04654049, {-2.1915578627094E-04, -3.0663361132094E-03, -1.6406301806609E-03}},
            {53, {0.07, -0.05, 2.15}, -0.01866283, {5.2717390891742E-03, 7.5718184385228E-04, -3.1051091109817E-03}},
            {35, {1.83, 0.02, -0.66}, -0.08663238, {-2.3480301959149E-03, -1.1255676263380E-03, 7.0087506903706E-03}},
            {1, {-0.52, 0.9, -0.33}, 0.02911772, {-3.3051939920697E-03, 4.1328791364001E-03, -5.6216411309073E-04}},
            {1, {-0.49, -0.88, -0.4}, 0.02963700, {6.0064088508141E-04, -6.9815724070496E-04, -1.7008472856374E-03}},
        });
}

TEST(GFN1, CalcForcesMatchesMethylIodideWater)
{
    check_halide(
        22, -13.438821188172,
        {
            {6, {0, 0, 0}, -0.06927674, {-5.7914366660597E-03, -3.8891508336272E-03, 3.3466901021290E-03}},
            {53, {0.07, -0.05, 2.15}, -0.03654869, {1.7189305411031E-03, 6.5161894502264E-04, -2.8560094361165E-03}},
            {8, {0.2, -0.12, 5.14}, -0.63561453, {-1.7138310025709E-03, -2.7282942627201E-02, -1.5475024111090E-02}},
            {1, {0.91, 0.51, 5.34}, 0.33547985, {-6.9984716333011E-03, 1.4021396864048E-02, 8.2030782262266E-03}},
            {1, {-0.5, 0.45, 5.49}, 0.33624596, {8.5772178335970E-03, 1.3603768908665E-02, 6.3243287099218E-03}},
            {1, {1.03, 0.02, -0.36}, 0.02243745, {4.2465606620080E-03, -9.3032659408783E-04, 1.4403645951685E-03}},
            {1, {-0.52, 0.9, -0.33}, 0.02192313, {-1.6438125430318E-03, 3.6778282299369E-03, -7.6307630395918E-05}},
            {1, {-0.49, -0.88, -0.4}, 0.02535358, {1.6048428082554E-03, 1.4780710724367E-04, -9.0712045584397E-04}},
        });
}

TEST(GFN1, BuildRejectsSolventWithoutNeighborList)
{
    auto frame = qm::make_h2();
    cpu::Context context;
    GFN1 method;
    method.set_solvation(ALPB{"water"});
    EXPECT_THROW(method.build({context, frame}), std::invalid_argument);
}

TEST(GFN1, BuildRejectsHalogenBondsWithoutNeighborList)
{
    auto frame = qm::make_water();
    frame.span(kAtom_atomic_number)[1] = 35;
    cpu::Context context;
    GFN1 method;
    qm::expect_throw_has<std::invalid_argument>([&] { method.build({context, frame}); }, {"halogen", "NeighborList"});
}

TEST(Gfn1, PrepareBasisOrdersBromineAndIodineShells)
{
    // Grimme et al., JCTC 2017, GFN1 Br 4s4p4d and I 5s5p5d.
    namespace detail = cpu::semiempirical::internal;
    detail::Gfn1System sys;
    const int z[] = {35, 53};
    detail::prepare_basis(sys, z, 2, 0, 1);
    ASSERT_EQ(sys.n_sh, 6);
    EXPECT_EQ(sys.n_ao, 18);
    EXPECT_EQ(sys.n_occ, 7);
    constexpr std::array offsets{0, 1, 4};
    constexpr std::array electrons{2., 5., 0.};
    for (int atom : {0, 1})
    {
        for (int l : {0, 1, 2})
        {
            const auto& shell = sys.sh[3 * atom + l];
            EXPECT_EQ(shell.atom, atom);
            EXPECT_EQ(shell.l, l);
            EXPECT_EQ(sys.el[atom]->pqn[l], 4 + atom);
            EXPECT_EQ(shell.ao0, 9 * atom + offsets[l]);
            EXPECT_EQ(shell.n0, electrons[l]);
            EXPECT_TRUE(shell.valence);
        }
    }
}

TEST(GFN1, LaunchRejectsUnsupportedElement)
{
    GFN1 g;
    auto frame = qm::make_h2();
    frame.span(kAtom_atomic_number)[1] = 36;
    cpu::Context ctx;
    g.build({ctx, frame});
    qm::expect_throw_has<std::runtime_error>([&] { g.launch({ctx, frame, 0, 0}); },
                                             {"unsupported element Z=36", "H/B/C/N/O/F/Si/P/S/Cl/Br/I"});
}

TEST(GFN1, LaunchRejectsHalogensOnLattice)
{
    for (int z : {9, 17, 35, 53})
    {
        auto frame = qm::make_h2();
        frame.span(kAtom_atomic_number)[1] = z;
        cpu::Context ctx;
        GFN1 method(0, 1, 300, DftbBoundary::lattice);
        method.build({ctx, frame});
        qm::expect_throw_has<std::invalid_argument>([&] { method.launch({ctx, frame, 0, 0}); },
                                                    {"GFN1 lattice", "cluster boundary"});
    }
}

TEST(GFN1, LaunchRejectsIncompatibleSpin)
{
    auto f = qm::make_h2();
    cpu::Context ctx;
    // H2 has four spatial orbitals. Seven electrons cannot form a quartet.
    for (auto [charge, mult] : {std::pair{0, -1}, {0, 0}, {0, 2}, {0, 5}, {-5, 4}, {1, 1}})
    {
        GFN1 g(charge, mult);
        g.build({ctx, f});
        EXPECT_THROW(g.launch({ctx, f, 0, 0}), std::invalid_argument);
    }
}

TEST(GFN1, LaunchPublishesFiniteNegativeEnergy)
{
    {
        auto f = qm::make_h2();
        f.box = cpu::Box{};
        cpu::FramePairs pairs(f, 3., cpu::NeighborListMode::Full);
        auto& ctx = pairs.context().runtime;
        GFN1 g;
        g.build({ctx, f});
        g.launch({ctx, f, 0, 0});
        EXPECT_TRUE(std::isfinite(g.last_energy()));
        EXPECT_LT(g.last_energy(), 0.0);
        EXPECT_NEAR(f.meta.get(kEnergy), g.last_energy(), 1e-12);
    }
    {
        auto f = qm::make_ch4();
        f.box = cpu::Box{};
        cpu::FramePairs pairs(f, 3., cpu::NeighborListMode::Full);
        auto& ctx = pairs.context().runtime;
        GFN1 g;
        g.build({ctx, f});
        g.launch({ctx, f, 0, 0});
        EXPECT_TRUE(std::isfinite(g.last_energy()));
        EXPECT_LT(g.last_energy(), 0.0);
    }
}

TEST(GFN1, LaunchRejectsElectronCountsOutsideBasis)
{
    auto f = qm::make_h2();
    cpu::Context ctx;
    for (int charge : {4, -8})
    {
        GFN1 g(charge);
        g.build({ctx, f});
        EXPECT_THROW(g.launch({ctx, f, 0, 0}), std::invalid_argument);
    }
}

TEST(Gfn1, UpdateGeometryRefreshesMatricesInPlace)
{
    auto f = qm::make_water();
    cpu::semiempirical::internal::Gfn1System sys;
    const int* z = f.span(kAtom_atomic_number);
    cpu::semiempirical::internal::prepare_basis(sys, z, f.nlocal(), 0, 1);
    StorageReal* x = f.span(kAtom_x);
    const auto saved = x[1];
    const auto* overlap = sys.S.data();
    const auto* hamiltonian = sys.H0.data();
    const auto* gamma = sys.gamma.data();
    const int h = sys.atom_sh0[1];
    const int ao = sys.sh[h].ao0;
    cpu::FramePairs pairs(f, 3., cpu::NeighborListMode::Full);
    auto refresh = [&] {
        cpu::semiempirical::internal::update_geometry(sys, pairs.context(), x, f.span(kAtom_y), f.span(kAtom_z), z, 1.);
        EXPECT_EQ(overlap, sys.S.data());
        EXPECT_EQ(hamiltonian, sys.H0.data());
        EXPECT_EQ(gamma, sys.gamma.data());
        return std::array{sys.S(0, ao), sys.H0(0, ao), sys.gamma[h]};
    };
    const auto initial = refresh();
    x[1] += 0.1;
    const auto displaced = refresh();
    x[1] = saved;
    const auto restored = refresh();
    for (std::size_t i = 0; i < initial.size(); ++i)
    {
        EXPECT_NE(displaced[i], initial[i]);
        EXPECT_NEAR(restored[i], initial[i], 1e-12);
    }
}

TEST(Gfn1, UpdateGeometryLimitsCoordinationButRetainsCoulombTail)
{
    namespace detail = cpu::semiempirical::internal;
    detail::Gfn1System sys;
    const int z[] = {1, 1};
    auto f = qm::make_h2(13.);
    f.box = cpu::Box{};
    cpu::FramePairs pairs(f, 15., cpu::NeighborListMode::Full);
    StorageReal* x = f.span(kAtom_x);
    const StorageReal zero[] = {0, 0};
    detail::prepare_basis(sys, z, 2, 0, 3);
    detail::update_geometry(sys, pairs.context(), x, zero, zero, z, 1.);
    EXPECT_GT(sys.cn[0], 0);
    x[1] = 14;
    detail::update_geometry(sys, pairs.context(), x, zero, zero, z, 1.);
    EXPECT_EQ(sys.cn[0], 0);
    EXPECT_EQ(sys.cn[1], 0);
    EXPECT_GT(sys.gamma[sys.atom_sh0[1]], 0);
}

TEST(Gfn1, PrepareBasisCountsThirdPeriodOrbitalsAndValenceElectrons)
{
    namespace detail = cpu::semiempirical::internal;
    detail::Gfn1System sys;
    const int z[] = {15, 16, 1};
    detail::prepare_basis(sys, z, 3, 0, 1);
    ASSERT_EQ(sys.n_sh, 8);
    EXPECT_EQ(sys.n_ao, 20);
    EXPECT_EQ(sys.n_occ, 6);
    for (int first : {0, 3})
    {
        EXPECT_EQ(sys.sh[first].prim.size(), 6u);
        EXPECT_EQ(sys.sh[first + 1].prim.size(), 6u);
        const auto& d = sys.sh[first + 2];
        EXPECT_EQ(d.prim.size(), 4u);
        EXPECT_EQ(d.nao, 5);
        EXPECT_EQ(d.n0, 0.);
        EXPECT_TRUE(d.valence);
    }
}

TEST(Gfn1, PrepareBasisAssignsHalogenShellsAndElectronExcessParameters)
{
    // Grimme et al., JCTC 2017. The GFN1 cubic coefficient uses positive charge.
    namespace detail = cpu::semiempirical::internal;
    detail::Gfn1System sys;
    const int z[] = {9, 17};
    detail::prepare_basis(sys, z, 2, 0, 1);
    ASSERT_EQ(sys.n_sh, 5);
    EXPECT_EQ(sys.n_ao, 13);
    EXPECT_EQ(sys.n_occ, 7);
    EXPECT_EQ(sys.sh[2].ao0, 4);
    for (int first : {0, 2})
    {
        const auto& s = sys.sh[first];
        const auto& p = sys.sh[first + 1];
        EXPECT_EQ(s.prim.size(), 6u);
        EXPECT_EQ(p.prim.size(), 6u);
        EXPECT_EQ(s.n0, 2.);
        EXPECT_EQ(p.n0, 5.);
        EXPECT_TRUE(s.valence);
        EXPECT_TRUE(p.valence);
        EXPECT_DOUBLE_EQ(s.gam3, first == 0 ? -0.1615037 : -0.1);
        EXPECT_EQ(s.gam3, p.gam3);
    }
    EXPECT_DOUBLE_EQ(sys.sh[1].hardness, 0.788194 * 0.9172648);
    EXPECT_DOUBLE_EQ(sys.sh[3].hardness, 0.519712 * 0.5518159);
    const auto& d = sys.sh[4];
    EXPECT_DOUBLE_EQ(d.hardness, 0.519712);
    EXPECT_EQ(d.prim.size(), 4u);
    EXPECT_EQ(d.nao, 5);
    EXPECT_EQ(d.n0, 0.);
    EXPECT_TRUE(d.valence);
}

TEST(Gfn1Basis, HscalePairIncludesValenceAndPolarizationCouplingsToD)
{
    // GFN1 Hamiltonian, Grimme et al. JCTC 2017. Equal electronegativities
    // isolate the shell constants. Polarization uses a separate mean.
    namespace basis = cpu::semiempirical::internal::basis;
    const auto& p = basis::element_row(15);
    const auto& s = basis::element_row(16);
    const auto& h = basis::element_row(1);
    EXPECT_DOUBLE_EQ(basis::hscale_pair(p, 0, p, 2), 1.925);
    EXPECT_DOUBLE_EQ(basis::hscale_pair(s, 2, s, 1), 2.125);
    EXPECT_DOUBLE_EQ(basis::hscale_pair(p, 2, p, 2), 2.);
    EXPECT_DOUBLE_EQ(basis::hscale_pair(s, 2, h, 1), 2.425);
    EXPECT_DOUBLE_EQ(basis::hscale_pair(h, 1, p, 2), 2.425);
    const auto& f = basis::element_row(9);
    const auto& cl = basis::element_row(17);
    EXPECT_DOUBLE_EQ(basis::hscale_pair(f, 1, cl, 2), 2.125 * (1. - 0.007 * 0.82 * 0.82));
    EXPECT_DOUBLE_EQ(basis::hscale_pair(p, 2, s, 2), 2. * (1. - 0.007 * 0.39 * 0.39));
}

TEST(Gfn1Basis, KshellRejectsUnknownAngularMomentum)
{
    namespace basis = cpu::semiempirical::internal::basis;
    EXPECT_THROW(basis::kshell(0, 3), std::invalid_argument);
    EXPECT_THROW(basis::kshell(-1, 2), std::invalid_argument);
}

TEST(GFN1, LastDipoleIncludesAtomicMomentsOnWater)
{
    // tblite 0.8.0 Calculator("GFN1-xTB"), Result.get("dipole") [e Bohr].
    // Neutral singlet, 0 K, accuracy 5e-4, max-iter 250, zero field.
    // make_water() with the last H at z = 0.10 Angstrom, scaled by
    // 1.8897261245650618 Bohr/Angstrom. Component tolerance 1e-5 e Bohr.
    constexpr std::array reference{0.686047943408, 0.881487099256, 0.094783559060};
    auto frame = qm::make_water();
    frame.span(kAtom_z)[2] = 0.1;
    GFN1 method;
    method.calc_energy(frame);
    const auto dipole = method.last_dipole();
    for (int k = 0; k < 3; ++k)
        EXPECT_NEAR(dipole[k], reference[k], 1e-5);

    frame.span(kAtom_atomic_number)[0] = 36;
    EXPECT_THROW(method.calc_forces(frame), std::runtime_error);
    EXPECT_THROW((void)method.last_dipole(), std::logic_error);
}

TEST(GFN1, LastDipoleUsesConvergedFormamideDensityWithAndWithoutField)
{
    // tblite 0.8.0 Calculator("GFN1-xTB"), Result.get("dipole") [e Bohr].
    // Neutral singlet at 0 K, accuracy 5e-4, max-iter 250. kFormamideAngstrom
    // scaled by 1.8897261245650618 Bohr/Angstrom. The second calculation
    // adds "electric-field" (0, 0.001, 0.002) Eh/(e Bohr).
    constexpr std::array zero_field{-1.942397452013, 0.537585160182, -0.039554243397};
    constexpr std::array in_field{-1.946673146324, 0.550253717836, -0.032376642332};
    cpu::Frame frame(6);
    for (int a = 0; a < frame.nlocal(); ++a)
    {
        frame.span(kAtom_atomic_number)[a] = kFormamideZ[a];
        frame.span(kAtom_x)[a] = kFormamideAngstrom[a][0];
        frame.span(kAtom_y)[a] = kFormamideAngstrom[a][1];
        frame.span(kAtom_z)[a] = kFormamideAngstrom[a][2];
    }
    GFN1 method;
    method.calc_forces(frame);
    const auto initial = method.last_dipole();
    method.set_electric_field({0., 0.001, 0.002});
    EXPECT_THROW((void)method.last_dipole(), std::logic_error);
    method.calc_energy(frame);
    const auto polarized = method.last_dipole();
    for (int k = 0; k < 3; ++k)
    {
        EXPECT_NEAR(initial[k], zero_field[k], 1e-5);
        EXPECT_NEAR(polarized[k], in_field[k], 1e-5);
    }
}

TEST(GFN1, SetElectricFieldUsesInputOriginForIon)
{
    // Translating H2+ by 1 Angstrom along F costs -Q F dot displacement.
    // The transverse field breaks the reflection symmetry of the bond.
    auto frame = qm::make_h2();
    GFN1 method{1, 2};
    method.set_electric_field({0., 0., 0.002});
    method.calc_energy(frame);
    const double initial = method.last_energy();
    const auto dipole = method.last_dipole();
    frame.span(kAtom_z)[0] = frame.span(kAtom_z)[1] = 1.;
    method.calc_forces(frame);
    constexpr double net = 0.002 * units::kHartreePerBohrInEvPerAngstrom;
    EXPECT_NEAR(method.last_energy() - initial, -net, 1e-8);
    const auto translated = method.last_dipole();
    EXPECT_NEAR(translated[0], dipole[0], 1e-7);
    EXPECT_NEAR(translated[1], dipole[1], 1e-7);
    EXPECT_NEAR(translated[2] - dipole[2], units::kAngstromInBohr, 1e-7);
    EXPECT_NEAR(frame.span(kAtom_fz)[0] + frame.span(kAtom_fz)[1], net, 1e-8);
}

TEST(GFN1, CalcForcesMatchesStaticFieldsInBothDirections)
{
    // tblite 0.8.0 Calculator("GFN1-xTB"), neutral singlet H2O, 0 K, max-iter 250.
    // O (0,0,0), H (0.96,0,0), H (-0.24,0.93,0.10) Angstrom, same origin throughout.
    // add("electric-field", F) in atomic units. Accuracy 5e-4 (1e-8 e RMS,
    // here max shell residual 1e-8 e), checked again at 5e-5. Result energy
    // relative to F=0 [eV], charges [e], negative gradient [eV/Angstrom].
    // 27.211386245988 eV/Eh and 1.8897261245650618 Bohr/Angstrom.
    struct Reference
    {
        std::array<double, 3> field;
        double shift;
        double charge[3];
        double force[3][3];
    };
    constexpr Reference cases[] = {{{0.002, 0., 0.},
                                    -0.03750370999,
                                    {-0.669267601, 0.336904830, 0.332362770},
                                    {{0.044281268, 0.480201205, 0.051634538},
                                     {-0.010910227, -0.161791824, -0.017396970},
                                     {-0.033371041, -0.318409381, -0.034237568}}},
                                   {{-0.002, 0., 0.},
                                    0.03716889860,
                                    {-0.665650154, 0.331206842, 0.334443312},
                                    {{0.173138116, 0.491563269, 0.052856265},
                                     {-0.051020866, -0.152887653, -0.016439533},
                                     {-0.122117250, -0.338675616, -0.036416733}}},
                                   {{0., 0.001, 0.002},
                                    -0.02919979200,
                                    {-0.668894531, 0.333855973, 0.335038559},
                                    {{0.105704842, 0.455840626, -0.048948587},
                                     {-0.029097546, -0.135008668, 0.034466000},
                                     {-0.076607296, -0.320831958, 0.014482587}}},
                                   {{0., -0.001, -0.002},
                                    0.02908980932,
                                    {-0.666028314, 0.334263646, 0.331764668},
                                    {{0.112536421, 0.515729107, 0.153119363},
                                     {-0.033811652, -0.179741348, -0.068351931},
                                     {-0.078724769, -0.335987759, -0.084767432}}}};
    auto frame = qm::make_water();
    frame.span(kAtom_z)[2] = 0.1;
    GFN1 method;
    method.calc_energy(frame);
    const double zero = method.last_energy();
    for (const auto& ref : cases)
    {
        SCOPED_TRACE(::testing::PrintToString(ref.field));
        method.set_electric_field(ref.field);
        method.calc_forces(frame);
        EXPECT_NEAR(method.last_energy() - zero, ref.shift, 1e-4);
        ASSERT_EQ(method.last_charges().size(), 3u);
        for (int a = 0; a < 3; ++a)
        {
            EXPECT_NEAR(method.last_charges()[a], ref.charge[a], 1e-4);
            EXPECT_NEAR(frame.span(kAtom_fx)[a], ref.force[a][0], 1e-3);
            EXPECT_NEAR(frame.span(kAtom_fy)[a], ref.force[a][1], 1e-3);
            EXPECT_NEAR(frame.span(kAtom_fz)[a], ref.force[a][2], 1e-3);
        }
    }
}
