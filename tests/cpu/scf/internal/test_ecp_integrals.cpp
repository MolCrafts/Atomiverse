/// @file tests/cpu/scf/internal/test_ecp_integrals.cpp
/// @brief Unit tests of `cpu::scf::internal::EcpIntegrals`
///        (cpu/scf/internal/ecp_integrals.h): the semi-local ECP U matrix of
///        `matrix()` against external PySCF ECPscalar pins — the real def2-ECP
///        on iodine (case A) and a synthetic f-channel ECP (case B) — and
///        its symmetry. No SCF.
///
/// Pinned oracle: PySCF 2.14.0, run externally (never a test dependency).
///
/// U-matrix pins (case A, real def2-ECP on I; engine Cartesian AO basis):
///
///   mol = gto.M(atom="I 0 0 0; H 0 0 3.0", unit="Bohr", cart=True,
///               basis={"I":[[0,[1.0,1.0]],[1,[0.9,1.0]],[2,[0.8,1.0]]],
///                      "H":[[0,[0.5,1.0]],[3,[1.1,1.0]]]},
///               ecp={"I":"def2-svp"})
///   U = mol.intor("ECPscalar")
///
/// U-matrix pins (case B, SYNTHETIC f-projector channel — def2-ECP itself
/// carries projectors only up to l=2/d, so the high-l type-2 path is pinned
/// through a user-defined PySCF ECP):
///
///   ecpB = {"Na": [10, [[-1, [[],[],[[1.5,-3.0]],[],[],[],[]]],
///                       [3,  [[],[],[[1.0, 5.0]],[],[],[],[]]]]]}
///   mol = gto.M(atom="Na 0 0 0; H 0 0 3.2", unit="Bohr", cart=True,
///               basis={"Na":[[0,[1.0,1.0]]],
///                      "H":[[0,[0.8,1.0]],[1,[1.1,1.0]],[3,[0.9,1.0]]]},
///               ecp=ecpB)
///
/// AO-basis mapping: the engine emits one Cartesian AO per shell in libcint
/// component order with the shared per-l normalization phys_norm_l(alpha);
/// PySCF cart AOs for l >= 2 keep the bare-monomial angular norm, so the
/// PySCF matrix is rescaled per AO by D_i = sqrt(S_engine_ii / S_pyscf_ii)
/// (constant per shell) before pinning: U_pin = D U_pyscf D. Rescaled pins
/// below reproduce the engine matrix to ~3e-13 (asserted at 1e-10).

#include <gtest/gtest.h>

#include <vector>

#include <xtensor/containers/xtensor.hpp>

#include "atomiverse/cpu/scf/basis_data/basis_table.h"
#include "atomiverse/cpu/scf/basis_data/ecp_def2.h"
#include "atomiverse/cpu/scf/cart.h"
#include "atomiverse/cpu/scf/internal/cartesian_shell_pack.h"
#include "atomiverse/cpu/scf/internal/ecp_integrals.h"
#include "atomiverse/cpu/scf/native_integrals.h"

using namespace ATV;
using cpu::scf::basis_data::AtomEcp;
using cpu::scf::basis_data::EcpChannel;
using cpu::scf::basis_data::EcpGaussianTerm;
using cpu::scf::internal::EcpCenter;
using cpu::scf::internal::EcpIntegrals;

namespace
{

/// Append one shell (all Cartesian components) with raw coefficient 1.0 and
/// the engine's shared per-l physical normalization.
void add_shell(std::vector<cpu::scf::native::Shell>& shells, std::vector<std::vector<double>>& store, int l,
               double alpha, const double center[3])
{
    const double norm = cpu::scf::internal::contraction_norm(l, alpha);
    for (int cart = 0; cart < cpu::scf::n_cart_of(l); ++cart)
    {
        store.push_back({alpha, norm});
        cpu::scf::native::Shell s{};
        s.n_prim = 1;
        s.alpha = store.back().data();
        s.coeff = store.back().data() + 1;
        s.center[0] = center[0];
        s.center[1] = center[1];
        s.center[2] = center[2];
        s.l = l;
        s.cart = cart;
        shells.push_back(s);
    }
}

/// def2-ECP on I at the origin, probed by s/p/d shells on I and s/f shells
/// on a ghost H 3 Bohr up z (case A of the PySCF ECPscalar oracle).
/// AO order: 0 s(I) | 1-3 p(I) | 4-9 d(I) | 10 s(H) | 11-20 f(H).
struct IodineProbe
{
    std::vector<cpu::scf::native::Shell> shells;
    std::vector<std::vector<double>> store;

    IodineProbe()
    {
        store.reserve(32);
        const double ci[3] = {0.0, 0.0, 0.0};
        const double ch[3] = {0.0, 0.0, 3.0}; // Bohr
        add_shell(shells, store, 0, 1.0, ci);
        add_shell(shells, store, 1, 0.9, ci);
        add_shell(shells, store, 2, 0.8, ci);
        add_shell(shells, store, 0, 0.5, ch);
        add_shell(shells, store, 3, 1.1, ch);
    }

    [[nodiscard]] xt::xtensor<double, 2> u_matrix() const
    {
        const auto& table = cpu::scf::basis_data::ecp_def2();
        EcpIntegrals ints{shells, {EcpCenter{{0.0, 0.0, 0.0}, &table[53]}}};
        return ints.matrix();
    }
};

} // namespace

TEST(EcpIntegrals, MatrixMatchesPyscfForDef2EcpOnIodine)
{
    const IodineProbe probe;
    ASSERT_EQ(probe.shells.size(), 21u);
    const auto U = probe.u_matrix();

    const double tol = 1e-10;
    // AO order: 0 s(I) | 1-3 p(I) | 4-9 d(I) | 10 s(H) | 11-20 f(H).
    EXPECT_NEAR(U(0, 0), 14.570165990955642, tol);   // on-center s|s
    EXPECT_NEAR(U(0, 3), 0.0, tol);                  // s|pz parity zero
    EXPECT_NEAR(U(3, 3), 1.3153155891567683, tol);   // pz|pz
    EXPECT_NEAR(U(4, 4), 0.3781208959791853, tol);   // dxx|dxx
    EXPECT_NEAR(U(9, 9), 0.37812089597918547, tol);  // dzz|dzz
    EXPECT_NEAR(U(0, 10), 0.11733491248147881, tol); // s(I)|s(H) off-center
    EXPECT_NEAR(U(3, 10), 0.019185187897729716, tol);
    EXPECT_NEAR(U(10, 10), 0.0013777647564709125, tol); // s(H)|s(H)
    EXPECT_NEAR(U(0, 13), -0.0013508245615027352, tol); // s(I)|f_xxz(H)
    EXPECT_NEAR(U(13, 13), 8.033850652280492e-05, tol);
    EXPECT_NEAR(U(0, 20), -0.3171136281006726, tol);  // s(I)|f_zzz(H)
    EXPECT_NEAR(U(9, 20), -0.07169738211390235, tol); // dzz(I)|f_zzz(H)
    EXPECT_NEAR(U(20, 20), 0.027673825681968182, tol);
    EXPECT_NEAR(U(6, 16), 0.003952726519762412, tol); // dxz(I)|f_xzz(H)
    EXPECT_NEAR(U(4, 11), 0.0, tol);                  // dxx|f_xxy parity zero
}

TEST(EcpIntegrals, MatrixIsSymmetric)
{
    const IodineProbe probe;
    ASSERT_EQ(probe.shells.size(), 21u);
    const auto U = probe.u_matrix();
    for (int i = 0; i < 21; ++i)
    {
        for (int j = 0; j < i; ++j)
            EXPECT_DOUBLE_EQ(U(i, j), U(j, i));
    }
}

TEST(EcpIntegrals, MatrixMatchesPyscfForSyntheticFChannel)
{
    std::vector<cpu::scf::native::Shell> shells;
    std::vector<std::vector<double>> store;
    store.reserve(24);
    const double cx[3] = {0.0, 0.0, 0.0};
    const double ch[3] = {0.0, 0.0, 3.2}; // Bohr
    add_shell(shells, store, 0, 1.0, cx);
    add_shell(shells, store, 0, 0.8, ch);
    add_shell(shells, store, 1, 1.1, ch);
    add_shell(shells, store, 3, 0.9, ch);
    ASSERT_EQ(shells.size(), 15u);

    // Synthetic semi-local ECP: one f (l=3) projector + local U_L, exactly
    // the user-defined PySCF ECP of case B in the file header. The local channel
    // sits last (relabeled l = L = 4).
    const AtomEcp ecp{10,
                      {EcpChannel{3, {EcpGaussianTerm{2, 1.0, 5.0}}}, EcpChannel{4, {EcpGaussianTerm{2, 1.5, -3.0}}}}};
    EcpIntegrals ints{shells, {EcpCenter{{0.0, 0.0, 0.0}, &ecp}}};
    const auto U = ints.matrix();

    const double tol = 1e-10;
    // AO order: 0 s(X) | 1 s(H) | 2-4 p(H) | 5-14 f(H).
    EXPECT_NEAR(U(0, 0), -1.2958781931745214, tol); // local only (on-center)
    EXPECT_NEAR(U(1, 1), 0.0004686514516159109, tol);
    EXPECT_NEAR(U(1, 4), -0.000801415612588452, tol);
    EXPECT_NEAR(U(4, 4), 0.0014194674322348753, tol); // pz|pz, f projector
    EXPECT_NEAR(U(2, 2), 0.00017798145582986112, tol);
    EXPECT_NEAR(U(5, 5), 0.003135088563530394, tol); // f_xxx|f_xxx
    EXPECT_NEAR(U(13, 13), 0.014502453251252007, tol);
    EXPECT_NEAR(U(1, 14), -0.0016804706902401598, tol); // s|f_zzz
    EXPECT_NEAR(U(4, 14), 0.004922158586548874, tol);   // pz|f_zzz
    EXPECT_NEAR(U(14, 14), -0.06850139838965047, tol);  // f_zzz|f_zzz
    EXPECT_NEAR(U(1, 13), 0.0, tol);                    // parity zeros
    EXPECT_NEAR(U(2, 7), 0.0, tol);
}

// ── Analytic ECP integrals and nuclear derivatives vs checked-in PySCF pins ──
// Cartesian/spherical local and nonlocal energies, spatial bra derivatives,
// atom-resolved nuclear derivatives and fixed-density contractions. No SCF.
#include "../pins/ecp_derivatives.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/scf/basis_set.h"
#include "atomiverse/cpu/scf/internal/integrals.h"
#include <initializer_list>
#include <iomanip>
#include <sstream>
#include <string>
#include <xtensor-blas/xlinalg.hpp>
#include <xtensor/views/xview.hpp>

using cpu::scf::BasisSet;
using cpu::scf::internal::IntegralWorkspace;

namespace
{
// NOLINTNEXTLINE(readability-function-cognitive-complexity): one pass over the stored elements of three operators
void check_ecp_pins(const ecp_reference::Case& pin, std::initializer_list<int> parts = {0, 1, 2})
{
    cpu::Frame frame(pin.natm);
    for (int a = 0; a < pin.natm; ++a)
    {
        frame.span(kAtom_atomic_number)[a] = pin.z[a];
        frame.span(kAtom_x)[a] =
            units::convert(pin.xyz[std::size_t{3} * a], units::Length::Bohr, units::Length::Angstrom);
        frame.span(kAtom_y)[a] = units::convert(pin.xyz[3 * a + 1], units::Length::Bohr, units::Length::Angstrom);
        frame.span(kAtom_z)[a] = units::convert(pin.xyz[3 * a + 2], units::Length::Bohr, units::Length::Angstrom);
    }
    cpu::scf::AtomList atoms(frame);
    const auto centers = atoms.apply_ecp("def2-ECP");
    const cpu::scf::ShellList shells(atoms, BasisSet::Def2TZVPPD);
    ASSERT_EQ(shells.n_basis, pin.ncart);
    ASSERT_EQ(centers.size(), 1);
    EXPECT_EQ(centers[0].atom, pin.center);
    EXPECT_EQ(atoms.n_electrons, pin.natm == 1 ? 25 : 34);
    EXPECT_EQ(atoms.atoms[pin.center].Z, 25);
    xt::xtensor<double, 2> c2s;
    const auto overlap = IntegralWorkspace::overlap(shells, &c2s);
    ASSERT_EQ(c2s.shape(1), pin.nsph);
    const auto ct = xt::transpose(c2s);
    for (int part : parts)
    {
        auto potential = *centers[0].ecp;
        if (part == 1)
            potential.channels = {potential.channels.back()};
        if (part == 2)
            potential.channels.back().terms.clear();
        auto selected = centers;
        selected[0].ecp = &potential;
        cpu::scf::internal::EcpIntegrals engine(shells.shells, selected);
        const auto matrix = engine.matrix();
        const auto ip = engine.bra_derivative(0);
        const auto du = engine.nuclear_derivative(pin.natm, shells.atom_of);
        xt::xtensor<double, 2> sph = xt::linalg::dot(ct, xt::linalg::dot(matrix, c2s));
        xt::xtensor<double, 3> ips = xt::zeros<double>({3, pin.nsph, pin.nsph});
        xt::xtensor<double, 4> dus = xt::zeros<double>({pin.natm, 3, pin.nsph, pin.nsph});
        for (int d = 0; d < 3; ++d)
        {
            xt::xtensor<double, 2> block = xt::view(ip, d, xt::all(), xt::all());
            xt::view(ips, d, xt::all(), xt::all()) = xt::linalg::dot(ct, xt::linalg::dot(block, c2s));
            for (int a = 0; a < pin.natm; ++a)
            {
                block = xt::view(du, a, d, xt::all(), xt::all());
                xt::view(dus, a, d, xt::all(), xt::all()) = xt::linalg::dot(ct, xt::linalg::dot(block, c2s));
            }
        }
        double energy_error = 0;
        double derivative_error = 0;
        for (bool spherical : {false, true})
        {
            for (const auto& e : spherical ? pin.sph : pin.cart)
            {
                if (e.part != part)
                    continue;
                double value = 0.0;
                if (e.d == -1)
                {
                    value = spherical ? sph(e.i, e.j) : matrix(e.i, e.j);
                }
                else if (e.d < 3)
                {
                    value = spherical ? ips(e.d, e.i, e.j) : ip(e.d, e.i, e.j);
                }
                else
                {
                    const int a = (e.d - 3) / 3;
                    const int d = (e.d - 3) % 3;
                    value = spherical ? dus(a, d, e.i, e.j) : du(a, d, e.i, e.j);
                }
                ASSERT_TRUE(std::isfinite(value));
                auto& err = e.d == -1 ? energy_error : derivative_error;
                err = std::max(err, std::abs(value - e.value));
            }
            const int n = spherical ? pin.nsph : pin.ncart;
            const auto& density = spherical ? pin.density_sph : pin.density_cart;
            for (int a = 0; a < pin.natm; ++a)
            {
                for (int d = 0; d < 3; ++d)
                {
                    double contraction = 0;
                    for (int i = 0; i < n; ++i)
                    {
                        for (int j = 0; j < n; ++j)
                            contraction += density[i * n + j] * (spherical ? dus(a, d, i, j) : du(a, d, i, j));
                    }
                    EXPECT_NEAR(contraction, pin.gradient[(part * pin.natm + a) * 3 + d], 3e-6)
                        << "part=" << part << " atom=" << a << " axis=" << d;
                }
            }
        }
        EXPECT_LE(energy_error, 1e-8) << "part=" << part;
        EXPECT_LE(derivative_error, 3e-6) << "part=" << part;
        const auto measured = [](double x) {
            std::ostringstream os;
            os << std::scientific << std::setprecision(17) << x;
            return os.str();
        };
        ::testing::Test::RecordProperty("energy_error_part_" + std::to_string(part), measured(energy_error));
        ::testing::Test::RecordProperty("derivative_error_part_" + std::to_string(part), measured(derivative_error));
        for (int d = 0; d < 3; ++d)
        {
            for (int i = 0; i < pin.ncart; ++i)
            {
                for (int j = 0; j < pin.ncart; ++j)
                {
                    double sum = 0;
                    for (int a = 0; a < pin.natm; ++a)
                        sum += du(a, d, i, j);
                    ASSERT_NEAR(sum, 0, 1e-12);
                }
            }
        }
    }
}
} // namespace

TEST(EcpIntegrals, NuclearDerivativeMatchesPySCFMethylIodidePins)
{
    // Part 0 (the full potential) is the sum of parts 1 and 2 and is checked
    // by the open-shell iodine case; the five-atom case checks the local and
    // semi-local channels only, to stay inside the unit-test time budget.
    check_ecp_pins(ecp_reference::cases()[0], {1, 2});
}
TEST(EcpIntegrals, NuclearDerivativeMatchesPySCFOpenShellIodinePins) { check_ecp_pins(ecp_reference::cases()[1]); }

TEST(EcpIntegrals, NuclearDerivativeMatchesOffCenterGShell)
{
    // PySCF 2.15.1, Cartesian Th 0 0 0 (Stuttgart RSC ECP60), H 0 0 2 Bohr,
    // spin 1, unit coefficients. For g_zzzz the z derivative needs h_zzzzz,
    // the last raised component. D = sqrt(105 / int1e_ovlp[15,15]).
    std::vector<cpu::scf::native::Shell> shells;
    std::vector<std::vector<double>> store;
    const double th[3] = {0.0, 0.0, 0.0};
    const double h[3] = {0.0, 0.0, 2.0};
    add_shell(shells, store, 0, 1.0, th);
    add_shell(shells, store, 4, 0.8, h);
    const auto family = cpu::scf::internal::default_orbital_ecp(BasisSet::Def2mTZVP);
    const auto& core = cpu::scf::EcpPotential::family_table(family).at(90);
    EcpIntegrals engine(shells, {EcpCenter{{0.0, 0.0, 0.0}, &core, 0}});
    std::vector<int> owners(shells.size(), 1);
    owners[0] = 0;
    const auto du = engine.nuclear_derivative(2, owners);
    // dU/dz_H in Ha/Bohr from -D ip[2,15,0] and -2 D^2 ip[2,15,15], ip = ECPscalar_ipnuc.
    EXPECT_NEAR(du(1, 2, 15, 0), -118.46585763013596, 1e-10);
    EXPECT_NEAR(du(1, 2, 15, 15), -1299.8622435727725, 1e-10);
}

TEST(EcpIntegrals, NuclearDerivativeKeepsCoincidentAtomOwners)
{
    // The production basis builder must preserve identity even when the
    // coordinates coincide; exercise its copy/move ownership too.
    cpu::Frame frame(2);
    frame.span(kAtom_atomic_number)[0] = 53;
    frame.span(kAtom_atomic_number)[1] = 53;
    cpu::scf::AtomList atoms(frame);
    const auto real_centers = atoms.apply_ecp("def2-ECP");
    ASSERT_EQ(real_centers.size(), 2);
    EXPECT_EQ(real_centers[0].atom, 0);
    EXPECT_EQ(real_centers[1].atom, 1);
    const cpu::scf::ShellList original(atoms, BasisSet::Def2TZVPPD);
    auto copied = original;
    const auto moved = std::move(copied);
    ASSERT_EQ(moved.atom_of.size(), original.shells.size());
    ASSERT_EQ(moved.atom_of.size() % 2, 0);
    for (std::size_t i = 0; i < moved.atom_of.size(); ++i)
        EXPECT_EQ(moved.atom_of[i], i < moved.atom_of.size() / 2 ? 0 : 1);

    const double alpha = 0.7;
    const double coeff = 1.0;
    std::vector<cpu::scf::native::Shell> shells(2);
    for (int i = 0; i < 2; ++i)
    {
        shells[i] = {1, &alpha, &coeff, {0.3, -0.2, 0.1}, 0, 0};
    }
    cpu::scf::basis_data::AtomEcp potential;
    potential.n_core = 0;
    potential.channels = {{0, {{2, 1.2, 0.7}}}, {-1, {{2, 0.9, -0.4}}}};
    const std::vector<cpu::scf::internal::EcpCenter> centers = {{{-0.4, 0.6, 0.2}, &potential, 2}};
    cpu::scf::internal::EcpIntegrals ecp(shells, centers);
    std::vector<int> owners{0, 1};
    const auto du = ecp.nuclear_derivative(3, owners);
    const auto ip = ecp.bra_derivative(0);
    // Both call orders reuse the same derivative workspace. Returned values
    // own their storage, so a consumer cannot corrupt subsequent assembly.
    auto returned = ecp.bra_derivative(0);
    returned.fill(0.0);
    const auto repeated = ecp.nuclear_derivative(3, owners);
    EXPECT_EQ(xt::amax(xt::abs(repeated - du))(), 0.0);
    EXPECT_GT(std::abs(ip(0, 0, 0)), 1e-5);
    EXPECT_NEAR(du(0, 0, 0, 1), -ip(0, 0, 1), 1e-13);
    EXPECT_NEAR(du(1, 0, 0, 1), -ip(0, 1, 0), 1e-13);
    EXPECT_NEAR(du(0, 0, 0, 0), -2 * ip(0, 0, 0), 1e-13);
    EXPECT_DOUBLE_EQ(du(1, 0, 0, 0), 0);
    owners[0] = -1;
    EXPECT_THROW(ecp.nuclear_derivative(3, owners), std::invalid_argument);
    owners[0] = 0;
    auto invalid_centers = centers;
    invalid_centers[0].atom = -1;
    cpu::scf::internal::EcpIntegrals invalid(shells, invalid_centers);
    EXPECT_THROW(invalid.nuclear_derivative(3, owners), std::invalid_argument);

    // Two selected ECP centers at the same position still have separate
    // nuclear owners. ipnuc sums both potentials; iprinv selects only one.
    auto two_centers = centers;
    two_centers.push_back(centers[0]);
    two_centers[1].atom = 1;
    cpu::scf::internal::EcpIntegrals combined(shells, two_centers);
    cpu::scf::internal::EcpIntegrals second(shells, {two_centers[1]});
    const auto both = combined.nuclear_derivative(3, owners);
    const xt::xtensor<double, 4> separate = ecp.nuclear_derivative(3, owners) + second.nuclear_derivative(3, owners);
    EXPECT_LT(xt::amax(xt::abs(both - separate))(), 1e-13);
}
