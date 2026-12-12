/// @file tests/cpu/scf/internal/test_ecp_integrals.cpp
/// @brief Unit tests of `cpu::scf::internal::EcpIntegrals`
///        (cpu/scf/internal/ecp_integrals.h): the semi-local ECP U matrix of
///        `matrix()` against external PySCF ECPscalar pins — the real def2-ECP
///        on iodine (probe A) and a synthetic f-channel ECP (probe B) — and
///        its symmetry. No SCF.
///
/// Pinned oracle: PySCF 2.14.0, run externally (never a test dependency).
///
/// U-matrix pins (probe A, real def2-ECP on I; engine Cartesian AO basis):
///
///   mol = gto.M(atom="I 0 0 0; H 0 0 3.0", unit="Bohr", cart=True,
///               basis={"I":[[0,[1.0,1.0]],[1,[0.9,1.0]],[2,[0.8,1.0]]],
///                      "H":[[0,[0.5,1.0]],[3,[1.1,1.0]]]},
///               ecp={"I":"def2-svp"})
///   U = mol.intor("ECPscalar")
///
/// U-matrix pins (probe B, SYNTHETIC f-projector channel — def2-ECP itself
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

#include "atomiverse/core/gto.h"
#include "atomiverse/cpu/scf/basis_data/basis_table.h"
#include "atomiverse/cpu/scf/basis_data/ecp_def2.h"
#include "atomiverse/cpu/scf/cart.h"
#include "atomiverse/cpu/scf/internal/ecp_integrals.h"
#include "atomiverse/cpu/scf/native_integrals.h"

using namespace ATV;
using cpu::scf::basis_data::AtomEcp;
using cpu::scf::basis_data::EcpChannel;
using cpu::scf::basis_data::EcpGaussianTerm;
using cpu::scf::internal::EcpCenter;
using cpu::scf::internal::EcpIntegrals;

namespace {

/// Append one shell (all Cartesian components) with raw coefficient 1.0 and
/// the engine's shared per-l physical normalization.
void add_shell(std::vector<cpu::scf::native::Shell>& shells,
               std::vector<std::vector<double>>& store, int l, double alpha,
               const double center[3]) {
    double norm = 0.0;
    switch (l) {
    case 0:
        norm = phys_norm_s(alpha);
        break;
    case 1:
        norm = phys_norm_p(alpha);
        break;
    case 2:
        norm = phys_norm_d(alpha);
        break;
    default:
        norm = phys_norm_f(alpha);
        break;
    }
    for (int cart = 0; cart < cpu::scf::n_cart_of(l); ++cart) {
        store.push_back({alpha, norm});
        cpu::scf::native::Shell s;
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
/// on a ghost H 3 Bohr up z (probe A of the PySCF ECPscalar oracle).
/// AO order: 0 s(I) | 1-3 p(I) | 4-9 d(I) | 10 s(H) | 11-20 f(H).
struct IodineProbe {
    std::vector<cpu::scf::native::Shell> shells;
    std::vector<std::vector<double>> store;

    IodineProbe() {
        store.reserve(32);
        const double ci[3] = {0.0, 0.0, 0.0};
        const double ch[3] = {0.0, 0.0, 3.0}; // Bohr
        add_shell(shells, store, 0, 1.0, ci);
        add_shell(shells, store, 1, 0.9, ci);
        add_shell(shells, store, 2, 0.8, ci);
        add_shell(shells, store, 0, 0.5, ch);
        add_shell(shells, store, 3, 1.1, ch);
    }

    xt::xtensor<double, 2> u_matrix() const {
        const auto& table = cpu::scf::basis_data::ecp_def2();
        EcpIntegrals ints{shells, {EcpCenter{{0.0, 0.0, 0.0}, &table[53]}}};
        return ints.matrix();
    }
};

} // namespace

TEST(EcpIntegrals, MatrixMatchesPyscfForDef2EcpOnIodine) {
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

TEST(EcpIntegrals, MatrixIsSymmetric) {
    const IodineProbe probe;
    ASSERT_EQ(probe.shells.size(), 21u);
    const auto U = probe.u_matrix();
    for (int i = 0; i < 21; ++i)
        for (int j = 0; j < i; ++j)
            EXPECT_DOUBLE_EQ(U(i, j), U(j, i));
}

TEST(EcpIntegrals, MatrixMatchesPyscfForSyntheticFChannel) {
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
    // the user-defined PySCF ECP of probe B in the file header. The local channel
    // sits last (relabeled l = L = 4).
    const AtomEcp ecp{10,
                      {EcpChannel{3, {EcpGaussianTerm{2, 1.0, 5.0}}},
                       EcpChannel{4, {EcpGaussianTerm{2, 1.5, -3.0}}}}};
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
