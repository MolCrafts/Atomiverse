/// @file cpu/scf/internal/integral_derivatives.cpp
/// @brief Analytic derivatives of molecular integrals w.r.t. nuclear positions.
///
/// Uses the angular momentum raising formula for derivatives:
///   d/dA_d <a|O|b> = 2*alpha_a * <a+1_d|O|b> - a_d * <a-1_d|O|b>
///
/// where <a+1_d| bumps angular momentum on center A in direction d by 1,
/// and <a-1_d| lowers it by 1 (vanishes if a_d == 0).
///
/// For two-center integrals, translational invariance gives d/dB = -d/dA.
/// Nuclear attraction has an additional term from the nuclear position.
///
/// Supports any l <= kMaxL (s, p, d shells) through the generic
/// primitive helpers in `native::`.
///
/// References:
///   Obara & Saika, JCP 84, 3963 (1986) -- recurrence relations
///   Szabo & Ostlund, Appendix C -- RHF gradient formulas
///   Helgaker, Jorgensen, Olsen, Ch. 9 -- molecular gradients

#include "atomiverse/cpu/scf/internal/integral_derivatives.h"
#include "atomiverse/core/gto.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/scf/cart.h"
#include "atomiverse/cpu/scf/internal/core_derivatives.h"
#include "atomiverse/cpu/scf/internal/shell_pair.h"
#include "atomiverse/cpu/scf/native_integrals.h"
#include "nuclear_recurrence.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <utility>
#include <vector>
#include <xtensor-blas/xlinalg.hpp>

namespace ATV {
namespace cpu {
namespace scf {

/// @brief Get Cartesian angular momentum exponents for a shell.
/// @details Decodes `sh.cart` (the per-shell-block index 0..n_cart_of(l)-1)
///   into `(l_x, l_y, l_z)` using the canonical libcint/PySCF enumeration
///   in `fill_cart_comps`. Supports any l ≤ kMaxL.
static inline void cart_exponents(const native::Shell& sh, int a_out[3]) {
    int comps[kMaxNCart][3];
    fill_cart_comps(sh.l, comps);
    a_out[0] = comps[sh.cart][0];
    a_out[1] = comps[sh.cart][1];
    a_out[2] = comps[sh.cart][2];
}

// ── Primitive-level derivative helpers ───────────────────────────────

/// @brief Derivative of primitive nuclear attraction w.r.t. center A (Gaussian center).
///
/// d/dA_d V(a,b) = 2*alpha_a * V(a+1_d, b) - a_d * V(a-1_d, b)
///
/// V is computed via native::nuclear_prim for a single nucleus.
/// The -Z_C prefactor is NOT included; caller must multiply.
///
/// @param a_ang Cartesian angular momenta on A [3].
/// @param b_ang Cartesian angular momenta on B [3].
/// @param gamma Sum of exponents.
/// @param alpha_a Exponent on center A.
/// @param A Center A position [3].
/// @param alpha_b Exponent on center B.
/// @param B Center B position [3].
/// @param C Nuclear position [3].
/// @param dV_dA Output: dV/dA in each direction [3].
void nuclear_deriv_prim_center_general(const int a_ang[3], const int b_ang[3],
                                       double alpha_a, const double A[3],
                                       double alpha_b, const double B[3],
                                       const double C[3], double dV_dA[3]) {
    const double gamma = alpha_a + alpha_b;
    const double mu = alpha_a * alpha_b / gamma;
    const double R2_AB = (A[0] - B[0]) * (A[0] - B[0])
                         + (A[1] - B[1]) * (A[1] - B[1])
                         + (A[2] - B[2]) * (A[2] - B[2]);
    const double K_AB = std::exp(-mu * R2_AB);

    double P[3], PA[3], PB[3], PC[3];
    for (int dd = 0; dd < 3; ++dd) {
        P[dd] = (alpha_a * A[dd] + alpha_b * B[dd]) / gamma;
        PA[dd] = P[dd] - A[dd];
        PB[dd] = P[dd] - B[dd];
        PC[dd] = P[dd] - C[dd];
    }

    for (int d = 0; d < 3; ++d) {
        int a_plus[3] = {a_ang[0], a_ang[1], a_ang[2]};
        a_plus[d] += 1;
        double V_plus =
            native::nuclear_prim(a_plus, b_ang, gamma, PA, PB, PC, K_AB);

        double result = 2.0 * alpha_a * V_plus;

        if (a_ang[d] > 0) {
            int a_minus[3] = {a_ang[0], a_ang[1], a_ang[2]};
            a_minus[d] -= 1;
            double V_minus =
                native::nuclear_prim(a_minus, b_ang, gamma, PA, PB, PC, K_AB);
            result -= a_ang[d] * V_minus;
        }

        dV_dA[d] = result;
    }
}

/// @brief Derivative of nuclear attraction w.r.t. nuclear position C.
///
/// The nucleus C appears in the Coulomb potential |r-C|^{-1}.
/// d/dC_d V(a,b;C) is computed by finite difference of the McMurchie-Davidson
/// R integrals w.r.t. C. Equivalently:
///   d/dC_d V = -d/dP_d V (for the P-C dependence only, keeping K_AB constant)
///
/// For the McMurchie-Davidson scheme:
///   V = (2pi/gamma) K_AB sum_{tuv} E[t]E[u]E[v] R^0_{tuv}(P-C)
///
/// d/dC_d only affects R^0_{tuv} via its PC dependence:
///   dR^0_{tuv}/dC_d = -dR^0_{tuv}/dPC_d = -(R^0_{t+delta_dx, u+delta_dy, v+delta_dz})
///     at next order = -R^0 with shifted index
///
/// Actually, the simplest correct approach: dV/dC_d = -dV/dP_d (for R dependence).
/// But dV/dP_d acts on both E and R. For the nuclear derivative w.r.t. C:
///   dV/dC_d = -(2pi/gamma) K_AB sum_{tuv} E[t]E[u]E[v] * dR^0_{tuv}/dPC_d
/// where dR^0_{tuv}/dPC_d = R^0_{t+delta_dx, u+delta_dy, v+delta_dz} (at the bumped index).
///
/// More precisely: R^0_{tuv} depends on PC, and the derivative is:
///   dR^0_{0,0,0}/dPC_d = R^1_{1_d, 0, 0} (via the downward recurrence)
///   But since we build R^0 from R^m, a cleaner way is:
///     dR^0_{tuv}/dC_d = -R^0_{t+delta_d(x), u+delta_d(y), v+delta_d(z)}  -- NO, this is wrong.
///
/// The correct way: from dV_pq^C/dC_d, the result is:
///   dV/dC_d = (2pi/gamma) K_AB sum_{tuv} E[t]E[u]E[v] * R^0_{t+delta_dx, u+delta_dy, v+delta_dz}
/// where delta_dx = (d==0), etc. This comes from differentiating the Hermite Coulomb integral
/// R^0_{tuv}(T) w.r.t. C_d.
///
/// Actually, the simplest and most correct formula uses translational invariance:
/// For a two-center integral V^C_ab summed over C:
///   d(total V)/dC_d = (contribution from C as a Gaussian center if C hosts a shell)
///                   + (contribution from C as a nuclear charge center)
///
/// The nuclear contribution dV_pq^C/dC_d has already been derived. We compute it
/// via a direct formula using Boys functions.
void nuclear_deriv_prim_nuc_general(const int a_ang[3], const int b_ang[3],
                                    double alpha_a, const double A[3],
                                    double alpha_b, const double B[3],
                                    const double C[3], double dV_dC[3]) {
    const double gamma = alpha_a + alpha_b;
    const double mu = alpha_a * alpha_b / gamma;
    const double R2_AB = (A[0] - B[0]) * (A[0] - B[0])
                         + (A[1] - B[1]) * (A[1] - B[1])
                         + (A[2] - B[2]) * (A[2] - B[2]);
    const double K_AB = std::exp(-mu * R2_AB);

    double P[3], PA[3], PB[3], PC[3];
    for (int dd = 0; dd < 3; ++dd) {
        P[dd] = (alpha_a * A[dd] + alpha_b * B[dd]) / gamma;
        PA[dd] = P[dd] - A[dd];
        PB[dd] = P[dd] - B[dd];
        PC[dd] = P[dd] - C[dd];
    }

    // The derivative dV/dC_d of the McMurchie-Davidson nuclear integral
    // w.r.t. nuclear position C is obtained by differentiating R^0_{tuv}:
    //   dR^0_{tuv}/dC_d = -dR^0_{tuv}/dPC_d
    // where dR^0_{tuv}/dPC_d involves the next-order R integrals.
    //
    // For the complete integral:
    //   V = (2pi/gamma) K_AB sum_{tuv} E[t]E[u]E[v] R^0_{tuv}
    //
    //   dV/dC_d = -(2pi/gamma) K_AB sum_{tuv} E[t]E[u]E[v] R^0_{t+d_x, u+d_y, v+d_z}
    //   where d_x = (d==0), d_y = (d==1), d_z = (d==2).
    //
    // This requires R^0 built to one higher order in direction d.
    // We implement this by evaluating V with a bumped angular momentum
    // on a fictitious direction, using the identity:
    //   dV/dC_d = -(2pi/gamma) K_AB sum_{tuv} E[t]E[u]E[v] R^0_{t+d_x, u+d_y, v+d_z}
    //
    // This equals: -V_prim(a_ang, b_ang + delta_d) evaluated with
    //   modified E coefficients for the b side... Actually this is not quite right.
    //
    // Simpler: just use the translational invariance of the total integral.
    // For a given nucleus C:
    //   d/dA_d V_C + d/dB_d V_C + d/dC_d V_C = 0  (translational invariance)
    // so:
    //   d/dC_d V_C = -(d/dA_d V_C + d/dB_d V_C)
    //
    // d/dA_d V_C uses angular momentum raising on center A.
    // d/dB_d V_C uses angular momentum raising on center B.
    // This is the cleanest approach.

    // Compute d/dA_d V_C (raising on center A)
    double dV_dA[3];
    for (int d = 0; d < 3; ++d) {
        int a_plus[3] = {a_ang[0], a_ang[1], a_ang[2]};
        a_plus[d] += 1;
        double V_plus =
            native::nuclear_prim(a_plus, b_ang, gamma, PA, PB, PC, K_AB);
        double result = 2.0 * alpha_a * V_plus;
        if (a_ang[d] > 0) {
            int a_minus[3] = {a_ang[0], a_ang[1], a_ang[2]};
            a_minus[d] -= 1;
            double V_minus =
                native::nuclear_prim(a_minus, b_ang, gamma, PA, PB, PC, K_AB);
            result -= a_ang[d] * V_minus;
        }
        dV_dA[d] = result;
    }

    // Compute d/dB_d V_C (raising on center B)
    double dV_dB[3];
    for (int d = 0; d < 3; ++d) {
        int b_plus[3] = {b_ang[0], b_ang[1], b_ang[2]};
        b_plus[d] += 1;
        double V_plus =
            native::nuclear_prim(a_ang, b_plus, gamma, PA, PB, PC, K_AB);
        double result = 2.0 * alpha_b * V_plus;
        if (b_ang[d] > 0) {
            int b_minus[3] = {b_ang[0], b_ang[1], b_ang[2]};
            b_minus[d] -= 1;
            double V_minus =
                native::nuclear_prim(a_ang, b_minus, gamma, PA, PB, PC, K_AB);
            result -= b_ang[d] * V_minus;
        }
        dV_dB[d] = result;
    }

    // Translational invariance: dV/dC = -(dV/dA + dV/dB)
    for (int d = 0; d < 3; ++d) {
        dV_dC[d] = -(dV_dA[d] + dV_dB[d]);
    }
}

static std::vector<int>
build_shell_to_atom_from_integrals(const internal::IntegralView& integrals) {
    const int n = integrals.n_basis;
    const int natm = static_cast<int>(integrals.atoms.size());
    std::vector<int> shell_to_atom(n, -1);

    for (int mu = 0; mu < n; ++mu) {
        const auto& sh = integrals.shells[mu];
        for (int a = 0; a < natm; ++a) {
            const double dx = sh.center[0] - integrals.atoms[a].pos[0];
            const double dy = sh.center[1] - integrals.atoms[a].pos[1];
            const double dz = sh.center[2] - integrals.atoms[a].pos[2];
            if (dx * dx + dy * dy + dz * dz < 1e-20) {
                shell_to_atom[mu] = a;
                break;
            }
        }
    }

    return shell_to_atom;
}

/// @brief Shell-center → atom index. Centers are Bohr and come from the
///        same Frame, so equality is bit-exact.
static std::vector<int> shell_owner(const std::vector<native::Shell>& shells,
                                    const std::vector<native::Atom>& atoms,
                                    int n_shell, const char* who) {
    const int natm = static_cast<int>(atoms.size());
    std::vector<int> owner(static_cast<std::size_t>(n_shell), -1);
    for (int i = 0; i < n_shell; ++i) {
        const double* c = shells[static_cast<std::size_t>(i)].center;
        for (int a = 0; a < natm; ++a) {
            const double* p = atoms[static_cast<std::size_t>(a)].pos;
            if (c[0] == p[0] && c[1] == p[1] && c[2] == p[2]) {
                owner[static_cast<std::size_t>(i)] = a;
                break;
            }
        }
        if (owner[static_cast<std::size_t>(i)] < 0)
            throw std::runtime_error(std::string(who) + ": shell "
                                     + std::to_string(i)
                                     + " center has no matching atom");
    }
    return owner;
}

/// @brief dO^sph[A,d] = c2sᵀ · dO^cart[A,d] · c2s. `c2s` is (n_cart, n_sph).
static xt::xtensor<double, 4>
deriv_to_spherical(const xt::xtensor<double, 4>& d_cart,
                   const xt::xtensor<double, 2>& c2s) {
    // Each spherical AO has support only on its own Cartesian shell.
    // Keep every nonzero coefficient of the stored transform, including
    // normalization, in Cartesian order for both sides of the product.
    const int n_cart = static_cast<int>(c2s.shape(0));
    const int n_sph = static_cast<int>(c2s.shape(1));
    std::vector<std::vector<std::pair<int, double>>> columns(n_sph);
    for (int j = 0; j < n_sph; ++j)
        for (int k = 0; k < n_cart; ++k)
            if (c2s(k, j) != 0.0)
                columns[j].emplace_back(k, c2s(k, j));

    const int natm = static_cast<int>(d_cart.shape(0));
    xt::xtensor<double, 4> d_sph = xt::empty<double>({natm, 3, n_sph, n_sph});
#ifdef _OPENMP
#pragma omp parallel
#endif
    {
        // One row of C^T dO per worker. The right product then reads
        // only the entries used by its output column.
        std::vector<double> row(n_cart);
#ifdef _OPENMP
#pragma omp for collapse(3) schedule(static)
#endif
        for (int a = 0; a < natm; ++a)
            for (int d = 0; d < 3; ++d)
                for (int i = 0; i < n_sph; ++i) {
                    std::fill(row.begin(), row.end(), 0.0);
                    for (const auto& [k, coeff] : columns[i])
                        for (int l = 0; l < n_cart; ++l)
                            row[l] += coeff * d_cart(a, d, k, l);
                    for (int j = 0; j < n_sph; ++j) {
                        double sum = 0;
                        for (const auto& [l, coeff] : columns[j])
                            sum += row[l] * coeff;
                        d_sph(a, d, i, j) = sum;
                    }
                }
    }
    return d_sph;
}

// ── Main entry point ─────────────────────────────────────────────────

namespace {
// Nuclear derivatives of pVp, without -Z. Each spatial derivative
// changes sign for a displacement of its Gaussian centre.
void pvp_prim_deriv(const int i[3], const int j[3], double a, const double* A,
                    double b, const double* B, const double* C, double da[3],
                    double db[3], double dc[3]) {
    using namespace internal::nuclear;
    const double z = a + b;
    double p[3], rr = 0;
    int la = 0, lb = 0;
    for (int t = 0; t < 3; ++t) {
        p[t] = (a * A[t] + b * B[t]) / z;
        rr += (A[t] - B[t]) * (A[t] - B[t]);
        la += i[t];
        lb += j[t];
        da[t] = db[t] = 0;
    }
    const double factor = 2 * units::pi / z * std::exp(-a * b / z * rr);
    integrate(
        lb + 2, la + lb + 3, z, p, A, B, C, factor,
        [&](const Recurrence& root) {
            const auto v = root.moments(i, j);
            double mixed[3];
            for (int t = 0; t < 3; ++t)
                mixed[t] = didj(root.g[t], i[t], j[t], a, b);
            for (int t = 0; t < 3; ++t) {
                const int y = (t + 1) % 3, w = (t + 2) % 3;
                const auto& h = root.g[t];
                const double va = di(h, i[t], j[t], a),
                             vb = dj(h, i[t], j[t], b);
                const double other = v[y] * v[w];
                // Differentiate the matching dot-product leg twice on one
                // centre, and the two transverse legs once on that centre.
                const double transverse = mixed[y] * v[w] + v[y] * mixed[w];
                da[t] -= dj_lapi(h, i[t], j[t], a, b) * other + va * transverse;
                db[t] -= di_lapj(h, i[t], j[t], a, b) * other + vb * transverse;
            }
        });
    for (int t = 0; t < 3; ++t)
        dc[t] = -(da[t] + db[t]);
}
} // namespace

IntegralDerivPack::IntegralDerivPack(const internal::IntegralView& ipack) {
    const int natm = static_cast<int>(ipack.atoms.size());
    // Build the Cartesian derivative blocks in the engine's Cartesian AO count
    // (== shells.size()); for a spherical pack these are sandwiched down to the
    // spherical AO count at the end of the constructor. Equals ipack.n_basis
    // for a Cartesian-convention pack (no sandwich).
    const int n_basis = ipack.n_ao_cart();

    this->n_atoms = natm;
    this->n_basis = n_basis;
    dS = xt::zeros<double>({(int)natm, (int)3, n_basis, n_basis});
    dT = xt::zeros<double>({(int)natm, (int)3, n_basis, n_basis});
    dV = xt::zeros<double>({(int)natm, (int)3, n_basis, n_basis});
    dV_nuc = xt::zeros<double>({(int)natm, (int)3});

    // Reuse the shell list already resolved in the internal::IntegralWorkspace — same
    // normalization, same ordering as the SCF path, works for any l.
    const auto& shells = ipack.shells;
    const auto& atoms = ipack.atoms;

    // Shell → atom mapping via shell-center vs atom-position match.
    // Both are in Bohr and constructed from the same Frame positions,
    // so bit-exact equality holds.
    const std::vector<int> shell_to_atom =
        shell_owner(shells, atoms, n_basis, "cpu::scf::IntegralDerivPack");

    // ── 1e integral derivatives ──────────────────────────────────────

    // Compute all Cartesian components together. Each worker owns both
    // triangles of its shell pairs, including the operator term on every
    // nucleus. Gaussian and operator centers can refer to the same atom.
    const auto blocks = blocks_from_shells(shells);
    const int count = static_cast<int>(blocks.size());
#pragma omp parallel
    {
        std::vector<double> core, overlap;
#pragma omp for schedule(dynamic)
        for (int a = 0; a < count; ++a) {
            const auto& A = blocks[a];
            for (int b = 0; b <= a; ++b) {
                const auto& B = blocks[b];
                const int n = A.n_cart * B.n_cart;
                core.resize((14 + 3 * natm) * n);
                overlap.resize(3 * n);
                internal::CoreDerivatives::cartesian_pair(
                    A, B, atoms, core.data(), overlap.data());
                for (int u = 0; u < A.n_cart; ++u) {
                    const int i = A.ao_start + u;
                    const int ai = shell_to_atom[i];
                    for (int v = 0; v < B.n_cart; ++v) {
                        const int j = B.ao_start + v;
                        if (j > i)
                            break;
                        const int aj = shell_to_atom[j];
                        const int k = u * B.n_cart + v;
                        for (int d = 0; d < 3; ++d) {
                            const auto add = [&](auto& matrix, int atom,
                                                 double value) {
                                matrix(atom, d, i, j) += value;
                                if (i != j)
                                    matrix(atom, d, j, i) += value;
                            };
                            // S and T are invariant under joint translation.
                            if (ai != aj) {
                                add(dS, ai, overlap[d * n + k]);
                                add(dS, aj, -overlap[d * n + k]);
                                add(dT, ai, core[(2 + d) * n + k]);
                                add(dT, aj, -core[(2 + d) * n + k]);
                            }
                            add(dV, ai, core[(8 + d) * n + k]);
                            add(dV, aj, core[(11 + d) * n + k]);
                            for (int c = 0; c < natm; ++c)
                                add(dV, c, core[(14 + 3 * c + d) * n + k]);
                        }
                    }
                }
            }
        }
    }

    // ── Nuclear repulsion derivative ─────────────────────────────────
    // V_nuc = sum_{A<B} Z_A * Z_B / R_AB
    // dV_nuc/dA_d = sum_{B!=A} Z_A * Z_B * (B_d - A_d) / R_AB^3
    for (int a = 0; a < natm; ++a) {
        for (int b = 0; b < natm; ++b) {
            if (a == b)
                continue;
            double dx = atoms[b].pos[0] - atoms[a].pos[0];
            double dy = atoms[b].pos[1] - atoms[a].pos[1];
            double dz = atoms[b].pos[2] - atoms[a].pos[2];
            double r = std::sqrt(dx * dx + dy * dy + dz * dz);
            double r3_inv = 1.0 / (r * r * r);
            double ZZ = atoms[a].Z * atoms[b].Z;
            dV_nuc(a, 0) += static_cast<double>(ZZ * dx * r3_inv);
            dV_nuc(a, 1) += static_cast<double>(ZZ * dy * r3_inv);
            dV_nuc(a, 2) += static_cast<double>(ZZ * dz * r3_inv);
        }
    }

    // ── Spherical convention: sandwich the 1e derivative blocks ──────────
    // The cart2sph coefficients are geometry-independent, so each nuclear
    // derivative block transforms by the SAME stored c2s the energy path used:
    //   dO^sph[A,d] = c2sᵀ · dO^cart[A,d] · c2s
    // (Schlegel & Frisch 1995; reuse ipack.c2s — never rebuilt). dV_nuc is
    // basis-independent and untouched. After this the dS/dT/dV blocks align
    // with the spherical P/W that ScfGradient::compute contracts against.
    if (ipack.spherical()) {
        dS = deriv_to_spherical(dS, ipack.c2s);
        dT = deriv_to_spherical(dT, ipack.c2s);
        dV = deriv_to_spherical(dV, ipack.c2s);
        this->n_basis = ipack.n_basis;
    }
}

xt::xtensor<double, 4> pvp_nuclear_deriv(const internal::IntegralView& ipack) {
    const int natm = static_cast<int>(ipack.atoms.size());
    const int n_cart = ipack.n_ao_cart();
    xt::xtensor<double, 4> dW = xt::zeros<double>({natm, 3, n_cart, n_cart});

    const auto& shells = ipack.shells;
    const auto& atoms = ipack.atoms;
    if (static_cast<int>(shells.size()) != n_cart)
        throw std::runtime_error(
            "pvp_nuclear_deriv: shell count does not match the Cartesian "
            "AO dimension");

    const std::vector<int> shell_to_atom =
        shell_owner(shells, atoms, n_cart, "pvp_nuclear_deriv");

    // Each triangular row owns both (i,j) and (j,i) for all three centers.
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic)
#endif
    for (int i = 0; i < n_cart; ++i) {
        const int atom_i = shell_to_atom[static_cast<std::size_t>(i)];
        int a_ang[3];
        cart_exponents(shells[static_cast<std::size_t>(i)], a_ang);
        for (int j = 0; j <= i; ++j) {
            const int atom_j = shell_to_atom[static_cast<std::size_t>(j)];
            int b_ang[3];
            cart_exponents(shells[static_cast<std::size_t>(j)], b_ang);
            const auto& shi = shells[static_cast<std::size_t>(i)];
            const auto& shj = shells[static_cast<std::size_t>(j)];
            for (int p = 0; p < shi.n_prim; ++p) {
                for (int q = 0; q < shj.n_prim; ++q) {
                    const double ci = shi.coeff[p];
                    const double cj = shj.coeff[q];
                    const double cpq = ci * cj;
                    for (int c = 0; c < natm; ++c) {
                        if (atoms[static_cast<std::size_t>(c)].Z == 0)
                            continue;
                        double dA[3], dB[3], dC[3];
                        pvp_prim_deriv(a_ang, b_ang, shi.alpha[p], shi.center,
                                       shj.alpha[q], shj.center,
                                       atoms[static_cast<std::size_t>(c)].pos,
                                       dA, dB, dC);
                        const double mz = -static_cast<double>(
                            atoms[static_cast<std::size_t>(c)].Z);
                        for (int k = 0; k < 3; ++k) {
                            const double va = cpq * mz * dA[k];
                            const double vb = cpq * mz * dB[k];
                            const double vc = cpq * mz * dC[k];
                            dW(atom_i, k, i, j) += va;
                            dW(atom_j, k, i, j) += vb;
                            dW(c, k, i, j) += vc;
                            if (i != j) {
                                dW(atom_i, k, j, i) += va;
                                dW(atom_j, k, j, i) += vb;
                                dW(c, k, j, i) += vc;
                            }
                        }
                    }
                }
            }
        }
    }

    if (ipack.spherical())
        return deriv_to_spherical(dW, ipack.c2s);
    return dW;
}

// ═════════════════════════════════════════════════════════════════════
// Second derivatives (hf-capability-gaps-13-cphf)
//
// Double application of the angular-momentum raising formula on the
// shared primitive kernels. Raise budget: at most +2 in total across the
// centers of one integral (either +2 on one center or +1 on two), which
// the primitive buffers in native_integrals.cpp are sized for.
// ═════════════════════════════════════════════════════════════════════

namespace {

/// @brief Second derivative d²/dX_i dX_j of a primitive integral w.r.t. ONE
///        Gaussian center X, by double application of the raising formula
///        D_i f(a) = 2α f(a+e_i) − a_i f(a−e_i) on the Cartesian powers.
/// @param eval  Callable double(const int a[3]) evaluating the primitive
///              with bumped powers on center X (all else fixed).
/// @param a_ang Unbumped Cartesian powers on X [3].
/// @param i     First derivative axis (0..2).
/// @param j     Second derivative axis (0..2).
/// @param alpha Gaussian exponent on X.
/// @return d²f/dX_i dX_j (units of `eval`, per Bohr²).
template <typename Eval>
static double d2_same_center(const Eval& eval, const int a_ang[3], int i, int j,
                             double alpha) {
    double result = 0.0;
    // + branch of D_i: 2α f(a+e_i), then D_j of it.
    int ap[3] = {a_ang[0], a_ang[1], a_ang[2]};
    ap[i] += 1;
    {
        int app[3] = {ap[0], ap[1], ap[2]};
        app[j] += 1;
        result += 4.0 * alpha * alpha * eval(app);
        if (ap[j] > 0) {
            int apm[3] = {ap[0], ap[1], ap[2]};
            apm[j] -= 1;
            result -= 2.0 * alpha * ap[j] * eval(apm);
        }
    }
    // − branch of D_i: −a_i f(a−e_i), then D_j of it.
    if (a_ang[i] > 0) {
        int am[3] = {a_ang[0], a_ang[1], a_ang[2]};
        am[i] -= 1;
        int amp[3] = {am[0], am[1], am[2]};
        amp[j] += 1;
        result -= 2.0 * alpha * a_ang[i] * eval(amp);
        if (am[j] > 0) {
            int amm[3] = {am[0], am[1], am[2]};
            amm[j] -= 1;
            result += a_ang[i] * am[j] * eval(amm);
        }
    }
    return result;
}

/// @brief Mixed second derivative d²/dA_i dB_j of a primitive integral
///        w.r.t. TWO different Gaussian centers (independent raisings).
/// @param eval  Callable double(const int a[3], const int b[3]) with bumped
///              powers on both centers.
/// @param a_ang Unbumped powers on A [3]; @param b_ang on B [3].
/// @param i     Axis of the A derivative; @param j axis of the B derivative.
/// @param alpha_a Exponent on A; @param alpha_b exponent on B.
/// @return d²f/dA_i dB_j (units of `eval`, per Bohr²).
template <typename Eval2>
static double d2_cross_center(const Eval2& eval, const int a_ang[3],
                              const int b_ang[3], int i, int j, double alpha_a,
                              double alpha_b) {
    int ap[3] = {a_ang[0], a_ang[1], a_ang[2]};
    ap[i] += 1;
    int bp[3] = {b_ang[0], b_ang[1], b_ang[2]};
    bp[j] += 1;

    double result = 4.0 * alpha_a * alpha_b * eval(ap, bp);
    if (b_ang[j] > 0) {
        int bm[3] = {b_ang[0], b_ang[1], b_ang[2]};
        bm[j] -= 1;
        result -= 2.0 * alpha_a * b_ang[j] * eval(ap, bm);
    }
    if (a_ang[i] > 0) {
        int am[3] = {a_ang[0], a_ang[1], a_ang[2]};
        am[i] -= 1;
        result -= 2.0 * alpha_b * a_ang[i] * eval(am, bp);
        if (b_ang[j] > 0) {
            int bm[3] = {b_ang[0], b_ang[1], b_ang[2]};
            bm[j] -= 1;
            result += a_ang[i] * b_ang[j] * eval(am, bm);
        }
    }
    return result;
}

} // namespace

IntegralSecondDerivPack::IntegralSecondDerivPack(
    const internal::IntegralView& ipack) {
    if (ipack.spherical())
        throw std::runtime_error(
            "cpu::scf::IntegralSecondDerivPack: spherical-convention packs "
            "are not supported — the derivative c2s sandwich is a follow-up "
            "chain link (no fallback)");

    const int natm = static_cast<int>(ipack.atoms.size());
    const int n = ipack.n_basis;
    n_atoms = natm;
    n_basis = n;
    d2S = xt::zeros<double>({natm, 3, natm, 3, n, n});
    d2T = xt::zeros<double>({natm, 3, natm, 3, n, n});
    d2V = xt::zeros<double>({natm, 3, natm, 3, n, n});
    d2V_nuc = xt::zeros<double>({natm, 3, natm, 3});

    const auto& shells = ipack.shells;
    const auto& atoms = ipack.atoms;
    const std::vector<int> shell_to_atom =
        build_shell_to_atom_from_integrals(ipack);
    for (int mu = 0; mu < n; ++mu)
        if (shell_to_atom[mu] < 0)
            throw std::runtime_error("cpu::scf::IntegralSecondDerivPack: shell "
                                     + std::to_string(mu)
                                     + " center has no matching atom");

    // Scatter helper: one (μν) value into the rank-6 tensor at
    // [(X,i),(Y,j)] and, when μ ≠ ν, into the mirrored (νμ) element.
    const auto scatter = [n](xt::xtensor<double, 6>& t, int X, int di, int Y,
                             int dj, int mu, int nu, double v) {
        t(X, di, Y, dj, mu, nu) += v;
        if (mu != nu)
            t(X, di, Y, dj, nu, mu) += v;
    };

    for (int mu = 0; mu < n; ++mu) {
        const int atom_a = shell_to_atom[mu];
        int a_ang[3];
        cart_exponents(shells[mu], a_ang);

        for (int nu = 0; nu <= mu; ++nu) {
            const int atom_b = shell_to_atom[nu];
            int b_ang[3];
            cart_exponents(shells[nu], b_ang);

            // ── d²S and d²T: two-center — every second derivative follows
            //    from AA_ij (translational invariance: ∂/∂B = −∂/∂A).
            for (int di = 0; di < 3; ++di) {
                for (int dj = di; dj < 3; ++dj) {
                    double s_aa = 0.0, t_aa = 0.0;
                    for (int p = 0; p < shells[mu].n_prim; ++p) {
                        for (int q = 0; q < shells[nu].n_prim; ++q) {
                            const double cc =
                                shells[mu].coeff[p] * shells[nu].coeff[q];
                            const double aa = shells[mu].alpha[p];
                            const double* A = shells[mu].center;
                            const double ab = shells[nu].alpha[q];
                            const double* B = shells[nu].center;
                            s_aa += cc
                                    * d2_same_center(
                                        [&](const int a[3]) {
                                            return native::overlap_prim_3d(
                                                a, b_ang, aa, A, ab, B);
                                        },
                                        a_ang, di, dj, aa);
                            t_aa += cc
                                    * d2_same_center(
                                        [&](const int a[3]) {
                                            return native::kinetic_prim_3d(
                                                a, b_ang, aa, A, ab, B);
                                        },
                                        a_ang, di, dj, aa);
                        }
                    }
                    // Supermatrix scatter (AA symmetric in (di,dj)):
                    //   AA = +v, BB = +v, AB = BA = −v.
                    const auto scatter_2c = [&](xt::xtensor<double, 6>& t,
                                                double v) {
                        const int dirs[2][2] = {{di, dj}, {dj, di}};
                        const int n_dir = (di == dj) ? 1 : 2;
                        for (int k = 0; k < n_dir; ++k) {
                            const int i = dirs[k][0], j = dirs[k][1];
                            scatter(t, atom_a, i, atom_a, j, mu, nu, v);
                            scatter(t, atom_b, i, atom_b, j, mu, nu, v);
                            scatter(t, atom_a, i, atom_b, j, mu, nu, -v);
                            scatter(t, atom_b, i, atom_a, j, mu, nu, -v);
                        }
                    };
                    scatter_2c(d2S, s_aa);
                    scatter_2c(d2T, t_aa);
                }
            }

            // ── d²V: three-center (A, B, nucleus C). Compute AA/BB/AB by
            //    raising; complete C-involving pairs by translational
            //    invariance of each derivative slot.
            for (int c = 0; c < natm; ++c) {
                double AA[3][3] = {}, BB[3][3] = {}, AB[3][3] = {};
                for (int p = 0; p < shells[mu].n_prim; ++p) {
                    for (int q = 0; q < shells[nu].n_prim; ++q) {
                        const double cc =
                            shells[mu].coeff[p] * shells[nu].coeff[q];
                        const double aa = shells[mu].alpha[p];
                        const double ab = shells[nu].alpha[q];
                        const double* A = shells[mu].center;
                        const double* B = shells[nu].center;
                        const double gamma = aa + ab;
                        const double m = aa * ab / gamma;
                        const double r2 = (A[0] - B[0]) * (A[0] - B[0])
                                          + (A[1] - B[1]) * (A[1] - B[1])
                                          + (A[2] - B[2]) * (A[2] - B[2]);
                        const double K_AB = std::exp(-m * r2);
                        double PA[3], PB[3], PC[3];
                        for (int d = 0; d < 3; ++d) {
                            const double Pd = (aa * A[d] + ab * B[d]) / gamma;
                            PA[d] = Pd - A[d];
                            PB[d] = Pd - B[d];
                            PC[d] = Pd - atoms[c].pos[d];
                        }
                        const double w =
                            cc * (-static_cast<double>(atoms[c].Z));
                        const auto eval_ab = [&](const int a[3],
                                                 const int b[3]) {
                            return native::nuclear_prim(a, b, gamma, PA, PB, PC,
                                                        K_AB);
                        };
                        for (int di = 0; di < 3; ++di) {
                            for (int dj = 0; dj < 3; ++dj) {
                                if (dj >= di) {
                                    AA[di][dj] +=
                                        w
                                        * d2_same_center(
                                            [&](const int a[3]) {
                                                return eval_ab(a, b_ang);
                                            },
                                            a_ang, di, dj, aa);
                                    BB[di][dj] +=
                                        w
                                        * d2_same_center(
                                            [&](const int b[3]) {
                                                return eval_ab(a_ang, b);
                                            },
                                            b_ang, di, dj, ab);
                                }
                                AB[di][dj] +=
                                    w
                                    * d2_cross_center(eval_ab, a_ang, b_ang, di,
                                                      dj, aa, ab);
                            }
                        }
                    }
                }
                // Symmetric completion of the same-center blocks.
                for (int di = 0; di < 3; ++di)
                    for (int dj = 0; dj < di; ++dj) {
                        AA[di][dj] = AA[dj][di];
                        BB[di][dj] = BB[dj][di];
                    }

                for (int di = 0; di < 3; ++di) {
                    for (int dj = 0; dj < 3; ++dj) {
                        const double aa_v = AA[di][dj];
                        const double bb_v = BB[di][dj];
                        const double ab_v = AB[di][dj];
                        const double ba_v = AB[dj][di]; // ∂²/∂B_i∂A_j
                        const double ac_v = -(aa_v + ab_v);
                        const double ca_v = -(aa_v + ba_v);
                        const double bc_v = -(ba_v + bb_v);
                        const double cb_v = -(ab_v + bb_v);
                        const double cc_v = aa_v + ab_v + ba_v + bb_v;
                        scatter(d2V, atom_a, di, atom_a, dj, mu, nu, aa_v);
                        scatter(d2V, atom_b, di, atom_b, dj, mu, nu, bb_v);
                        scatter(d2V, atom_a, di, atom_b, dj, mu, nu, ab_v);
                        scatter(d2V, atom_b, di, atom_a, dj, mu, nu, ba_v);
                        scatter(d2V, atom_a, di, c, dj, mu, nu, ac_v);
                        scatter(d2V, c, di, atom_a, dj, mu, nu, ca_v);
                        scatter(d2V, atom_b, di, c, dj, mu, nu, bc_v);
                        scatter(d2V, c, di, atom_b, dj, mu, nu, cb_v);
                        scatter(d2V, c, di, c, dj, mu, nu, cc_v);
                    }
                }
            }
        }
    }

    // ── Nuclear repulsion second derivative ─────────────────────────
    // V = Σ_{a<b} Z_a Z_b / |R_a − R_b|:
    //   ∂²V/∂a_i∂a_j = Z_a Z_b (3 d_i d_j / r⁵ − δ_ij / r³), d = R_a − R_b;
    //   ∂²V/∂a_i∂b_j = −∂²V/∂a_i∂a_j;  b↔b equals a↔a.
    for (int a = 0; a < natm; ++a) {
        for (int b = 0; b < a; ++b) {
            const double dx = atoms[a].pos[0] - atoms[b].pos[0];
            const double dy = atoms[a].pos[1] - atoms[b].pos[1];
            const double dz = atoms[a].pos[2] - atoms[b].pos[2];
            const double d[3] = {dx, dy, dz};
            const double r2 = dx * dx + dy * dy + dz * dz;
            const double r = std::sqrt(r2);
            const double r3_inv = 1.0 / (r * r2);
            const double r5_inv = r3_inv / r2;
            const double ZZ = static_cast<double>(atoms[a].Z)
                              * static_cast<double>(atoms[b].Z);
            for (int di = 0; di < 3; ++di) {
                for (int dj = 0; dj < 3; ++dj) {
                    const double v = ZZ
                                     * (3.0 * d[di] * d[dj] * r5_inv
                                        - (di == dj ? r3_inv : 0.0));
                    d2V_nuc(a, di, a, dj) += v;
                    d2V_nuc(b, di, b, dj) += v;
                    d2V_nuc(a, di, b, dj) -= v;
                    d2V_nuc(b, di, a, dj) -= v;
                }
            }
        }
    }
}

} // namespace scf
} // namespace cpu
} // namespace ATV
