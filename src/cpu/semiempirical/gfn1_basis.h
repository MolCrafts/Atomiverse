#pragma once
#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/semiempirical/basis_data/gfn1_tables.h"
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace ATV::cpu::semiempirical::internal::basis {
using namespace basis_data;
inline constexpr double kPi = 3.14159265358979323846;
inline constexpr double kA2Bohr = units::kAngstromInBohr;
inline const Gfn1Element& element_row(int z) {
    for (std::size_t i = 0; i < kGfn1NElements; ++i)
        if (kGfn1Elements[i].z == z)
            return kGfn1Elements[i];
    throw std::runtime_error(
        "GFN1: unsupported element Z=" + std::to_string(z)
        + " (static organic tables cover H/C/N/O only; add a row to "
          "basis_data/gfn1_tables.h)");
}

inline double pyykko_rcov_A(int z) {
    switch (z) {
    case 1:
        return 0.32;
    case 6:
        return 0.75;
    case 7:
        return 0.71;
    case 8:
        return 0.63;
    default:
        throw std::runtime_error("GFN1: no D3 rcov for Z=" + std::to_string(z));
    }
}

// tblite exp CN uses mctc get_covalent_rad = (4/3) Pyykkö, k=16.
inline double d3_rcov_bohr(int z) {
    return (4.0 / 3.0) * pyykko_rcov_A(z) * kA2Bohr;
}

inline double kshell(int la, int lb) {
    if ((la == 0 && lb == 1) || (la == 1 && lb == 0))
        return kGfn1Ksp;
    const double ka = (la == 0) ? kGfn1Ks : kGfn1Kp;
    const double kb = (lb == 0) ? kGfn1Ks : kGfn1Kp;
    return 0.5 * (ka + kb);
}

inline double hscale_pair(const Gfn1Element& ea, int ish, const Gfn1Element& eb,
                          int jsh) {
    const bool va = ea.valence[ish];
    const bool vb = eb.valence[jsh];
    const int la = ea.ang[ish];
    const int lb = eb.ang[jsh];
    if (va && vb) {
        const double den = (ea.en - eb.en) * (ea.en - eb.en);
        double kpair = 1.0;
        if (ea.z == 1 && eb.z == 1)
            kpair = kGfn1KHH;
        else if ((ea.z == 1 && eb.z == 7) || (ea.z == 7 && eb.z == 1))
            kpair = kGfn1KNH;
        const double km = kpair * kshell(la, lb);
        return km * (1.0 + kGfn1KEn * den);
    }
    if (va && !vb)
        return 0.5 * (kshell(la, la) + kGfn1Kdiff);
    if (!va && vb)
        return 0.5 * (kshell(lb, lb) + kGfn1Kdiff);
    return kGfn1Kdiff;
}

// Stewart STO-nG (JCP 52, 431 (1970)) as used by tblite basis/slater.f90.
inline void sto_ng(int ng, int n, int l, double zeta,
                   std::vector<double>& alpha, std::vector<double>& coeff) {
    alpha.assign(static_cast<std::size_t>(ng), 0.0);
    coeff.assign(static_cast<std::size_t>(ng), 0.0);
    if (ng == 4 && n == 1 && l == 0) {
        alpha = {5.216844534, 9.546182760e-1, 2.652034102e-1, 8.801862774e-2};
        coeff = {5.675242080e-2, 2.601413550e-1, 5.328461143e-1,
                 2.916254405e-1};
    } else if (ng == 3 && n == 2 && l == 0) {
        alpha = {2.581578398, 1.567622104e-1, 6.018332272e-2};
        coeff = {-5.994474934e-2, 5.960385398e-1, 4.581786291e-1};
    } else if (ng == 6 && n == 2 && l == 0) {
        alpha = {2.768496241e+1, 5.077140627,    1.426786050,
                 2.040335729e-1, 9.260298399e-2, 4.416183978e-2};
        coeff = {-4.151277819e-3, -2.067024148e-2, -5.150303337e-2,
                 3.346271174e-1,  5.621061301e-1,  1.712994697e-1};
    } else if (ng == 6 && n == 2 && l == 1) {
        alpha = {5.868285913,    1.530329631,    5.475665231e-1,
                 2.288932733e-1, 1.046655969e-1, 4.948220127e-2};
        coeff = {7.924233646e-3, 5.144104825e-2, 1.898400060e-1,
                 4.049863191e-1, 4.012362861e-1, 1.051855189e-1};
    } else {
        throw std::runtime_error("GFN1: no Stewart STO-nG for n="
                                 + std::to_string(n) + " l=" + std::to_string(l)
                                 + " ng=" + std::to_string(ng));
    }
    const double z2 = zeta * zeta;
    for (int i = 0; i < ng; ++i) {
        alpha[static_cast<std::size_t>(i)] *= z2;
        const double a = alpha[static_cast<std::size_t>(i)];
        // Primitive Cartesian norm: (2α/π)^{3/4} (4α)^{l/2} / sqrt((2l-1)!!).
        const double nrm =
            std::pow(2.0 * a / kPi, 0.75) * std::pow(4.0 * a, 0.5 * l);
        coeff[static_cast<std::size_t>(i)] *= nrm;
    }
}

struct Prim {
    double a = 0;
    double c = 0;
};

struct Shell {
    int atom = 0;
    int l = 0;
    int ao0 = 0;
    int nao = 1;
    bool valence = true;
    double h = 0;        ///< CN-shifted onsite [Hartree].
    double kcn = 0;      ///< dh/dCN = −kcn [Hartree].
    double shpoly = 0;   ///< k_poly.
    double hardness = 0; ///< η_l [Hartree].
    double n0 = 0;
    double gam3 = 0; ///< Atomic Γ (same on every shell of the atom).
    double rad = 0;
    std::vector<Prim> prim;
};

inline double ov1d(int la, int lb, double alpha, double beta, double Aa,
                   double Ba) {
    const double gamma = alpha + beta;
    const double P = (alpha * Aa + beta * Ba) / gamma;
    const double mu = alpha * beta / gamma;
    const double dx = Aa - Ba;
    const double I00 = std::sqrt(kPi / gamma) * std::exp(-mu * dx * dx);
    if (la == 0 && lb == 0)
        return I00;
    const double I10 = (P - Aa) * I00;
    const double I01 = (P - Ba) * I00;
    if (la == 1 && lb == 0)
        return I10;
    if (la == 0 && lb == 1)
        return I01;
    return (P - Aa) * I01 + 0.5 / gamma * I00;
}

inline double ov3d(int lxa, int lya, int lza, double alpha, const double A[3],
                   int lxb, int lyb, int lzb, double beta, const double B[3]) {
    return ov1d(lxa, lxb, alpha, beta, A[0], B[0])
           * ov1d(lya, lyb, alpha, beta, A[1], B[1])
           * ov1d(lza, lzb, alpha, beta, A[2], B[2]);
}

inline void cart_pow(int l, int m, int pows[3][3]) {
    // m = 0,1,2 → px, py, pz for l=1; ignored for l=0.
    pows[m][0] = pows[m][1] = pows[m][2] = 0;
    if (l == 1)
        pows[m][m] = 1;
}

inline double self_overlap(const std::vector<Prim>& prim, int l) {
    double s = 0;
    const double A[3] = {0, 0, 0};
    const int nao = (l == 0) ? 1 : 3;
    for (int ia = 0; ia < nao; ++ia) {
        int pa[3][3] = {};
        cart_pow(l, ia, pa);
        for (const auto& p : prim)
            for (const auto& q : prim)
                s += p.c * q.c
                     * ov3d(pa[ia][0], pa[ia][1], pa[ia][2], p.a, A, pa[ia][0],
                            pa[ia][1], pa[ia][2], q.a, A);
    }
    return s / static_cast<double>(nao);
}

inline void renormalize(std::vector<Prim>& prim, int l) {
    const double s = self_overlap(prim, l);
    if (s <= 0)
        throw std::runtime_error("GFN1: non-positive shell self-overlap");
    const double nrm = 1.0 / std::sqrt(s);
    for (auto& p : prim)
        p.c *= nrm;
}

inline double ss_overlap(const std::vector<Prim>& a,
                         const std::vector<Prim>& b) {
    double s = 0;
    const double A[3] = {0, 0, 0};
    for (const auto& p : a)
        for (const auto& q : b)
            s += p.c * q.c * ov3d(0, 0, 0, p.a, A, 0, 0, 0, q.a, A);
    return s;
}

inline void orthogonalize_s(std::vector<Prim>& target,
                            const std::vector<Prim>& ref) {
    const double s = ss_overlap(ref, target);
    for (const auto& p : ref)
        target.push_back({p.a, -s * p.c});
    renormalize(target, 0);
}

inline void fill_shell_prims(Shell& sh, const Gfn1Element& el, int ish,
                             const Shell* ortho_against) {
    std::vector<double> alpha, coeff;
    sto_ng(el.nprim[ish], el.pqn[ish], el.ang[ish], el.zeta[ish], alpha, coeff);
    sh.prim.resize(alpha.size());
    for (std::size_t i = 0; i < alpha.size(); ++i)
        sh.prim[i] = {alpha[i], coeff[i]};
    // tblite leaves Stewart+primitive-norm contractions as-is; only the
    // Gram–Schmidt 2s (H polarization) is re-normalized.
    if (ortho_against)
        orthogonalize_s(sh.prim, ortho_against->prim);
}

} // namespace ATV::cpu::semiempirical::internal::basis
