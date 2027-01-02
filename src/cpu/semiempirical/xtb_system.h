/// @file src/cpu/semiempirical/xtb_system.h
/// @brief Shells, overlap, H0, gamma and pair gradients shared by the
///        extended tight-binding methods with shell charges and
///        Klopman–Ohno Coulomb. Atomic units.
#pragma once
#include "atomiverse/core/precision.h"
#include "atomiverse/cpu/linalg/matrix.h"
#include "atomiverse/electronic/internal/gfn1_range.h"
#include "dftb_molecular_rows.h"
#include "xtb_basis.h"
#include "xtb_cutoff.h"
#include "xtb_d_overlap.h"
#include "xtb_field.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <span>
#include <vector>

namespace ATV::cpu::semiempirical::internal
{

template <class Element>
struct ShellSystem
{
    int n_at = 0;
    int n_ao = 0;
    int n_sh = 0;
    MolecularRows::Owners rows;
    std::vector<Gfn2Position> points;
    std::vector<const Element*> el;
    std::vector<std::array<double, 3>> xyz; // Bohr
    std::vector<double> cn, dEdcn;
    std::vector<basis::Shell> sh;
    std::vector<int> atom_sh0; // first shell of atom
    linalg::RealMatrix S;
    linalg::RealMatrix H0;
    std::vector<double> gamma; // n_sh * n_sh
};

// The complete rows populate every shell block of gamma at geometry setup.
// Each SCC iteration needs only a dense matrix-vector contraction.
template <class Element>
double shell_potential(const ShellSystem<Element>& sys, int i, std::span<const double> q)
{
    const auto first = sys.gamma.begin() + static_cast<std::size_t>(i) * sys.n_sh;
    return std::inner_product(first, first + sys.n_sh, q.begin(), 0.);
}

/// The numbers that differ between the methods' pair terms.
struct PairTerms
{
    double gamma_exponent;     ///< Klopman–Ohno exponent.
    double cn_steepness;       ///< Exponent of the coordination number.
    double repulsion_exponent; ///< Power of R in the repulsion exponent.
    double repulsion_range;    ///< Largest pair distance [Bohr].
};

inline double distance(const std::array<double, 3>& a, const std::array<double, 3>& b, double d[3])
{
    for (int k = 0; k < 3; ++k)
        d[k] = a[k] - b[k];
    return std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
}

// With D = A - B, the Gaussian product centre has offsets -beta D/g
// and alpha D/g from A and B. Contract the radial factors once per shell
// pair. A p-p pair also has a diagonal term from the variance 1/(2g).
// The overlap and its derivative skip the same primitive pairs.
struct ShellOverlap
{
    int la, lb;
    double radial = 0, diagonal = 0;
    double second = 0, d_second = 0;
    double d_radial = 0, d_diagonal = 0; // twice the derivatives w.r.t. |D|²

    ShellOverlap(const basis::Shell& a, const basis::Shell& b, double r2,
                 double limit = electronic::internal::kPrimitiveExponent)
        : la(a.l), lb(b.l)
    {
        for (const auto& p : a.prim)
        {
            for (const auto& q : b.prim)
            {
                if (electronic::internal::screen_primitive(p.a, q.a, r2, limit))
                    continue;
                const double g = p.a + q.a;
                const double mu = p.a * q.a / g;
                const double volume = basis::kPi / g;
                double term = p.c * q.c * volume * std::sqrt(volume) * std::exp(-mu * r2);
                // For harmonics f,g at the product centre, Wick contraction
                // gives fg + v grad f . grad g + v²/2 Hess f : Hess g.
                // Each cross contraction removes one offset on each side.
                // This costs O(primitive pairs + AO pairs), also for d-d.
                if (la == 2 && lb == 2)
                {
                    const double moment = term * 0.75 / (g * g);
                    second += moment;
                    d_second -= 2 * mu * moment;
                }
                if (la == 2)
                    term *= -q.a / g;
                if (lb == 2)
                    term *= p.a / g;
                if (la != 0 && lb != 0)
                {
                    const double variance = term * (0.5 / g);
                    diagonal += variance;
                    d_diagonal -= 2 * mu * variance;
                }
                if (a.l)
                    term *= -q.a / g;
                if (b.l)
                    term *= p.a / g;
                radial += term;
                d_radial -= 2 * mu * term;
            }
        }
    }

    double value(int i, int j, const double d[3], double* grad = nullptr) const
    {
        if (la == 2 || lb == 2)
        {
            const SolidHarmonic a(la, i, d);
            const SolidHarmonic b(lb, j, d);
            const auto& u = a.gradient;
            const auto& v = b.gradient;
            const double product = a.value * b.value;
            const double cross = u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
            if (grad)
            {
                const double slope = d_radial * product + d_diagonal * cross + (i == j ? d_second : 0.);
                for (int k = 0; k < 3; ++k)
                {
                    double dc = 0;
                    for (int m = 0; m < 3; ++m)
                    {
                        if (la == 2)
                            dc += SolidHarmonic::hessian[i][k][m] * v[m];
                        if (lb == 2)
                            dc += SolidHarmonic::hessian[j][k][m] * u[m];
                    }
                    grad[k] = slope * d[k] + radial * (u[k] * b.value + v[k] * a.value) + diagonal * dc;
                }
            }
            return radial * product + diagonal * cross + (i == j ? second : 0.);
        }
        // An s orbital has no Cartesian factor.
        const double x = la == 0 ? 1. : d[i];
        const double y = lb == 0 ? 1. : d[j];
        const bool same_axis = la == 1 && lb == 1 && i == j;
        if (grad)
        {
            const double slope = d_radial * x * y + (same_axis ? d_diagonal : 0.);
            for (int k = 0; k < 3; ++k)
                grad[k] = slope * d[k];
            if (la == 1)
                grad[i] += radial * y;
            if (lb == 1)
                grad[j] += radial * x;
        }
        return radial * x * y + (same_axis ? diagonal : 0.);
    }
};

/// @brief Number the shells and orbitals of the atoms in `sys.el` and size
///        every geometry-dependent array.
template <class Element>
void place_shells(ShellSystem<Element>& sys)
{
    using basis::Shell;
    sys.n_at = static_cast<int>(sys.el.size());
    std::size_t shells = 0;
    for (const auto* e : sys.el)
        shells += static_cast<std::size_t>(e->n_shell);
    sys.sh.clear();
    sys.sh.reserve(shells); // `valence_s` below stays valid
    sys.atom_sh0.clear();
    sys.n_ao = 0;
    for (int a = 0; a < sys.n_at; ++a)
    {
        const Element& e = *sys.el[a];
        sys.atom_sh0.push_back(static_cast<int>(sys.sh.size()));
        const Shell* valence_s = nullptr;
        for (int i = 0; i < e.n_shell; ++i)
        {
            Shell& sh = sys.sh.emplace_back();
            sh.atom = a;
            sh.l = e.ang[i];
            sh.nao = 2 * sh.l + 1;
            sh.ao0 = sys.n_ao;
            sh.valence = e.valence[i];
            sh.kcn = e.kcn[i];
            sh.shpoly = e.shpoly[i];
            sh.hardness = e.gam * e.lgam[i];
            sh.n0 = e.refocc[i];
            sh.gam3 = e.gam3;
            sh.rad = e.rad;
            const bool second_s = sh.l == 0 && !sh.valence;
            basis::fill_shell_prims(sh, e, i, second_s ? valence_s : nullptr);
            sys.n_ao += sh.nao;
            if (sh.l == 0 && sh.valence)
                valence_s = &sh;
        }
    }
    sys.n_sh = static_cast<int>(sys.sh.size());
    sys.atom_sh0.push_back(sys.n_sh);

    const auto n = static_cast<std::size_t>(sys.n_ao);
    sys.rows.resize(sys.el.size());
    sys.points.resize(sys.el.size());
    sys.xyz.resize(sys.el.size());
    sys.cn.resize(sys.el.size());
    sys.dEdcn.resize(sys.el.size());
    sys.S.resize({n, n});
    sys.H0.resize({n, n});
    sys.gamma.resize(shells * shells);
}

/// Exponential coordination count of one pair at distance `r`.
inline double pair_cn(double r, double rcov, double steepness)
{
    if (r < 1e-14 || r > electronic::internal::kShortRangeBohr)
        return 0;
    return 1.0 / (1.0 + std::exp(-steepness * (rcov / r - 1.0)));
}

/// Klopman–Ohno interaction at the harmonic mean hardness.
inline double gamma_ko(double r, double eta_a, double eta_b, double g)
{
    const double eta = 2.0 / (1.0 / eta_a + 1.0 / eta_b);
    return 1.0 / std::pow(std::pow(r, g) + std::pow(eta, -g), 1.0 / g);
}

/// Distance polynomial of the off-site H0 and its derivative.
struct ShellPolynomial
{
    double a, b, slope;
    ShellPolynomial(const basis::Shell& i, const basis::Shell& j, double r)
    {
        const double rr = std::sqrt(r / ((i.rad + j.rad) * basis::kA2Bohr));
        a = 1.0 + i.shpoly * rr;
        b = 1.0 + j.shpoly * rr;
        slope = (i.shpoly * b + j.shpoly * a) * (0.5 * rr / r);
    }
};

/// @param hscale Method function `(row_a, shell, row_b, shell)` that returns
///        the constant off-site scale.
template <class Element, class Scale>
double pair_scale(const ShellSystem<Element>& sys, int i, int j, Scale hscale)
{
    const auto& a = sys.sh[i];
    const auto& b = sys.sh[j];
    return hscale(*sys.el[a.atom], i - sys.atom_sh0[a.atom], *sys.el[b.atom], j - sys.atom_sh0[b.atom]);
}

/// @brief Overlap, H0, coordination numbers and gamma at new positions.
/// @param length Factor from the unit of the positions to Å.
/// @param centered_dipoles Optional midpoint dipoles [Bohr] in strict lower AO triangle order.
template <class Element, class Scale>
void place_atoms(ShellSystem<Element>& sys, const StorageReal* x, const StorageReal* y, const StorageReal* z,
                 const int* type, double length, const PairTerms& terms, Scale hscale,
                 const std::array<double, 3>& field = {}, std::span<std::array<double, 3>> centered_dipoles = {})
{
    const bool applied = field != std::array<double, 3>{};
    const double bohr = basis::kA2Bohr;
    for (int a = 0; a < sys.n_at; ++a)
        sys.xyz[a] = {x[a] * length * bohr, y[a] * length * bohr, z[a] * length * bohr};
    std::fill(sys.cn.begin(), sys.cn.end(), 0.);
    double d[3];
    for (int a = 0; a < sys.n_at; ++a)
    {
        for (int b : sys.rows.upper(a))
        {
            const double r = distance(sys.xyz[a], sys.xyz[b], d);
            if (r < 1e-6)
                throw std::invalid_argument("Molecular D3: coincident atomic positions");
            const double count =
                pair_cn(r, basis::d3_rcov_bohr(type[a]) + basis::d3_rcov_bohr(type[b]), terms.cn_steepness);
            sys.cn[a] += count;
            sys.cn[b] += count;
        }
    }
    for (int i = 0; i < sys.n_sh; ++i)
    {
        auto& sh = sys.sh[i];
        sh.h = sys.el[sh.atom]->level[i - sys.atom_sh0[sh.atom]] - sh.kcn * sys.cn[sh.atom];
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) if (sys.n_sh > 64)
#endif
    for (int i = 0; i < sys.n_sh; ++i)
    {
        const auto& si = sys.sh[i];
        auto assemble = [&](int j) {
            const auto& sj = sys.sh[j];
            double delta[3];
            const double r = distance(sys.xyz[si.atom], sys.xyz[sj.atom], delta);
            sys.gamma[j * sys.n_sh + i] = sys.gamma[i * sys.n_sh + j] =
                gamma_ko(r, si.hardness, sj.hardness, terms.gamma_exponent);
            double h = 0.5 * (si.h + sj.h);
            if (si.atom != sj.atom)
            {
                const ShellPolynomial poly(si, sj, r);
                h *= pair_scale(sys, i, j, hscale) * poly.a * poly.b;
            }
            const double r2 = delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2];
            const ShellOverlap overlap(si, sj, r2);
            // NOLINTNEXTLINE(cppcoreguidelines-pro-type-member-init): evaluate fills all active entries before use
            CenteredDipole<false> dipole;
            // Products within one shell are even about its centre.
            const bool active = i != j && (applied || !centered_dipoles.empty()) && dipole.evaluate(si, sj, delta, r2);
            for (int ia = 0; ia < si.nao; ++ia)
            {
                for (int ib = 0; ib < sj.nao; ++ib)
                {
                    const double s = overlap.value(ia, ib, delta);
                    const int mu = si.ao0 + ia;
                    const int nu = sj.ao0 + ib;
                    sys.S(nu, mu) = sys.S(mu, nu) = s;
                    const auto moment = active ? dipole.components(ia, ib) : std::array<double, 3>{};
                    if (!centered_dipoles.empty() && mu > nu)
                        centered_dipoles[static_cast<std::size_t>(mu) * (mu - 1) / 2 + nu] = moment;
                    const double shift =
                        applied ? std::inner_product(field.begin(), field.end(), moment.begin(), 0.) : 0.;
                    sys.H0(nu, mu) = sys.H0(mu, nu) = s * h + shift;
                }
            }
        };
        for (int b : sys.rows.lower(si.atom))
        {
            for (int j = sys.atom_sh0[b]; j < sys.atom_sh0[b + 1]; ++j)
                assemble(j);
        }
        for (int j = sys.atom_sh0[si.atom]; j <= i; ++j)
            assemble(j);
    }
}

/// Screened core repulsion [Hartree].
template <class Element>
double repulsive_energy(const ShellSystem<Element>& sys, const PairTerms& terms)
{
    double energy = 0;
    double d[3];
    for (int a = 0; a < sys.n_at; ++a)
    {
        for (int b : sys.rows.upper(a))
        {
            const double r = distance(sys.xyz[a], sys.xyz[b], d);
            if (r < 1e-12 || r > terms.repulsion_range)
                continue;
            const Element& ea = *sys.el[a];
            const Element& eb = *sys.el[b];
            energy += ea.zeff * eb.zeff / r *
                      std::exp(-std::sqrt(ea.alpha * eb.alpha) * std::pow(r, terms.repulsion_exponent));
        }
    }
    return energy;
}

/// @brief dE/dCN [Hartree] of every atom, through the shell levels.
/// @param P Density matrix.
template <class Element, class Scale>
void coordination_slopes(ShellSystem<Element>& sys, const linalg::RealMatrix& P, Scale hscale)
{
    double d[3];
    // Add the level response to the dispersion response already in dEdcn.
    for (int i = 0; i < sys.n_sh; ++i)
    {
        const auto& si = sys.sh[i];
        double dEdh = 0;
        auto contract = [&](int j) {
            const auto& sj = sys.sh[j];
            double scale = 1;
            if (si.atom != sj.atom)
            {
                const double r = distance(sys.xyz[si.atom], sys.xyz[sj.atom], d);
                const ShellPolynomial poly(si, sj, r);
                scale = pair_scale(sys, i, j, hscale) * poly.a * poly.b;
            }
            for (int ia = 0; ia < si.nao; ++ia)
            {
                for (int ja = 0; ja < sj.nao; ++ja)
                    dEdh += P(si.ao0 + ia, sj.ao0 + ja) * scale * sys.S(si.ao0 + ia, sj.ao0 + ja);
            }
        };
        for (int j = sys.atom_sh0[si.atom]; j < sys.atom_sh0[si.atom + 1]; ++j)
            contract(j);
        for (int b : sys.rows[si.atom])
        {
            for (int j = sys.atom_sh0[b]; j < sys.atom_sh0[b + 1]; ++j)
                contract(j);
        }
        sys.dEdcn[si.atom] -= dEdh * si.kcn;
    }
}

/// @brief dE/dR [Hartree/Bohr] at a converged density: H0, overlap, Coulomb,
///        coordination number (including dispersion) and repulsion.
/// @param P Density matrix.
/// @param W Energy-weighted density matrix [Hartree].
/// @param V Shell potentials [Hartree].
/// @param q Shell populations minus reference.
/// @param g Output, one vector per atom.
template <class Element, class Scale>
void nuclear_gradient(ShellSystem<Element>& sys, const linalg::RealMatrix& P, const linalg::RealMatrix& W,
                      const std::vector<double>& V, const std::vector<double>& q, const int* type,
                      const PairTerms& terms, Scale hscale, std::vector<std::array<double, 3>>& g,
                      const std::array<double, 3>& field = {})
{
    std::ranges::fill(g, std::array<double, 3>{});
    // Pull atoms a and b along their unit vector.
    auto pull = [&g](int a, int b, const double d[3], double r, double slope) {
        for (int k = 0; k < 3; ++k)
        {
            const double t = slope * (d[k] / r);
            g[a][k] += t;
            g[b][k] -= t;
        }
    };
    double d[3];
    coordination_slopes(sys, P, hscale);
    const auto& dEdcn = sys.dEdcn;

    // Unique atom pairs: Tr(P dH0 − W dS) needs the factor 2 for μν+νμ.
    for (int i = 0; i < sys.n_sh; ++i)
    {
        const auto& si = sys.sh[i];
        const int a = si.atom;
        for (int b : sys.rows.upper(a))
        {
            const double r = distance(sys.xyz[a], sys.xyz[b], d);
            for (int j = sys.atom_sh0[b]; j < sys.atom_sh0[b + 1]; ++j)
            {
                const auto& sj = sys.sh[j];
                const ShellPolynomial poly(si, sj, r);
                const double hs = pair_scale(sys, i, j, hscale);
                const double scale = hs * poly.a * poly.b;
                const double havg = 0.5 * (si.h + sj.h);
                const double vij = 0.5 * (V[i] + V[j]);
                const double r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                const ShellOverlap overlap(si, sj, r2);
                // NOLINTNEXTLINE(cppcoreguidelines-pro-type-member-init): evaluate fills all active entries before use
                CenteredDipole<true> dipole;
                const bool active = field != std::array<double, 3>{} && dipole.evaluate(si, sj, d, r2);
                for (int ia = 0; ia < si.nao; ++ia)
                {
                    for (int ib = 0; ib < sj.nao; ++ib)
                    {
                        double ds[3];
                        const double s = overlap.value(ia, ib, d, ds);
                        const double p = P(si.ao0 + ia, sj.ao0 + ib);
                        const double w = W(si.ao0 + ia, sj.ao0 + ib);
                        for (int k = 0; k < 3; ++k)
                        {
                            const double dh = havg * (hs * poly.slope * (d[k] / r) * s + scale * ds[k]);
                            const double shift = active ? dipole.derivative(ia, ib, k, field) : 0.;
                            const double t = 2.0 * (p * (dh + shift) + (vij * p - w) * ds[k]);
                            g[a][k] += t;
                            g[b][k] -= t;
                        }
                    }
                }
                const double e = terms.gamma_exponent;
                const double gamma = gamma_ko(r, si.hardness, sj.hardness, e);
                pull(a, b, d, r, -q[i] * q[j] * std::pow(r, e - 1.0) * std::pow(gamma, e + 1.0));
            }
        }
    }

    for (int a = 0; a < sys.n_at; ++a)
    {
        for (int b : sys.rows.upper(a))
        {
            const double r = distance(sys.xyz[a], sys.xyz[b], d);
            if (r < 1e-14)
                continue;
            const double rcov = basis::d3_rcov_bohr(type[a]) + basis::d3_rcov_bohr(type[b]);
            const double f = pair_cn(r, rcov, terms.cn_steepness);
            pull(a, b, d, r, (dEdcn[a] + dEdcn[b]) * f * (1.0 - f) * (-terms.cn_steepness * rcov / (r * r)));
            if (r > terms.repulsion_range)
                continue;
            const Element& ea = *sys.el[a];
            const Element& eb = *sys.el[b];
            const double n = terms.repulsion_exponent;
            const double k = std::sqrt(ea.alpha * eb.alpha);
            pull(a, b, d, r,
                 ea.zeff * eb.zeff / r * std::exp(-k * std::pow(r, n)) * (-1.0 / r - n * k * std::pow(r, n - 1.0)));
        }
    }
}

} // namespace ATV::cpu::semiempirical::internal
