#include "atomiverse/cpu/semiempirical/internal/dftb_3ob_sk.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/cpu/semiempirical/basis_data/dftb_3ob_p_tables.h"
#include "atomiverse/cpu/semiempirical/basis_data/dftb_3ob_ps_tables.h"
#include "atomiverse/cpu/semiempirical/basis_data/dftb_3ob_reverse_tables.h"
#include "atomiverse/cpu/semiempirical/basis_data/dftb_3ob_s_tables.h"
#include "atomiverse/cpu/semiempirical/basis_data/dftb_3ob_sp_tables.h"
#include "atomiverse/cpu/semiempirical/internal/dftb2_3ob_lattice.h"
#include "atomiverse/cpu/semiempirical/internal/dftb3_kmesh.h"
#include "atomiverse/cpu/semiempirical/internal/dftb3_lattice.h"
#include "atomiverse/cpu/semiempirical/internal/dftb_gamma.h"
#include "dftb_d_block.h"
#include <algorithm>
#include <cmath>
#include <span>
// Column-major GEMM. Spelled out here rather than reached through an array
// library for the same reason `eigensolve.h` declares its LAPACK entry points
// by hand: these are rank-k updates on raw buffers in the SCC inner loop, and
// they must not go through an expression-template temporary.
namespace ATV::cpu::semiempirical::internal
{
using basis_data::kDftb3obElements;
using basis_data::kDftb3obPairs;
/// @brief Density matrix \f$P = f\,C_{occ}C_{occ}^{\mathsf T}\f$ [e].
///
/// A rank-`n_occ` update, i.e. one GEMM. Written as a scalar triple loop this
/// is `n_occ * n_ao^2` element accesses with the inner index striding the
/// leading dimension — 7.2e9 cache-hostile accesses **per SCC iteration** at
/// n_ao = 2432.
void build_density(const linalg::RealMatrix& C, int n_ao, int n_occ, double fill, linalg::RealMatrix& P)
{
    const double beta = 0.0;
    dgemm_("N", "T", &n_ao, &n_ao, &n_occ, &fill, C.data(), &n_ao, C.data(), &n_ao, &beta, P.data(), &n_ao);
}

void weighted_density(const linalg::RealMatrix& C, const linalg::RealVector& eps_orb, int n_ao, int n_occ, double fill,
                      linalg::RealMatrix& W, std::vector<double>& scaled)
{
    const double beta = 0;
    scaled.resize(static_cast<std::size_t>(n_ao) * static_cast<std::size_t>(n_occ));
    for (int o = 0; o < n_occ; ++o)
    {
        const double e = eps_orb(o);
        const double* col = C.data() + static_cast<std::size_t>(o) * static_cast<std::size_t>(n_ao);
        double* dst = scaled.data() + static_cast<std::size_t>(o) * static_cast<std::size_t>(n_ao);
        for (int mu = 0; mu < n_ao; ++mu)
            dst[mu] = e * col[mu];
    }
    dgemm_("N", "T", &n_ao, &n_ao, &n_occ, &fill, scaled.data(), &n_ao, C.data(), &n_ao, &beta, W.data(), &n_ao);
}

/// @brief Diagonal of \f$PS\f$ — the Mulliken AO populations.
///
/// \f$(PS)_{\mu\mu}=\sum_\nu P_{\mu\nu}S_{\nu\mu}\f$ and both matrices are
/// symmetric, so this is a column-wise elementwise product: \f$O(N^2)\f$.
/// Forming the whole \f$PS\f$ product to read its diagonal is \f$O(N^3)\f$
/// for the same numbers.
void ps_diagonal(const linalg::RealMatrix& P, const linalg::RealMatrix& S, int n_ao, std::vector<double>& out)
{
    out.assign(static_cast<std::size_t>(n_ao), 0.0);
    const double* __restrict pd = P.data();
    const double* __restrict sd = S.data();
    for (int nu = 0; nu < n_ao; ++nu)
    {
        const std::size_t off = static_cast<std::size_t>(nu) * static_cast<std::size_t>(n_ao);
        const double* __restrict pc = pd + off;
        const double* __restrict sc = sd + off;
        for (int mu = 0; mu < n_ao; ++mu)
            out[static_cast<std::size_t>(mu)] += pc[mu] * sc[mu];
    }
}

/// Σ_μν A_μν B_μν — Tr(AB) for the symmetric density/Hamiltonian pair.
double trace_product(const linalg::RealMatrix& a, const linalg::RealMatrix& b)
{
    const int n = static_cast<int>(a.shape(0));
    double t = 0;
    for (int mu = 0; mu < n; ++mu)
    {
        for (int nu = 0; nu < n; ++nu)
            t += a(mu, nu) * b(mu, nu);
    }
    return t;
}

// ── 3ob-3-1 path (internal Ha / Bohr; public eV / Å) ───────────────────

namespace
{
constexpr std::span<const Dftb3obPair> groups[]{kDftb3obPairs,           basis_data::k3obPPairs,
                                                basis_data::k3obSPairs,  basis_data::k3obReversePairs,
                                                basis_data::k3obPsPairs, basis_data::k3obSpPairs};
}

bool uses_spd_3ob(const Frame& frame)
{
    const auto* numbers = frame.span(kAtom_atomic_number).data();
    return std::ranges::any_of(std::span(numbers, frame.nlocal()), [](int z) {
        return std::ranges::find(k3obSpdElements, z, &Dftb3obElement::z) != std::end(k3obSpdElements);
    });
}

double spd_cutoff_3ob()
{
    static const double reach = [] {
        double radius = 0.;
        for (auto group : groups)
        {
            for (const auto& p : group)
                radius = std::max({radius, p.rep_cutoff, p.grid * p.n_grid + 1.});
        }
        return radius * units::kBohrInAngstrom;
    }();
    return reach;
}

const Dftb3obElement& element_3ob(int z, bool include_d)
{
    for (const auto& kDftb3obElement : kDftb3obElements)
    {
        if (kDftb3obElement.z == z)
            return kDftb3obElement;
    }
    if (include_d)
    {
        for (const auto& element : k3obSpdElements)
        {
            if (element.z == z)
                return element;
        }
    }
    throw std::runtime_error("ThreeOb: unsupported element Z=" + std::to_string(z) +
                             (include_d ? " (H/C/N/O/P/S only)" : " (H/C/N/O only)"));
}

const Dftb3obPair& pair_3ob(int za, int zb, const SlaterKosterSet* tables)
{
    if (tables)
        return tables->pair(za, zb);
    for (auto group : groups)
    {
        for (const auto& pair : group)
        {
            if (pair.z_a == za && pair.z_b == zb)
                return pair;
        }
    }
    throw std::runtime_error("ThreeOb: no SK table for pair Z=" + std::to_string(za) + "-" + std::to_string(zb));
}

namespace
{

// Uniform eight-point Lagrange interpolation. Accumulate all radial
// channels together so each point is read exactly once.
template <std::size_t N>
void interp_3ob_sk(const Dftb3obPair& p, double r, double (&out)[N], double* derivative = nullptr)
{
    if (derivative)
        std::fill_n(derivative, N, 0.);
    std::fill_n(out, N, 0.);
    const double end = p.n_grid * p.grid;
    if (r >= end + 1)
        return;
    int last = std::clamp(static_cast<int>(r / p.grid) + 4, 8, p.n_grid);
    auto sample = [&](double distance, double* y, double* slope = nullptr) {
        const double x = distance / p.grid - (last - 7);
        for (int i = 0; i < 8; ++i)
        {
            // Product rule without division by x-j, including exact knots.
            double w = 1;
            double dw = 0;
            for (int j = 0; j < 8; ++j)
            {
                if (i != j)
                {
                    dw = (dw * (x - j) + w) / (i - j);
                    w *= (x - j) / (i - j);
                }
            }
            const int row = last - 8 + i;
            auto add = [&](const double* v) {
                for (std::size_t k = 0; k < N; ++k)
                    y[k] += w * v[k];
                if (slope)
                {
                    for (std::size_t k = 0; k < N; ++k)
                        slope[k] += dw * v[k] / p.grid;
                }
            };
            if constexpr (N == 12)
            {
                add(p.d[row]);
            }
            else
            {
                static_assert(N == 8);
                const auto& t = p.sk[row];
                const double v[] = {t.h_ss, t.h_sp, t.h_pps, t.h_ppp, t.s_ss, t.s_sp, t.s_pps, t.s_ppp};
                add(v);
            }
        }
    };
    if (r < end)
    {
        sample(r, out, derivative);
        return;
    }
    // Quintic continuation to zero over the last Bohr, matching value,
    // slope and curvature at the final grid point.
    constexpr double h = 1e-5;
    double l[N]{};
    double m[N]{};
    double u[N]{};
    sample(end - h, l);
    sample(end, m);
    sample(end + h, u);
    const double x = end + 1 - r;
    for (std::size_t k = 0; k < N; ++k)
    {
        const double d = (l[k] - u[k]) / (2 * h);
        const double dd = (l[k] + u[k] - 2 * m[k]) / (h * h);
        const double a = 10 * m[k] - 4 * d + 0.5 * dd;
        const double b = -15 * m[k] + 7 * d - dd;
        const double c = 6 * m[k] - 3 * d + 0.5 * dd;
        out[k] = ((c * x + b) * x + a) * x * x * x;
        if (derivative)
            derivative[k] = -((5 * c * x + 4 * b) * x + 3 * a) * x * x;
    }
}

// Only ordered pairs with d orbitals on the second centre have sd/pd data.
class DChannels
{
  public:
    DChannels(const Dftb3obElement& a, const Dftb3obElement& b, double r, bool derivative)
    {
        if (b.n_ao == 9)
            interp_3ob_sk(pair_3ob(a.z, b.z), r, value_, derivative ? slope_ : nullptr);
    }

    template <bool Derivative>
    [[nodiscard]] double d_channel(int matrix, int channel, double /*r*/) const
    {
        return (Derivative ? slope_ : value_)[6 * matrix + channel];
    }

  private:
    double value_[12]{};
    double slope_[12]{};
};

template <bool Derivative, class Write>
void rotate_d(const Dftb3obElement& a, const Dftb3obElement& b, double r, const double* dir, Write write)
{
    if (a.n_ao < 9 && b.n_ao < 9)
        return;
    const DChannels ab(a, b, r, Derivative);
    const DChannels ba(b, a, r, Derivative);
    d_block<Derivative>(ab, ba, a.n_ao, b.n_ao, r, dir, write);
}

} // namespace

double rep_3ob(const Dftb3obPair& p, double r_bohr)
{
    if (r_bohr >= p.rep_cutoff)
        return 0.0;
    // First interval start
    const double r0 = p.rep_int[0];
    if (r_bohr < r0)
        return std::exp(-p.rep_a1 * r_bohr + p.rep_a2) + p.rep_a3;
    for (int i = 0; i < p.n_rep_int; ++i)
    {
        const double* iv = p.rep_int + static_cast<std::size_t>(i) * 8;
        const double ra = iv[0];
        const double rb = iv[1];
        if (r_bohr < rb || std::abs(r_bohr - rb) < 1e-14)
        {
            const double dr = r_bohr - ra;
            double e = 0;
            double pow = 1.0;
            for (int k = 0; k < 6; ++k)
            {
                e += iv[2 + k] * pow;
                pow *= dr;
            }
            return e;
        }
    }
    return 0.0;
}

/// dE_rep/dR [Ha/Bohr] of the 3ob repulsive (exp + spline).
double rep_3ob_dr(const Dftb3obPair& p, double r_bohr)
{
    if (r_bohr >= p.rep_cutoff)
        return 0.0;
    const double r0 = p.rep_int[0];
    if (r_bohr < r0)
        return -p.rep_a1 * std::exp(-p.rep_a1 * r_bohr + p.rep_a2);
    for (int i = 0; i < p.n_rep_int; ++i)
    {
        const double* iv = p.rep_int + static_cast<std::size_t>(i) * 8;
        const double ra = iv[0];
        const double rb = iv[1];
        if (r_bohr < rb || std::abs(r_bohr - rb) < 1e-14)
        {
            const double dr = r_bohr - ra;
            // e = c0 + c1 dr + c2 dr^2 + ... + c5 dr^5
            // de/dr = c1 + 2 c2 dr + ... + 5 c5 dr^4
            double de = 0;
            double pow = 1.0;
            for (int k = 1; k < 6; ++k)
            {
                de += static_cast<double>(k) * iv[2 + k] * pow;
                pow *= dr;
            }
            return de;
        }
    }
    return 0.0;
}

void fill_sk_block_3ob(const Dftb3obElement& ea, const Dftb3obElement& eb, int za, int zb, double dx, double dy,
                       double dz, double r, linalg::RealMatrix& H0, linalg::RealMatrix& S, int ia0, int ib0,
                       const SlaterKosterSet* tables)
{
    if (r < 1e-12)
        return;
    const double inv_r = 1.0 / r;
    const double l = dx * inv_r;
    const double m = dy * inv_r;
    const double n = dz * inv_r;

    const Dftb3obPair& p_ab = pair_3ob(za, zb, tables);
    double ch[8];
    interp_3ob_sk(p_ab, r, ch);
    double Hss = ch[0];
    double Hsp = ch[1];
    double Hpps = ch[2];
    double Hppp = ch[3];
    double Sss = ch[4];
    double Ssp = ch[5];
    double Spps = ch[6];
    double Sppp = ch[7];
    // A_p-B_s uses B_s-A_p with the bond direction reversed.
    double Hps = Hsp;
    double Sps = Ssp;
    if (ea.n_ao >= 4 && za != zb)
    {
        const Dftb3obPair& p_ba = pair_3ob(zb, za, tables);
        double rev[8];
        interp_3ob_sk(p_ba, r, rev);
        Hps = rev[1];
        Sps = rev[5];
    }

    auto set_hs = [&](int i, int j, double hv, double sv) {
        H0(ia0 + i, ib0 + j) = hv;
        H0(ib0 + j, ia0 + i) = hv;
        S(ia0 + i, ib0 + j) = sv;
        S(ib0 + j, ia0 + i) = sv;
    };

    const double dir[3] = {l, m, n};
    rotate_d<false>(ea, eb, r, dir, [&](int matrix, int i, int j, const BondScalar& v) {
        auto& block = matrix == 0 ? H0 : S;
        block(ia0 + i, ib0 + j) = block(ib0 + j, ia0 + i) = v.value;
    });
    set_hs(0, 0, Hss, Sss);
    if (ea.n_ao >= 1 && eb.n_ao >= 4)
    {
        set_hs(0, 1, l * Hsp, l * Ssp);
        set_hs(0, 2, m * Hsp, m * Ssp);
        set_hs(0, 3, n * Hsp, n * Ssp);
    }
    if (ea.n_ao >= 4 && eb.n_ao >= 1)
    {
        set_hs(1, 0, -l * Hps, -l * Sps);
        set_hs(2, 0, -m * Hps, -m * Sps);
        set_hs(3, 0, -n * Hps, -n * Sps);
    }
    if (ea.n_ao >= 4 && eb.n_ao >= 4)
    {
        for (int a = 0; a < 3; ++a)
        {
            for (int b = 0; b < 3; ++b)
            {
                const double d_ab = (a == b) ? 1.0 : 0.0;
                const double hv = dir[a] * dir[b] * (Hpps - Hppp) + d_ab * Hppp;
                const double sv = dir[a] * dir[b] * (Spps - Sppp) + d_ab * Sppp;
                set_hs(1 + a, 1 + b, hv, sv);
            }
        }
    }
}

/// SK block derivatives w.r.t. bond vector R_B − R_A [Bohr] (3ob tables).
void fill_sk_block_deriv_3ob(const Dftb3obElement& ea, const Dftb3obElement& eb, int za, int zb, double dx, double dy,
                             double dz, double r, linalg::RealMatrix dH0[3], linalg::RealMatrix dS[3], int ia0, int ib0,
                             const SlaterKosterSet* tables)
{
    if (r < 1e-12)
        return;
    const double inv_r = 1.0 / r;
    const double dir[3] = {dx * inv_r, dy * inv_r, dz * inv_r};

    const Dftb3obPair& p_ab = pair_3ob(za, zb, tables);
    double ch[8];
    double dch[8];
    interp_3ob_sk(p_ab, r, ch, dch);
    double Hsp = ch[1];
    double Hpps = ch[2];
    double Hppp = ch[3];
    double Ssp = ch[5];
    double Spps = ch[6];
    double Sppp = ch[7];
    double dHss = dch[0];
    double dHsp = dch[1];
    double dHpps = dch[2];
    double dHppp = dch[3];
    double dSss = dch[4];
    double dSsp = dch[5];
    double dSpps = dch[6];
    double dSppp = dch[7];
    // A_p-B_s uses B_s-A_p with the bond direction reversed.
    double Hps = Hsp;
    double Sps = Ssp;
    double dHps = dHsp;
    double dSps = dSsp;
    if (ea.n_ao >= 4 && za != zb)
    {
        const Dftb3obPair& p_ba = pair_3ob(zb, za, tables);
        double rev[8];
        double drev[8];
        interp_3ob_sk(p_ba, r, rev, drev);
        Hps = rev[1];
        Sps = rev[5];
        dHps = drev[1];
        dSps = drev[5];
    }

    rotate_d<true>(ea, eb, r, dir, [&](int matrix, int i, int j, const BondScalar& v) {
        for (int k = 0; k < 3; ++k)
            (matrix == 0 ? dH0[k] : dS[k])(ia0 + i, ib0 + j) = v.gradient[k];
    });
    auto ddir = [&](int alpha, int k) {
        const double dab = (alpha == k) ? 1.0 : 0.0;
        return (dab - dir[alpha] * dir[k]) * inv_r;
    };

    for (int k = 0; k < 3; ++k)
    {
        const double dr_dk = dir[k];
        dH0[k](ia0, ib0) = dHss * dr_dk;
        dS[k](ia0, ib0) = dSss * dr_dk;

        if (ea.n_ao >= 1 && eb.n_ao >= 4)
        {
            for (int a = 0; a < 3; ++a)
            {
                dH0[k](ia0, ib0 + 1 + a) = ddir(a, k) * Hsp + dir[a] * dHsp * dr_dk;
                dS[k](ia0, ib0 + 1 + a) = ddir(a, k) * Ssp + dir[a] * dSsp * dr_dk;
            }
        }
        if (ea.n_ao >= 4 && eb.n_ao >= 1)
        {
            for (int a = 0; a < 3; ++a)
            {
                dH0[k](ia0 + 1 + a, ib0) = -(ddir(a, k) * Hps + dir[a] * dHps * dr_dk);
                dS[k](ia0 + 1 + a, ib0) = -(ddir(a, k) * Sps + dir[a] * dSps * dr_dk);
            }
        }
        if (ea.n_ao >= 4 && eb.n_ao >= 4)
        {
            const double dHsig = dHpps - dHppp;
            const double dSsig = dSpps - dSppp;
            const double Hsig = Hpps - Hppp;
            const double Ssig = Spps - Sppp;
            for (int a = 0; a < 3; ++a)
            {
                for (int b = 0; b < 3; ++b)
                {
                    const double dab = (a == b) ? 1.0 : 0.0;
                    dH0[k](ia0 + 1 + a, ib0 + 1 + b) = (ddir(a, k) * dir[b] + dir[a] * ddir(b, k)) * Hsig +
                                                       dir[a] * dir[b] * dHsig * dr_dk + dab * dHppp * dr_dk;
                    dS[k](ia0 + 1 + a, ib0 + 1 + b) = (ddir(a, k) * dir[b] + dir[a] * ddir(b, k)) * Ssig +
                                                      dir[a] * dir[b] * dSsig * dr_dk + dab * dSppp * dr_dk;
                }
            }
        }
    }
}

ForceScratch3ob::ForceScratch3ob(int orbitals, int occupied) : scaled(static_cast<std::size_t>(orbitals) * occupied)
{
    const auto m = static_cast<std::size_t>(orbitals);
    W.resize({m, m});
    for (int i = 0; i < 3; ++i)
    {
        dH0[i].resize({9, 9});
        dS[i].resize({9, 9});
    }
}

void spin_force_densities_3ob(ForceScratch3ob& scratch, const linalg::RealMatrix& alpha, const linalg::RealMatrix& beta,
                              const linalg::RealVector& eps, const linalg::RealVector& eps_beta, int n_alpha,
                              int n_beta, const std::vector<double>& magnetic, linalg::RealMatrix& density,
                              const linalg::RealMatrix& density_beta, linalg::RealMatrix& work)
{
    const int n_ao = static_cast<int>(magnetic.size());
    // Fold the spin part of dH/dS into the Pulay matrix. The shared
    // pair contraction then needs just P_total and the charge shift.
    auto& W = scratch.W;
    weighted_density(beta, eps_beta, n_ao, n_beta, 1., work, scratch.scaled);
    weighted_density(alpha, eps, n_ao, n_alpha, 1., W, scratch.scaled);
    for (int j = 0; j < n_ao; ++j)
    {
        for (int i = 0; i < n_ao; ++i)
        {
            W(i, j) += work(i, j) - 0.5 * (magnetic[i] + magnetic[j]) * (density(i, j) - density_beta(i, j));
            density(i, j) += density_beta(i, j);
        }
    }
}

/// Closed-form nuclear gradient (+ optional intensive stress) for spin-summed
/// SCC-DFTB2/3 on 3ob tables. Internally Ha/Bohr; writes Frame forces in eV/Å and
/// stress in eV/Å³ Voigt (xx,yy,zz,xy,xz,yz), mechanical convention
/// σ = −(1/Ω)∂E/∂ε — same assembly and same sign as the restricted MioSketch
/// path.
///
/// Under homogeneous strain the bond derivative contracts with the
/// complete translated displacement, including images of the same atom.
///
/// @param vol_a3 Cell volume Ω [Å³]; only read when `stress_voigt` is non-null.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): one walk over the pairs fills every term
void analytic_forces_3ob(ForceScratch3ob& scratch, int n_at, const std::vector<const Dftb3obElement*>& el,
                         const std::vector<int>& ao0, const std::vector<int>& Z, const std::vector<double>& x_b,
                         const std::vector<double>& y_b, const std::vector<double>& z_b, const std::vector<double>& dq,
                         AccReal* fx, AccReal* fy, AccReal* fz, bool want_forces,
                         double* stress_voigt /* nullable, length 6 */, double vol_a3, const Dftb3Scc* third,
                         const std::vector<double>& dV, const linalg::RealMatrix& P, Dftb3Lattice* lattice,
                         const Dftb3KMesh* mesh, const DftbImages* images, const PairList* molecule,
                         const SlaterKosterSet* tables)
{
    if (third && !lattice && !molecule)
        throw std::logic_error("DFTB3: molecular forces require a complete NeighborList");
    auto dist = [&](int i, int j, double& dx, double& dy, double& dz) {
        dx = x_b[static_cast<std::size_t>(j)] - x_b[static_cast<std::size_t>(i)];
        dy = y_b[static_cast<std::size_t>(j)] - y_b[static_cast<std::size_t>(i)];
        dz = z_b[static_cast<std::size_t>(j)] - z_b[static_cast<std::size_t>(i)];
        return std::sqrt(dx * dx + dy * dy + dz * dz);
    };

    if (tables && !molecule)
        throw std::invalid_argument("DFTB2: imported SKF forces need full molecular neighbor rows");
    auto& [W, dH0, dS, scaled] = scratch;

    constexpr double fscale = units::kHartreePerBohrInEvPerAngstrom;

    // One SK block spans at most 9×9 AOs (s + p + d). Sizing this scratch by the
    // whole basis and re-zeroing it per pair-image made the force walk
    // O(N²·n_ao²): 141 MB of memset for every bond in a 1088-atom cell.
    // `set_block_derivative` assigns every element it reads back, so the
    // scratch needs neither the size nor the zeroing.
    // ∂E/∂ε in Voigt order [Ha] (strain is dimensionless), before −1/Ω.
    double dE_de[6] = {0, 0, 0, 0, 0, 0};

    for (int a = 0; a < n_at; ++a)
    {
        const auto& ea = *el[static_cast<std::size_t>(a)];
        const int ia = ao0[static_cast<std::size_t>(a)];
        auto bond = [&](int b, double dx, double dy, double dz, double r, Dftb3KMesh::Image translation = {}) {
            if (a == b && !stress_voigt)
                return;
            const auto& eb = *el[b];
            const int ib = ao0[static_cast<std::size_t>(b)];
            const double dir[3] = {dx / r, dy / r, dz / r};
            double dE_dbond[3] = {0, 0, 0}; // ∂E/∂bond [Ha/Bohr]

            if (r <= internal::sk_cutoff_3ob(Z[a], Z[b], tables))
            {
                fill_sk_block_deriv_3ob(ea, eb, Z[static_cast<std::size_t>(a)], Z[static_cast<std::size_t>(b)], dx, dy,
                                        dz, r, dH0, dS, 0, 0, tables);
                const double shift = 0.5 * (dV[static_cast<std::size_t>(a)] + dV[static_cast<std::size_t>(b)]);
                const int na = ea.n_ao;
                const int nb = eb.n_ao;
                Dftb3KMesh::Block image_p;
                Dftb3KMesh::Block image_w;
                if (mesh)
                    mesh->project(translation, ia, ib, na, nb, image_p, image_w);
                for (int k = 0; k < 3; ++k)
                {
                    double acc = 0;
                    for (int i = 0; i < na; ++i)
                    {
                        for (int j = 0; j < nb; ++j)
                        {
                            const double p = mesh ? image_p[nb * i + j] : P(ia + i, ib + j);
                            const double w = mesh ? image_w[nb * i + j] : W(ia + i, ib + j);
                            const double dh = dH0[k](i, j);
                            const double ds = dS[k](i, j);
                            acc += p * (dh + shift * ds) - w * ds;
                        }
                    }
                    dE_dbond[k] += 2.0 * acc;
                }
            }

            const double charge_gradient =
                (lattice || images) ? 0.
                : third             ? third->pair_energy_distance_derivative(a, b, dq)
                                    : dq[a] * dq[b] * dftb_gamma::dgamma_dr_au(r, ea.hubbard_u, eb.hubbard_u);
            for (int k = 0; k < 3; ++k)
                dE_dbond[k] += charge_gradient * dir[k];

            const auto& pr = pair_3ob(Z[a], Z[b], tables);
            const double dErep_dr = rep_3ob_dr(pr, r);
            for (int k = 0; k < 3; ++k)
            {
                dE_dbond[k] += dErep_dr * dir[k];
                // Mesh rows keep one orientation except for self-images.
                if (images && !lattice && (!mesh || a == b))
                    dE_dbond[k] *= 0.5;
            }

            // The periodic third-order rows include both T and -T for
            // self-images, but only one orientation for distinct atoms.
            if (lattice && a == b)
            {
                for (double& component : dE_dbond)
                    component *= .5;
            }

            // F = −∂E/∂R; bond = R_B − R_A ⇒ F_A += ∂E/∂bond, F_B −= ∂E/∂bond
            // after converting Ha/Bohr → eV/Å.
            if (want_forces && a != b && fx && fy && fz)
            {
                const double fax = dE_dbond[0] * fscale;
                const double fay = dE_dbond[1] * fscale;
                const double faz = dE_dbond[2] * fscale;
                fx[a] += static_cast<AccReal>(fax);
                fy[a] += static_cast<AccReal>(fay);
                fz[a] += static_cast<AccReal>(faz);
                fx[b] -= static_cast<AccReal>(fax);
                fy[b] -= static_cast<AccReal>(fay);
                fz[b] -= static_cast<AccReal>(faz);
            }

            if (stress_voigt)
            {
                // Pair virial, Voigt order and sign taken from the restricted
                // MioSketch path: off-diagonals are doubled because the affine
                // strain is symmetric (ε_αβ = ε_βα = h). [Ha], bond in Bohr.
                const double R[3] = {dx, dy, dz};
                dE_de[0] += dE_dbond[0] * R[0];
                dE_de[1] += dE_dbond[1] * R[1];
                dE_de[2] += dE_dbond[2] * R[2];
                dE_de[3] += dE_dbond[0] * R[1] + dE_dbond[1] * R[0]; // xy
                dE_de[4] += dE_dbond[0] * R[2] + dE_dbond[2] * R[0]; // xz
                dE_de[5] += dE_dbond[1] * R[2] + dE_dbond[2] * R[1]; // yz
            }
        };
        if (images && !lattice)
        {
            if (mesh)
            {
                images->translated_bonds(a, bond);
            }
            else
            {
                images->bonds(a, bond);
            }
        }
        else if (lattice)
        {
            for (const auto& image : lattice->bonds(a))
                bond(image.b, image.x, image.y, image.z, image.r, image.translation);
        }
        else
        {
            auto direct = [&](int b) {
                double dx = 0;
                double dy = 0;
                double dz = 0;
                const double r = dist(a, b, dx, dy, dz);
                if (r >= 1e-12)
                    bond(b, dx, dy, dz, r);
            };
            if (molecule)
            {
                molecular_bonds_3ob(*molecule, a, direct);
            }
            else
            {
                for (int b = a + 1; b < n_at; ++b)
                    direct(b);
            }
        }
    }
    if (lattice && want_forces)
        lattice->add_forces(dq, fx, fy, fz, images);
    if (stress_voigt)
    {
        if (vol_a3 <= 0.0)
            throw std::runtime_error("DFTB2(ThreeOb): non-positive box volume for stress");
        // ∂E/∂ε [Ha] → [eV]; Ω [Å³] ⇒ σ [eV/Å³].
        for (int v = 0; v < 6; ++v)
            stress_voigt[v] = -dE_de[v] * units::kHartreeInEv / vol_a3;
    }
}

} // namespace ATV::cpu::semiempirical::internal
