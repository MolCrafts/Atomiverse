/// @file cpu/scf/internal/kpoint_hf.cpp
/// @brief Periodic k-point RHF and UHF. KUHF iteration is `cpu::scf::KUHF`;
///        this file only steps one cycle.

#include "atomiverse/cpu/scf/internal/kpoint_hf.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/scf/internal/kpoint_hf_gradient.h"
#include "atomiverse/cpu/scf/internal/kpoint_hf_stress.h"
#include "atomiverse/cpu/scf/internal/krhf_fermi.h"
#include "atomiverse/cpu/units/frame.h"

#include "atomiverse/core/units.h"
#include "atomiverse/cpu/electronic/k_points.h"
#include "atomiverse/cpu/linalg/eigensolve.h"
#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/cpu/scf/internal/basis_workspace.h"
#include "atomiverse/cpu/scf/native_integrals.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numbers>
#include <omp.h>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>

namespace ATV::cpu::scf::internal
{

namespace
{

constexpr double kPi = std::numbers::pi;
constexpr double kPrecision = 1e-8;

int fft_bin(int i, int n)
{
    // np.fft.fftfreq(n)[i] * n, odd or even.
    if (i <= (n - 1) / 2)
        return i;
    return i - n;
}

double estimate_rcut_one(double alpha, int l, double c, double precision)
{
    // Real-space cutoff estimate.
    const double theta = alpha * 0.5;
    const double a1 = 1.0 / std::sqrt(alpha * 2.0);
    const double norm_ang = (2.0 * l + 1.0) / (4.0 * kPi);
    double fac = 2.0 * kPi * c * c * norm_ang / theta / precision;
    fac *= 4.0 * alpha * alpha;
    double r0 = 20.0;
    const auto pl = static_cast<double>(2 * l + 2);
    for (int it = 0; it < 2; ++it)
    {
        const double mid = r0 * 0.5 + a1;
        r0 = std::sqrt(std::log(fac * r0 * std::pow(mid, pl) + 1.0) / theta);
    }
    return r0;
}

double estimate_ke_one(double alpha, int l, double c, double precision)
{
    // Kinetic-energy cutoff estimate for the full Coulomb interaction.
    const double norm_ang = (2.0 * l + 1.0) / (4.0 * kPi);
    const double fac = 32.0 * kPi * kPi * std::pow(2.0 * kPi, 1.5) * c * c * norm_ang /
                       std::pow(2.0 * alpha, 2.0 * l + 0.5) / precision;
    double ecut = 20.0;
    const double pl = static_cast<double>(l) - 0.5;
    for (int it = 0; it < 2; ++it)
        ecut = std::log(fac * std::pow(ecut * 2.0, pl) + 1.0) * 4.0 * alpha;
    return ecut;
}

struct CMat
{
    int n = 0;
    std::vector<std::complex<double>> a;
    std::complex<double>& operator()(int i, int j) { return a[i * n + j]; }
    std::complex<double> operator()(int i, int j) const { return a[i * n + j]; }
    static CMat zeros(int n)
    {
        CMat m;
        m.n = n;
        m.a.assign(static_cast<std::size_t>(n) * n, {0.0, 0.0});
        return m;
    }
    void hermitize()
    {
        for (int i = 0; i < n; ++i)
        {
            (*this)(i, i) = {(*this)(i, i).real(), 0.0};
            for (int j = i + 1; j < n; ++j)
            {
                const std::complex<double> h = 0.5 * ((*this)(i, j) + std::conj((*this)(j, i)));
                (*this)(i, j) = h;
                (*this)(j, i) = std::conj(h);
            }
        }
    }
    [[nodiscard]] linalg::CplxMatrix to_xt() const
    {
        linalg::CplxMatrix m = xt::zeros<std::complex<double>>({n, n});
        for (int i = 0; i < n; ++i)
        {
            for (int j = 0; j < n; ++j)
                m(i, j) = (*this)(i, j);
        }
        return m;
    }
};

std::vector<std::array<double, 3>> image_vectors(const Box& box, double rcut, const std::array<double, 3>& reach)
{
    int m[3];
    for (int d = 0; d < 3; ++d)
    {
        double bound = rcut / box.face_height(d);
        for (int j = 0; j < 3; ++j)
            bound += std::abs(box.inv_cell()(d, j)) * reach[j];
        if (!(bound < std::numeric_limits<int>::max() / 2.0 - 1.))
            throw std::invalid_argument("k-point HF image range exceeds the index limit");
        m[d] = static_cast<int>(std::ceil(bound));
    }
    std::vector<std::array<double, 3>> ts;
    ts.reserve((std::size_t{2} * m[0] + 1) * (2 * m[1] + 1) * (2 * m[2] + 1));
    for (int ix = -m[0]; ix <= m[0]; ++ix)
    {
        for (int iy = -m[1]; iy <= m[1]; ++iy)
        {
            for (int iz = -m[2]; iz <= m[2]; ++iz)
            {
                const auto t =
                    box.to_cartesian({static_cast<double>(ix), static_cast<double>(iy), static_cast<double>(iz)});
                // The lattice sum accounts for the extent of the cell. Bound
                // the distance to any relevant pair by the distance to its
                // displacement box.
                double r2 = 0;
                for (int d = 0; d < 3; ++d)
                {
                    const double gap = std::max(0.0, std::abs(t[d]) - reach[d]);
                    r2 += gap * gap;
                }
                if (std::sqrt(r2) <= rcut + 1e-12)
                    ts.push_back({t[0], t[1], t[2]});
            }
        }
    }
    if (ts.empty())
        ts.push_back({0.0, 0.0, 0.0});
    return ts;
}

void grid_geometry(const Box& box, const int mesh[3], std::vector<double>& coords, std::vector<double>& gv)
{
    const int ng = mesh[0] * mesh[1] * mesh[2];
    coords.resize(static_cast<size_t>(ng) * 3);
    gv.resize(coords.size());
    const auto b = box.recip_cell();
    for (int g = 0; g < ng; ++g)
    {
        Vec3 bin{static_cast<double>(fft_bin(g / mesh[2] / mesh[1], mesh[0])),
                 static_cast<double>(fft_bin(g / mesh[2] % mesh[1], mesh[1])),
                 static_cast<double>(fft_bin(g % mesh[2], mesh[2]))};
        const auto r = box.to_cartesian({bin[0] / mesh[0], bin[1] / mesh[1], bin[2] / mesh[2]});
        const auto q = b * bin;
        for (int d = 0; d < 3; ++d)
        {
            coords[3 * g + d] = r[d];
            gv[3 * g + d] = q[d];
        }
    }
}

std::vector<double> coulomb_kernel(const Box& box, const int mesh[3], const double* gv, const Vec3& shift, double zero)
{
    const int ng = mesh[0] * mesh[1] * mesh[2];
    const auto b = box.recip_cell();
    std::vector<double> coul(ng);
    for (int g = 0; g < ng; ++g)
    {
        const auto q = wrapped_wavevector(box.cell(), b, mesh, gv + size_t{3} * g, shift);
        const double g2 = q.norm_squared();
        coul[g] = g2 == 0 ? zero : 4 * kPi / g2;
    }
    return coul;
}

using Complex = std::complex<double>;
using Axis = std::array<double, 3>;
using Panel = std::vector<Complex>;

// Orthorhombic translations factor along the three axes. Sum each primitive
// and its center derivative in 1D, then form the tensor product on the mesh.
// The rectangular image envelope includes the entire radial cutoff sphere.
void eval_ao(const std::vector<native::Shell>& shells, const std::vector<Axis>& images, const double L[3],
             std::array<int, 3> mesh, const Axis& kpt, Panel& ao, Panel* derivative)
{
    const auto n = shells.size();
    const int ng = fft_grid_size(mesh);
    ao.assign(n * ng, 0.);
    if (derivative)
        derivative->assign(3 * n * ng, 0.);
    Axis extent{};
    for (const auto& t : images)
    {
        for (int d = 0; d < 3; ++d)
            extent[d] = std::max(extent[d], std::abs(t[d]));
    }
    for (size_t mu = 0; mu < n; ++mu)
    {
        const auto& sh = shells[mu];
        for (int p = 0; p < sh.n_prim; ++p)
        {
            std::array<Panel, 3> v;
            std::array<Panel, 3> dv;
            for (int d = 0; d < 3; ++d)
            {
                v[d].resize(mesh[d]);
                dv[d].resize(mesh[d]);
                const bool linear = sh.l == 1 && sh.cart == d;
                const int limit = static_cast<int>(std::round(extent[d] / L[d]));
                for (int i = -limit; i <= limit; ++i)
                {
                    const auto phase = std::polar(1., kpt[d] * i * L[d]);
                    for (int j = 0; j < mesh[d]; ++j)
                    {
                        const double u = fft_bin(j, mesh[d]) * L[d] / mesh[d] - sh.center[d] - i * L[d];
                        const double a = sh.alpha[p];
                        const auto e = phase * std::exp(-a * u * u);
                        const double poly = linear ? u : 1.;
                        v[d][j] += poly * e;
                        dv[d][j] += (2 * a * u * poly - (linear ? 1. : 0.)) * e;
                    }
                }
            }
#pragma omp parallel for schedule(static)
            for (int x = 0; x < mesh[0]; ++x)
            {
                for (int y = 0; y < mesh[1]; ++y)
                {
                    const auto xy = sh.coeff[p] * v[0][x] * v[1][y];
                    const auto dx = sh.coeff[p] * dv[0][x] * v[1][y];
                    const auto dy = sh.coeff[p] * v[0][x] * dv[1][y];
                    for (int z = 0; z < mesh[2]; ++z)
                    {
                        const auto index = ((x * mesh[1] + y) * mesh[2] + z) * n + mu;
                        ao[index] += xy * v[2][z];
                        if (derivative)
                        {
                            (*derivative)[3 * index] += dx * v[2][z];
                            (*derivative)[3 * index + 1] += dy * v[2][z];
                            (*derivative)[3 * index + 2] += xy * dv[2][z];
                        }
                    }
                }
            }
        }
    }
}

CMat bloch_1e(const std::vector<native::Shell>& shells, const std::vector<std::array<double, 3>>& images,
              const double kpt[3], bool kinetic)
{
    const int nao = static_cast<int>(shells.size());
    CMat m = CMat::zeros(nao);
    for (int i = 0; i < nao; ++i)
    {
        for (int j = 0; j < nao; ++j)
        {
            std::complex<double> acc{0.0, 0.0};
            for (const auto& T : images)
            {
                native::Shell b = shells[static_cast<std::size_t>(j)];
                b.center[0] += T[0];
                b.center[1] += T[1];
                b.center[2] += T[2];
                const double integ = kinetic ? native::kinetic(shells[static_cast<std::size_t>(i)], b)
                                             : native::overlap(shells[static_cast<std::size_t>(i)], b);
                const std::complex<double> phase =
                    std::exp(std::complex<double>(0.0, kpt[0] * T[0] + kpt[1] * T[1] + kpt[2] * T[2]));
                acc += phase * integ;
            }
            m(i, j) = acc;
        }
    }
    m.hermitize();
    return m;
}

struct Orth
{
    linalg::CplxMatrix X; // nao x nmo
    int nmo = 0;
};

Orth canonical_x(const CMat& S)
{
    std::vector<double> eval;
    linalg::CplxMatrix U;
    linalg::eigh_hermitian(S.to_xt(), eval, U);
    const int n = S.n;
    int first = 0;
    constexpr double kDrop = 1e-8;
    while (first < n && eval[static_cast<std::size_t>(first)] < kDrop)
        ++first;
    if (first < n && eval[static_cast<std::size_t>(first)] < -1e-8)
        throw std::runtime_error("KRHF: Bloch overlap is not positive semidefinite");
    const int m = n - first;
    if (m <= 0)
        throw std::runtime_error("KRHF: overlap has no positive eigenvalue");
    Orth o;
    o.nmo = m;
    o.X = xt::zeros<std::complex<double>>({n, m});
    for (int j = 0; j < m; ++j)
    {
        const double inv = 1.0 / std::sqrt(eval[static_cast<std::size_t>(first) + j]);
        for (int i = 0; i < n; ++i)
            o.X(i, j) = U(i, first + j) * inv;
    }
    return o;
}

void eigh_fock(const CMat& F, const Orth& orth, std::vector<double>& eps, linalg::CplxMatrix& C, double shift,
               std::span<const double> occupations)
{
    // For a level shift, the previous orbitals already form an S-orthonormal
    // basis. In this basis the virtual projector is diagonal, even after rank reduction.
    const auto& X = shift > 0 ? C : orth.X;
    const int n = F.n;
    const int m = orth.nmo;
    linalg::CplxMatrix Fm = xt::zeros<std::complex<double>>({n, m});
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < m; ++j)
        {
            std::complex<double> s{0.0, 0.0};
            for (int k = 0; k < n; ++k)
                s += F(i, k) * X(k, j);
            Fm(i, j) = s;
        }
    }
    linalg::CplxMatrix Hp = xt::zeros<std::complex<double>>({m, m});
    for (int i = 0; i < m; ++i)
    {
        for (int j = 0; j < m; ++j)
        {
            std::complex<double> s{0.0, 0.0};
            for (int k = 0; k < n; ++k)
                s += std::conj(X(k, i)) * Fm(k, j);
            Hp(i, j) = s;
        }
        if (shift > 0 && occupations[i] == 0)
            Hp(i, i) += shift;
    }
    linalg::CplxMatrix Cp;
    linalg::eigh_hermitian(Hp, eps, Cp);
    for (int j = 0; j < m; ++j)
    {
        for (int i = 0; i < n; ++i)
        {
            std::complex<double> s{0.0, 0.0};
            for (int k = 0; k < m; ++k)
                s += X(i, k) * Cp(k, j);
            Fm(i, j) = s;
        }
    }
    C = std::move(Fm);
}

void make_rdm1(const linalg::CplxMatrix& C, const std::vector<double>& occ, CMat& dm)
{
    const int n = static_cast<int>(C.shape()[0]);
    std::ranges::fill(dm.a, 0.0);
    for (int a = 0; a < static_cast<int>(occ.size()); ++a)
    {
        if (!(occ[static_cast<std::size_t>(a)] > 0.0))
            continue;
        const double o = occ[static_cast<std::size_t>(a)];
        for (int i = 0; i < n; ++i)
        {
            for (int j = 0; j < n; ++j)
                dm(i, j) += C(i, a) * o * std::conj(C(j, a));
        }
    }
    dm.hermitize();
}

// k and band break ties in the original traversal order, without the
// temporary buffer of stable_sort.
using Band = std::tuple<double, int, int>;

void occupy(const std::vector<std::vector<double>>& eps, int nocc, double fill, std::vector<std::vector<double>>& occ,
            std::vector<Band>& all)
{
    all.clear();
    const int nk = static_cast<int>(eps.size());
    for (int k = 0; k < nk; ++k)
    {
        for (int a = 0; a < static_cast<int>(eps[k].size()); ++a)
            all.emplace_back(eps[static_cast<std::size_t>(k)][static_cast<std::size_t>(a)], k, a);
    }
    if (nocc < 0 || nocc > static_cast<int>(all.size()))
    {
        throw std::runtime_error("k-point HF: occupied count exceeds the "
                                 "basis");
    }
    std::ranges::sort(all);
    occ.resize(nk);
    for (int k = 0; k < nk; ++k)
        occ[k].assign(eps[k].size(), 0.0);
    for (int i = 0; i < nocc; ++i)
    {
        const auto& [energy, k, a] = all[i];
        occ[k][a] = fill;
    }
}

} // namespace

std::array<int, 3> fft_mesh_orthorhombic(const double L_bohr[3], const PgtoSpec* prims, int nprim, double precision)
{
    if (nprim <= 0)
        throw std::runtime_error("fft_mesh_orthorhombic: no primitives");
    double ecut = 0.0;
    for (int i = 0; i < nprim; ++i)
        ecut = std::max(ecut, estimate_ke_one(prims[i].alpha, prims[i].l, std::abs(prims[i].c_scaled), precision));
    std::array<int, 3> mesh{1, 1, 1};
    const double gcut = std::sqrt(2.0 * ecut);
    for (int d = 0; d < 3; ++d)
    {
        if (!(L_bohr[d] > 0.0))
            throw std::runtime_error("fft_mesh_orthorhombic: edge must be positive");
        const double bd = 2.0 * kPi / L_bohr[d];
        const double gmax = gcut / std::abs(bd);
        mesh[static_cast<std::size_t>(d)] = static_cast<int>(std::ceil(gmax - 1e-12)) * 2 + 1;
    }
    return mesh;
}

double lattice_rcut(const PgtoSpec* prims, int nprim, double precision)
{
    double r = 0.0;
    for (int i = 0; i < nprim; ++i)
        r = std::max(r, estimate_rcut_one(prims[i].alpha, prims[i].l, std::abs(prims[i].c_scaled), precision));
    return r;
}

namespace
{
double ewald_real(const double* Z, const double (*R)[3], int natm, const Box& box, double eta, double ew_cut,
                  std::span<double> gradient, Strain* strain)
{
    std::array<double, 3> span{};
    for (int d = 0; d < 3; ++d)
    {
        const auto [lo, hi] =
            std::minmax_element(R, R + natm, [d](const auto& a, const auto& b) { return a[d] < b[d]; });
        span[d] = (*hi)[d] - (*lo)[d];
    }
    const auto images = image_vectors(box, ew_cut, span);

    // d log eta = -tr(strain)/6. Include the split derivative in each
    // truncated sum as well as the self and neutralizing terms.
    double ewovrl = 0.0;
    for (const auto& T : images)
    {
        for (int i = 0; i < natm; ++i)
        {
            for (int j = 0; j < natm; ++j)
            {
                const double dx = R[i][0] - R[j][0] + T[0];
                const double dy = R[i][1] - R[j][1] + T[1];
                const double dz = R[i][2] - R[j][2] + T[2];
                const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
                if (r < 1e-16)
                    continue;
                const double term = Z[i] * Z[j] * std::erfc(eta * r) / r;
                ewovrl += term;
                if (strain || !gradient.empty())
                {
                    const double split = 2 * eta / std::sqrt(kPi) * Z[i] * Z[j] * std::exp(-eta * eta * r * r);
                    const double scale = -(term + split) / (r * r);
                    if (strain)
                    {
                        add_dyad(*strain, {dx, dy, dz}, 0.5 * scale);
                        add_trace(*strain, split / 12.);
                    }
                    if (!gradient.empty())
                    {
                        for (int d = 0; d < 3; ++d)
                            gradient[3 * i + d] += scale * (R[i][d] - R[j][d] + T[d]);
                    }
                }
            }
        }
    }
    return 0.5 * ewovrl;
}
} // namespace

double ewald_nuclear(const double* Z, const double (*R)[3], int natm, const Box& box, double precision,
                     std::span<double> gradient, Strain* strain)
{
    if (!gradient.empty() && gradient.size() != 3 * static_cast<size_t>(natm))
        throw std::invalid_argument("Ewald gradient needs three components per atom");
    if (natm <= 0)
        return 0.0;
    const double vol = box.volume();
    if (!(vol > 0.0))
        throw std::runtime_error("ewald_nuclear: cell volume must be positive");
    double zsum = 0.0;
    double z2 = 0.0;
    for (int a = 0; a < natm; ++a)
    {
        zsum += Z[a];
        z2 += Z[a] * Z[a];
    }
    // Ewald parameter in three dimensions: eta = vol^{-1/6}.
    const double eta = 1.0 / std::pow(vol, 1.0 / 6.0);
    const double ew_cut = estimate_rcut_one(eta * eta, 0, 1.0, precision);
    const double ewovrl = ewald_real(Z, R, natm, box, eta, ew_cut, gradient, strain);

    double ewself = -0.5 * z2 * 2.0 * eta / std::sqrt(kPi);
    const double background = -0.5 * zsum * zsum * kPi / (eta * eta * vol);
    if (strain)
        add_trace(*strain, -ewself / 6. - 2. * background / 3.);
    ewself += background;

    const double log_precision = std::log(precision / (zsum * 16.0 * kPi * kPi));
    const double ke = -2.0 * eta * eta * log_precision;
    const auto lengths = box.lengths();
    std::array<int, 3> mesh{};
    for (int d = 0; d < 3; ++d)
        mesh[d] = 2 * static_cast<int>(std::ceil(std::sqrt(2 * ke) * lengths[d] / (2 * kPi) - 1e-12)) + 1;
    std::vector<double> coords;
    std::vector<double> gv;
    grid_geometry(box, mesh.data(), coords, gv);
    const int ng = mesh[0] * mesh[1] * mesh[2];
    double ewg = 0.0;
    for (int g = 0; g < ng; ++g)
    {
        const double gx = gv[static_cast<std::size_t>(g) * 3];
        const double gy = gv[static_cast<std::size_t>(g) * 3 + 1];
        const double gz = gv[static_cast<std::size_t>(g) * 3 + 2];
        const double g2 = gx * gx + gy * gy + gz * gz;
        if (g2 == 0.0)
            continue;
        std::complex<double> zsi{0.0, 0.0};
        for (int a = 0; a < natm; ++a)
        {
            const double phase = gx * R[a][0] + gy * R[a][1] + gz * R[a][2];
            zsi += Z[a] * std::complex<double>(std::cos(-phase), std::sin(-phase));
        }
        const double coul = 4.0 * kPi / g2 / vol;
        const double factor = std::exp(-g2 / (4. * eta * eta)) * coul;
        const double term = std::norm(zsi) * factor;
        ewg += term;
        if (strain)
        {
            add_trace(*strain, -0.5 * term * (1. + g2 / (12. * eta * eta)));
            add_dyad(*strain, {gx, gy, gz}, term * (1 / g2 + 0.25 / (eta * eta)));
        }
        if (!gradient.empty())
        {
            for (int a = 0; a < natm; ++a)
            {
                const double phase = gx * R[a][0] + gy * R[a][1] + gz * R[a][2];
                const double scale = factor * std::imag(std::conj(zsi) * std::polar(Z[a], -phase));
                for (int d = 0; d < 3; ++d)
                    gradient[3 * a + d] += scale * gv[3 * g + d];
            }
        }
    }
    ewg *= 0.5;
    return ewovrl + ewself + ewg;
}

int fft_grid_size(std::array<int, 3> mesh)
{
    int size = 1;
    for (int axis : mesh)
    {
        // Phase tables use axis² indices and coordinates use 3*size.
        if (axis <= 0 || axis % 2 == 0 || axis > std::numeric_limits<int>::max() / axis ||
            axis > std::numeric_limits<int>::max() / 3 / size)
            throw std::invalid_argument("k-point HF needs a representable FFT grid with positive odd dimensions");
        size *= axis;
    }
    return size;
}

int require_full_mesh(const ATV::electronic::MonkhorstPack& mesh, const char* owner,
                      std::optional<std::array<int, 3>> fft_mesh)
{
    if (mesh.time_reversal)
    {
        throw std::invalid_argument(std::string(owner) + ": the exchange needs every k point; set "
                                                         "time_reversal = false in the mesh");
    }
    const int ng = fft_mesh ? fft_grid_size(*fft_mesh) : 1;
    // Exchange stores ng * nk² entries. Divide out both copies of each axis
    // so even a k-point count that would overflow int is never formed.
    int capacity = std::numeric_limits<int>::max() / ng;
    for (int axis : mesh.mesh)
    {
        if (axis < 1)
            throw std::invalid_argument("MonkhorstPack: every axis of the k mesh needs at least one point");
        capacity = capacity / axis / axis;
        if (capacity == 0)
            throw std::invalid_argument("k-point HF grid panels exceed the index range");
    }
    return ng;
}

KpointFft::KpointFft(std::array<int, 3> mesh)
    : mesh_(mesh), scratch_(static_cast<std::size_t>(mesh[0]) * mesh[1] * mesh[2])
{
    for (int d = 0; d < 3; ++d)
    {
        const int n = mesh[d];
        for (auto& table : phase_[d])
            table.resize(static_cast<std::size_t>(n) * n);
        for (int k = 0; k < n; ++k)
        {
            for (int j = 0; j < n; ++j)
            {
                const double angle = -2. * kPi * k * j / n;
                const std::complex<double> z{std::cos(angle), std::sin(angle)};
                phase_[d][0][k * n + j] = z;
                phase_[d][1][k * n + j] = std::conj(z);
            }
        }
    }
}

void KpointFft::transform(std::span<std::complex<double>> data, bool inverse)
{
    transform(data, scratch_, inverse);
    std::ranges::copy(scratch_, data.begin());
}

void KpointFft::transform(std::span<std::complex<double>> input, std::span<std::complex<double>> output,
                          bool inverse) const
{
    const auto ng = scratch_.size();
    if (input.size() < ng || output.size() < ng)
        throw std::runtime_error("fft3: buffer shorter than the mesh");
    // In column-major order each grid is n x lines. Compute X^T F for
    // symmetric Fourier matrix F, rotating the contiguous axis to the end.
    // Three rotations restore C order and leave the result in output.
    const double beta[2]{};
    for (int d = 2; d >= 0; --d)
    {
        const int n = mesh_[d];
        const int lines = static_cast<int>(ng / n);
        const double alpha[2]{inverse ? 1. / n : 1., 0.};
        zgemm_("T", "N", &lines, &n, &n, alpha, reinterpret_cast<const double*>(input.data()), &n,
               reinterpret_cast<const double*>(phase_[d][inverse].data()), &n, beta,
               reinterpret_cast<double*>(output.data()), &lines);
        std::swap(input, output);
    }
}

namespace
{

struct FockWorkspace
{
    std::vector<CMat> vj, vhf;
    std::vector<std::vector<CMat>> evaluated;
    std::vector<Panel> exchange_action;
    Panel phase, integrals;
    double residual = 0;
    std::vector<std::vector<CMat>> vk;
    std::vector<std::vector<std::complex<double>>> aodm;
    std::vector<std::complex<double>> rho, rho1, vrdm;

    int workers = 1;
    std::vector<std::complex<double>> transformed;

    void prepare(int nk, int nao, std::size_t ng, int spins)
    {
        vj.assign(nk, CMat::zeros(nao));
        vhf = vj;
        vk.assign(spins, vj);
        evaluated = vk;
        phase.resize(ng);
        aodm.resize(spins);
        for (auto& spin : aodm)
            spin.resize(ng * nao);
        rho.resize(ng);
        workers = std::min(omp_get_max_threads(), nao);
        transformed.resize(ng * workers);
        rho1.resize(ng * workers);
        vrdm.resize(ng * workers * spins);
    }
};

void build_j(const std::vector<std::vector<std::complex<double>>>& ao, const std::vector<CMat>& dm,
             const std::vector<double>& coul, const int mesh[3], double vol, KpointFft& fft, FockWorkspace& work)
{
    const int nk = static_cast<int>(dm.size());
    const int nao = dm[0].n;
    const int ng = mesh[0] * mesh[1] * mesh[2];
    auto& rho = work.rho;
    std::ranges::fill(rho, 0.0);
    // A(g,mu) and D are row-major. BLAS sees their transposes, so
    // D^T A^T gives (A D)^T. Reuse the exchange scratch one grid tile
    // at a time to keep each product local until its contraction.
    constexpr int tile = 512;
    const double one[2] = {1., 0.};
    const double zero[2] = {};
    auto* panel = work.aodm.front().data();
    for (int k = 0; k < nk; ++k)
    {
        for (int start = 0; start < ng; start += tile)
        {
            const int count = std::min(tile, ng - start);
            const auto* basis = ao[k].data() + static_cast<size_t>(start) * nao;
            zgemm_("N", "N", &nao, &count, &nao, one, reinterpret_cast<const double*>(dm[k].a.data()), &nao,
                   reinterpret_cast<const double*>(basis), &nao, zero, reinterpret_cast<double*>(panel), &nao);
            for (int g = 0; g < count; ++g)
            {
                double density = 0.;
                for (int nu = 0; nu < nao; ++nu)
                {
                    const auto i = static_cast<size_t>(g) * nao + nu;
                    density += panel[i].real() * basis[i].real() + panel[i].imag() * basis[i].imag();
                }
                rho[start + g] += density;
            }
        }
    }
    const double inv_nk = 1.0 / static_cast<double>(nk);
    for (int g = 0; g < ng; ++g)
        rho[static_cast<std::size_t>(g)] = rho[static_cast<std::size_t>(g)].real() * inv_nk;
    fft.transform(rho, false);
    for (int g = 0; g < ng; ++g)
        rho[static_cast<std::size_t>(g)] *= coul[static_cast<std::size_t>(g)];
    fft.transform(rho, true);
    const double w = vol / static_cast<double>(ng);
    // J = A† diag(w V) A. Accumulate J^T in the same row-major layout.
    for (int k = 0; k < nk; ++k)
    {
        auto& j = work.vj[k];
        for (int start = 0; start < ng; start += tile)
        {
            const int count = std::min(tile, ng - start);
            const auto* basis = ao[k].data() + static_cast<size_t>(start) * nao;
            for (int g = 0; g < count; ++g)
            {
                const double vr = rho[start + g].real() * w;
                for (int nu = 0; nu < nao; ++nu)
                {
                    const auto i = static_cast<size_t>(g) * nao + nu;
                    panel[i] = vr * basis[i];
                }
            }
            zgemm_("N", "C", &nao, &nao, &count, one, reinterpret_cast<const double*>(panel), &nao,
                   reinterpret_cast<const double*>(basis), &nao, start == 0 ? zero : one,
                   reinterpret_cast<double*>(j.a.data()), &nao);
        }
        j.hermitize();
    }
}

// For a bounded working set, assemble the exchange map once. For each
// ordered k pair B_ij = sqrt(v_q) FFT(conj(phi_i) phi_j exp(-iqr)).
// An elongated supercell can give a negative Ewald weight. In that
// case keep G=0 unscaled and add its signed outer product separately.
// Parseval gives (ij|pl) = Ω/(M² K) sum_G B_ij conj(B_pl). A single
// Gram product replaces repeated transforms by O(K² n⁴) SCF contractions.
// Above the memory budget use the same Coulomb map in streamed rows.
void prepare_exchange(const std::vector<Panel>& ao, const std::vector<double>& coords, const std::vector<Axis>& kpts,
                      const std::vector<double>& coul_k, double vol, KpointFft& fft, FockWorkspace& work)
{
    const int n = work.vj.front().n;
    const int nk = static_cast<int>(ao.size());
    const int ng = static_cast<int>(work.phase.size());
    const size_t pairs = static_cast<size_t>(n) * n;
    constexpr size_t capacity = 512ULL * 1024 * 1024 / sizeof(Complex);
    if (pairs > capacity / ng || pairs > capacity / pairs / nk / nk || pairs * ng + pairs * pairs * nk * nk > capacity)
        return;
    const int dim = static_cast<int>(pairs);
    Panel panel(pairs * ng);
    work.integrals.resize(pairs * pairs * nk * nk);

    // Real Gaussian functions give A(-k) = conj(A(k)). Match exact
    // negatives only, since folding across a zone face shifts FFT bins.
    std::vector<size_t> opposite;
    opposite.reserve(kpts.size());
    for (const auto& k : kpts)
    {
        const auto partner = std::ranges::find(kpts, Axis{-k[0], -k[1], -k[2]});
        opposite.push_back(static_cast<size_t>(partner - kpts.begin()));
    }
    const double alpha[2] = {vol / ng / ng / nk, 0.};
    const double beta[2] = {};
    for (int k2 = 0; k2 < nk; ++k2)
    {
        for (int k1 = 0; k1 < nk; ++k1)
        {
            const size_t idx = k2 * nk + k1;
            // B(-k1,-k2,G) = conj(B(k1,k2,-G)). The odd grid pairs
            // G with -G and the Coulomb weights match, including G=0.
            // Conjugate the earlier Gram block in O(n⁴), retaining every
            // k point and its independently occupied density in build_k.
            const size_t partner = opposite[k2] * nk + opposite[k1];
            if (opposite[k1] < kpts.size() && opposite[k2] < kpts.size() && partner < idx)
            {
                const auto source = std::span(work.integrals).subspan(partner * pairs * pairs, pairs * pairs);
                std::ranges::transform(source, work.integrals.data() + idx * pairs * pairs,
                                       [](Complex z) { return std::conj(z); });
                continue;
            }
            const double* coul = coul_k.data() + idx * ng;
            const int first = coul[0] < 0 ? 1 : 0;
            for (int g = 0; g < ng; ++g)
            {
                double angle = 0.;
                for (int d = 0; d < 3; ++d)
                    angle += coords[3 * g + d] * (kpts[k1][d] - kpts[k2][d]);
                work.phase[g] = std::polar(1., angle);
            }
#pragma omp parallel for schedule(static) num_threads(work.workers)
            for (int pair = 0; pair < dim; ++pair)
            { // NOLINT(openmp-exception-escape): both spans have the validated transform size
                auto input = std::span(work.rho1).subspan(static_cast<size_t>(omp_get_thread_num()) * ng, ng);
                auto out = std::span(panel).subspan(static_cast<size_t>(pair) * ng, ng);
                const int i = pair / n;
                const int j = pair % n;
                for (int g = 0; g < ng; ++g)
                    input[g] = std::conj(ao[k1][g * n + i]) * work.phase[g] * ao[k2][g * n + j];
                fft.transform(input, out, false);
                for (int g = first; g < ng; ++g)
                    out[g] *= std::sqrt(coul[g]);
            }
            const auto* data = reinterpret_cast<const double*>(panel.data() + first);
            auto* block = reinterpret_cast<double*>(work.integrals.data() + idx * pairs * pairs);
            const int count = ng - first;
            zgemm_("C", "N", &dim, &dim, &count, alpha, data, &ng, data, &ng, beta, block, &dim);
            if (first != 0)
            {
                const double weight[2] = {alpha[0] * coul[0], 0.};
                const double add[2] = {1., 0.};
                const auto* zero = reinterpret_cast<const double*>(panel.data());
                zgemm_("C", "N", &dim, &dim, &first, weight, zero, &ng, zero, &ng, add, block, &dim);
            }
        }
    }
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): loops over k pairs and orbital pairs around two transforms
void build_k(const std::vector<std::vector<std::complex<double>>>& ao, std::span<const std::vector<CMat>> dm,
             const std::vector<double>& coords, const std::vector<std::array<double, 3>>& kpts,
             const std::vector<double>& coul_k, const int mesh[3], double vol, KpointFft& fft, FockWorkspace& work,
             bool action = false)
{
    // fft_jk.get_k_kpts, exxdiv='ewald', kpts_band = kpts.
    const int nk = static_cast<int>(dm.front().size());
    const int nao = dm.front()[0].n;
    const int ng = mesh[0] * mesh[1] * mesh[2];
    const double weight = (1.0 / static_cast<double>(nk)) * (vol / static_cast<double>(ng));
    auto& vk = work.vk;
    auto& aodm = work.aodm;
    auto& rho1 = work.rho1;
    auto& vrdm = work.vrdm;
    for (auto& spin : vk)
    {
        for (auto& m : spin)
            std::ranges::fill(m.a, 0.0);
    }
    if (!action && !work.integrals.empty())
    {
        const size_t pairs = static_cast<size_t>(nao) * nao;
        for (int k2 = 0; k2 < nk; ++k2)
        {
            for (int k1 = 0; k1 < nk; ++k1)
            {
                const auto* block = work.integrals.data() + (k2 * nk + k1) * pairs * pairs;
                for (size_t sp = 0; sp < dm.size(); ++sp)
                {
                    for (int i = 0; i < nao; ++i)
                    {
                        for (int j = 0; j < nao; ++j)
                        {
                            for (int p = 0; p < nao; ++p)
                            {
                                for (int l = 0; l < nao; ++l)
                                {
                                    vk[sp][k1](i, p) +=
                                        block[(i * nao + j) * pairs + static_cast<size_t>(p) * nao + l] *
                                        dm[sp][k2](j, l);
                                }
                            }
                        }
                    }
                }
            }
        }
        return;
    }
    if (action)
        work.exchange_action.assign(dm.size() * nk, Panel(static_cast<size_t>(nao) * ng));
    for (int k2 = 0; k2 < nk; ++k2)
    {
        const auto& ao2 = ao[static_cast<std::size_t>(k2)];
        for (std::size_t sp = 0; sp < dm.size(); ++sp)
        {
            for (int g = 0; g < ng; ++g)
            {
                for (int mu = 0; mu < nao; ++mu)
                {
                    std::complex<double> s{0.0, 0.0};
                    for (int nu = 0; nu < nao; ++nu)
                    {
                        s += dm[sp][static_cast<std::size_t>(k2)](mu, nu) *
                             std::conj(ao2[static_cast<std::size_t>(g) * nao + nu]);
                    }
                    aodm[sp][static_cast<std::size_t>(mu) * ng + g] = s;
                }
            }
        }
        // The convolved AO pair is spin independent. Reuse it for both
        // unrestricted densities before advancing to the next k pair.
        for (int k1 = 0; k1 < nk; ++k1)
        {
            const auto& ao1 = ao[static_cast<std::size_t>(k1)];
            const Vec3 kd = {kpts[k2][0] - kpts[k1][0], kpts[k2][1] - kpts[k1][1], kpts[k2][2] - kpts[k1][2]};
            for (int g = 0; g < ng; ++g)
            {
                const double dot =
                    coords[static_cast<size_t>(3) * g] * kd[0] + coords[3 * g + 1] * kd[1] + coords[3 * g + 2] * kd[2];
                work.phase[g] = std::polar(1., -dot);
            }
            const double* coul = coul_k.data() + static_cast<std::size_t>((k2 * nk + k1) * ng);
            // A worker owns one exchange row. Contract each transformed
            // pair into every spin before recycling its two grid buffers.
#pragma omp parallel for schedule(static) num_threads(work.workers)
            for (int i = 0; i < nao; ++i)
            { // NOLINT(openmp-exception-escape): both buffers hold the mesh, so transform accepts them
                const auto offset = static_cast<std::size_t>(omp_get_thread_num()) * ng;
                auto slice = std::span(rho1).subspan(offset, ng);
                auto reciprocal = std::span(work.transformed).subspan(offset, ng);
                auto row = std::span(vrdm).subspan(offset * dm.size(), ng * dm.size());
                std::ranges::fill(row, 0.);
                for (int j = 0; j < nao; ++j)
                {
                    for (int g = 0; g < ng; ++g)
                    {
                        const auto phase = work.phase[g];
                        slice[g] = std::conj(ao1[static_cast<std::size_t>(g) * nao + i]) * phase *
                                   ao2[static_cast<std::size_t>(g) * nao + j];
                    }
                    fft.transform(slice, reciprocal, false);
                    for (int g = 0; g < ng; ++g)
                        reciprocal[g] *= coul[g];
                    fft.transform(reciprocal, slice, true);
                    for (std::size_t sp = 0; sp < dm.size(); ++sp)
                    {
                        const auto* source = aodm[sp].data() + static_cast<std::size_t>(j) * ng;
                        for (int g = 0; g < ng; ++g)
                            row[sp * ng + g] += slice[g] * source[g];
                    }
                }
                for (std::size_t sp = 0; sp < dm.size(); ++sp)
                {
                    auto contracted = row.subspan(sp * ng, ng);
                    for (int g = 0; g < ng; ++g)
                        contracted[g] *= std::conj(work.phase[g]);
                    if (action)
                    {
                        auto& r = work.exchange_action[sp * nk + k1];
                        for (int g = 0; g < ng; ++g)
                            r[i * ng + g] += weight * contracted[g];
                        continue;
                    }
                    for (int p = 0; p < nao; ++p)
                    {
                        std::complex<double> s{0.0, 0.0};
                        for (int g = 0; g < ng; ++g)
                            s += contracted[g] * ao1[static_cast<std::size_t>(g) * nao + p];
                        vk[sp][static_cast<std::size_t>(k1)](i, p) += weight * s;
                    }
                }
            }
        }
    }
    for (auto& spin : vk)
    {
        for (auto& matrix : spin)
            matrix.hermitize();
    }
}

double energy_elec(const std::vector<CMat>& dm, const std::vector<CMat>& H, const std::vector<CMat>& vhf)
{
    const int nk = static_cast<int>(dm.size());
    const int nao = dm[0].n;
    std::complex<double> e1{0.0, 0.0};
    std::complex<double> e2{0.0, 0.0};
    for (int k = 0; k < nk; ++k)
    {
        for (int i = 0; i < nao; ++i)
        {
            for (int j = 0; j < nao; ++j)
            {
                // einsum kij,kji -> dm[k](i,j) * H[k](j,i)
                e1 += dm[k](i, j) * H[k](j, i);
                e2 += dm[k](i, j) * vhf[k](j, i);
            }
        }
    }
    return (e1.real() + 0.5 * e2.real()) / static_cast<double>(nk);
}

struct Setup
{
    Box box;
    Strain ion{}, probe{};
    std::vector<OccupiedPanel> occupied;
    ShellList shells;
    std::vector<Axis> images, positions;
    std::vector<double> charges, gv;
    Panel vnuc;
    std::vector<Panel> derivative;
    xt::xtensor<double, 2> nuclear_gradient;
    std::optional<KpointFft> fft;
    int mesh[3]{};

    int nk = 0, nao = 0, ng = 0, nocc = 0, ne_total = 0;
    double vol = 0, enuc = 0;
    std::vector<std::array<double, 3>> kpts;
    std::vector<double> coords, coul_j, coul_k;
    std::vector<std::vector<std::complex<double>>> ao;
    std::vector<CMat> H;
    std::vector<Orth> orth;
};

KpointFft& mesh_fft(Setup& s)
{
    if (!s.fft)
        throw std::logic_error("k-point HF: the setup is incomplete");
    return *s.fft;
}

std::vector<PgtoSpec> grid_primitives(std::span<const native::Shell> shells, int max_l)
{
    std::vector<PgtoSpec> prims;
    for (const auto& sh : shells)
    {
        if (sh.l > max_l)
        {
            throw std::runtime_error(max_l == 0 ? "Device assembly requires s shells (krhf_ao_lgt0)"
                                                : "FFT collocation requires s or p shells");
        }
        for (int p = 0; p < sh.n_prim; ++p)
        {
            // Remove the Cartesian angular normalization.
            PgtoSpec spec;
            spec.l = sh.l;
            spec.alpha = sh.alpha[p];
            spec.c_scaled = std::abs(sh.coeff[p]) * std::sqrt(4.0 * kPi / (2 * sh.l + 1));
            prims.push_back(spec);
        }
    }
    return prims;
}

CMat core_on_grid(CMat kinetic, const Panel& aok, const Panel& vnuc_g)
{
    const int nao = kinetic.n;
    const int ng = static_cast<int>(vnuc_g.size());
    CMat V = CMat::zeros(nao);

    for (int g = 0; g < ng; ++g)
    {
        const double vr = vnuc_g[static_cast<std::size_t>(g)].real();
        for (int mu = 0; mu < nao; ++mu)
        {
            const std::complex<double> bra = std::conj(aok[static_cast<std::size_t>(g) * nao + mu]) * vr;
            for (int nu = 0; nu < nao; ++nu)
                V(mu, nu) += bra * aok[static_cast<std::size_t>(g) * nao + nu];
        }
    }
    V.hermitize();

    for (size_t i = 0; i < kinetic.a.size(); ++i)
        kinetic.a[i] += V.a[i];
    return kinetic;
}

Setup setup_krhf(const Frame& frame, BasisSet basis, const ATV::electronic::MonkhorstPack& k_points, int charge,
                 const char* tag = "KRHF", bool restricted = true, KrhfGrid* grid = nullptr, bool cpu_cycle = false,
                 std::optional<std::array<int, 3>> requested = {}, KpointDerivative derivative = KpointDerivative::None)
{
    if (!cpu_cycle && !frame.box.is_orthorhombic())
    {
        throw std::runtime_error(std::string(tag) + ": Frame.box must be orthorhombic (triclinic cells are not "
                                                    "supported)");
    }

    const bool forces = derivative == KpointDerivative::Forces;
    const bool stress = derivative == KpointDerivative::Stress;
    const Box box(frame.box.cell() * units::kAngstromInBohr);
    const double vol = box.volume();
    if (!(vol > 0.))
        throw std::invalid_argument("k-point HF requires a periodic cell of positive volume");
    const auto lengths = box.lengths();
    const double L[3] = {lengths[0], lengths[1], lengths[2]};

    AtomList atoms(frame, charge);
    ShellList shells(atoms, basis);
    const int nao = static_cast<int>(shells.shells.size());
    if (nao < 1)
        throw std::runtime_error(std::string(tag) + ": basis produced no functions");

    const auto prims = grid_primitives(shells.shells, cpu_cycle ? 1 : 0);
    const auto mesh =
        requested ? *requested : fft_mesh_orthorhombic(L, prims.data(), static_cast<int>(prims.size()), kPrecision);
    const int ng = require_full_mesh(k_points, tag, mesh);
    if (nao > std::numeric_limits<int>::max() / ng)
        throw std::invalid_argument("k-point HF grid panels exceed the index range");
    const double rcut = lattice_rcut(prims.data(), static_cast<int>(prims.size()), kPrecision);
    // Bloch integrals pair two shell centers. Collocation pairs a shell
    // with a point on the origin-centered FFT grid, including negative bins.
    std::array<double, 3> reach{};
    for (int d = 0; d < 3; ++d)
    {
        const auto [lo, hi] = std::ranges::minmax_element(
            shells.shells, [d](const auto& a, const auto& b) { return a.center[d] < b.center[d]; });
        double extent = 0;
        for (int j = 0; j < 3; ++j)
            extent += 0.5 * std::abs(box.cell()(d, j));
        reach[d] = std::max(hi->center[d] - lo->center[d],
                            extent + std::max(std::abs(lo->center[d]), std::abs(hi->center[d])));
    }
    auto images = image_vectors(box, rcut, reach);

    std::vector<std::array<double, 3>> kpts; // 1/Bohr
    for (const auto& point : electronic::sample_kpoints(k_points))
    {
        const auto k = box.recip_cell() * Vec3{point.frac[0], point.frac[1], point.frac[2]};
        kpts.push_back({k[0], k[1], k[2]});
    }
    const int nk = static_cast<int>(kpts.size());

    // Electrons on the k-mesh = (sum Z)*nk - charge.
    int zsum = 0;
    for (const auto& at : atoms.atoms)
        zsum += at.Z;
    const int ne_total = zsum * nk - charge;
    if (ne_total <= 0 || (restricted && ne_total % 2 != 0))
    {
        throw std::runtime_error(std::string(tag) + (restricted
                                                         ? ": electron count across the k-mesh must be positive and "
                                                           "even"
                                                         : ": electron count across the k-mesh must be positive"));
    }
    const int nocc = restricted ? ne_total / 2 : 0;

    // Probe-charge Madelung on the Monkhorst–Pack supercell (tools.madelung).
    Setup out;
    out.box = box;
    auto super = box.cell();
    for (int d = 0; d < 3; ++d)
    {
        for (int j = 0; j < 3; ++j)
            super(j, d) *= k_points.mesh[d];
    }
    const double zprobe = 1.0;
    const double rprobe[1][3] = {{0.0, 0.0, 0.0}};
    const double madelung =
        -2.0 * ewald_nuclear(&zprobe, rprobe, 1, Box(super), kPrecision, {}, stress ? &out.probe : nullptr);

    std::vector<double> Z(static_cast<std::size_t>(atoms.atoms.size()));
    std::vector<std::array<double, 3>> Rarr(atoms.atoms.size());
    for (int a = 0; a < static_cast<int>(atoms.atoms.size()); ++a)
    {
        Z[static_cast<std::size_t>(a)] = static_cast<double>(atoms.atoms[a].Z);
        Rarr[static_cast<std::size_t>(a)] = {atoms.atoms[a].pos[0], atoms.atoms[a].pos[1], atoms.atoms[a].pos[2]};
    }
    std::span<double> gradient;
    if (forces)
    {
        out.nuclear_gradient = xt::zeros<double>({static_cast<int>(Z.size()), 3});
        gradient = {out.nuclear_gradient.data(), out.nuclear_gradient.size()};
        out.derivative.resize(nk);
    }
    const double enuc =
        ewald_nuclear(Z.data(), reinterpret_cast<const double (*)[3]>(Rarr.data()),
                      static_cast<int>(atoms.atoms.size()), box, kPrecision, gradient, stress ? &out.ion : nullptr);
    out.mesh[0] = mesh[0];
    out.mesh[1] = mesh[1];
    out.mesh[2] = mesh[2];
    out.nk = nk;
    out.nao = nao;
    out.ng = ng;
    out.nocc = nocc;
    out.ne_total = ne_total;
    out.vol = vol;
    out.enuc = enuc;
    if (grid)
    {
        grid->positions = std::move(Rarr);
        grid->charges = std::move(Z);
        grid->madelung = madelung;
        grid->lengths = {L[0], L[1], L[2]};
        grid->images = images;
        grid->offsets.push_back(0);
        for (const auto& sh : shells.shells)
        {
            grid->centers.push_back({sh.center[0], sh.center[1], sh.center[2]});
            grid->alpha.insert(grid->alpha.end(), sh.alpha, sh.alpha + sh.n_prim);
            grid->coeff.insert(grid->coeff.end(), sh.coeff, sh.coeff + sh.n_prim);
            grid->offsets.push_back(static_cast<int>(grid->alpha.size()));
        }
        out.kpts = std::move(kpts);
        return out;
    }
    std::vector<double> coords;
    std::vector<double> gv;
    grid_geometry(box, mesh.data(), coords, gv);

    const std::vector<double> coul_j = coulomb_kernel(box, mesh.data(), gv.data(), Vec3::zeros(), 0.);

    std::vector<double> coul_k(static_cast<std::size_t>(nk * nk * ng));
    for (int k2 = 0; k2 < nk; ++k2)
    {
        for (int k1 = 0; k1 < nk; ++k1)
        {
            const Vec3 kd = {kpts[k2][0] - kpts[k1][0], kpts[k2][1] - kpts[k1][1], kpts[k2][2] - kpts[k1][2]};
            auto ck = coulomb_kernel(box, mesh.data(), gv.data(), kd, nk * vol * madelung);
            std::ranges::copy(ck, coul_k.begin() + (static_cast<std::ptrdiff_t>(k2) * nk + k1) * ng);
        }
    }

    // Nuclear attraction, fft.get_nuc: charge = -Z, no quadrature weight.
    std::vector<std::complex<double>> vnuc_g(static_cast<std::size_t>(ng), {0.0, 0.0});
    for (int g = 0; g < ng; ++g)
    {
        const double gx = gv[static_cast<std::size_t>(g) * 3];
        const double gy = gv[g * 3 + 1];
        const double gz = gv[g * 3 + 2];
        std::complex<double> si_dot{0.0, 0.0};
        for (auto& atom : atoms.atoms)
        {
            const double phase = gx * atom.pos[0] + gy * atom.pos[1] + gz * atom.pos[2];
            const std::complex<double> si(std::cos(-phase), std::sin(-phase));
            si_dot += (-static_cast<double>(atom.Z)) * si;
        }
        vnuc_g[static_cast<std::size_t>(g)] = si_dot * coul_j[static_cast<std::size_t>(g)];
    }
    out.fft.emplace(mesh).transform(vnuc_g, true);

    std::vector<std::vector<std::complex<double>>> ao(static_cast<std::size_t>(nk));
    std::vector<CMat> S(static_cast<std::size_t>(nk));
    std::vector<CMat> H(static_cast<std::size_t>(nk));
    std::vector<Orth> orth(static_cast<std::size_t>(nk));
    for (int k = 0; k < nk; ++k)
    {
        auto* gradient_panel = forces ? &out.derivative[k] : nullptr;
        if (box.is_orthorhombic())
        {
            eval_ao(shells.shells, images, L, mesh, kpts[k], ao[k], gradient_panel);
        }
        else
        {
            collocate(shells.shells, images, box, mesh, coords, {&kpts[k], 1}, ao[k], gradient_panel, {});
        }
        auto Tm = bloch_1e(shells.shells, images, kpts[k].data(), true);
        S[static_cast<std::size_t>(k)] = bloch_1e(shells.shells, images, kpts[k].data(), false);
        H[k] = core_on_grid(std::move(Tm), ao[k], vnuc_g);
        orth[static_cast<std::size_t>(k)] = canonical_x(S[static_cast<std::size_t>(k)]);
    }

    out.kpts = std::move(kpts);
    if (stress)
    {
        out.occupied.resize((restricted ? 1 : 2) * static_cast<size_t>(nk));
        for (auto& panel : out.occupied)
            panel.coefficients.resize(static_cast<size_t>(nao) * nao);
    }
    if (forces || stress)
    {
        out.shells = std::move(shells);
        out.images = std::move(images);
        out.positions = std::move(Rarr);
        out.charges = std::move(Z);
        out.gv = std::move(gv);
        out.vnuc = std::move(vnuc_g);
    }
    out.coords = std::move(coords);
    out.coul_j = coul_j;
    out.coul_k = std::move(coul_k);
    out.ao = std::move(ao);
    out.H = std::move(H);
    out.orth = std::move(orth);
    return out;
}

Setup setup_kuhf(const Frame& frame, BasisSet basis, const ATV::electronic::MonkhorstPack& k_points, int n_alpha,
                 int n_beta, int charge, bool cpu_cycle = false, std::optional<std::array<int, 3>> mesh = {},
                 KpointDerivative derivative = KpointDerivative::None)
{
    Setup s = setup_krhf(frame, basis, k_points, charge, "KUHF", false, nullptr, cpu_cycle, mesh, derivative);
    if (n_alpha < 0 || n_beta < 0 || n_alpha != s.ne_total - n_beta)
    {
        throw std::runtime_error("KUHF: n_alpha + n_beta must equal the mesh electron count (sum "
                                 "Z)*nk - charge. The spin n_alpha - n_beta is the mesh total and "
                                 "is not multiplied by nk; got n_alpha=" +
                                 std::to_string(n_alpha) + " n_beta=" + std::to_string(n_beta) +
                                 " ne=" + std::to_string(s.ne_total));
    }
    int capacity = 0;
    for (const auto& orth : s.orth)
        capacity += orth.nmo;
    if (std::max(n_alpha, n_beta) > capacity)
        throw std::runtime_error("KUHF: occupied count exceeds the basis rank");
    return s;
}

KrhfStatic pack_static(Setup s)
{
    KrhfStatic o;
    o.mesh[0] = s.mesh[0];
    o.mesh[1] = s.mesh[1];
    o.mesh[2] = s.mesh[2];
    o.nk = s.nk;
    o.nao = s.nao;
    o.ng = s.ng;
    o.nocc = s.nocc;
    o.vol = s.vol;
    o.enuc = s.enuc;
    o.kpts = std::move(s.kpts);
    o.coords = std::move(s.coords);
    o.coul_j = std::move(s.coul_j);
    o.coul_k = std::move(s.coul_k);
    if (s.ao.empty())
        return o;
    o.nmo = std::vector<int>(static_cast<std::size_t>(s.nk));
    if (!s.ao.front().empty())
        o.ao.resize(static_cast<std::size_t>(s.nk) * s.ng * s.nao);
    o.H.resize(static_cast<std::size_t>(s.nk) * s.nao * s.nao);
    o.X.resize(static_cast<std::size_t>(s.nk) * s.nao * s.nao);
    for (int k = 0; k < s.nk; ++k)
    {
        o.nmo[static_cast<std::size_t>(k)] = s.orth[static_cast<std::size_t>(k)].nmo;
        const auto& aok = s.ao[static_cast<std::size_t>(k)];
        for (int i = 0; i < static_cast<int>(aok.size()); ++i)
            o.ao[(static_cast<std::size_t>(k) * s.ng) * s.nao + i] = aok[static_cast<std::size_t>(i)];
        for (int i = 0; i < s.nao; ++i)
        {
            for (int j = 0; j < s.nao; ++j)
                o.H[(static_cast<std::size_t>(k) * s.nao + i) * s.nao + j] = s.H[static_cast<std::size_t>(k)](i, j);
        }
        const int m = s.orth[static_cast<std::size_t>(k)].nmo;
        for (int i = 0; i < s.nao; ++i)
        {
            for (int j = 0; j < m; ++j)
            {
                o.X[(static_cast<std::size_t>(k) * s.nao + i) * s.nao + j] =
                    s.orth[static_cast<std::size_t>(k)].X(i, j);
            }
        }
    }
    return o;
}

} // namespace

KrhfStatic krhf_assemble(const Frame& frame, BasisSet basis, const ATV::electronic::MonkhorstPack& k_points, int charge,
                         KrhfGrid* grid)
{
    if (grid)
        *grid = {};
    return pack_static(setup_krhf(frame, basis, k_points, charge, "KRHF", true, grid));
}

KrhfStatic kuhf_assemble(const Frame& frame, BasisSet basis, const ATV::electronic::MonkhorstPack& k_points,
                         int n_alpha, int n_beta, int charge)
{
    return pack_static(setup_kuhf(frame, basis, k_points, n_alpha, n_beta, charge));
}

namespace
{

void initialize_fock(std::span<std::vector<CMat>> spins, const std::vector<CMat>& core,
                     std::span<const Complex> initial)
{
    if (!initial.empty() && initial.size() != spins.size() * core.size() * core.front().a.size())
        throw std::invalid_argument("initial Fock matrices must cover every spin, k point and AO pair");
    for (auto& spin : spins)
    {
        spin = core;
        if (initial.empty())
            continue;
        for (auto& matrix : spin)
        {
            std::ranges::copy(initial.first(matrix.a.size()), matrix.a.begin());
            initial = initial.subspan(matrix.a.size());
        }
    }
}

void eigh_all(const Setup& s, const std::vector<CMat>& f, std::vector<std::vector<double>>& eps,
              std::vector<linalg::CplxMatrix>& cmo, std::span<const std::vector<double>> occupations)
{
    // A negative probe correction raises occupied levels by -M. Apply a
    // Saunders–Hillier shift of -M to virtual levels only for the orbital
    // update. Leave F[D], its occupied-virtual residual and the energy intact.
    const double shift = occupations.empty() ? 0. : std::max(0., -s.coul_k.front() / s.vol / s.nk);
    eps.resize(s.nk);
    cmo.resize(s.nk);
    for (int k = 0; k < s.nk; ++k)
    {
        const auto occ = occupations.empty() ? std::span<const double>{} : std::span(occupations[k]);
        eigh_fock(f[k], s.orth[k], eps[k], cmo[k], shift, occ);
    }
}

/// vhf = J + k_coeff*K, F = H + vhf. Both matrices are Hermitian.
/// k_coeff is −1/2 for KRHF (`KSCF.get_fock`) and −1 for KUHF (`get_veff`).
void assemble_vhf_fock(const std::vector<CMat>& H, const std::vector<CMat>& vj, const std::vector<CMat>& vk,
                       double k_coeff, std::vector<CMat>& fock, std::vector<CMat>& vhf)
{
    const int nk = static_cast<int>(H.size());
    const int nao = nk == 0 ? 0 : H[0].n;
    for (int k = 0; k < nk; ++k)
    {
        const auto ik = static_cast<std::size_t>(k);
        for (int i = 0; i < nao; ++i)
        {
            for (int j = 0; j < nao; ++j)
                vhf[ik](i, j) = vj[ik](i, j) + k_coeff * vk[ik](i, j);
        }
        vhf[ik].hermitize();
        for (int i = 0; i < nao; ++i)
        {
            for (int j = 0; j < nao; ++j)
                fock[ik](i, j) = H[ik](i, j) + vhf[ik](i, j);
        }
        fock[ik].hermitize();
    }
}

// Squared occupied-virtual orbital gradient of the density entering F[D].
double orbital_residual2(const std::vector<CMat>& fock, const std::vector<linalg::CplxMatrix>& c,
                         const std::vector<std::vector<double>>& occ)
{
    double sum = 0;
    for (size_t k = 0; k < fock.size(); ++k)
    {
        const auto& f = fock[k];
        for (size_t i = 0; i < occ[k].size(); ++i)
        {
            if (occ[k][i] == 0)
                continue;
            for (size_t a = 0; a < occ[k].size(); ++a)
            {
                if (occ[k][a] != 0)
                    continue;
                Complex v{};
                for (int p = 0; p < f.n; ++p)
                {
                    for (int q = 0; q < f.n; ++q)
                        v += std::conj(c[k](p, a)) * f(p, q) * c[k](q, i);
                }
                sum += std::norm(occ[k][i] * v);
            }
        }
    }
    return sum;
}

// Copy only the occupied columns before diagonalization replaces them.
// Counts may move between k points. Each panel can hold the full rank.
void capture_evaluated(Setup& s, FockWorkspace& work, int spin, const std::vector<CMat>& dm,
                       const std::vector<linalg::CplxMatrix>& c, const std::vector<std::vector<double>>& occ)
{
    if (s.derivative.empty() && s.occupied.empty())
        return;
    work.evaluated[spin] = dm;
    if (s.occupied.empty())
        return;
    for (int k = 0; k < s.nk; ++k)
    {
        auto& panel = s.occupied[spin * s.nk + k];
        panel.count = 0;
        for (size_t a = 0; a < occ[k].size(); ++a)
        {
            if (occ[k][a] == 0.)
                continue;
            for (int mu = 0; mu < s.nao; ++mu)
                panel.coefficients[static_cast<size_t>(panel.count) * s.nao + mu] = c[k](mu, a);
            ++panel.count;
        }
    }
}

void cell_virial(Frame& frame, Setup& s, const FockWorkspace& work, std::span<const std::vector<CMat>> fock)
{
    if (s.occupied.empty())
        throw std::logic_error("k-point stress requires strain setup");
    auto total = grid_strain(s.box, {s.mesh[0], s.mesh[1], s.mesh[2]}, s.shells.shells, s.images, s.kpts, s.coords,
                             s.gv, s.ao, s.coul_j, s.coul_k, s.vnuc, work.rho, s.probe, s.occupied, mesh_fft(s));
    for (int k = 0; k < s.nk; ++k)
    {
        const auto deriv = bloch_derivatives(s.shells.shells, s.images, s.kpts[k], true);
        for (size_t sp = 0; sp < fock.size(); ++sp)
        {
            contract_bloch(deriv, s.shells.atom_of, work.evaluated[sp][k].a, fock[sp][k].a, fock.size() == 1 ? 2. : 1.,
                           s.nk, total, true);
        }
    }
    auto& virial = frame.meta.get(kStress);
    for (size_t d = 0; d < total.size(); ++d)
        virial[d] = -(total[d] + s.ion[d]) * units::kHartreeInEv;
}

GradientResult nuclear_forces(Setup& s, FockWorkspace& work, std::span<const std::vector<CMat>> fock, double energy)
{
    if (s.derivative.empty())
        throw std::logic_error("k-point forces require derivative setup");
    const auto& dm = work.evaluated;
    const double filling = dm.size() == 1 ? 2. : 1.;
    auto grad = s.nuclear_gradient;
    const int ng = s.ng;
    const int n = s.nao;
    const double w = s.vol / ng;
    // J and K are self-adjoint under the full mesh trace. Differentiate
    // one outer AO and double its real part. Replaying K once supplies
    // the row before projection, including the Madelung contribution.
    build_k(s.ao, dm, s.coords, s.kpts, s.coul_k, s.mesh, s.vol, mesh_fft(s), work, true);
    for (int k = 0; k < s.nk; ++k)
    {
        const auto deriv = bloch_derivatives(s.shells.shells, s.images, s.kpts[k]);
        for (size_t sp = 0; sp < dm.size(); ++sp)
        {
            const auto& density = dm[sp][k];
            contract_bloch(deriv, s.shells.atom_of, density.a, fock[sp][k].a, filling, s.nk,
                           {grad.data(), grad.size()});
            const auto& row = work.exchange_action[sp * s.nk + k];
            for (int p = 0; p < n; ++p)
            {
                const int atom = s.shells.atom_of[p];
                Axis sum{};
                for (int g = 0; g < ng; ++g)
                {
                    const double local = s.vnuc[g].real() + w * work.rho[g].real();
                    Complex action{};
                    for (int i = 0; i < n; ++i)
                        action += density(p, i) * (local * std::conj(s.ao[k][g * n + i]) - row[i * ng + g] / filling);
                    for (int d = 0; d < 3; ++d)
                        sum[d] += std::real(action * s.derivative[k][(static_cast<size_t>(g) * n + p) * 3 + d]);
                }
                for (int d = 0; d < 3; ++d)
                    grad(atom, d) += 2. * sum[d] / s.nk;
            }
        }
    }
    // FFT(V_H) already contains coul(G) FFT(rho_avg). The ionic
    // operator derivative has no quadrature factor other than 1/M.
    auto potential = work.rho;
    mesh_fft(s).transform(potential, false);
    for (size_t a = 0; a < s.positions.size(); ++a)
    {
        for (int g = 0; g < ng; ++g)
        {
            const auto* gv = s.gv.data() + std::size_t{3} * g;
            const auto& r = s.positions[a];
            const double phase = gv[0] * r[0] + gv[1] * r[1] + gv[2] * r[2];
            const double scale = -std::imag(std::conj(potential[g]) * std::polar(s.charges[a], -phase)) / ng;
            for (int d = 0; d < 3; ++d)
                grad(a, d) += scale * gv[d];
        }
    }
    return {FromHartreeBohr{}, grad, energy};
}

/// |E − E_prev| [Hartree], or +∞ on the first call. Does not judge convergence.
double energy_step(double energy, double& previous, bool& have_previous)
{
    const double delta = have_previous ? std::abs(energy - previous) : std::numeric_limits<double>::infinity();
    previous = energy;
    have_previous = true;
    return delta;
}

} // namespace

struct KrhfCycle
{
    Setup setup;
    FockWorkspace work;
    std::vector<Band> bands;
    double sigma = 0;
    std::vector<double> spectrum;
    KrhfFilling current, evaluated;
    std::vector<CMat> dm;
    std::vector<CMat> fock;
    std::vector<std::vector<double>> eps;
    std::vector<linalg::CplxMatrix> cmo;
    double energy = 0.0;
    double previous = 0.0;
    bool have_previous = false;
};

void krhf_cycle_delete(KrhfCycle* cycle) { std::default_delete<KrhfCycle>{}(cycle); }

KrhfCycleOwner krhf_cycle_open(const Frame& frame, BasisSet basis, const ATV::electronic::MonkhorstPack& k_points,
                               int charge, double sigma, std::optional<std::array<int, 3>> mesh,
                               KpointDerivative derivative, std::span<const Complex> initial_fock)
{
    KrhfCycleOwner own(new KrhfCycle, &krhf_cycle_delete);
    own->sigma = sigma;
    own->setup = setup_krhf(frame, basis, k_points, charge, "KRHF", true, nullptr, true, mesh, derivative);
    const auto& s = own->setup;
    own->work.prepare(s.nk, s.nao, s.ng, 1);
    prepare_exchange(s.ao, s.coords, s.kpts, s.coul_k, s.vol, mesh_fft(own->setup), own->work);
    own->dm = own->work.vj;
    initialize_fock({&own->fock, 1}, s.H, initial_fock);
    krhf_cycle_diagonalize(*own);
    krhf_cycle_density(*own);
    // Reserve both occupation buffers before the first density update.
    own->evaluated.occupations = own->current.occupations;
    return own;
}

void krhf_cycle_fock(KrhfCycle& c)
{
    // KSCF.get_fock with diis=None: F = H + J[dm] − ½ K[dm].
    // energy_elec is the symmetric trace of that density, not the next one.
    const Setup& s = c.setup;
    build_j(s.ao, c.dm, s.coul_j, s.mesh, s.vol, mesh_fft(c.setup), c.work);
    build_k(s.ao, {&c.dm, 1}, s.coords, s.kpts, s.coul_k, s.mesh, s.vol, mesh_fft(c.setup), c.work);
    assemble_vhf_fock(s.H, c.work.vj, c.work.vk.front(), -0.5, c.fock, c.work.vhf);
    if (c.sigma == 0)
        c.work.residual = std::sqrt(orbital_residual2(c.fock, c.cmo, c.current.occupations));
    capture_evaluated(c.setup, c.work, 0, c.dm, c.cmo, c.current.occupations);
    std::swap(c.current, c.evaluated);
    c.energy = energy_elec(c.dm, s.H, c.work.vhf) + s.enuc;
}

void krhf_cycle_diagonalize(KrhfCycle& c)
{
    std::span<const std::vector<double>> occupations;
    if (c.sigma == 0)
        occupations = c.evaluated.occupations;
    eigh_all(c.setup, c.fock, c.eps, c.cmo, occupations);
}

void krhf_cycle_density(KrhfCycle& c)
{
    auto& occ = c.current.occupations;
    if (c.sigma == 0)
    {
        occupy(c.eps, c.setup.nocc, 2.0, occ, c.bands);
        c.current.electrons = 2.0 * c.setup.nocc / c.setup.nk;
    }
    else
    {
        krhf_fermi(c.eps, c.setup.nocc, c.sigma, c.spectrum, c.current);
    }
    for (std::size_t k = 0; k < occ.size(); ++k)
        make_rdm1(c.cmo[k], occ[k], c.dm[k]);
}

const KrhfFilling& krhf_cycle_filling(const KrhfCycle& c) { return c.evaluated; }

double krhf_cycle_residual(const KrhfCycle& c)
{
    double change = c.work.residual;
    if (c.sigma > 0)
    {
        const auto& occ = c.current.occupations;
        for (std::size_t k = 0; k < occ.size(); ++k)
        {
            for (std::size_t a = 0; a < occ[k].size(); ++a)
                change = std::max(change, std::abs(occ[k][a] - c.evaluated.occupations[k][a]));
        }
    }
    return change;
}

double krhf_cycle_energy(const KrhfCycle& c) { return c.energy; }

double krhf_cycle_delta(KrhfCycle& c)
{
    return energy_step(c.energy - c.sigma * c.evaluated.entropy, c.previous, c.have_previous);
}

struct KuhfCycle
{
    Setup setup;
    FockWorkspace work;
    std::vector<Band> bands;
    int n_alpha = 0;
    int n_beta = 0;
    std::array<std::vector<std::vector<double>>, 2> occupations; ///< [spin][k][retained orbital].
    std::vector<CMat> dm[2];
    std::vector<CMat> fock[2];
    std::vector<std::vector<double>> eps[2];
    std::vector<linalg::CplxMatrix> cmo[2];
    double energy = 0.0;
    double previous = 0.0;
    bool have_previous = false;
};

void kuhf_cycle_delete(KuhfCycle* cycle) { std::default_delete<KuhfCycle>{}(cycle); }

void kuhf_cycle_diagonalize(KuhfCycle& c)
{
    // KUHF.eig → KSCF.eig, one Hermitian diagonalization per spin.
    for (int sp = 0; sp < 2; ++sp)
        eigh_all(c.setup, c.fock[sp], c.eps[sp], c.cmo[sp], c.occupations[sp]);
}

void kuhf_cycle_density(KuhfCycle& c)
{
    // kuhf.get_occ (fill 1) then make_rdm1, each spin.
    const int nocc[2] = {c.n_alpha, c.n_beta};
    for (int sp = 0; sp < 2; ++sp)
    {
        occupy(c.eps[sp], nocc[sp], 1.0, c.occupations[sp], c.bands);
        for (int k = 0; k < c.setup.nk; ++k)
            make_rdm1(c.cmo[sp][k], c.occupations[sp][k], c.dm[sp][k]);
    }
}

KuhfCycleOwner kuhf_cycle_open(const Frame& frame, BasisSet basis, const ATV::electronic::MonkhorstPack& k_points,
                               int n_alpha, int n_beta, int charge, std::optional<std::array<int, 3>> mesh,
                               KpointDerivative derivative, std::span<const Complex> initial_fock)
{
    KuhfCycleOwner own(new KuhfCycle, &kuhf_cycle_delete);
    own->setup = setup_kuhf(frame, basis, k_points, n_alpha, n_beta, charge, true, mesh, derivative);
    own->n_alpha = n_alpha;
    own->n_beta = n_beta;
    const auto& s = own->setup;
    own->work.prepare(s.nk, s.nao, s.ng, 2);
    prepare_exchange(s.ao, s.coords, s.kpts, s.coul_k, s.vol, mesh_fft(own->setup), own->work);
    for (auto& spin : own->dm)
        spin = own->work.vj;
    initialize_fock(own->fock, s.H, initial_fock);
    kuhf_cycle_diagonalize(*own);
    kuhf_cycle_density(*own);
    return own;
}

void kuhf_cycle_fock(KuhfCycle& c)
{
    // KUHF.get_veff: J = Ja + Jb, vhf = J − K on each spin.
    // KUHF.energy_elec sums both spins (1/nk, half the vhf trace).
    // The trace is this density, not the one the following eig builds.
    const Setup& s = c.setup;
    const int nk = s.nk;
    const int nao = s.nao;
    auto& dm_j = c.work.vhf;
    for (int k = 0; k < nk; ++k)
    {
        const auto ik = static_cast<std::size_t>(k);
        for (int i = 0; i < nao; ++i)
        {
            for (int j = 0; j < nao; ++j)
                dm_j[ik](i, j) = c.dm[0][ik](i, j) + c.dm[1][ik](i, j);
        }
    }
    build_j(s.ao, dm_j, s.coul_j, s.mesh, s.vol, mesh_fft(c.setup), c.work);
    build_k(s.ao, c.dm, s.coords, s.kpts, s.coul_k, s.mesh, s.vol, mesh_fft(c.setup), c.work);
    double residual2 = 0.;
    double e_elec = 0.0;
    for (int sp = 0; sp < 2; ++sp)
    {
        auto& vhf = c.work.vhf;
        assemble_vhf_fock(s.H, c.work.vj, c.work.vk[sp], -1.0, c.fock[sp], vhf);
        capture_evaluated(c.setup, c.work, sp, c.dm[sp], c.cmo[sp], c.occupations[sp]);
        residual2 += orbital_residual2(c.fock[sp], c.cmo[sp], c.occupations[sp]);
        e_elec += energy_elec(c.dm[sp], s.H, vhf);
    }
    c.work.residual = std::sqrt(residual2);
    c.energy = e_elec + s.enuc;
}

double kuhf_cycle_residual(const KuhfCycle& c) { return c.work.residual; }
GradientResult krhf_cycle_forces(KrhfCycle& c) { return nuclear_forces(c.setup, c.work, {&c.fock, 1}, c.energy); }
GradientResult kuhf_cycle_forces(KuhfCycle& c) { return nuclear_forces(c.setup, c.work, c.fock, c.energy); }

void publish_kpoint_stress(Frame& frame, KrhfCycle& c) { cell_virial(frame, c.setup, c.work, {&c.fock, 1}); }

void publish_kpoint_stress(Frame& frame, KuhfCycle& c) { cell_virial(frame, c.setup, c.work, c.fock); }

Strain kpoint_pressure(const Frame& frame)
{
    const auto style = units::has_frame_units(frame) ? units::PhysicalUnits::from_style(units::frame_profile(frame),
                                                                                        units::reduced_reference(frame))
                                                     : units::PhysicalUnits::from_style("electronic");
    const auto length = style.length();
    const units::Conversion scale(style.energy() / (length * length * length), style.pressure());
    Strain result{};
    const auto& virial = frame.meta.get(kStress);
    for (size_t d = 0; d < result.size(); ++d)
        result[d] = scale(virial[d] / frame.box.volume());
    return result;
}

void publish_kpoint_forces(Frame& frame, const GradientResult& result, bool accumulate)
{
    AccReal* columns[] = {frame.span(kAtom_fx), frame.span(kAtom_fy), frame.span(kAtom_fz)};
    for (int d = 0; d < 3; ++d)
    {
        for (int i = 0; i < frame.nlocal(); ++i)
            columns[d][i] = (accumulate ? columns[d][i] : 0.) + result.forces(i, d);
    }
}

double kuhf_cycle_energy(const KuhfCycle& c) { return c.energy; }

double kuhf_cycle_delta(KuhfCycle& c) { return energy_step(c.energy, c.previous, c.have_previous); }

} // namespace ATV::cpu::scf::internal
