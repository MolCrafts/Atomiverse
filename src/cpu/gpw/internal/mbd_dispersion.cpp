/// @file cpu/gpw/internal/mbd_dispersion.cpp
/// @brief MBD@rsSCS free-atom / periodic energy + ionic forces.

#include "atomiverse/cpu/gpw/internal/mbd_dispersion.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <xtensor-blas/xlinalg.hpp>
#include <xtensor/containers/xtensor.hpp>

#include "atomiverse/core/dispersion/internal/ts.h"
#include "atomiverse/core/dispersion/internal/ts_tables.h"
#include "atomiverse/cpu/gpw/internal/periodic.h"
#include "atomiverse/cpu/linalg/eigensolve.h"
#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/cpu/linalg/internal/lapack.h"
#include "atomiverse/cpu/linalg/matrix.h"
#include "atomiverse/cpu/neighbor/frame_pairs.h"
#include "atomiverse/cpu/neighbor/nearest_pairs.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"

namespace ATV::cpu::gpw
{
namespace
{

using linalg::RealMatrix;
using Cplx = std::complex<double>;

// Gauss–Legendre n = 15 on [-1,1] (numpy.polynomial.legendre.leggauss).
constexpr int kNLeg = 15;
constexpr double kLegX[kNLeg] = {-0.9879925180204854, -0.9372733924007058, -0.8482065834104272,  -0.7244177313601701,
                                 -0.5709721726085388, -0.3941513470775634, -0.20119409399743451, 0.0,
                                 0.20119409399743451, 0.3941513470775634,  0.5709721726085388,   0.7244177313601701,
                                 0.8482065834104272,  0.9372733924007058,  0.9879925180204854};
constexpr double kLegW[kNLeg] = {0.030753241996117203, 0.0703660474881084, 0.10715922046717141, 0.13957067792615444,
                                 0.16626920581699398,  0.1861610000155622, 0.1984314853271116,  0.2025782419255613,
                                 0.1984314853271116,   0.1861610000155622, 0.16626920581699398, 0.13957067792615444,
                                 0.10715922046717141,  0.0703660474881084, 0.030753241996117203};

// Imaginary frequencies (n = 15, L = 0.6): prepend u=0 with weight 0, reverse-mapped
// Gauss–Legendre half-line.
constexpr int kNFreq = 16; // 1 + n

void free_atom_params(int Z, double& alpha, double& c6, double& rvdw)
{
    if (!ATV::dispersion::internal::ts_supports_element(Z))
    {
        throw std::runtime_error("GPW MBD: element Z=" + std::to_string(Z) +
                                 " is not in the in-tree free-atom table (no fallback)");
    }
    const double* row = ATV::dispersion::internal::kTsFreeAtom[Z - 1];
    alpha = row[0];
    c6 = row[1];
    rvdw = row[2];
}

/// @brief Fermi damping f = 1 / (1 + exp(−a (R/S − 1))).
double damping_fermi(double r, double s_vdw, double a)
{
    if (!(s_vdw > 0.0))
        return 0.0;
    const double x = -a * (r / s_vdw - 1.0);
    if (x > 60.0)
        return 0.0;
    if (x < -60.0)
        return 1.0;
    return 1.0 / (1.0 + std::exp(x));
}

/// @brief Bare dipole tensor.
void T_bare(double Rx, double Ry, double Rz, double T[3][3])
{
    const double r2 = Rx * Rx + Ry * Ry + Rz * Rz;
    if (r2 < 1e-30)
    {
        for (int a = 0; a < 3; ++a)
        {
            for (int b = 0; b < 3; ++b)
                T[a][b] = 0.0;
        }
        return;
    }
    const double r = std::sqrt(r2);
    const double r5 = r2 * r2 * r;
    const double inv_r5 = 1.0 / r5;
    const double R[3] = {Rx, Ry, Rz};
    for (int a = 0; a < 3; ++a)
    {
        for (int b = 0; b < 3; ++b)
        {
            T[a][b] = (-3.0 * R[a] * R[b] + (a == b ? r2 : 0.0)) * inv_r5;
        }
    }
}

/// @brief Gaussian-damped Coulomb dipole tensor.
void T_erf_coulomb(double Rx, double Ry, double Rz, double sigma, double T[3][3])
{
    double bare[3][3];
    T_bare(Rx, Ry, Rz, bare);
    const double r2 = Rx * Rx + Ry * Ry + Rz * Rz;
    if (r2 < 1e-30 || !(sigma > 0.0))
    {
        for (int a = 0; a < 3; ++a)
        {
            for (int b = 0; b < 3; ++b)
                T[a][b] = 0.0;
        }
        return;
    }
    const double r = std::sqrt(r2);
    const double r5 = r2 * r2 * r;
    const double inv_r5 = 1.0 / r5;
    const double zeta = r / sigma;
    const double theta = 2.0 * zeta / std::sqrt(M_PI) * std::exp(-zeta * zeta);
    const double erf_theta = std::erf(zeta) - theta;
    const double R[3] = {Rx, Ry, Rz};
    for (int a = 0; a < 3; ++a)
    {
        for (int b = 0; b < 3; ++b)
        {
            const double rr_r5 = R[a] * R[b] * inv_r5;
            T[a][b] = erf_theta * bare[a][b] + (2.0 * zeta * zeta * theta) * rr_r5;
        }
    }
}

/// @brief erfc-screened Coulomb dipole tensor.
void T_erfc(double Rx, double Ry, double Rz, double alpha, double T[3][3])
{
    const double r2 = Rx * Rx + Ry * Ry + Rz * Rz;
    if (r2 < 1e-30)
    {
        for (int a = 0; a < 3; ++a)
        {
            for (int b = 0; b < 3; ++b)
                T[a][b] = 0.0;
        }
        return;
    }
    const double r = std::sqrt(r2);
    const double r3 = r2 * r;
    const double r5 = r2 * r2 * r;
    const double ar = alpha * r;
    const double expa = std::exp(-(ar * ar));
    const double B = (std::erfc(ar) + (2.0 * ar / std::sqrt(M_PI)) * expa) / r3;
    const double C = (3.0 * std::erfc(ar) + (2.0 * ar / std::sqrt(M_PI)) * (3.0 + 2.0 * ar * ar) * expa) / r5;
    const double R[3] = {Rx, Ry, Rz};
    for (int a = 0; a < 3; ++a)
    {
        for (int b = 0; b < 3; ++b)
        {
            T[a][b] = -C * R[a] * R[b] + (a == b ? B : 0.0);
        }
    }
}

/// @brief Images per axis that cover a sphere around any atom.
void supercell_circum(const double cell[3], double radius, int range[3])
{
    for (int d = 0; d < 3; ++d)
    {
        const double L = cell[d];
        if (!(L > 0.0))
            throw std::runtime_error("GPW MBD: cell edge must be positive");
        range[d] = static_cast<int>(std::ceil(radius / L + 0.5));
    }
}

void freq_grid(std::vector<double>& freq, std::vector<double>& freq_w)
{
    constexpr double L = 0.6;
    freq.resize(kNFreq);
    freq_w.resize(kNFreq);
    freq[0] = 0.0;
    freq_w[0] = 0.0;
    std::array<double, kNLeg> xmap{};
    std::array<double, kNLeg> wmap{};
    for (int i = 0; i < kNLeg; ++i)
    {
        const double x = kLegX[i];
        const double w = kLegW[i];
        wmap[static_cast<std::size_t>(i)] = 2.0 * L / ((1.0 - x) * (1.0 - x)) * w;
        xmap[static_cast<std::size_t>(i)] = L * (1.0 + x) / (1.0 - x);
    }
    for (int i = 0; i < kNLeg; ++i)
    {
        freq[1 + i] = xmap[kNLeg - 1 - i];
        freq_w[1 + i] = wmap[kNLeg - 1 - i];
    }
}

/// @brief α_nlc = (α0^{-1} I + T)^{-1}  (3N×3N real).
RealMatrix screening_matrix(const std::vector<double>& alpha_0, const RealMatrix& dip)
{
    const int n = static_cast<int>(alpha_0.size());
    RealMatrix A = dip;
    for (int i = 0; i < n; ++i)
    {
        const double inv_a = 1.0 / alpha_0[static_cast<std::size_t>(i)];
        for (int a = 0; a < 3; ++a)
            A(3 * i + a, 3 * i + a) += inv_a;
    }
    return xt::linalg::inv(A);
}

std::vector<double> contract_atomic_alpha(const RealMatrix& a_nlc, int n)
{
    std::vector<double> a(static_cast<std::size_t>(n), 0.0);
    for (int i = 0; i < n; ++i)
    {
        double sum = 0.0;
        for (int j = 0; j < n; ++j)
        {
            for (int ax = 0; ax < 3; ++ax)
                sum += a_nlc(3 * i + ax, 3 * j + ax);
        }
        a[static_cast<std::size_t>(i)] = sum / 3.0;
    }
    return a;
}

/// Range of the real-space sums of a periodic cell [1/Bohr].
double ewald_exponent(const double cell[3])
{
    return 2.5 / std::cbrt(std::max(std::abs(cell[0] * cell[1] * cell[2]), 0.2));
}

/// @brief Short-range coupling (1 - f) T_erf of the self-consistent screening.
RealMatrix short_range_dipoles(const std::vector<std::array<double, 3>>& pos, const std::vector<double>& radius,
                               const std::vector<double>& sigma, double beta, double a_fermi, const double cell[3])
{
    const std::size_t n = pos.size();
    RealMatrix dip = xt::zeros<double>({3 * n, 3 * n});
    int range[3];
    supercell_circum(cell, 6.0 / ewald_exponent(cell), range);
    for (const LatticeImage& image : lattice_images(range, cell))
    {
        for (std::size_t i = 0; i < n; ++i)
        {
            for (std::size_t j = 0; j < n; ++j)
            {
                const double Rx = pos[i][0] - pos[j][0] + image.shift[0];
                const double Ry = pos[i][1] - pos[j][1] + image.shift[1];
                const double Rz = pos[i][2] - pos[j][2] + image.shift[2];
                const double r = std::sqrt(Rx * Rx + Ry * Ry + Rz * Rz);
                const double scale = 1.0 - damping_fermi(r, beta * (radius[i] + radius[j]), a_fermi);
                double T[3][3];
                T_erf_coulomb(Rx, Ry, Rz, std::sqrt(sigma[i] * sigma[i] + sigma[j] * sigma[j]), T);
                for (std::size_t a = 0; a < 3; ++a)
                {
                    for (std::size_t b = 0; b < 3; ++b)
                        dip(3 * i + a, 3 * j + b) += T[a][b] * scale;
                }
            }
        }
    }
    return dip;
}

/// Square matrix of 3x3 blocks, one per pair of atoms, column major.
struct BlockMatrix
{
    std::size_t rows;
    std::vector<Cplx> values;

    explicit BlockMatrix(std::size_t atoms) : rows(3 * atoms), values(rows * rows, Cplx{0.0, 0.0}) {}
    Cplx& operator()(std::size_t row, std::size_t column) { return values[column * rows + row]; }
    /// Add scale · u ⊗ u to the block of atoms i and j.
    void add_projector(std::size_t i, std::size_t j, double scale, const double u[3], Cplx phase)
    {
        for (std::size_t a = 0; a < 3; ++a)
        {
            for (std::size_t b = 0; b < 3; ++b)
                (*this)(3 * i + a, 3 * j + b) += scale * u[a] * u[b] * phase;
        }
    }
};

/// Real-space part of the Ewald sum of f T at a wave vector.
void add_real_space_dipoles(const std::vector<std::array<double, 3>>& pos, const std::vector<double>& radius,
                            double beta, double a_fermi, const double cell[3], const double k_point[3], double alpha,
                            BlockMatrix& dip)
{
    const double cutoff = 6.0 / alpha;
    int range[3];
    supercell_circum(cell, cutoff, range);
    for (const LatticeImage& image : lattice_images(range, cell))
    {
        for (std::size_t i = 0; i < pos.size(); ++i)
        {
            for (std::size_t j = 0; j < pos.size(); ++j)
            {
                const double Rx = pos[i][0] - pos[j][0] + image.shift[0];
                const double Ry = pos[i][1] - pos[j][1] + image.shift[1];
                const double Rz = pos[i][2] - pos[j][2] + image.shift[2];
                const double r = std::sqrt(Rx * Rx + Ry * Ry + Rz * Rz);
                if (r > cutoff)
                    continue;
                const double f = damping_fermi(r, beta * (radius[i] + radius[j]), a_fermi);
                double Tb[3][3];
                double Te[3][3];
                T_bare(Rx, Ry, Rz, Tb);
                T_erfc(Rx, Ry, Rz, alpha, Te);
                const double angle = -(k_point[0] * Rx + k_point[1] * Ry + k_point[2] * Rz);
                const Cplx phase{std::cos(angle), std::sin(angle)};
                for (std::size_t a = 0; a < 3; ++a)
                {
                    for (std::size_t b = 0; b < 3; ++b)
                        dip(3 * i + a, 3 * j + b) += phase * (f * Tb[a][b] + (Te[a][b] - Tb[a][b]));
                }
            }
        }
    }
}

/// Reciprocal part of the same sum, with the self term.
void add_reciprocal_dipoles(const std::vector<std::array<double, 3>>& pos, const double cell[3],
                            const double k_point[3], double alpha, BlockMatrix& dip)
{
    const std::size_t n = pos.size();
    const double volume = std::abs(cell[0] * cell[1] * cell[2]);
    const double cutoff = 10.0 * alpha;
    const double rec_cell[3] = {2.0 * M_PI / cell[0], 2.0 * M_PI / cell[1], 2.0 * M_PI / cell[2]};
    int range[3];
    supercell_circum(rec_cell, cutoff, range);
    for (std::size_t p = 0; p < dip.rows; ++p)
        dip(p, p) -= 4.0 * alpha * alpha * alpha / (3.0 * std::sqrt(M_PI));

    const auto weight = [&](double k2) { return 4.0 * M_PI / volume * std::exp(-k2 / (4.0 * alpha * alpha)) / k2; };
    const double k2 = k_point[0] * k_point[0] + k_point[1] * k_point[1] + k_point[2] * k_point[2];
    for (std::size_t i = 0; i < n; ++i)
    {
        for (std::size_t j = 0; j < n; ++j)
        {
            if (std::sqrt(k2) > 1e-15)
            {
                dip.add_projector(i, j, weight(k2), k_point, 1.0);
                continue;
            }
            // Average over the directions of a vanishing wave vector.
            for (std::size_t a = 0; a < 3; ++a)
                dip(3 * i + a, 3 * j + a) += 4.0 * M_PI / (3.0 * volume);
        }
    }

    for (const LatticeImage& image : lattice_images(range, rec_cell))
    {
        const auto& G = image.shift;
        const double K[3] = {k_point[0] + G[0], k_point[1] + G[1], k_point[2] + G[2]};
        const double K2 = K[0] * K[0] + K[1] * K[1] + K[2] * K[2];
        if (image.cell == std::array{0, 0, 0} || std::sqrt(K2) > cutoff)
            continue;
        const double pref = weight(K2);
        for (std::size_t i = 0; i < n; ++i)
        {
            for (std::size_t j = 0; j < n; ++j)
            {
                const double angle =
                    G[0] * (pos[i][0] - pos[j][0]) + G[1] * (pos[i][1] - pos[j][1]) + G[2] * (pos[i][2] - pos[j][2]);
                dip.add_projector(i, j, pref, K, {std::cos(angle), std::sin(angle)});
            }
        }
    }
}

/// @throws std::runtime_error for a value below -1e-10.
double root_of_eigenvalue(double value)
{
    if (value < -1e-10)
    {
        throw std::runtime_error("GPW MBD: negative eigenvalue of dynamical matrix (" + std::to_string(value) + ")");
    }
    return std::sqrt(std::max(value, 0.0));
}

/// @brief Sum of sqrt of Hermitian eigenvalues (ascending, column-major A).
double sum_sqrt_eigvals_hermitian(std::vector<Cplx>& A_colmaj, int n3)
{
    // JOBZ='N': eigenvalues only. Documented min: LWORK=n+1, LRWORK=n, LIWORK=1
    // Use comfortable workspace.
    char jobz = 'N';
    char uplo = 'U';
    int n = n3;
    int lda = n3;
    std::vector<double> w(static_cast<std::size_t>(n3));
    int lwork = std::max(2 * n3 + 1, 1);
    int lrwork = std::max(n3, 1);
    int liwork = 1;
    // Complex workspace; LAPACK sees interleaved re/im doubles (see
    // linalg/eigensolve.h zheevd_ binding).
    std::vector<Cplx> work(static_cast<std::size_t>(lwork));
    std::vector<double> rwork(static_cast<std::size_t>(lrwork));
    std::vector<int> iwork(static_cast<std::size_t>(liwork));
    int info = 0;
    zheevd_(&jobz, &uplo, &n, reinterpret_cast<double*>(A_colmaj.data()), &lda, w.data(),
            reinterpret_cast<double*>(work.data()), &lwork, rwork.data(), &lrwork, iwork.data(), &liwork, &info);
    if (info != 0)
        throw std::runtime_error("GPW MBD: zheevd failed with info=" + std::to_string(info));
    double sum = 0.0;
    for (const double value : w)
        sum += root_of_eigenvalue(value);
    return sum;
}

/// @brief Mesh shifted by half a step, folded into (−0.5,0.5].
std::vector<std::array<double, 3>> get_kpts(const double cell[3], const int k_mesh[3])
{
    const double b1 = 2.0 * M_PI / cell[0];
    const double b2 = 2.0 * M_PI / cell[1];
    const double b3 = 2.0 * M_PI / cell[2];
    std::vector<std::array<double, 3>> pts;
    pts.reserve(static_cast<std::size_t>(k_mesh[0]) * k_mesh[1] * k_mesh[2]);
    for (int i = 0; i < k_mesh[0]; ++i)
    {
        for (int j = 0; j < k_mesh[1]; ++j)
        {
            for (int k = 0; k < k_mesh[2]; ++k)
            {
                double fx = (static_cast<double>(i) + 0.5) / static_cast<double>(k_mesh[0]);
                double fy = (static_cast<double>(j) + 0.5) / static_cast<double>(k_mesh[1]);
                double fz = (static_cast<double>(k) + 0.5) / static_cast<double>(k_mesh[2]);
                if (fx > 0.5)
                    fx -= 1.0;
                if (fy > 0.5)
                    fy -= 1.0;
                if (fz > 0.5)
                    fz -= 1.0;
                pts.push_back({fx * b1, fy * b2, fz * b3});
            }
        }
    }
    return pts;
}

/// One oscillator per atom.
struct Oscillators
{
    std::vector<double> alpha;  ///< Static polarizability [a.u.].
    std::vector<double> omega;  ///< Frequency [Hartree].
    std::vector<double> radius; ///< Van der Waals radius [Bohr].

    /// @throws std::runtime_error for a polarizability that is not positive.
    void add(double static_alpha, double c6, double vdw_radius)
    {
        const double a2 = static_alpha * static_alpha;
        const double frequency = (4.0 / 3.0) * c6 / a2;
        if (!(static_alpha > 0 && frequency > 0 && vdw_radius > 0) || !std::isfinite(frequency) ||
            !std::isfinite(vdw_radius))
            throw std::runtime_error("MBD: oscillator parameters must be finite and positive");
        alpha.push_back(static_alpha);
        omega.push_back(frequency);
        radius.push_back(vdw_radius);
    }
};

/// Free atoms scaled by their volumes.
Oscillators free_oscillators(const std::vector<int>& Z, const std::vector<double>& vol_ratio)
{
    Oscillators atoms;
    for (std::size_t i = 0; i < Z.size(); ++i)
    {
        double alpha = 0.0;
        double c6 = 0.0;
        double radius = 0.0;
        free_atom_params(Z[i], alpha, c6, radius);
        const double v = vol_ratio.empty() ? 1.0 : vol_ratio[i];
        if (!(v > 0.0) || !std::isfinite(v))
            throw std::runtime_error("GPW MBD: volume ratio must be positive finite");
        const auto scaled = ATV::dispersion::internal::TsAtom{alpha, c6, radius}.scaled(v);
        atoms.add(scaled.alpha, scaled.c6, scaled.radius);
    }
    return atoms;
}

/// One triangle of the isolated response and Hamiltonian, column major.
/// The list covers the molecular diameter, so no physical cutoff is applied.
class IsolatedCoupling
{
  public:
    IsolatedCoupling(const std::vector<std::array<double, 3>>& pos, const std::vector<double>& radius, double beta,
                     double steepness, bool derivatives)
        : dim_(3 * static_cast<int>(pos.size())), matrix_(9 * pos.size() * pos.size()), rhs_(9 * pos.size()),
          work_(64 * static_cast<std::size_t>(dim_)), derivatives_(derivatives)
    {
        const int n = static_cast<int>(pos.size());
        Frame frame(n);
        auto lo = pos.front();
        auto hi = lo;
        for (const auto& point : pos)
        {
            for (int d = 0; d < 3; ++d)
            {
                lo[d] = std::min(lo[d], point[d]);
                hi[d] = std::max(hi[d], point[d]);
            }
        }
        const double reach = 1.0 + 1.001 * std::hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]);
        if (!std::isfinite(reach * reach) || reach > std::numeric_limits<StorageReal>::max())
            throw std::invalid_argument("MBD: molecular extent is too large");
        // Shift the list coordinates before narrowing to the Frame storage precision.
        const auto x = frame.span(kAtom_x);
        const auto y = frame.span(kAtom_y);
        const auto z = frame.span(kAtom_z);
        for (int i = 0; i < n; ++i)
        {
            x[i] = pos[i][0] - lo[0];
            y[i] = pos[i][1] - lo[1];
            z[i] = pos[i][2] - lo[2];
        }
        NeighborList<> neighbor(reach, 0.0);
        FramePairs snapshot(frame, neighbor);
        const NearestPairs list(snapshot.context(), NeighborListMode::Full, reach, "MBD");
        const auto count = pos.size() * (pos.size() - 1) / 2;
        pairs_.reserve(count);
        std::vector<int> seen(n, -1);
        for (int i = 0; i < n; ++i)
        {
            list.for_each(i, [&](int j, double, double, double, double) {
                if (j <= i)
                    return;
                if (seen[j] == i)
                    throw std::runtime_error("MBD: duplicate neighbor");
                seen[j] = i;
                const double dx = pos[i][0] - pos[j][0];
                const double dy = pos[i][1] - pos[j][1];
                const double dz = pos[i][2] - pos[j][2];
                const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
                if (r < 1e-15)
                    throw std::invalid_argument("MBD requires distinct positions");
                pairs_.push_back({static_cast<std::size_t>(i), static_cast<std::size_t>(j), dx, dy, dz, r,
                                  1.0 - damping_fermi(r, beta * (radius[i] + radius[j]), steepness)});
            });
        }
        if (pairs_.size() != count)
            throw std::runtime_error("MBD: neighbor list does not cover every pair");
    }

    // Solve AX = 1_N ⊗ I_3. Each block of X sums one block row of the inverse,
    // including the response of every other atom. Only three RHS are needed.
    void screen(std::vector<double>& alpha, const std::vector<double>& sigma, double weight)
    {
        const auto assemble = [&] {
            for (std::size_t i = 0; i < alpha.size(); ++i)
                diagonal(i, 1.0 / alpha[i]);
            for (const auto& p : pairs_)
            {
                double tensor[3][3]{};
                if (p.short_range != 0)
                {
                    const double s = sigma[p.i];
                    const double t = sigma[p.j];
                    T_erf_coulomb(p.x, p.y, p.z, std::sqrt(s * s + t * t), tensor);
                }
                block(p, tensor, p.short_range);
            }
        };
        assemble();
        std::ranges::fill(rhs_, 0.0);
        for (int k = 0; k < dim_; ++k)
            rhs_[k + (k % 3) * dim_] = 1.0;
        constexpr int nrhs = 3;
        int info = 0;
        std::vector<int> pivots;
        dpotrf_("L", &dim_, matrix_.data(), &dim_, &info);
        if (info == 0)
        {
            dpotrs_("L", &dim_, &nrhs, matrix_.data(), &dim_, rhs_.data(), &dim_, &info);
        }
        else if (info > 0)
        {
            // Indefinite response is not itself a negative coupled mode.
            assemble();
            pivots.resize(dim_);
            const int lwork = static_cast<int>(work_.size());
            dsysv_("L", &dim_, &nrhs, matrix_.data(), &dim_, pivots.data(), rhs_.data(), &dim_, work_.data(), &lwork,
                   &info);
        }
        if (info != 0)
            throw std::runtime_error("MBD: screening solve failed with info=" + std::to_string(info));
        if (derivatives_)
            screens_.push_back({matrix_, std::move(pivots), rhs_, alpha, sigma, weight});
        for (std::size_t i = 0; i < alpha.size(); ++i)
            alpha[i] = trace_field(rhs_, i);
    }

    long double coupled_frequencies(const Oscillators& atoms, const std::vector<double>& pre, double beta,
                                    double steepness)
    {
        for (std::size_t i = 0; i < atoms.omega.size(); ++i)
            diagonal(i, atoms.omega[i] * atoms.omega[i]);
        for (const auto& p : pairs_)
        {
            double tensor[3][3];
            T_bare(p.x, p.y, p.z, tensor);
            const double f = damping_fermi(p.r, beta * (atoms.radius[p.i] + atoms.radius[p.j]), steepness);
            block(p, tensor, f * pre[3 * p.i] * pre[3 * p.j]);
        }
        int info = 0;
        const int lwork = static_cast<int>(work_.size());
        dsyev_(derivatives_ ? "V" : "N", "L", &dim_, matrix_.data(), &dim_, rhs_.data(), work_.data(), &lwork, &info);
        if (info != 0)
            throw std::runtime_error("MBD: coupled eigensolve failed with info=" + std::to_string(info));
        long double sum = 0;
        for (int k = 0; k < dim_; ++k)
        {
            const double value = rhs_[k];
            if (!(value > 0) || !std::isfinite(value))
                throw std::runtime_error("MBD: unstable coupled mode (non-positive or non-finite eigenvalue)");
            sum += std::sqrt(value);
        }
        return sum;
    }

    // Blood-Forsythe et al., Chem. Sci. 7, 1712 (2016). The scalar energy needs
    // one adjoint per frequency, not a 3N x 3N inverse per perturbation.
    internal::MbdDerivatives reverse(const Oscillators& atoms, const std::vector<double>& pre,
                                     const std::vector<double>& radius, std::span<const double> volumes, double beta,
                                     double steepness)
    {
        const auto n = atoms.alpha.size();
        internal::MbdDerivatives result;
        result.gradient.resize(n);
        result.adjoint.resize(n);

        // G = dE/dH = U diag(lambda^(-1/2)) U^T / 4, including degenerate modes.
        for (int k = 0; k < dim_; ++k)
        {
            const double scale = 0.5 / std::sqrt(std::sqrt(rhs_[k]));
            for (int row = 0; row < dim_; ++row)
                matrix_[static_cast<std::size_t>(k) * dim_ + row] *= scale;
        }
        std::vector<double> g(matrix_.size());
        linalg::internal::syrk_lower('N', dim_, dim_, 1., matrix_.data(), dim_, 0., g.data(), dim_);

        // Accumulate derivatives with respect to log(A), log(Omega).
        // R' = R_free (A / alpha_free)^(1/3) has no explicit volume dependence.
        std::vector<double> log_alpha(n);
        std::vector<double> log_omega(n);
        for (std::size_t i = 0; i < n; ++i)
        {
            const double w = atoms.omega[i];
            log_omega[i] = -1.5 * w;
            for (int a = 0; a < 3; ++a)
                log_omega[i] += 2 * w * w * g[(3 * i + a) * (dim_ + 1)];
        }
        for (const auto& p : pairs_)
        {
            Block bar{};
            for (int a = 0; a < 3; ++a)
            {
                for (int b = 0; b < 3; ++b)
                    bar[a][b] = 2 * g[(3 * p.i + a) * dim_ + 3 * p.j + b] * pre[3 * p.i] * pre[3 * p.j];
            }
            const double coupling = p.contract(bar, atoms.radius, {}, beta, steepness, result.gradient, log_alpha);
            for (const auto i : {p.i, p.j})
            {
                log_omega[i] += coupling;
                log_alpha[i] += 0.5 * coupling;
            }
        }
        for (std::size_t i = 0; i < n; ++i)
            log_alpha[i] -= 2 * log_omega[i];

        for (const auto& screen : screens_)
        {
            // X = M^-1 J. Solve M^T Y = dE/dX using the same factorization.
            // Omega = 4 sum_u w_u s(u)^2 / (pi A^2), s = tr(X_i)/3.
            std::ranges::fill(rhs_, 0.);
            for (std::size_t i = 0; i < n; ++i)
            {
                const double alpha = atoms.alpha[i];
                const double s = trace_field(screen.fields, i);
                const double ds = screen.weight == 0
                                      ? log_alpha[i] / alpha
                                      : 8 * screen.weight * s * log_omega[i] / (M_PI * alpha * alpha * atoms.omega[i]);
                for (std::size_t a = 0; a < 3; ++a)
                    rhs_[3 * i + a * (dim_ + 1)] = ds / 3;
            }
            const int nrhs = 3;
            int info = 0;
            if (screen.pivots.empty())
            {
                dpotrs_("L", &dim_, &nrhs, screen.factors.data(), &dim_, rhs_.data(), &dim_, &info);
            }
            else
            {
                dsytrs_("L", &dim_, &nrhs, screen.factors.data(), &dim_, screen.pivots.data(), rhs_.data(), &dim_,
                        &info);
            }
            if (info != 0)
                throw std::runtime_error("MBD: adjoint screening solve failed with info=" + std::to_string(info));
            // dE = -tr(Y^T dM X). The free oscillator frequency is independent
            // of v, so d(1/alpha(u))/d log(v) = -1/alpha(u).
            for (std::size_t k = 0; k < rhs_.size(); ++k)
            {
                const auto i = (k % dim_) / 3;
                result.adjoint[i] += rhs_[k] * screen.fields[k] / screen.alpha[i];
            }
            for (const auto& p : pairs_)
            {
                if (p.short_range == 0)
                    continue;
                const auto bar = screening_block(p, screen.fields);
                p.contract(bar, radius, screen.sigma, beta, steepness, result.gradient, result.adjoint);
            }
        }
        for (std::size_t i = 0; i < volumes.size(); ++i)
            result.adjoint[i] /= volumes[i];
        return result;
    }

  private:
    using Block = std::array<std::array<double, 3>, 3>;
    struct Pair
    {
        std::size_t i, j;
        double x, y, z, r, short_range;

        // Contract the independent block with c (q I + t nn^T) / r^3.
        // At short range q = erf(zeta) - theta, b = 2 zeta² theta,
        // t = b - 3q. Their log(zeta) derivatives are b and -2 zeta² b.
        double contract(const Block& bar, std::span<const double> radius, std::span<const double> sigma, double beta,
                        double steepness, std::vector<std::array<double, 3>>& gradient,
                        std::vector<double>& log_ratio) const
        {
            const double n[]{x / r, y / r, z / r};
            double trace = 0;
            double project = 0;
            double action[3]{};
            for (int a = 0; a < 3; ++a)
            {
                trace += bar[a][a];
                for (int b = 0; b < 3; ++b)
                {
                    project += n[a] * bar[a][b] * n[b];
                    action[a] += (bar[a][b] + bar[b][a]) * n[b];
                }
            }
            const double sum = radius[i] + radius[j];
            const double scale = beta * sum;
            const double f = sigma.empty() ? damping_fermi(r, scale, steepness) : 1 - short_range;
            const double c = sigma.empty() ? f : short_range;
            const double inv3 = 1 / (r * r * r);
            double q = 1;
            double t = -3;
            double width = 0;
            if (!sigma.empty())
            {
                const double si = sigma[i] * sigma[i];
                const double sj = sigma[j] * sigma[j];
                const double zeta = r / std::sqrt(si + sj);
                const double theta = 2 * zeta / std::sqrt(M_PI) * std::exp(-zeta * zeta);
                const double b = 2 * zeta * zeta * theta;
                q = std::erf(zeta) - theta;
                t = b - 3 * q;
                width = c * inv3 * b * (trace - 2 * zeta * zeta * project);
                log_ratio[i] -= width * si / (3 * (si + sj));
                log_ratio[j] -= width * sj / (3 * (si + sj));
            }
            const double bare = inv3 * (q * trace + t * project);
            const double value = c * bare;
            const double damping = (sigma.empty() ? 1 : -1) * steepness * r / scale * f * (1 - f) * bare;
            log_ratio[i] -= damping * radius[i] / (3 * sum);
            log_ratio[j] -= damping * radius[j] / (3 * sum);
            for (int a = 0; a < 3; ++a)
            {
                const double dr =
                    ((damping + width - 3 * value) * n[a] + c * inv3 * t * (action[a] - 2 * project * n[a])) / r;
                gradient[i][a] += dr;
                gradient[j][a] -= dr;
            }
            return value;
        }
    };

    [[nodiscard]] double trace_field(const std::vector<double>& field, std::size_t i) const
    {
        return (field[3 * i] + field[3 * i + 1 + dim_] + field[3 * i + 2 + std::size_t{2} * dim_]) / 3.0;
    }

    [[nodiscard]] Block screening_block(const Pair& p, const std::vector<double>& fields) const
    {
        Block bar{};
        for (int a = 0; a < 3; ++a)
        {
            for (int b = 0; b < 3; ++b)
            {
                for (std::size_t k = 0; k < 3; ++k)
                {
                    const auto i = 3 * p.i + a + k * dim_;
                    const auto j = 3 * p.j + b + k * dim_;
                    bar[a][b] -= rhs_[i] * fields[j] + fields[i] * rhs_[j];
                }
            }
        }
        return bar;
    }

    void diagonal(std::size_t i, double value)
    {
        for (std::size_t a = 0; a < 3; ++a)
        {
            for (std::size_t b = a; b < 3; ++b)
                matrix_[(3 * i + a) * dim_ + 3 * i + b] = a == b ? value : 0.0;
        }
    }

    void block(const Pair& p, const double tensor[3][3], double scale)
    {
        for (std::size_t a = 0; a < 3; ++a)
        {
            for (std::size_t b = 0; b < 3; ++b)
                matrix_[(3 * p.i + a) * dim_ + 3 * p.j + b] = scale * tensor[a][b];
        }
    }

    int dim_;
    std::vector<Pair> pairs_;
    std::vector<double> matrix_, rhs_, work_;
    bool derivatives_;
    struct Screen
    {
        std::vector<double> factors;
        std::vector<int> pivots;
        std::vector<double> fields, alpha, sigma;
        double weight;
    };
    std::vector<Screen> screens_;
};

/// Self-consistent screening by the short-range coupling.
Oscillators screened_oscillators(const Oscillators& atoms, const std::vector<std::array<double, 3>>& pos, double beta,
                                 double a_fermi, IsolatedCoupling* isolated, const double cell[3])
{
    const std::size_t n = pos.size();
    std::vector<double> freq;
    std::vector<double> freq_w;
    freq_grid(freq, freq_w);
    std::vector<double> alpha(n);
    std::vector<double> sigma(n);
    std::vector<double> static_alpha;
    std::vector<double> c6_sum(n, 0.0);
    for (std::size_t iu = 0; iu < freq.size(); ++iu)
    {
        for (std::size_t i = 0; i < n; ++i)
        {
            alpha[i] = atoms.alpha[i] / (1.0 + (freq[iu] / atoms.omega[i]) * (freq[iu] / atoms.omega[i]));
            sigma[i] = std::cbrt(std::sqrt(2.0 / M_PI) * alpha[i] / 3.0);
        }
        if (isolated)
        {
            isolated->screen(alpha, sigma, freq_w[iu]);
        }
        else
        {
            const RealMatrix dip = short_range_dipoles(pos, atoms.radius, sigma, beta, a_fermi, cell);
            alpha = contract_atomic_alpha(screening_matrix(alpha, dip), static_cast<int>(n));
        }
        for (std::size_t i = 0; i < n; ++i)
        {
            if (!(alpha[i] > 0) || !std::isfinite(alpha[i]))
                throw std::runtime_error("MBD: screened polarizability must be finite and positive");
            c6_sum[i] += freq_w[iu] * alpha[i] * alpha[i];
        }
        if (iu == 0)
            static_alpha = alpha;
    }
    Oscillators screened;
    for (std::size_t i = 0; i < n; ++i)
    {
        const double ratio = static_alpha[i] / atoms.alpha[i];
        if (!(ratio > 0.0))
            throw std::runtime_error("GPW MBD: screened alpha non-positive");
        screened.add(static_alpha[i], 3.0 / M_PI * c6_sum[i], atoms.radius[i] * std::cbrt(ratio));
    }
    return screened;
}

/// The same sum of a periodic system at one wave vector.
double coupled_frequencies_k(const Oscillators& atoms, const std::vector<double>& pre,
                             const std::vector<std::array<double, 3>>& pos, double beta, double a_fermi,
                             const double cell[3], const double k_point[3])
{
    BlockMatrix C(pos.size());
    const double alpha = ewald_exponent(cell);
    add_real_space_dipoles(pos, atoms.radius, beta, a_fermi, cell, k_point, alpha, C);
    add_reciprocal_dipoles(pos, cell, k_point, alpha, C);
    for (std::size_t p = 0; p < C.rows; ++p)
    {
        for (std::size_t q = 0; q < C.rows; ++q)
            C(p, q) *= pre[p] * pre[q];
        C(p, p) += atoms.omega[p / 3] * atoms.omega[p / 3];
    }
    // Remove the anti-Hermitian rounding errors.
    for (std::size_t p = 0; p < C.rows; ++p)
    {
        for (std::size_t q = p; q < C.rows; ++q)
        {
            const Cplx mean = 0.5 * (C(p, q) + std::conj(C(q, p)));
            C(p, q) = mean;
            C(q, p) = std::conj(mean);
        }
    }
    return sum_sqrt_eigvals_hermitian(C.values, static_cast<int>(C.rows));
}

/// @throws std::runtime_error for shapes, damping, positions, cell or mesh
///         that are not valid.
void check_mbd_input(const std::vector<int>& Z, const std::vector<std::array<double, 3>>& pos_bohr,
                     const double cell_bohr[3], bool periodic, double beta, double a_fermi,
                     const std::vector<double>& vol_ratio, std::span<const int> k_mesh)
{
    if (pos_bohr.size() != Z.size())
        throw std::runtime_error("GPW MBD: Z and pos size mismatch");
    if (!vol_ratio.empty() && vol_ratio.size() != Z.size())
        throw std::runtime_error("GPW MBD: vol_ratio size mismatch");
    const auto positive = [](double value) { return value > 0.0 && std::isfinite(value); };
    if (!positive(beta) || !positive(a_fermi))
        throw std::runtime_error("GPW MBD: beta and a_fermi must be positive finite");
    for (const auto& pos : pos_bohr)
    {
        if (!std::ranges::all_of(pos, [](double x) { return std::isfinite(x); }))
            throw std::runtime_error("GPW MBD: positions must be finite");
    }
    if (!periodic)
        return;
    if (!cell_bohr || !std::all_of(cell_bohr, cell_bohr + 3, positive))
        throw std::runtime_error("GPW MBD: periodic requires positive finite orthorhombic cell edges");
    if (std::ranges::any_of(k_mesh, [](int points) { return points < 1; }))
        throw std::runtime_error("GPW MBD: periodic k_mesh components must be ≥ 1");
}

} // namespace

namespace internal
{

double mbd_rsscs_energy(const std::vector<int>& Z, const std::vector<std::array<double, 3>>& pos_bohr,
                        const double cell_bohr[3], bool periodic, double beta, double a_fermi,
                        const std::vector<double>& vol_ratio, const int* k_mesh_in, std::vector<double>* screened_alpha,
                        MbdDerivatives* derivatives)
{
    constexpr int kDefaultMesh[3] = {2, 2, 2};
    const int* k_mesh = k_mesh_in ? k_mesh_in : kDefaultMesh;
    check_mbd_input(Z, pos_bohr, cell_bohr, periodic, beta, a_fermi, vol_ratio, {k_mesh, 3});
    if (derivatives && periodic)
        throw std::invalid_argument("MBD screening derivatives require an isolated molecule");
    if (Z.empty())
    {
        if (derivatives)
            *derivatives = {};
        return 0.0;
    }
    const auto free_atoms = free_oscillators(Z, vol_ratio);
    std::optional<IsolatedCoupling> isolated;
    if (!periodic)
        isolated.emplace(pos_bohr, free_atoms.radius, beta, a_fermi, derivatives != nullptr);
    auto atoms = screened_oscillators(free_atoms, pos_bohr, beta, a_fermi, isolated ? &*isolated : nullptr, cell_bohr);

    std::vector<double> pre;
    pre.reserve(3 * Z.size());
    long double sum_omega = 0.0;
    for (std::size_t i = 0; i < Z.size(); ++i)
    {
        pre.insert(pre.end(), 3, atoms.omega[i] * std::sqrt(atoms.alpha[i]));
        sum_omega += atoms.omega[i];
    }
    long double coupled = 0.0;
    if (periodic)
    {
        const auto kpts = get_kpts(cell_bohr, k_mesh);
        for (const auto& k_point : kpts)
            coupled += coupled_frequencies_k(atoms, pre, pos_bohr, beta, a_fermi, cell_bohr, k_point.data());
        coupled /= static_cast<double>(kpts.size());
    }
    else
    {
        coupled = isolated->coupled_frequencies(atoms, pre, beta, a_fermi);
        if (derivatives)
            *derivatives = isolated->reverse(atoms, pre, free_atoms.radius, vol_ratio, beta, a_fermi);
    }
    if (screened_alpha)
        *screened_alpha = std::move(atoms.alpha);
    return static_cast<double>(0.5L * coupled - 1.5L * sum_omega);
}

} // namespace internal

MbdResult mbd_rsscs_pbe(const std::vector<int>& Z, const std::vector<std::array<double, 3>>& pos_bohr,
                        const double cell_bohr[3], bool periodic, double beta, double a_fermi,
                        const std::vector<double>& vol_ratio, const int* k_mesh_in)
{
    const std::size_t n = Z.size();

    MbdResult res;
    res.energy = internal::mbd_rsscs_energy(Z, pos_bohr, cell_bohr, periodic, beta, a_fermi, vol_ratio, k_mesh_in);
    res.forces.assign(n, {0.0, 0.0, 0.0});
    if (n == 0)
        return res;

    // Central differences of the energy. Step 1e-4 Bohr is a stable compromise for the 3N×3N eigensolve
    // (unit tests re-check vs an independent h=1e-5 FD).
    constexpr double kH = 1.0e-4;
    auto pos = pos_bohr;
    for (std::size_t i = 0; i < n; ++i)
    {
        for (int d = 0; d < 3; ++d)
        {
            const double save = pos[i][d];
            pos[i][d] = save + kH;
            const double ep =
                internal::mbd_rsscs_energy(Z, pos, cell_bohr, periodic, beta, a_fermi, vol_ratio, k_mesh_in);
            pos[i][d] = save - kH;
            const double em =
                internal::mbd_rsscs_energy(Z, pos, cell_bohr, periodic, beta, a_fermi, vol_ratio, k_mesh_in);
            pos[i][d] = save;
            res.forces[i][d] = -(ep - em) / (2.0 * kH);
        }
    }
    return res;
}

} // namespace ATV::cpu::gpw
