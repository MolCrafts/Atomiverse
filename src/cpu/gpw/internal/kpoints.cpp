/// @file src/cpu/gpw/internal/kpoints.cpp
/// @brief Monkhorst-Pack k-point machinery for the GPW RKS SCF (see header).

#include "atomiverse/cpu/gpw/internal/kpoints.h"

#include "atomiverse/cpu/gpw/internal/product_collint.h"
#include <algorithm>
#include <cmath>
#include <complex>
#include <exception>
#include <limits>
#include <stdexcept>
#include <string>

#include <xtensor/containers/xtensor.hpp>
#include <xtensor/generators/xbuilder.hpp>

#include "atomiverse/cpu/device/chunked_range.h"
#include "atomiverse/cpu/gpw/internal/gpw_geometry.h"
#include "atomiverse/cpu/gpw/internal/gth_integrals.h" // Prim, gth_projector_overlap
#include "atomiverse/cpu/gpw/internal/one_electron.h" // prim_overlap, prim_kinetic
#include "atomiverse/cpu/linalg/orbital_tangent.h" // c_mul, c_dagger_mul (zgemm)

#include <omp.h>

namespace ATV {
namespace cpu {
namespace gpw {
namespace internal {

namespace {

using Cplx = std::complex<double>;

// A complex AO tile and its real counterpart occupy 24 KiB together.
// Keep the complex tile hot while streaming the image cells in order.
constexpr std::size_t kBlochTile = 1024;

constexpr double kTwoPi = 6.283185307179586476925286766559;

// Per-axis Bloch phase table e^{2 pi i kappa_d t} for t in [-m, m], indexed
// t + m. One table per (k, axis); the image phase is the 3-axis product.
struct PhaseTables {
    std::vector<std::vector<Cplx>> ax[3]; // ax[d][ik][t + m[d]]

    PhaseTables(const std::vector<KPoint>& kpts, const int m[3]) {
        for (int d = 0; d < 3; ++d) {
            ax[d].resize(kpts.size());
            for (std::size_t ik = 0; ik < kpts.size(); ++ik) {
                std::vector<Cplx>& tab = ax[d][ik];
                tab.resize(static_cast<std::size_t>(2 * m[d] + 1));
                for (int t = -m[d]; t <= m[d]; ++t) {
                    const double arg = kTwoPi * kpts[ik].frac[d] * t;
                    tab[static_cast<std::size_t>(t + m[d])] =
                        Cplx(std::cos(arg), std::sin(arg));
                }
            }
        }
    }
};

// Re Tr(A B) for row-major complex matrices (no conjugation — the physical
// traces Tr(P T) pair a Hermitian density with a Hermitian operator).
// (defined in the outer anonymous namespace for reuse by the SCF loop through
// the header consumers; kept local here — the solver computes its own.)

} // namespace

std::vector<KPoint> monkhorst_pack(const int mesh[3], bool time_reversal,
                                   bool gamma_centered) {
    for (int d = 0; d < 3; ++d)
        if (mesh[d] < 1)
            throw std::invalid_argument(
                "monkhorst_pack: mesh subdivision must be >= 1 (axis "
                + std::to_string(d) + " got " + std::to_string(mesh[d]) + ")");

    std::vector<KPoint> full;
    const double w0 = 1.0 / (static_cast<double>(mesh[0]) * mesh[1] * mesh[2]);
    for (int r0 = 1; r0 <= mesh[0]; ++r0)
        for (int r1 = 1; r1 <= mesh[1]; ++r1)
            for (int r2 = 1; r2 <= mesh[2]; ++r2) {
                KPoint kp;
                const int r[3] = {r0, r1, r2};
                for (int d = 0; d < 3; ++d) {
                    // Centering adds half a mesh spacing on even axes.
                    const int shift =
                        gamma_centered && mesh[d] % 2 == 0 ? 1 : 0;
                    double f = (2.0 * r[d] - mesh[d] - 1.0 + shift)
                               / (2.0 * static_cast<double>(mesh[d]));
                    // Canonicalize to (-1/2, 1/2].
                    f -= std::floor(f + 0.5);
                    if (f <= -0.5)
                        f += 1.0;
                    kp.frac[d] = f;
                }
                kp.weight = w0;
                full.push_back(kp);
            }

    if (!time_reversal)
        return full;

    // Fold kappa and -kappa (mod 1): keep the first of each pair, double its
    // weight. Self-paired points (kappa == -kappa mod 1: components 0 or 1/2)
    // keep weight w0.
    std::vector<KPoint> folded;
    std::vector<bool> used(full.size(), false);
    const double tol = 1e-12;
    auto same = [&](const double a[3], const double b[3]) {
        for (int d = 0; d < 3; ++d) {
            double diff = a[d] - b[d];
            diff -= std::nearbyint(diff); // mod 1
            if (std::abs(diff) > tol)
                return false;
        }
        return true;
    };
    for (std::size_t i = 0; i < full.size(); ++i) {
        if (used[i])
            continue;
        used[i] = true;
        KPoint kp = full[i];
        double neg[3] = {-kp.frac[0], -kp.frac[1], -kp.frac[2]};
        for (std::size_t j = i + 1; j < full.size(); ++j) {
            if (used[j])
                continue;
            if (same(full[j].frac, neg)) {
                used[j] = true;
                kp.weight += full[j].weight;
                break; // MP meshes have no duplicate points
            }
        }
        folded.push_back(kp);
    }
    return folded;
}

/// Energy-weighted density \(W = \mathrm{occ}\sum_o \varepsilon_o c_o c_o^\dagger\).
CplxMatrix energy_weighted_from_occ(const std::vector<Cplx>& C_occ,
                                    const std::vector<double>& eps, int nb,
                                    int n_occ, double occ) {
    if (C_occ.size() != static_cast<std::size_t>(nb) * n_occ
        || eps.size() < static_cast<std::size_t>(n_occ))
        throw std::invalid_argument("GPW Bloch occupied orbitals and energies "
                                    "do not match the AO basis");
    CplxMatrix W = xt::zeros<Cplx>({nb, nb});
    if (n_occ <= 0)
        return W;
    for (int o = 0; o < n_occ; ++o) {
        const double w = occ * eps[static_cast<std::size_t>(o)];
        for (int i = 0; i < nb; ++i) {
            const Cplx ci = w
                            * C_occ[static_cast<std::size_t>(i) * n_occ
                                    + static_cast<std::size_t>(o)];
            for (int j = 0; j < nb; ++j)
                W(i, j) += ci
                           * std::conj(C_occ[static_cast<std::size_t>(j) * n_occ
                                             + static_cast<std::size_t>(o)]);
        }
    }
    return W;
}

double filling_tolerance(ATV::electronic::Smearing kind, double electrons,
                         double residual_ha) {
    if (kind != ATV::electronic::Smearing::fermi_dirac || residual_ha >= 1e-10)
        return 1e-10;
    // At the Hartree scale charge fluctuations should be smaller than
    // the requested commutator residual. Allow roundoff in the weighted sum.
    return std::min(
        1e-10, std::max(16 * std::numeric_limits<double>::epsilon() * electrons,
                        0.1 * residual_ha));
}

std::pair<std::vector<std::vector<double>>, std::vector<std::vector<double>>>
fill_metallic(std::span<const std::vector<double>> alpha,
              std::span<const std::vector<double>> beta,
              std::span<const double> weights, double electrons, double sigma,
              ATV::electronic::Smearing kind, int order, double& mu,
              double& count, double& entropy, double count_tol) {
    if (alpha.size() != weights.size()
        || (!beta.empty() && beta.size() != weights.size()))
        throw std::invalid_argument(
            "GPW: one spectrum per sampled k and spin required");
    const double degeneracy = beta.empty() ? 2.0 : 1.0;
    std::vector<AccReal> levels, band_weights;
    for (std::size_t k = 0; k < weights.size(); ++k) {
        auto append = [&](const auto& spectrum) {
            levels.insert(levels.end(), spectrum.begin(), spectrum.end());
            band_weights.insert(band_weights.end(), spectrum.size(),
                                weights[k]);
        };
        append(alpha[k]);
        if (!beta.empty())
            append(beta[k]);
    }
    mu = ATV::electronic::find_fermi_level(levels, band_weights, electrons,
                                           sigma, kind, order, degeneracy,
                                           count_tol);
    count = entropy = 0;
    std::vector<std::vector<double>> a(alpha.size()), b(beta.size());
    for (std::size_t k = 0; k < weights.size(); ++k) {
        // Preserve per-block summation for the SCF energy and reuse the
        // occupations already evaluated for the charge reduction.
        auto fill = [&](const auto& spectrum) {
            band_weights.assign(spectrum.size(), weights[k]);
            auto block = ATV::electronic::fill_occupations(
                spectrum, band_weights, mu, sigma, kind, order, degeneracy);
            count += block.n_occ;
            entropy += block.entropy;
            return std::move(block.occ);
        };
        a[k] = fill(alpha[k]);
        if (!beta.empty())
            b[k] = fill(beta[k]);
    }
    return {std::move(a), std::move(b)};
}

/// Energy-weighted density from full Bloch MOs + fractional occupations
/// \(W=\sum_b f_b\varepsilon_b c_b c_b^\dagger\).
CplxMatrix energy_weighted_from_frac(const CplxMatrix& C,
                                     const std::vector<double>& eps,
                                     const std::vector<double>& f) {
    const int nb = static_cast<int>(C.shape(0));
    const int m = static_cast<int>(C.shape(1));
    const int nfill = std::min(
        m, std::min(static_cast<int>(eps.size()), static_cast<int>(f.size())));
    CplxMatrix W = xt::zeros<Cplx>({nb, nb});
    for (int o = 0; o < nfill; ++o) {
        const double fo = f[static_cast<std::size_t>(o)];
        if (!(std::abs(fo) > 1e-14))
            continue;
        const double w = fo * eps[static_cast<std::size_t>(o)];
        for (int i = 0; i < nb; ++i) {
            const Cplx ci = w * C(i, o);
            for (int j = 0; j < nb; ++j)
                W(i, j) += ci * std::conj(C(j, o));
        }
    }
    return W;
}

namespace {
struct WeightSum {
    double scale;
    long double scaled_sum;
};

WeightSum checked_k_sampling(const int mesh[3],
                             std::span<const std::array<double, 3>> points,
                             std::span<const double> weights,
                             bool gamma_centered) {
    if (gamma_centered && !points.empty())
        throw std::invalid_argument(
            "GPW k_gamma_centered requires a generated k_mesh");
    for (int d = 0; d < 3; ++d)
        if (mesh[d] < 1)
            throw std::invalid_argument(
                "GPW: k_mesh subdivisions must be >= 1");
    if (points.size() != weights.size())
        throw std::invalid_argument(
            "GPW: k_points and k_point_weights must have the same length");
    if (points.empty())
        return {1, 1};
    double scale = 0;
    for (std::size_t i = 0; i < points.size(); ++i) {
        for (double coordinate : points[i])
            if (!std::isfinite(coordinate))
                throw std::invalid_argument("GPW: k_points must be finite");
        if (!std::isfinite(weights[i]))
            throw std::invalid_argument(
                "GPW: explicit k-point weights must be finite");
        scale = std::max(scale, std::abs(weights[i]));
    }
    long double total = 0;
    if (scale > 0)
        for (double weight : weights)
            total += static_cast<long double>(weight) / scale;
    if (total == 0)
        throw std::invalid_argument(
            "GPW: explicit k-point weights have zero total");
    return {scale, total};
}
} // namespace

void validate_k_sampling(const int mesh[3],
                         std::span<const std::array<double, 3>> points,
                         std::span<const double> weights, bool gamma_centered) {
    checked_k_sampling(mesh, points, weights, gamma_centered);
}

std::vector<KPoint>
sample_kpoints(const int mesh[3], bool time_reversal,
               std::span<const std::array<double, 3>> points,
               std::span<const double> weights, bool gamma_centered) {
    const auto [scale, total] =
        checked_k_sampling(mesh, points, weights, gamma_centered);
    if (points.empty())
        return monkhorst_pack(mesh, time_reversal, gamma_centered);
    std::vector<KPoint> sampled;
    sampled.reserve(points.size());
    for (std::size_t i = 0; i < points.size(); ++i) {
        const double weight = static_cast<double>(
            (static_cast<long double>(weights[i]) / scale) / total);
        if (!std::isfinite(weight))
            throw std::invalid_argument("GPW: normalized k-point weight "
                                        "exceeds double precision range");
        sampled.push_back({{points[i][0], points[i][1], points[i][2]}, weight});
    }
    return sampled;
}

std::vector<std::vector<std::complex<double>>>
build_fourier_overlap_links(const std::vector<GridBasisFunction>& basis,
                            const std::vector<double>& radii, const double L[3],
                            const int m[3], double screen,
                            std::span<const FourierOverlapLink> links) {
    const int nb = static_cast<int>(basis.size());
    if (radii.size() != basis.size())
        throw std::invalid_argument(
            "Fourier overlap: basis/radius shape mismatch");
    if (!(screen >= 0.0) || !std::isfinite(screen))
        throw std::invalid_argument(
            "Fourier overlap: screen must be finite and nonnegative");
    for (int d = 0; d < 3; ++d)
        if (!(L[d] > 0.0) || !std::isfinite(L[d]) || m[d] < 0)
            throw std::invalid_argument(
                "Fourier overlap: invalid periodic cell/image extent");
    for (const double radius : radii)
        if (!(radius >= 0.0) || !std::isfinite(radius))
            throw std::invalid_argument(
                "Fourier overlap: radius must be finite and nonnegative");

    std::vector<std::vector<std::size_t>> groups;
    for (std::size_t link = 0; link < links.size(); ++link) {
        for (int d = 0; d < 3; ++d)
            if (!std::isfinite(links[link].ket_frac[d])
                || !std::isfinite(links[link].q_bohr[d]))
                throw std::invalid_argument(
                    "Fourier overlap: link vectors must be finite");
        std::size_t group = 0;
        for (; group < groups.size(); ++group)
            if (links[link].q_bohr == links[groups[group][0]].q_bohr)
                break;
        if (group == groups.size())
            groups.emplace_back();
        groups[group].push_back(link);
    }

    // Full dot-product phases match the individual-link convention. These
    // depend only on the integer image and ket k, not on the Gaussian pair.
    const std::size_t n_images = static_cast<std::size_t>(2 * m[0] + 1)
                                 * static_cast<std::size_t>(2 * m[1] + 1)
                                 * static_cast<std::size_t>(2 * m[2] + 1);
    std::vector<std::vector<Cplx>> phases(links.size(),
                                          std::vector<Cplx>(n_images));
    std::size_t image = 0;
    for (int tx = -m[0]; tx <= m[0]; ++tx)
        for (int ty = -m[1]; ty <= m[1]; ++ty)
            for (int tz = -m[2]; tz <= m[2]; ++tz, ++image)
                for (std::size_t link = 0; link < links.size(); ++link) {
                    const auto& k = links[link].ket_frac;
                    const double arg =
                        kTwoPi * (k[0] * tx + k[1] * ty + k[2] * tz);
                    phases[link][image] = {std::cos(arg), std::sin(arg)};
                }
    std::vector<std::vector<Cplx>> operators(
        links.size(), std::vector<Cplx>(static_cast<std::size_t>(nb) * nb));
    const int n_groups = static_cast<int>(groups.size());
    std::vector<std::exception_ptr> row_errors(
        static_cast<std::size_t>(n_groups) * nb);
#pragma omp parallel for collapse(2) schedule(dynamic, 1)
    for (int group = 0; group < n_groups; ++group)
        for (int i = 0; i < nb; ++i) {
            try {
                const auto& a = basis[static_cast<std::size_t>(i)];
                if (a.empty())
                    continue;
                const auto& group_links =
                    groups[static_cast<std::size_t>(group)];
                const auto& q_bohr = links[group_links[0]].q_bohr;
                for (int j = 0; j < nb; ++j) {
                    const auto& b = basis[static_cast<std::size_t>(j)];
                    if (b.empty() || pair_overlap_bound(a, b, L, true) < screen)
                        continue;
                    const double reach = radii[static_cast<std::size_t>(i)]
                                         + radii[static_cast<std::size_t>(j)];
                    const double reach2 = reach * reach;
                    const double* ac = a[0].center;
                    const double* bc = b[0].center;
                    const std::size_t element =
                        static_cast<std::size_t>(i) * nb + j;
                    std::size_t image = 0;
                    for (int tx = -m[0]; tx <= m[0]; ++tx)
                        for (int ty = -m[1]; ty <= m[1]; ++ty)
                            for (int tz = -m[2]; tz <= m[2]; ++tz, ++image) {
                                const double T[3] = {tx * L[0], ty * L[1],
                                                     tz * L[2]};
                                const double dx = ac[0] - bc[0] - T[0];
                                const double dy = ac[1] - bc[1] - T[1];
                                const double dz = ac[2] - bc[2] - T[2];
                                if (dx * dx + dy * dy + dz * dz > reach2)
                                    continue;
                                Cplx local{0.0, 0.0};
                                for (const auto& pa : a)
                                    for (const auto& pb : b) {
                                        GridPrimitive shifted = pb;
                                        shifted.center[0] += T[0];
                                        shifted.center[1] += T[1];
                                        shifted.center[2] += T[2];
                                        local += prim_overlap_fourier(
                                            pa, shifted, q_bohr.data());
                                    }
                                for (const std::size_t link : group_links)
                                    operators[link][element] +=
                                        phases[link][image] * local;
                            }
                }
            } catch (...) {
                row_errors[static_cast<std::size_t>(group) * nb + i] =
                    std::current_exception();
            }
        }
    for (const auto& error : row_errors)
        if (error)
            std::rethrow_exception(error);
    return operators;
}

std::vector<std::vector<Cplx>>
build_bloch_cell_phases(std::span<const KPoint> kpoints,
                        std::span<const std::array<int, 3>> cells) {
    std::vector<std::vector<Cplx>> phases(kpoints.size(),
                                          std::vector<Cplx>(cells.size()));
    for (std::size_t k = 0; k < kpoints.size(); ++k) {
        const auto& point = kpoints[k];
        for (std::size_t c = 0; c < cells.size(); ++c) {
            const auto& t = cells[c];
            const double angle = -kTwoPi
                                 * (point.frac[0] * t[0] + point.frac[1] * t[1]
                                    + point.frac[2] * t[2]);
            phases[k][c] = Cplx(std::cos(angle), std::sin(angle));
        }
    }
    return phases;
}

std::vector<std::vector<double>>
build_bloch_density_stack(const GpwGeometry& geometry,
                          std::span<const CplxMatrix> density,
                          std::size_t first_k, std::size_t stride) {
    const auto& kpoints = geometry.kpoints;
    const auto& phases = geometry.bloch_cell_phases;
    if (stride == 0 || density.size() != kpoints.size()
        || phases.size() != kpoints.size())
        throw std::invalid_argument(
            "GPW Bloch density stack requires the assembled k points");
    const auto nb = static_cast<std::size_t>(geometry.ao.nb());
    std::vector<std::vector<double>> D(geometry.products.cells.size(),
                                       std::vector<double>(nb * nb, 0.0));
    for (std::size_t k = first_k; k < kpoints.size(); k += stride)
        accumulate_bloch_density_stack(density[k], kpoints[k].weight, phases[k],
                                       D);
    return D;
}

CplxMatrix
phase_bloch_potential(int nb, const std::vector<std::vector<double>>& potential,
                      std::span<const std::complex<double>> phases) {
    CplxMatrix V = xt::zeros<Cplx>({nb, nb});
#pragma omp parallel for schedule(static) if (V.size() > kBlochTile            \
                                                  && !omp_in_parallel())
    for (std::size_t begin = 0; begin < V.size(); begin += kBlochTile) {
        const auto end = std::min(begin + kBlochTile, V.size());
        for (std::size_t c = 0; c < phases.size(); ++c) {
            const auto phase = std::conj(phases[c]);
            const auto& Vc = potential[c];
            for (std::size_t e = begin; e < end; ++e)
                V.data()[e] += phase * Vc[e];
        }
    }
    return V;
}

void accumulate_bloch_density_stack(
    const CplxMatrix& P, double weight,
    std::span<const std::complex<double>> phases,
    std::vector<std::vector<double>>& density_stack) {
    if (P.shape()[0] != P.shape()[1] || phases.size() != density_stack.size())
        throw std::invalid_argument("Bloch density stack: incompatible shapes");
    for (const auto& cell : density_stack)
        if (cell.size() != P.size())
            throw std::invalid_argument(
                "Bloch density stack: incompatible cell matrix size");
    const auto* values = P.data();
#pragma omp parallel for schedule(static) if (P.size() > kBlochTile            \
                                                  && !omp_in_parallel())
    for (std::size_t begin = 0; begin < P.size(); begin += kBlochTile) {
        const auto end = std::min(begin + kBlochTile, P.size());
        for (std::size_t c = 0; c < density_stack.size(); ++c) {
            const auto phase = phases[c];
            for (std::size_t e = begin; e < end; ++e)
                density_stack[c][e] += weight
                                       * (values[e].real() * phase.real()
                                          - values[e].imag() * phase.imag());
        }
    }
}

OrbitalSupport::OrbitalSupport(const std::vector<GridBasisFunction>& basis,
                               double eps_default) {
    if (eps_default == 0)
        return;
    // CP2K qs_interactions.F init_interaction_radii_orb_basis takes
    // the outermost shell radius per primitive, EPS_PGF_ORB = sqrt(EPS_DEFAULT).
    for (const auto& bf : basis)
        for (const auto& p : bf) {
            auto& r = radii[{p.center[0], p.center[1], p.center[2], p.alpha}];
            r = std::max(r, gaussian_tail_radius(p.coeff, p.alpha,
                                                 p.l[0] + p.l[1] + p.l[2],
                                                 std::sqrt(eps_default)));
        }
}
double OrbitalSupport::radius(const GridPrimitive& p) const {
    return radii.at({p.center[0], p.center[1], p.center[2], p.alpha});
}

void build_overlap_kinetic_k(const std::vector<GridBasisFunction>& basis,
                             const std::vector<double>& radii,
                             const double L[3], const int m[3], double screen,
                             const std::vector<KPoint>& kpts,
                             std::vector<CplxMatrix>& S_k,
                             std::vector<CplxMatrix>& T_k, double eps_default) {
    const OrbitalSupport support(basis, eps_default);
    const int nb = static_cast<int>(basis.size());
    const int nk = static_cast<int>(kpts.size());
    S_k.assign(static_cast<std::size_t>(nk),
               CplxMatrix(xt::zeros<Cplx>({nb, nb})));
    T_k.assign(static_cast<std::size_t>(nk),
               CplxMatrix(xt::zeros<Cplx>({nb, nb})));
    const PhaseTables ph(kpts, m);

    // Flattened image list + pre-multiplied Bloch phases (one Cplx per k·image).
    // Saves two complex multiplies per (image, k) in the pair loop.
    const int nx = 2 * m[0] + 1, ny = 2 * m[1] + 1, nz = 2 * m[2] + 1;
    const int nimg = nx * ny * nz;
    struct Img {
        int tx, ty, tz;
        double T[3];
    };
    std::vector<Img> imgs(static_cast<std::size_t>(nimg));
    std::vector<Cplx> phase_ik(static_cast<std::size_t>(nk)
                               * static_cast<std::size_t>(nimg));
    int ii = 0;
    for (int tx = -m[0]; tx <= m[0]; ++tx)
        for (int ty = -m[1]; ty <= m[1]; ++ty)
            for (int tz = -m[2]; tz <= m[2]; ++tz, ++ii) {
                imgs[static_cast<std::size_t>(ii)].tx = tx;
                imgs[static_cast<std::size_t>(ii)].ty = ty;
                imgs[static_cast<std::size_t>(ii)].tz = tz;
                imgs[static_cast<std::size_t>(ii)].T[0] = tx * L[0];
                imgs[static_cast<std::size_t>(ii)].T[1] = ty * L[1];
                imgs[static_cast<std::size_t>(ii)].T[2] = tz * L[2];
                for (int ik = 0; ik < nk; ++ik) {
                    phase_ik[static_cast<std::size_t>(ik)
                                 * static_cast<std::size_t>(nimg)
                             + static_cast<std::size_t>(ii)] =
                        ph.ax[0][static_cast<std::size_t>(ik)]
                             [static_cast<std::size_t>(tx + m[0])]
                        * ph.ax[1][static_cast<std::size_t>(ik)]
                               [static_cast<std::size_t>(ty + m[1])]
                        * ph.ax[2][static_cast<std::size_t>(ik)]
                               [static_cast<std::size_t>(tz + m[2])];
                }
            }

    // Upper-triangle pair list for load-balanced OMP (row-parallel left the
    // last rows starved; dynamic pair chunks match CP2K pair tasks better).
    const long npairs = static_cast<long>(nb) * (static_cast<long>(nb) + 1) / 2;
#pragma omp parallel for schedule(dynamic, 8)
    for (long p = 0; p < npairs; ++p) {
        // Decode upper-tri (i,j): p = i*nb - i*(i-1)/2 + (j-i) with j>=i.
        // Solve i from p via quadratic; small-nb linear scan is fine too.
        int i = 0;
        long rem = p;
        long row = nb;
        while (rem >= row) {
            rem -= row;
            --row;
            ++i;
        }
        const int j = i + static_cast<int>(rem);
        const GridBasisFunction& a = basis[static_cast<std::size_t>(i)];
        const GridBasisFunction& b = basis[static_cast<std::size_t>(j)];
        if (a.empty() || b.empty())
            continue;
        if (pair_overlap_bound(a, b, L, true) < screen)
            continue;
        const double reach = radii[static_cast<std::size_t>(i)]
                             + radii[static_cast<std::size_t>(j)];
        const double reach2 = reach * reach;
        const double* ac = a[0].center;
        const double* bc = b[0].center;
        // Pack live images first (branch-free ST + phase over a short list).
        // For diamond Si + MOLOPT most of nimg is dead — packing cuts mispredicts.
        thread_local std::vector<int> live;
        live.clear();
        live.reserve(32);
        for (int im = 0; im < nimg; ++im) {
            const Img& img = imgs[static_cast<std::size_t>(im)];
            const double dx = ac[0] - bc[0] - img.T[0];
            const double dy = ac[1] - bc[1] - img.T[1];
            const double dz = ac[2] - bc[2] - img.T[2];
            if (dx * dx + dy * dy + dz * dz <= reach2)
                live.push_back(im);
        }
        std::vector<Cplx> s_acc(static_cast<std::size_t>(nk), Cplx(0, 0));
        std::vector<Cplx> t_acc(static_cast<std::size_t>(nk), Cplx(0, 0));
        for (int im : live) {
            const Img& img = imgs[static_cast<std::size_t>(im)];
            double s_im = 0.0, t_im = 0.0;
            if (support.radii.empty())
                contracted_ST_shift(a, b, img.T, s_im, t_im);
            else {
                double r2 = 0;
                for (int d = 0; d < 3; ++d) {
                    double delta = ac[d] - bc[d] - img.T[d];
                    r2 += delta * delta;
                }
                for (size_t u = 0; u < a.size(); ++u)
                    for (size_t v = 0; v < b.size(); ++v) {
                        double cutoff =
                            support.radius(a[u]) + support.radius(b[v]);
                        if (r2 > cutoff * cutoff)
                            continue;
                        auto q = b[v];
                        for (int d = 0; d < 3; ++d)
                            q.center[d] += img.T[d];
                        double sv, tv;
                        prim_ST(a[u], q, sv, tv);
                        s_im += sv;
                        t_im += tv;
                    }
            }
            for (int ik = 0; ik < nk; ++ik) {
                const Cplx phase = phase_ik[static_cast<std::size_t>(ik)
                                                * static_cast<std::size_t>(nimg)
                                            + static_cast<std::size_t>(im)];
                s_acc[static_cast<std::size_t>(ik)] += phase * s_im;
                t_acc[static_cast<std::size_t>(ik)] += phase * t_im;
            }
        }
        for (int ik = 0; ik < nk; ++ik) {
            S_k[static_cast<std::size_t>(ik)](i, j) =
                s_acc[static_cast<std::size_t>(ik)];
            T_k[static_cast<std::size_t>(ik)](i, j) =
                t_acc[static_cast<std::size_t>(ik)];
            if (j != i) {
                S_k[static_cast<std::size_t>(ik)](j, i) =
                    std::conj(s_acc[static_cast<std::size_t>(ik)]);
                T_k[static_cast<std::size_t>(ik)](j, i) =
                    std::conj(t_acc[static_cast<std::size_t>(ik)]);
            }
        }
    }
}

namespace {

struct BlochProjectors {
    int slots;
    std::vector<int> offsets;
    std::vector<std::vector<Cplx>> overlaps;
    std::vector<char> active;
};

BlochProjectors bloch_projectors(
    const std::vector<GridBasisFunction>& basis,
    const std::vector<double>& radii, const GpwAtom& at, const double L[3],
    const int mimg[3], double proj_eps, int nk, const PhaseTables& ph,
    const OrbitalSupport& support,
    const std::vector<std::array<GridBasisFunction, 3>>* derivatives = nullptr,
    int axis = 0) {
    const int nb = static_cast<int>(basis.size());
    double rmax_ch = 0.0;
    for (const auto& ch : at.nonlocal)
        rmax_ch = std::max(rmax_ch, ch.r);
    const double proj_reach = rmax_ch * proj_eps;
    // Flat slot layout over (channel, m, iproj).
    int nslot = 0;
    std::vector<int> choff(at.nonlocal.size());
    for (std::size_t c = 0; c < at.nonlocal.size(); ++c) {
        choff[c] = nslot;
        nslot += (2 * at.nonlocal[c].l + 1) * at.nonlocal[c].nproj;
    }
    const double* A = at.pos;
    // O_mu^k[slot] = <chi_mu^k | p_A> = sum_T e^{-i k T} <phi_mu(.-T)|p_A>.
    // per-k, per-basis slot vectors (complex); (nb x nslot) per k.
    std::vector<std::vector<Cplx>> O(
        static_cast<std::size_t>(nk),
        std::vector<Cplx>(static_cast<std::size_t>(nb) * nslot, Cplx(0, 0)));
    std::vector<char> any(static_cast<std::size_t>(nb), 0);

#pragma omp parallel for schedule(dynamic, 4)
    for (int mu = 0; mu < nb; ++mu) {
        const auto index = static_cast<std::size_t>(mu);
        const auto& bf = basis[index];
        if (bf.empty())
            continue;
        const auto& primitives = derivatives ? (*derivatives)[index][axis] : bf;
        const double reach = radii[static_cast<std::size_t>(mu)] + proj_reach;
        const double reach2 = reach * reach;
        std::vector<double> o_im(static_cast<std::size_t>(nslot));
        bool got = false;
        for (int tx = -mimg[0]; tx <= mimg[0]; ++tx)
            for (int ty = -mimg[1]; ty <= mimg[1]; ++ty)
                for (int tz = -mimg[2]; tz <= mimg[2]; ++tz) {
                    const double T[3] = {tx * L[0], ty * L[1], tz * L[2]};
                    const double dx = bf[0].center[0] + T[0] - A[0];
                    const double dy = bf[0].center[1] + T[1] - A[1];
                    const double dz = bf[0].center[2] + T[2] - A[2];
                    if (dx * dx + dy * dy + dz * dz > reach2)
                        continue;
                    std::fill(o_im.begin(), o_im.end(), 0.0);
                    bool nz = false;
                    for (const auto& p : primitives) {
                        if (p.coeff == 0.0)
                            continue;
                        if (!support.radii.empty()) {
                            double reach_p = support.radius(p) + proj_reach;
                            if (dx * dx + dy * dy + dz * dz > reach_p * reach_p)
                                continue;
                        }
                        Prim g;
                        g.alpha = p.alpha;
                        g.center[0] = p.center[0] + T[0];
                        g.center[1] = p.center[1] + T[1];
                        g.center[2] = p.center[2] + T[2];
                        g.l[0] = p.l[0];
                        g.l[1] = p.l[1];
                        g.l[2] = p.l[2];
                        for (std::size_t c = 0; c < at.nonlocal.size(); ++c) {
                            const auto& ch = at.nonlocal[c];
                            const int nm = 2 * ch.l + 1;
                            for (int mm = 0; mm < nm; ++mm)
                                for (int ip = 0; ip < ch.nproj; ++ip) {
                                    const double v =
                                        p.coeff
                                        * gth_projector_overlap(
                                            g, A, ch.l, ip + 1, ch.r, mm);
                                    if (v != 0.0) {
                                        o_im[static_cast<std::size_t>(
                                            choff[c] + mm * ch.nproj + ip)] +=
                                            v;
                                        nz = true;
                                    }
                                }
                        }
                    }
                    if (!nz)
                        continue;
                    got = true;
                    for (int ik = 0; ik < nk; ++ik) {
                        // Slot gather with the PLAIN phase e^{+2πi κ·t}:
                        // summing the projector images T″ collapses the
                        // double Bloch sum to V_nl^k(μν) = Σ_A O_μ h
                        // conj(O_ν) with O_μ = Σ_u e^{−iku}⟨φ_μ(·−u)|p⟩;
                        // storing O′ = conj(O) here lets the assembly
                        // below keep the ⟨bra|·|ket⟩ shape
                        // conj(O′_μ)·h·O′_ν ≡ O_μ·h·conj(O_ν). Putting
                        // the conjugate on the gather instead (the naive
                        // ⟨χ_μ|p_A⟩ reading) evaluates V_nl at −k — it
                        // stays Hermitian and Γ/zone-boundary exact, but
                        // broke the supercell folding identity by 2 Ha at
                        // κ = ±1/4 (caught by acceptance gate A2).
                        const Cplx phase =
                            ph.ax[0][static_cast<std::size_t>(ik)]
                                 [static_cast<std::size_t>(tx + mimg[0])]
                            * ph.ax[1][static_cast<std::size_t>(ik)]
                                   [static_cast<std::size_t>(ty + mimg[1])]
                            * ph.ax[2][static_cast<std::size_t>(ik)]
                                   [static_cast<std::size_t>(tz + mimg[2])];
                        Cplx* dst = O[static_cast<std::size_t>(ik)].data()
                                    + static_cast<std::size_t>(mu) * nslot;
                        for (int t = 0; t < nslot; ++t)
                            dst[t] += phase * o_im[static_cast<std::size_t>(t)];
                    }
                }
        if (got)
            any[static_cast<std::size_t>(mu)] = 1;
    }

    return {nslot, std::move(choff), std::move(O), std::move(any)};
}

std::vector<Cplx> couple_projectors(const GpwAtom& at,
                                    const BlochProjectors& projectors, int ik) {
    const auto& Ok = projectors.overlaps[static_cast<std::size_t>(ik)];
    const auto& choff = projectors.offsets;
    const auto& any = projectors.active;
    const int nslot = projectors.slots;
    const int nb = static_cast<int>(any.size());
    std::vector<Cplx> hO(Ok.size(), Cplx(0, 0));
    for (int mu = 0; mu < nb; ++mu) {
        if (!any[static_cast<std::size_t>(mu)])
            continue;
        const Cplx* src = Ok.data() + static_cast<std::size_t>(mu) * nslot;
        Cplx* dst = hO.data() + static_cast<std::size_t>(mu) * nslot;
        for (std::size_t c = 0; c < at.nonlocal.size(); ++c) {
            const auto& ch = at.nonlocal[c];
            const int nm = 2 * ch.l + 1;
            for (int mm = 0; mm < nm; ++mm) {
                const int base = choff[c] + mm * ch.nproj;
                for (int p1 = 0; p1 < ch.nproj; ++p1) {
                    Cplx s(0, 0);
                    for (int p2 = 0; p2 < ch.nproj; ++p2)
                        s += ch.hij(p1, p2)
                             * src[static_cast<std::size_t>(base + p2)];
                    dst[static_cast<std::size_t>(base + p1)] = s;
                }
            }
        }
    }
    return hO;
}

} // namespace

namespace {
struct LocalImages {
    // Fix the operator in the home cell. Both AOs may have several
    // images overlapping it, including in a small primitive cell.
    struct Image {
        Prim gaussian;
        double coeff;
        std::array<int, 3> cell;
    };
    std::vector<std::vector<Image>> images;
    LocalImages(const GpwAtom& atom,
                const std::vector<GridBasisFunction>& basis,
                const OrbitalSupport& support, const double L[3], double eps,
                const std::vector<std::array<GridBasisFunction, 3>>*
                    derivatives = nullptr,
                int axis = 0)
        : images(basis.size()) {
        const double tail = std::sqrt(-2 * std::log(eps)) * atom.rloc;
#pragma omp parallel for schedule(dynamic)
        for (size_t i = 0; i < images.size(); ++i) {
            for (const auto& p :
                 (derivatives ? (*derivatives)[i][axis] : basis[i])) {
                const double radius = support.radius(p) + tail;
                int lo[3], hi[3];
                for (int d = 0; d < 3; ++d) {
                    const double offset = atom.pos[d] - p.center[d];
                    lo[d] = std::ceil((offset - radius) / L[d]);
                    hi[d] = std::floor((offset + radius) / L[d]);
                }
                for (int x = lo[0]; x <= hi[0]; ++x)
                    for (int y = lo[1]; y <= hi[1]; ++y)
                        for (int z = lo[2]; z <= hi[2]; ++z) {
                            Image im{{p.alpha, {}, {p.l[0], p.l[1], p.l[2]}},
                                     p.coeff,
                                     {x, y, z}};
                            double r2 = 0;
                            for (int d = 0; d < 3; ++d) {
                                im.gaussian.center[d] =
                                    p.center[d] + im.cell[d] * L[d];
                                double delta =
                                    im.gaussian.center[d] - atom.pos[d];
                                r2 += delta * delta;
                            }
                            if (r2 <= radius * radius)
                                images[i].push_back(im);
                        }
            }
        }
    }
    static void integrate(const GpwAtom& atom, const std::vector<Image>& bra,
                          const std::vector<Image>& ket,
                          const std::vector<KPoint>& kpts,
                          std::vector<Cplx>& values) {
        std::fill(values.begin(), values.end(), Cplx{});
        for (const auto& a : bra)
            for (const auto& b : ket) {
                const double v = a.coeff * b.coeff
                                 * gth_local_sr(a.gaussian, b.gaussian,
                                                atom.pos, atom.rloc, atom.cloc);
                for (std::size_t k = 0; k < kpts.size(); ++k) {
                    double phase = 0;
                    for (int d = 0; d < 3; ++d)
                        phase += kpts[k].frac[d] * (b.cell[d] - a.cell[d]);
                    values[k] += v * std::polar(1., kTwoPi * phase);
                }
            }
    }
};
} // namespace

void add_local_k(std::vector<CplxMatrix>& matrices,
                 const std::vector<GridBasisFunction>& basis,
                 const std::vector<GpwAtom>& atoms, const double L[3],
                 const std::vector<KPoint>& kpts, double eps) {
    const OrbitalSupport support(basis, eps);
    for (const auto& atom : atoms) {
        if (atom.cloc.empty())
            continue;
        const LocalImages local(atom, basis, support, L, eps);
#pragma omp parallel for schedule(dynamic)
        for (std::size_t i = 0; i < basis.size(); ++i) {
            if (local.images[i].empty())
                continue;
            std::vector<Cplx> values(kpts.size());
            for (std::size_t j = i; j < basis.size(); ++j) {
                if (local.images[j].empty())
                    continue;
                LocalImages::integrate(atom, local.images[i], local.images[j],
                                       kpts, values);
                for (std::size_t k = 0; k < kpts.size(); ++k) {
                    matrices[k](i, j) += values[k];
                    if (i != j)
                        matrices[k](j, i) += std::conj(values[k]);
                }
            }
        }
    }
}

void add_local_k_forces(
    const GpwGeometry& geometry,
    const std::vector<std::array<GridBasisFunction, 3>>& derivatives,
    std::span<const int> owner, std::span<const CplxMatrix> density, double eps,
    std::vector<std::array<double, 3>>& force) {
    const auto& basis = geometry.ao.basis;
    const auto& kpts = geometry.kpoints;
    const auto* L = geometry.cell.data();
    const OrbitalSupport support(basis, eps);
    for (std::size_t a = 0; a < geometry.atoms.size(); ++a) {
        const auto& atom = geometry.atoms[a];
        if (atom.cloc.empty())
            continue;
        const LocalImages local(atom, basis, support, L, eps);
        for (int axis = 0; axis < 3; ++axis) {
            const LocalImages deriv(atom, basis, support, L, eps, &derivatives,
                                    axis);
            std::vector<double> gradient(basis.size());
#pragma omp parallel for schedule(dynamic)
            for (std::size_t i = 0; i < basis.size(); ++i) {
                if (deriv.images[i].empty()
                    || static_cast<std::size_t>(owner[i]) == a)
                    continue;
                std::vector<Cplx> values(kpts.size());
                for (std::size_t j = 0; j < basis.size(); ++j) {
                    if (local.images[j].empty())
                        continue;
                    LocalImages::integrate(atom, deriv.images[i],
                                           local.images[j], kpts, values);
                    for (std::size_t k = 0; k < kpts.size(); ++k)
                        gradient[i] += 2 * kpts[k].weight
                                       * std::real(std::conj(density[k](i, j))
                                                   * values[k]);
                }
            }
            for (std::size_t i = 0; i < basis.size(); ++i) {
                force[owner[i]][axis] -= gradient[i];
                force[a][axis] += gradient[i];
            }
        }
    }
}

void add_nonlocal_kb_k(std::vector<CplxMatrix>& V_k,
                       const std::vector<GridBasisFunction>& basis,
                       const std::vector<GpwAtom>& atoms,
                       const std::vector<double>& radii, const double L[3],
                       const int mimg[3], double screen,
                       const std::vector<KPoint>& kpts, double eps_default) {
    const OrbitalSupport support(basis, eps_default);
    const int nb = static_cast<int>(basis.size());
    const int nk = static_cast<int>(kpts.size());
    const PhaseTables ph(kpts, mimg);
    const double proj_eps = std::sqrt(2.0 * std::log(1.0 / screen));

    for (const auto& at : atoms) {
        if (at.nonlocal.empty())
            continue;
        const auto projectors = bloch_projectors(basis, radii, at, L, mimg,
                                                 proj_eps, nk, ph, support);
        const int nslot = projectors.slots;
        const auto& any = projectors.active;
        for (int ik = 0; ik < nk; ++ik) {
            const auto& Ok = projectors.overlaps[static_cast<std::size_t>(ik)];
            const auto hO = couple_projectors(at, projectors, ik);
            CplxMatrix& V = V_k[static_cast<std::size_t>(ik)];
#pragma omp parallel for schedule(static)
            for (int mu = 0; mu < nb; ++mu) {
                if (!any[static_cast<std::size_t>(mu)])
                    continue;
                const Cplx* o1 =
                    Ok.data() + static_cast<std::size_t>(mu) * nslot;
                for (int nu = 0; nu < nb; ++nu) {
                    if (!any[static_cast<std::size_t>(nu)])
                        continue;
                    const Cplx* h2 =
                        hO.data() + static_cast<std::size_t>(nu) * nslot;
                    Cplx s(0, 0);
                    for (int t = 0; t < nslot; ++t)
                        s += std::conj(o1[t]) * h2[t];
                    V(mu, nu) += s;
                }
            }
        }
    }
}

template <class Matrix>
void add_nonlocal_kb_k_forces(
    const GpwGeometry& geometry,
    const std::vector<std::array<GridBasisFunction, 3>>& derivatives,
    std::span<const int> owner, std::span<const Matrix> density, double screen,
    std::vector<std::array<double, 3>>& force, double eps_default) {
    const OrbitalSupport support(geometry.ao.basis, eps_default);
    const auto& ao = geometry.ao;
    // Real Γ geometries have no Bloch grid. Their single phase is unity.
    static const std::vector<KPoint> gamma{KPoint{}};
    const auto& kpts = geometry.kpoints.empty() ? gamma : geometry.kpoints;
    if (density.size() != kpts.size())
        throw std::invalid_argument(
            "GPW projector forces require one density per k-point");
    const auto* cell = geometry.cell.data();
    const int nk = static_cast<int>(kpts.size());
    const PhaseTables ph(kpts, ao.mimg);
    const double proj_eps = std::sqrt(2.0 * std::log(1.0 / screen));
    for (std::size_t A = 0; A < geometry.atoms.size(); ++A) {
        const auto& at = geometry.atoms[A];
        if (at.nonlocal.empty())
            continue;
        const auto projectors = bloch_projectors(
            ao.basis, ao.radii, at, cell, ao.mimg, proj_eps, nk, ph, support);
        const auto nslot = static_cast<std::size_t>(projectors.slots);
        std::vector<std::vector<Cplx>> coupled(static_cast<std::size_t>(nk));
        for (int ik = 0; ik < nk; ++ik)
            coupled[static_cast<std::size_t>(ik)] =
                couple_projectors(at, projectors, ik);
        for (int axis = 0; axis < 3; ++axis) {
            // Differentiate exactly the AO images used for the SCF projector.
            const auto deriv =
                bloch_projectors(ao.basis, ao.radii, at, cell, ao.mimg,
                                 proj_eps, nk, ph, support, &derivatives, axis);
            for (int mu = 0; mu < ao.nb(); ++mu) {
                const auto u = static_cast<std::size_t>(mu);
                const auto atom = static_cast<std::size_t>(owner[u]);
                if (atom == A || !deriv.active[u])
                    continue;
                double gradient = 0;
                for (std::size_t k = 0; k < kpts.size(); ++k) {
                    const auto* dO = deriv.overlaps[k].data() + u * nslot;
                    for (int nu = 0; nu < ao.nb(); ++nu) {
                        const auto v = static_cast<std::size_t>(nu);
                        if (!projectors.active[v])
                            continue;
                        const auto* hO = coupled[k].data() + v * nslot;
                        Cplx dV = 0;
                        for (std::size_t slot = 0; slot < nslot; ++slot)
                            dV += std::conj(dO[slot]) * hO[slot];
                        gradient +=
                            2 * kpts[k].weight
                            * std::real(std::conj(density[k](mu, nu)) * dV);
                    }
                }
                // Translating the projector reverses the AO-center derivative.
                force[atom][axis] -= gradient;
                force[A][axis] += gradient;
            }
        }
    }
}

template void add_nonlocal_kb_k_forces(
    const GpwGeometry& geometry,
    const std::vector<std::array<GridBasisFunction, 3>>& derivatives,
    std::span<const int> owner, std::span<const linalg::RealMatrix> density,
    double screen, std::vector<std::array<double, 3>>& force, double);
template void add_nonlocal_kb_k_forces(
    const GpwGeometry& geometry,
    const std::vector<std::array<GridBasisFunction, 3>>& derivatives,
    std::span<const int> owner, std::span<const CplxMatrix> density,
    double screen, std::vector<std::array<double, 3>>& force, double);

KpointBasisGrid
build_kpoint_basis_grid(const UniformGrid& grid,
                        const std::vector<GridBasisFunction>& basis,
                        const std::vector<KPoint>& kpts, double eps) {
    KpointBasisGrid kbg;
    const int nb = static_cast<int>(basis.size());
    const int nk = static_cast<int>(kpts.size());
    const long npts = grid.npts();
    kbg.nb = nb;
    kbg.npts = npts;
    kbg.weight = grid.weight();
    // Diffuse bases in few-Bohr cells touch every point through some image, so
    // every grid point is active (dense per-point storage; no CSR pruning).
    kbg.gidx.resize(static_cast<std::size_t>(npts));
    for (long g = 0; g < npts; ++g)
        kbg.gidx[static_cast<std::size_t>(g)] = g;
    kbg.chi.assign(
        static_cast<std::size_t>(nk),
        std::vector<Cplx>(static_cast<std::size_t>(npts) * nb, Cplx(0, 0)));

    const long n0 = grid.n[0], n1 = grid.n[1], n2 = grid.n[2];
    const double d0 = grid.L[0] / n0, d1 = grid.L[1] / n1, d2 = grid.L[2] / n2;

#pragma omp parallel for schedule(dynamic, 1)
    for (int u = 0; u < nb; ++u) {
        const GridBasisFunction& bf = basis[static_cast<std::size_t>(u)];
        if (bf.empty())
            continue;
        const double rc = basis_function_radius(bf, eps);
        const double c[3] = {bf[0].center[0], bf[0].center[1], bf[0].center[2]};
        const long n[3] = {n0, n1, n2};
        const double dx[3] = {d0, d1, d2};
        long lo[3], hi[3];
        for (int d = 0; d < 3; ++d) {
            const long ih = static_cast<long>(std::ceil(rc / dx[d]));
            const long ic = static_cast<long>(std::floor(c[d] / dx[d]));
            lo[d] = ic - ih;
            hi[d] = ic + ih;
        }
        // Per-axis image index range of the unwrapped window and its phase
        // table: cell index i lies in image t = (i - wrap(i)) / n.
        auto img_of = [](long i, long nn) {
            const long ii = ((i % nn) + nn) % nn;
            return (i - ii) / nn;
        };
        long tlo[3], thi[3];
        for (int d = 0; d < 3; ++d) {
            tlo[d] = img_of(lo[d], n[d]);
            thi[d] = img_of(hi[d], n[d]);
        }
        std::vector<std::vector<std::vector<Cplx>>> ptab(
            static_cast<std::size_t>(nk));
        for (int ik = 0; ik < nk; ++ik) {
            ptab[static_cast<std::size_t>(ik)].resize(3);
            for (int d = 0; d < 3; ++d) {
                auto& tab = ptab[static_cast<std::size_t>(ik)]
                                [static_cast<std::size_t>(d)];
                tab.resize(static_cast<std::size_t>(thi[d] - tlo[d] + 1));
                for (long t = tlo[d]; t <= thi[d]; ++t) {
                    // chi accumulates with e^{-2 pi i kappa . t'} (the window
                    // cell t' holds the image T = -T').
                    const double arg =
                        -kTwoPi * kpts[static_cast<std::size_t>(ik)].frac[d]
                        * static_cast<double>(t);
                    tab[static_cast<std::size_t>(t - tlo[d])] =
                        Cplx(std::cos(arg), std::sin(arg));
                }
            }
        }
        // Each Cartesian primitive separates into three one-dimensional
        // factors. Contract a contiguous z line before screening: neither
        // individual primitives nor already summed images have the AO cutoff.
        long len[3];
        std::vector<double> axis[3];
        for (int d = 0; d < 3; ++d) {
            len[d] = hi[d] - lo[d] + 1;
            axis[d].resize(bf.size() * len[d]);
            for (std::size_t a = 0; a < bf.size(); ++a) {
                const auto& p = bf[a];
                for (long t = 0; t < len[d]; ++t) {
                    const double r =
                        grid.origin[d] + grid.L[d] * (lo[d] + t) / n[d];
                    const double x = r - p.center[d];
                    double f = std::exp(-p.alpha * x * x);
                    for (int q = 0; q < p.l[d]; ++q)
                        f *= x;
                    axis[d][a * len[d] + t] = f;
                }
            }
        }

        // Group images of the same wrapped line, retaining i,j,z image
        // order. Write each strided grid coefficient only once.
        std::vector<double> line(len[2]);
        std::vector<Cplx> sums(kpts.size() * n2);
        for (long x = lo[0]; x <= std::min(hi[0], lo[0] + n0 - 1); ++x) {
            const long ii = x - img_of(x, n0) * n0;
            for (long y = lo[1]; y <= std::min(hi[1], lo[1] + n1 - 1); ++y) {
                const long jj = y - img_of(y, n1) * n1;
                const long base = (ii * n1 + jj) * n2;
                std::fill(sums.begin(), sums.end(), Cplx{});
                for (long i = x; i <= hi[0]; i += n0) {
                    const long ti = (i - ii) / n0 - tlo[0];
                    for (long j = y; j <= hi[1]; j += n1) {
                        const long tj = (j - jj) / n1 - tlo[1];
                        std::fill(line.begin(), line.end(), 0.0);
                        for (std::size_t a = 0; a < bf.size(); ++a) {
                            const double xy =
                                bf[a].coeff * axis[0][a * len[0] + (i - lo[0])]
                                * axis[1][a * len[1] + (j - lo[1])];
                            const double* z = axis[2].data() + a * len[2];
                            for (long t = 0; t < len[2]; ++t)
                                line[t] += xy * z[t];
                        }
                        for (long image = tlo[2]; image <= thi[2]; ++image) {
                            const long start = image * n2;
                            const long first = std::max(0L, lo[2] - start);
                            const long end = std::min(n2, hi[2] - start + 1);
                            for (long z = first; z < end; ++z) {
                                const double val = line[start + z - lo[2]];
                                if (std::fabs(val) <= eps)
                                    continue;
                                for (std::size_t k = 0; k < kpts.size(); ++k) {
                                    const auto& pt = ptab[k];
                                    const Cplx phase = pt[0][ti] * pt[1][tj]
                                                       * pt[2][image - tlo[2]];
                                    sums[k * n2 + z] += phase * val;
                                }
                            }
                        }
                    }
                }
                for (std::size_t k = 0; k < kpts.size(); ++k)
                    for (long z = 0; z < n2; ++z)
                        kbg.chi[k][static_cast<std::size_t>(base + z) * nb
                                   + u] = sums[k * n2 + z];
            }
        }
    }
    return kbg;
}

void collocate_density_k(const KpointBasisGrid& kbg, int ik,
                         const CplxMatrix& P_k, double wk,
                         std::vector<double>& rho) {
    const int nb = kbg.nb;
    const long npts = kbg.npts;
    const std::vector<Cplx>& chi = kbg.chi[static_cast<std::size_t>(ik)];
#pragma omp parallel
    {
        std::vector<Cplx> y(static_cast<std::size_t>(nb));
        std::vector<int> active(static_cast<std::size_t>(nb));
#pragma omp for schedule(static)
        for (long g = 0; g < npts; ++g) {
            const Cplx* v = chi.data() + static_cast<std::size_t>(g) * nb;
            int nactive = 0;
            for (int u = 0; u < nb; ++u)
                if (v[u] != Cplx(0, 0))
                    active[static_cast<std::size_t>(nactive++)] = u;
            // rho_k(g) = sum_uv P_uv v_u conj(v_v). Exactly zero basis
            // values contribute nothing for finite inputs. This temporary
            // view retains ascending AO indices and the original sums; it
            // introduces no screening threshold or persistent representation.
            for (int au = 0; au < nactive; ++au) {
                const int u = active[static_cast<std::size_t>(au)];
                Cplx s(0, 0);
                const Cplx* Pu = &P_k(u, 0);
                for (int aw = 0; aw < nactive; ++aw) {
                    const int w = active[static_cast<std::size_t>(aw)];
                    s += Pu[w] * std::conj(v[w]);
                }
                y[static_cast<std::size_t>(u)] = s;
            }
            double acc = 0.0;
            for (int au = 0; au < nactive; ++au) {
                const int u = active[static_cast<std::size_t>(au)];
                acc += (v[u] * y[static_cast<std::size_t>(u)]).real();
            }
            rho[static_cast<std::size_t>(g)] += wk * acc;
        }
    }
}

CplxMatrix integrate_potential_k(const KpointBasisGrid& kbg, int ik,
                                 const std::vector<double>& V_r) {
    const int nb = kbg.nb;
    const long npts = kbg.npts;
    const double w = kbg.weight;
    const std::vector<Cplx>& chi = kbg.chi[static_cast<std::size_t>(ik)];
    CplxMatrix V = xt::zeros<Cplx>({nb, nb});
    // Reproducible reduction: a FIXED partition of the grid into chunks, one
    // nb² accumulator each, folded in ascending chunk order. The per-thread
    // block merged under `#pragma omp critical` this replaces mixed partials in
    // thread-completion order, so S_k-metric quantities built from V_k differed
    // run to run — which is what made the multi-k GW Newton QP solve
    // intermittently miss its root. See cpu/device/chunked_range.h.
    const std::size_t nn = static_cast<std::size_t>(nb) * nb;
    const device::ChunkedRange range(
        npts, device::block_reduce_chunks(nn * sizeof(Cplx)));
    const long nc = range.chunks();
    std::vector<Cplx> part(static_cast<std::size_t>(nc) * nn, Cplx(0, 0));
#pragma omp parallel for schedule(dynamic, 1)
    for (long c = 0; c < nc; ++c) {
        Cplx* Vloc = &part[static_cast<std::size_t>(c) * nn];
        std::vector<int> active(static_cast<std::size_t>(nb));
        const long glo = range.begin(c), ghi = range.end(c);
        for (long g = glo; g < ghi; ++g) {
            const double vg = w * V_r[static_cast<std::size_t>(g)];
            if (vg == 0.0)
                continue;
            const Cplx* v = chi.data() + static_cast<std::size_t>(g) * nb;
            int nactive = 0;
            for (int u = 0; u < nb; ++u)
                if (v[u] != Cplx(0, 0))
                    active[static_cast<std::size_t>(nactive++)] = u;
            for (int au = 0; au < nactive; ++au) {
                const int u = active[static_cast<std::size_t>(au)];
                const Cplx cu = vg * std::conj(v[u]);
                Cplx* row = Vloc + static_cast<std::size_t>(u) * nb;
                for (int at = 0; at < nactive; ++at) {
                    const int t = active[static_cast<std::size_t>(at)];
                    row[t] += cu * v[t];
                }
            }
        }
    }
    for (long c = 0; c < nc; ++c) {
        const Cplx* Vloc = &part[static_cast<std::size_t>(c) * nn];
        for (int u = 0; u < nb; ++u)
            for (int t = 0; t < nb; ++t)
                V(u, t) += Vloc[static_cast<std::size_t>(u) * nb + t];
    }
    return V;
}

KOrth::KOrth(const CplxMatrix& S_k, double tau) {
    const int n = static_cast<int>(S_k.shape(0));
    std::vector<double> s;
    CplxMatrix U;
    linalg::eigh_hermitian(S_k, s, U); // ascending
    s_min = s.empty() ? 0.0 : s[0];
    // A Bloch overlap is a Gram matrix at every k — a negative eigenvalue
    // means the phased lattice sum is WRONG, not ill-conditioned (same guard
    // as the Γ path).
    constexpr double kPsdTol = -1e-8;
    if (s_min < kPsdTol)
        throw std::runtime_error(
            "GPW kpoints: S_k is not positive semidefinite (s_min="
            + std::to_string(s_min)
            + ") — the phased lattice sum is incomplete");
    int first = 0;
    if (tau > 0)
        while (first < n && s[static_cast<std::size_t>(first)] < tau)
            ++first;
    n_dropped = first;
    const int m = n - first;
    if (m == 0)
        throw std::runtime_error(
            "GPW kpoints: every overlap eigenvalue below lindep threshold "
            "at this k — no basis left");
    X = xt::zeros<Cplx>({n, m});
    for (int j = 0; j < m; ++j) {
        const double inv_sqrt =
            1.0 / std::sqrt(s[static_cast<std::size_t>(first + j)]);
        for (int i = 0; i < n; ++i)
            X(i, j) = U(i, first + j) * inv_sqrt;
    }
}

std::pair<std::vector<double>, CplxMatrix> diagonalize_k(const CplxMatrix& H_k,
                                                         const KOrth& orth) {
    // Dense complex products go through BLAS zgemm (linalg::c_mul /
    // linalg::c_dagger_mul, same row-major CplxMatrix type).
    const CplxMatrix Hp =
        linalg::c_dagger_mul(orth.X, linalg::c_mul(H_k, orth.X));
    std::vector<double> eps;
    CplxMatrix Cp;
    linalg::eigh_hermitian(Hp, eps, Cp);
    return {std::move(eps), linalg::c_mul(orth.X, Cp)};
}

std::pair<std::vector<double>, CplxMatrix>
natural_orbitals_k(const CplxMatrix& P_k, const CplxMatrix& S_k,
                   const KOrth& orth) {
    return diagonalize_k(linalg::c_mul(S_k, linalg::c_mul(P_k, S_k)), orth);
}

CplxMatrix occupied_density_k(const CplxMatrix& C,
                              std::span<const double> occ) {
    const auto nb = C.shape(0);
    const auto nfill = std::min(C.shape(1), occ.size());
    std::size_t active = 0;
    for (double f : occ.first(nfill))
        if (f > 1e-14)
            ++active;
    if (!active)
        return xt::zeros<Cplx>({nb, nb});
    // Pack only contributing columns. The left factor carries the occupation
    // once, preserving the scalar contraction's screening and phase convention.
    CplxMatrix weighted = CplxMatrix::from_shape({nb, active});
    CplxMatrix adjoint = CplxMatrix::from_shape({active, nb});
    for (std::size_t i = 0; i < nb; ++i) {
        std::size_t b = 0;
        for (std::size_t o = 0; o < nfill; ++o) {
            if (!(occ[o] > 1e-14))
                continue;
            weighted(i, b) = occ[o] * C(i, o);
            adjoint(b++, i) = std::conj(C(i, o));
        }
    }
    return linalg::c_mul(weighted, adjoint);
}

CplxMatrix k_diis_error(const CplxMatrix& H, const CplxMatrix& P,
                        const CplxMatrix& S, const CplxMatrix& X) {
    const CplxMatrix comm = linalg::c_mul(H, linalg::c_mul(P, S))
                            - linalg::c_mul(S, linalg::c_mul(P, H));
    return linalg::c_dagger_mul(X, linalg::c_mul(comm, X));
}

std::vector<CplxMatrix> KDiis::step(const std::vector<CplxMatrix>& H,
                                    const std::vector<CplxMatrix>& e) {
    h_hist_.push_back(H);
    e_hist_.push_back(e);
    while (static_cast<int>(h_hist_.size()) > max_vectors_) {
        h_hist_.erase(h_hist_.begin());
        e_hist_.erase(e_hist_.begin());
        local_gram_.erase(local_gram_.begin());
        for (auto& row : local_gram_)
            row.erase(row.begin());
    }
    const int m = static_cast<int>(h_hist_.size());
    local_gram_.emplace_back(m);

    const int nk = static_cast<int>(H.size());
    const int dim = m + 1;
    xt::xtensor<double, 2> B = xt::zeros<double>({dim, dim});
    // Only the newest residual has changed. Keep the rank-local triangle
    // so the reducer still receives the same unreduced block at each step.
    const int newest = m - 1;
#pragma omp parallel for schedule(static)
    for (int j = 0; j < m; ++j) {
        double val = 0.0;
        for (int ik = 0; ik < nk; ++ik) {
            const CplxMatrix& ei =
                e_hist_[newest][static_cast<std::size_t>(ik)];
            const CplxMatrix& ej = e_hist_[static_cast<std::size_t>(j)]
                                          [static_cast<std::size_t>(ik)];
            // Empty (zero-size) slots are non-owned k under MPI RR —
            // their contribution is Allreduced in from the owner rank.
            if (ei.size() == 0 || ej.size() == 0)
                continue;
            double s = 0.0;
            const std::size_t nn = ei.size();
            const Cplx* pi = ei.data();
            const Cplx* pj = ej.data();
            for (std::size_t t = 0; t < nn; ++t)
                s += (std::conj(pi[t]) * pj[t]).real();
            val += std::abs(weights_[static_cast<std::size_t>(ik)]) * s;
        }
        local_gram_[newest][j] = val;
    }
    if (m < 2)
        return h_hist_.back();
    for (int i = 0; i < m; ++i)
        for (int j = 0; j <= i; ++j) {
            B(i, j) = local_gram_[i][j];
            B(j, i) = B(i, j);
        }
    // The caller owns the distribution and supplies its matching reduction.
    // Only the residual block is reduced, never the Lagrange row/column.
    if (sum_) {
        std::vector<double> pack(static_cast<std::size_t>(m * m));
        for (int i = 0; i < m; ++i)
            for (int j = 0; j < m; ++j)
                pack[static_cast<std::size_t>(i * m + j)] = B(i, j);
        sum_(pack.data(), m * m);
        for (int i = 0; i < m; ++i)
            for (int j = 0; j < m; ++j)
                B(i, j) = pack[static_cast<std::size_t>(i * m + j)];
    }

    for (int i = 0; i < m; ++i) {
        B(m, i) = -1.0;
        B(i, m) = -1.0;
    }
    B(m, m) = 0.0;

    // Solve the bordered Pulay system by Gaussian elimination with partial
    // pivoting (small dense real system; falls back to the latest H when the
    // subspace is singular).
    std::vector<double> rhs(static_cast<std::size_t>(dim), 0.0);
    rhs[static_cast<std::size_t>(m)] = -1.0;
    std::vector<double> M(static_cast<std::size_t>(dim) * dim);
    for (int i = 0; i < dim; ++i)
        for (int j = 0; j < dim; ++j)
            M[static_cast<std::size_t>(i) * dim + j] = B(i, j);
    bool singular = false;
    for (int col = 0; col < dim && !singular; ++col) {
        int piv = col;
        double best = std::abs(M[static_cast<std::size_t>(col) * dim + col]);
        for (int r = col + 1; r < dim; ++r) {
            const double v =
                std::abs(M[static_cast<std::size_t>(r) * dim + col]);
            if (v > best) {
                best = v;
                piv = r;
            }
        }
        if (best < 1e-14) {
            singular = true;
            break;
        }
        if (piv != col) {
            for (int j = 0; j < dim; ++j)
                std::swap(M[static_cast<std::size_t>(col) * dim + j],
                          M[static_cast<std::size_t>(piv) * dim + j]);
            std::swap(rhs[static_cast<std::size_t>(col)],
                      rhs[static_cast<std::size_t>(piv)]);
        }
        const double d = M[static_cast<std::size_t>(col) * dim + col];
        for (int r = 0; r < dim; ++r) {
            if (r == col)
                continue;
            const double f = M[static_cast<std::size_t>(r) * dim + col] / d;
            if (f == 0.0)
                continue;
            for (int j = col; j < dim; ++j)
                M[static_cast<std::size_t>(r) * dim + j] -=
                    f * M[static_cast<std::size_t>(col) * dim + j];
            rhs[static_cast<std::size_t>(r)] -=
                f * rhs[static_cast<std::size_t>(col)];
        }
    }
    if (singular)
        return h_hist_.back();
    std::vector<double> c(static_cast<std::size_t>(m));
    for (int i = 0; i < m; ++i)
        c[static_cast<std::size_t>(i)] =
            rhs[static_cast<std::size_t>(i)]
            / M[static_cast<std::size_t>(i) * dim + i];

    std::vector<CplxMatrix> out;
    out.reserve(static_cast<std::size_t>(nk));
    for (int ik = 0; ik < nk; ++ik) {
        CplxMatrix Hd = xt::zeros<Cplx>(
            h_hist_.back()[static_cast<std::size_t>(ik)].shape());
        for (int i = 0; i < m; ++i)
            Hd += c[static_cast<std::size_t>(i)]
                  * h_hist_[static_cast<std::size_t>(i)]
                           [static_cast<std::size_t>(ik)];
        out.push_back(std::move(Hd));
    }
    return out;
}

} // namespace internal
} // namespace gpw
} // namespace cpu
} // namespace ATV
