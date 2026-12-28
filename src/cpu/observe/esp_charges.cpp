#ifdef ATV_ESP_REPLAY
#include "esp_samples.h"
#endif
#include "atomiverse/cpu/observe/internal/esp_grid.h"
/// @file cpu/observe/esp_charges.cpp
/// @brief MK / CHELPG ESP-fitted charges implementation. @see esp_charges.h

#include "atomiverse/cpu/observe/esp_charges.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

#include <xtensor-blas/xlinalg.hpp>

#include "atomiverse/core/units.h"
#include "atomiverse/cpu/frame/internal/open_positions.h"
#include "atomiverse/cpu/scf/internal/esp_integrals.h"
#include "atomiverse/cpu/scf/internal/shell_pair.h"

namespace ATV {
namespace cpu {

internal::MkDirection internal::mk_direction(int k, int n) {
    const double golden = kPi * (3.0 - std::sqrt(5.0));
    const double z = 1.0 - 2.0 * (k + 0.5) / n;
    const double phi = k * golden;
    return {std::sqrt(std::max(0.0, std::fma(-z, z, 1.0))), std::cos(phi),
            std::sin(phi), z};
}

namespace {

using scf::MeanFieldOutputs;
using scf::RealMatrix;
using scf::RealVector;

using internal::bondi_radius;
using internal::esp_data_units;
using internal::EspSites;

double dist(const std::array<double, 3>& a, const std::array<double, 3>& b) {
    const double dx = a[0] - b[0], dy = a[1] - b[1], dz = a[2] - b[2];
    return std::sqrt(dx * dx + dy * dy + dz * dz);
}

/// @brief QM ESP V_k = Σ_A Z_A/|R_A−r_k| − Tr(P·⟨1/|r−r_k|⟩) [Hartree/e]
std::vector<double> qm_esp(const MeanFieldOutputs& outputs,
                           const EspSites& sites,
                           const std::vector<std::array<double, 3>>& grid_ang) {
    const auto blocks = scf::blocks_from_shells(*outputs.shells);
    auto V = scf::internal::electronic_potential(
        blocks, outputs.result->density_total(), outputs.c2s.get(), grid_ang);
    for (std::size_t k = 0; k < grid_ang.size(); ++k) {
        double v_nuc = 0.0;
        for (std::size_t a = 0; a < sites.z.size(); ++a)
            v_nuc += sites.z[a]
                     / (dist(grid_ang[k], sites.pos_ang[a])
                        * units::kAngstromInBohr);
        V[k] += v_nuc;
    }
    return V;
}

/// @brief Lagrange-constrained least squares (shared by MK and CHELPG):
///        KKT system [[A, 1], [1ᵀ, 0]]·[q; λ] = [b; q_tot], solved with
///        xt::linalg::solve; SVD minimum-norm solution when degenerate.
std::vector<double>
constrained_fit(const std::vector<double>& V,
                const std::vector<std::array<double, 3>>& grid_ang,
                const EspSites& sites, double q_tot) {
    if (V.size() != grid_ang.size())
        throw std::invalid_argument(
            "esp_charges: potential samples (" + std::to_string(V.size())
            + ") != grid points (" + std::to_string(grid_ang.size()) + ")");
    const int natm = static_cast<int>(sites.z.size());
    const std::size_t npts = grid_ang.size();

#ifdef ATV_ESP_REPLAY
    ATV::internal::esp_samples = V;
#endif
    // Design matrix column A: 1/|r_k − R_A| [1/Bohr].
    RealMatrix rinv =
        RealMatrix::from_shape({npts, static_cast<std::size_t>(natm)});
#pragma omp parallel for
    for (int A = 0; A < natm; ++A)
        for (std::size_t k = 0; k < npts; ++k)
            rinv(k, A) =
                1.0
                / (dist(grid_ang[k], sites.pos_ang[static_cast<std::size_t>(A)])
                   * units::kAngstromInBohr);

    // Normal equations + the multiplier row.
    const int n = natm + 1;
    RealMatrix K = xt::zeros<double>({n, n});
    RealVector rhs = xt::zeros<double>({n});
    // RealMatrix is column-major. Pair adjacent columns to reuse the
    // read of x, keeping each extended-precision sum in probe order.
#pragma omp parallel for schedule(dynamic, 1)
    for (int a = 0; a < natm; ++a) {
        const double* x = rinv.data() + a * npts;
        for (int b = 0; b < a; b += 2) {
            const double* y = rinv.data() + b * npts;
            long double first = 0, second = 0;
            for (std::size_t k = 0; k < npts; ++k) {
                first += x[k] * y[k];
                second += x[k] * y[npts + k];
            }
            K(a, b) = K(b, a) = static_cast<double>(first);
            K(a, b + 1) = K(b + 1, a) = static_cast<double>(second);
        }
        long double sum = 0;
        for (std::size_t k = 0; k < npts; ++k)
            sum += x[k] * V[k];
        rhs(a) = static_cast<double>(sum);
        if (a % 2 == 0) {
            long double diagonal = 0;
            for (std::size_t k = 0; k < npts; ++k)
                diagonal += x[k] * x[k];
            K(a, a) = static_cast<double>(diagonal);
        }
        K(a, natm) = 1.0;
        K(natm, a) = 1.0;
    }
    rhs(natm) = q_tot;

    // Condition probe: SVD of the KKT matrix. Well-conditioned → direct
    // solve; degenerate (buried / coincident atoms) → SVD minimum-norm
    // pseudo-inverse from the same factors (must not diverge).
    auto svd = xt::linalg::svd(K, /*full_matrices=*/false);
    const RealMatrix& U = std::get<0>(svd);
    const RealVector& s = std::get<1>(svd);
    const RealMatrix& Vt = std::get<2>(svd);
    const double s_max = s(0);
    const double cutoff = s_max * 1e-12;

    RealVector sol;
    if (s(n - 1) > cutoff) {
        sol = xt::linalg::solve(K, rhs);
    } else {
        const RealVector Ub = xt::linalg::dot(xt::transpose(U), rhs);
        RealVector w = xt::zeros<double>({n});
        for (int i = 0; i < n; ++i)
            w(i) = (s(i) > cutoff) ? Ub(i) / s(i) : 0.0;
        sol = xt::linalg::dot(xt::transpose(Vt), w);
    }

    std::vector<double> q(static_cast<std::size_t>(natm));
    for (int a = 0; a < natm; ++a)
        q[static_cast<std::size_t>(a)] = sol(a);
    return q;
}

/// @brief Handle guard + total charge q_tot = Σ Z − N_el for the fit entries.
double check_handle_q_tot(const MeanFieldOutputs& outputs,
                          const EspSites& sites) {
    if (!outputs.result || !outputs.shells || !outputs.ready)
        throw std::invalid_argument(
            "esp_charges: null MeanFieldOutputs (did you forget "
            "method.result_handle()?)");
    if (!*outputs.ready)
        throw std::invalid_argument(
            "esp_charges: MeanFieldOutputs not ready — run the method first");
    using Spin = scf::SlaterDeterminant::Spin;
    double q_tot = 0.0;
    for (const int z : sites.z)
        q_tot += static_cast<double>(z);
    q_tot -= static_cast<double>(outputs.result->n_electrons(Spin::alpha)
                                 + outputs.result->n_electrons(Spin::beta));
    return q_tot;
}

template <class Model>
std::vector<double> fit_molecular(const Model& model,
                                  const MeanFieldOutputs& outputs,
                                  const Frame& frame) {
    if (units::needs_conversion(frame, "electronic")) {
        auto native = units::convert(frame, "electronic");
        auto result = fit_molecular(model, outputs, native);
        const units::Conversion charge(esp_data_units(native).charge(),
                                       esp_data_units(frame).charge());
        for (auto& value : result)
            value = charge(value);
        return result;
    }
    // The probes surround the same whole molecule that the SCF solved.
    Frame whole(frame);
    const cpu::internal::OpenPositions open(
        whole, cpu::internal::OpenPositions::From::first_atom);
    const EspSites sites{whole};
    const double q_tot = check_handle_q_tot(outputs, sites);
    const auto g = model.grid(whole);
    const auto V = qm_esp(outputs, sites, g);
    return constrained_fit(V, g, sites, q_tot);
}

std::vector<double> fit_supplied(std::vector<double> values,
                                 std::vector<std::array<double, 3>> points,
                                 const Frame& frame, double q_tot,
                                 std::optional<units::Unit> potential_unit,
                                 std::optional<units::Unit> grid_unit) {
    const auto source = esp_data_units(frame);
    const auto native = units::PhysicalUnits::from_style("electronic");
    internal::esp_to_atomic_potential(values, frame, source, potential_unit);
    const units::Conversion length(grid_unit.value_or(source.length()),
                                   native.length());
    const units::Conversion charge(source.charge(), native.charge());
    for (auto& point : points)
        for (auto& value : point)
            value = length(value);
    auto result =
        constrained_fit(values, points, EspSites{frame}, charge(q_tot));
    for (auto& value : result)
        value = charge.inverse(value);
    return result;
}

} // namespace

std::vector<std::array<double, 3>> MKCharges::grid(const Frame& frame) const {
    const EspSites sites{frame};
    const int natm = static_cast<int>(sites.z.size());

    std::vector<std::array<double, 3>> pts;
    for (int a = 0; a < natm; ++a) {
        for (const double s : shell_scales) {
            const double r =
                s * bondi_radius(sites.z[static_cast<std::size_t>(a)]);
            const int n = internal::mk_count(density_per_ang2, r);
            for (int k = 0; k < n; ++k) {
                const auto dir = internal::mk_direction(k, n);
                std::array<double, 3> p;
                dir.project(r, sites.pos_ang[a].data(), p.data());
                bool keep = true;
                for (int b = 0; b < natm && keep; ++b) {
                    if (b == a)
                        continue;
                    const double rb =
                        s * bondi_radius(sites.z[static_cast<std::size_t>(b)]);
                    if (internal::exclusion_distance(p.data(),
                                                     sites.pos_ang[b].data())
                        < rb)
                        keep = false;
                }
                if (keep)
                    pts.push_back(p);
            }
        }
    }
    internal::grid_to_frame_units(pts, frame);
    return pts;
}

std::vector<double> MKCharges::fit(const scf::MeanFieldOutputs& outputs,
                                   const Frame& frame) const {
    return fit_molecular(*this, outputs, frame);
}

std::vector<double>
MKCharges::fit_potential(const std::vector<double>& V,
                         const std::vector<std::array<double, 3>>& grid_ang,
                         const Frame& frame, double q_tot,
                         std::optional<units::Unit> potential_unit,
                         std::optional<units::Unit> grid_unit) const {
    return fit_supplied(V, grid_ang, frame, q_tot, potential_unit, grid_unit);
}

std::vector<std::array<double, 3>>
ChelpgCharges::grid(const Frame& frame) const {
    const EspSites sites{frame};
    const int natm = static_cast<int>(sites.z.size());

    internal::check_chelpg(natm, spacing_ang, band_ang);
    std::array<double, 3> lo = sites.pos_ang[0];
    std::array<double, 3> hi = sites.pos_ang[0];
    for (int a = 1; a < natm; ++a)
        for (int d = 0; d < 3; ++d) {
            lo[static_cast<std::size_t>(d)] =
                std::min(lo[static_cast<std::size_t>(d)],
                         sites.pos_ang[static_cast<std::size_t>(a)]
                                      [static_cast<std::size_t>(d)]);
            hi[static_cast<std::size_t>(d)] =
                std::max(hi[static_cast<std::size_t>(d)],
                         sites.pos_ang[static_cast<std::size_t>(a)]
                                      [static_cast<std::size_t>(d)]);
        }

    // Pre-resolve radii (throws before any point is emitted).
    std::vector<double> rvdw(static_cast<std::size_t>(natm));
    for (int a = 0; a < natm; ++a)
        rvdw[static_cast<std::size_t>(a)] =
            bondi_radius(sites.z[static_cast<std::size_t>(a)]);

    std::array<std::vector<double>, 3> axes;
    for (int d = 0; d < 3; ++d) {
        const double start = lo[static_cast<std::size_t>(d)] - band_ang;
        const double stop = hi[static_cast<std::size_t>(d)] + band_ang;
        for (int i = 0;; ++i) {
            const double c = std::fma(double(i), spacing_ang, start);
            if (c > stop + 1e-9)
                break;
            axes[static_cast<std::size_t>(d)].push_back(c);
        }
    }

    std::vector<std::array<double, 3>> pts;
    for (const double x : axes[0])
        for (const double y : axes[1])
            for (const double z : axes[2]) {
                const std::array<double, 3> p = {x, y, z};
                bool outside_all = true;
                bool near_one = false;
                for (int a = 0; a < natm; ++a) {
                    const double d = internal::exclusion_distance(
                        p.data(), sites.pos_ang[a].data());
                    if (d < rvdw[static_cast<std::size_t>(a)]) {
                        outside_all = false;
                        break;
                    }
                    if (d <= rvdw[static_cast<std::size_t>(a)] + band_ang)
                        near_one = true;
                }
                if (outside_all && near_one)
                    pts.push_back(p);
            }
    internal::grid_to_frame_units(pts, frame);
    return pts;
}

std::vector<double> ChelpgCharges::fit(const scf::MeanFieldOutputs& outputs,
                                       const Frame& frame) const {
    return fit_molecular(*this, outputs, frame);
}

std::vector<double>
ChelpgCharges::fit_potential(const std::vector<double>& V,
                             const std::vector<std::array<double, 3>>& grid_ang,
                             const Frame& frame, double q_tot,
                             std::optional<units::Unit> potential_unit,
                             std::optional<units::Unit> grid_unit) const {
    return fit_supplied(V, grid_ang, frame, q_tot, potential_unit, grid_unit);
}

} // namespace cpu
} // namespace ATV
