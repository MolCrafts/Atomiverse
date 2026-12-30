#include "atomiverse/cpu/gpw/internal/xdm_moments.h"

#include "atomiverse/core/dispersion/internal/xdm.h"
#include "atomiverse/cpu/gpw/basis_data/xdm_tables.h"
#include "atomiverse/cpu/gpw/internal/product_collint.h"
#include "atomiverse/cpu/neighbor/frame_pairs.h"
#include "atomiverse/cpu/neighbor/nearest_pairs.h"
#include "atomiverse/cpu/scf/internal/xdm.h"

#include <algorithm>
#include <cmath>
#include <map>

namespace ATV::cpu::gpw
{
scf::XDM::Pair GpwResult::xdm_pair(std::size_t i, std::size_t j) const { return internal::xdm_pair(xdm_atoms, i, j); }

namespace internal
{
constexpr double kPanelThreshold = 1e-15;

scf::XDM::Pair xdm_pair(std::span<const scf::XDM::Atom> atoms, std::size_t i, std::size_t j)
{
    if (i >= atoms.size() || j >= atoms.size())
        throw std::out_of_range("XDM pair index outside density-derived atoms");
    if (i < j)
        std::swap(i, j);
    return dispersion::internal::xdm_pair<scf::XDM::Pair>(atoms[i], atoms[j], kXdmPbeA1, 2.4690);
}

std::array<double, 5> xdm_panel(std::array<int, 3> powers, std::array<double, 3> delta, double alpha, double gaussian,
                                double max_coefficient)
{
    // Differentiate x^l by the product rule without dividing by x, including
    // at a nodal plane. Screen the diagonal terms before taking the trace.
    std::array<double, 3> p{1, 1, 1};
    std::array<double, 3> dp{};
    std::array<double, 3> ddp{};
    for (int k = 0; k < 3; ++k)
    {
        for (int l = 0; l < powers[k]; ++l)
        {
            ddp[k] = ddp[k] * delta[k] + 2 * dp[k];
            dp[k] = dp[k] * delta[k] + p[k];
            p[k] *= delta[k];
        }
    }
    const auto screen = [max_coefficient](double v) {
        return std::abs(v) * max_coefficient > kPanelThreshold ? v : 0.;
    };
    std::array<double, 5> out{screen(gaussian * p[0] * p[1] * p[2])};
    for (int k = 0; k < 3; ++k)
    {
        const double u = 2 * alpha * delta[k];
        const double f = gaussian * p[(k + 1) % 3] * p[(k + 2) % 3];
        out[k + 1] = screen(f * (dp[k] - u * p[k]));
        out[4] += screen(f * (ddp[k] - 2 * u * dp[k] + (u * u - 2 * alpha) * p[k]));
    }
    return out;
}

namespace
{
using Vec = std::array<double, 3>;
using Powers = std::array<int, 3>;

// Cartesian terms with the same centre and exponent share one exponential.
// Combine their signed contraction weights into the occupied orbitals once,
// so the screening bound is that of the actual primitive in the determinant.
struct RadialGroup
{
    Vec center;
    double alpha;
    std::vector<std::pair<Powers, std::size_t>> columns;
    double radius2{};
};

std::vector<RadialGroup> pack(const GpwGeometry& geometry, const linalg::RealMatrix& c, int no,
                              scf::internal::XDMQuadrature& mesh)
{
    std::map<std::pair<Vec, double>, std::size_t> index;
    std::map<std::pair<std::size_t, Powers>, std::size_t> columns;
    std::vector<RadialGroup> groups;
    for (int i = 0; i < geometry.ao.nb(); ++i)
    {
        for (const auto& p : geometry.ao.basis[i])
        {
            const auto center = std::to_array(p.center);
            auto [group, added] = index.try_emplace({center, p.alpha}, groups.size());
            if (added)
                groups.push_back({center, p.alpha, {}});
            auto [col, fresh] = columns.try_emplace({group->second, std::to_array(p.l)}, mesh.max_c.size());
            if (fresh)
            {
                mesh.max_c.push_back(0);
                mesh.occupied.resize(mesh.max_c.size() * no);
            }
            for (int j = 0; j < no; ++j)
                mesh.occupied[col->second * no + j] += p.coeff * c(i, j);
        }
    }
    for (std::size_t i = 0; i < mesh.occupied.size(); ++i)
    {
        if (!std::isfinite(mesh.occupied[i]))
            throw std::invalid_argument("XDM nonfinite occupied coefficient");
        mesh.max_c[i / no] = std::max(mesh.max_c[i / no], std::abs(mesh.occupied[i]));
    }
    for (const auto& [key, col] : columns)
        groups[key.first].columns.emplace_back(key.second, col);
    for (auto& group : groups)
    {
        int degree = 0;
        double coefficient = 0;
        for (const auto& [powers, col] : group.columns)
        {
            degree = std::max(degree, powers[0] + powers[1] + powers[2]);
            coefficient = std::max(coefficient, mesh.max_c[col]);
        }
        // For r >= 1 Bohr the product rule bounds every value, gradient and
        // diagonal Hessian entry by (1 + L + 2 alpha)^2 r^(L+2) exp(-alpha r²)
        // for all degrees up to L. Use the outer root with rounding margin
        // so discarded groups would screen to zero even before tracing.
        const double factor = 1 + degree + 2 * group.alpha;
        const double radius = std::max(
            1., gaussian_tail_radius(coefficient * factor * factor, group.alpha, degree + 2, kPanelThreshold / 2));
        group.radius2 = radius * radius;
    }
    return groups;
}
} // namespace

double xdm_energy(const GpwGeometry& geometry, const linalg::RealMatrix& C, int occupied,
                  std::span<const dispersion::XDMReference> references, GpwResult& result)
{
    if (occupied < 1 || occupied > geometry.ao.nb() || C.shape()[0] != geometry.ao.basis.size() ||
        C.shape()[1] < static_cast<std::size_t>(occupied) || result.C_beta.size() != 0)
        throw std::invalid_argument("XDM requires matching occupied restricted orbitals");
    std::vector<scf::native::Atom> centers;
    double electrons = 0;
    for (const auto& a : geometry.atoms)
    {
        centers.push_back({a.z, {a.pos[0], a.pos[1], a.pos[2]}});
        electrons += a.z_val;
    }
    if (electrons != 2. * occupied)
        throw std::invalid_argument("XDM requires neutral integer valence occupations");
    const auto refs = scf::internal::xdm_references(centers, references);
    scf::internal::XDMQuadrature mesh(centers);
    const auto groups = pack(geometry, C, occupied, mesh);
    // For each shell contract C_active * A_active^T. A radial group
    // screened at every point has only zero columns in A. Pack its block
    // on the first surviving point so GEMM scales with the active width.
    const auto panel = [&](std::span<const Vec> points, double* out, std::vector<double>& packed) {
        packed.clear();
        packed.reserve(mesh.occupied.size());
        const auto stride = 5 * points.size();
        for (const auto& group : groups)
        {
            double* block = nullptr;
            for (std::size_t g = 0; g < points.size(); ++g)
            {
                Vec d{};
                double r2 = 0;
                for (int k = 0; k < 3; ++k)
                {
                    d[k] = points[g][k] - group.center[k];
                    r2 += d[k] * d[k];
                }
                if (r2 > group.radius2)
                    continue;
                if (!block)
                {
                    block = out;
                    out += stride * group.columns.size();
                    std::fill(block, out, 0.);
                    for (const auto& column : group.columns)
                    {
                        const auto* row = mesh.occupied.data() + column.second * occupied;
                        packed.insert(packed.end(), row, row + occupied);
                    }
                }
                const double gaussian = std::exp(-group.alpha * r2);
                auto offset = 5 * g;
                for (const auto& [powers, col] : group.columns)
                {
                    std::ranges::copy(xdm_panel(powers, d, group.alpha, gaussian, mesh.max_c[col]), block + offset);
                    offset += stride;
                }
            }
        }
        return std::span<const double>(packed);
    };
    result.xdm_atoms = mesh.integrate(centers, refs, occupied, panel);
    const int n = static_cast<int>(centers.size());
    Frame sites(n);
    result.volume_ratios.resize(n);
    for (int i = 0; i < n; ++i)
    {
        result.volume_ratios[i] = result.xdm_atoms[i].volume / refs[i]->volume;
        sites.span(kAtom_x)[i] = centers[i].pos[0] - centers[0].pos[0];
        sites.span(kAtom_y)[i] = centers[i].pos[1] - centers[0].pos[1];
        sites.span(kAtom_z)[i] = centers[i].pos[2] - centers[0].pos[2];
    }
    // Select every distinct pair on an open Frame. Use the double-precision
    // separations already computed for the Becke partition in the energy.
    const double reach = 1.01 * *std::ranges::max_element(mesh.sep) + 1;
    FramePairs list(sites, reach, NeighborListMode::Half);
    const NearestPairs pairs(list.context(), NeighborListMode::Half, reach, "GPW XDM");
    double energy = 0;
    for (int i = 0; i < n; ++i)
    {
        pairs.for_each(i, [&](int j, double, double, double, double) {
            const double r = mesh.sep[static_cast<std::size_t>(i) * n + j];
            energy += dispersion::internal::damped_pair(result.xdm_pair(i, j), r * r).energy;
        });
    }
    if (!std::isfinite(energy))
        throw std::runtime_error("XDM nonfinite pair energy");
    return energy;
}
} // namespace internal
} // namespace ATV::cpu::gpw
