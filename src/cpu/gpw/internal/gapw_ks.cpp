/// @file Restricted GAPW energy and first variation. Lippert, Hutter and
/// Parrinello (1999) and Krack and Parrinello, PCCP 2, 2105–2112 (2000).
#include "atomiverse/cpu/gpw/internal/gapw_ks.h"
#include <algorithm>
#include <cmath>
#include <map>
#include <numbers>
#include <numeric>

#include "atomiverse/core/internal/environment.h"
#include "atomiverse/core/log.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/gpw/internal/core_overlap.h"
#include "atomiverse/cpu/gpw/internal/gamma_matrices.h"
#include "atomiverse/cpu/gpw/internal/grid_fft.h"
#include "atomiverse/cpu/gpw/internal/one_electron.h"
#include "atomiverse/cpu/gpw/internal/poisson_fft.h"
#include "atomiverse/cpu/gpw/internal/product_collint.h"
#include "atomiverse/cpu/neighbor/frame_pairs.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/xc/xc_internal.h"
#include <xsimd/xsimd.hpp>

namespace ATV::cpu::gpw::internal
{
namespace
{
constexpr double eps = 1e-12;
constexpr int modes = 9; // monopole through quadrupole
struct OrbitalImage
{
    GridPrimitive primitive;
    int column;
    double r2;
    double radius;
};

// Work relative to the nucleus. The exponent of the three-Gaussian
// prefactor bounds the erfc tail before either Coulomb integral is needed.
void add_attraction(linalg::RealMatrix& core, const GpwAtom& atom, const std::vector<OrbitalImage>& images)
{
    const double zeta = 0.5 / (atom.rloc * atom.rloc);
    constexpr double origin[3] = {};
    // A bra image owns its triangular partial sum. Merging in image
    // order keeps the reduction independent of the thread count.
    const auto nb = core.shape(0);
    std::vector<double> rows(images.size() * nb);
#pragma omp parallel for schedule(dynamic, 8)
    for (std::size_t i = 0; i < images.size(); ++i)
    {
        const auto& a = images[i];
        const auto& p = a.primitive;
        for (std::size_t j = 0; j <= i; ++j)
        {
            const auto& b = images[j];
            const auto& q = b.primitive;
            double d2 = 0;
            for (int d = 0; d < 3; ++d)
            {
                const double dx = p.center[d] - q.center[d];
                d2 += dx * dx;
            }
            const double reach = a.radius + b.radius;
            if (d2 > reach * reach)
            {
                continue;
            }
            const double exponent =
                (p.alpha * q.alpha * d2 + zeta * (p.alpha * a.r2 + q.alpha * b.r2)) / (p.alpha + q.alpha + zeta);
            if (exponent > 34.)
            {
                continue;
            }
            const double v = atom.z_val * screened_attraction(p, q, origin, atom.rloc);
            rows[i * nb + b.column] += i == j ? v * 0.5 : v;
        }
    }
    for (std::size_t i = 0; i < images.size(); ++i)
    {
        for (std::size_t j = 0; j < nb; ++j)
        {
            const double value = rows[i * nb + j];
            core(images[i].column, j) += value;
            core(j, images[i].column) += value;
        }
    }
}
// Use one orbital support for S, T, short-range attraction and
// the soft products. The pair list already enumerates each ket image.
void add_kinetic(const GpwAtom& atom, const GpwAtom& other, const GapwSpecies& left, const GapwSpecies& right,
                 int first, int second, const double delta[3], double distance, linalg::RealMatrix& overlap_matrix,
                 linalg::RealMatrix& core)
{
    for (std::size_t a = 0; a < atom.basis.size(); ++a)
    {
        for (std::size_t b = 0; b < other.basis.size(); ++b)
        {
            const auto mu = first + a;
            const auto nu = second + b;
            if (nu > mu)
            {
                continue;
            }
            double s = 0.;
            double t = 0.;
            for (std::size_t x = 0; x < atom.basis[a].size(); ++x)
            {
                auto p = atom.basis[a][x];
                std::fill_n(p.center, 3, 0.);
                for (std::size_t y = 0; y < other.basis[b].size(); ++y)
                {
                    if (distance > left.radii[a][x] + right.radii[b][y])
                    {
                        continue;
                    }
                    auto q = other.basis[b][y];
                    std::copy_n(delta, 3, q.center);
                    double ds = 0;
                    double dt = 0;
                    prim_ST(p, q, ds, dt);
                    s += ds;
                    t += dt;
                }
            }
            overlap_matrix(mu, nu) += s;
            core(mu, nu) += t;
            if (mu != nu)
            {
                overlap_matrix(nu, mu) += s;
                core(nu, mu) += t;
            }
        }
    }
}
void project_image(const GpwAtom& atom, const GpwAtom& other, const GapwSpecies& kind, const GapwSpecies& right,
                   int first, const double delta[3], double r2, bool offsite, std::vector<OrbitalImage>& images,
                   GapwProjection& center)
{
    for (int b = 0; b < static_cast<int>(other.basis.size()); ++b)
    {
        const int nu = first + b;
        const auto limit = GapwSpecies::threshold(other.z, other.basis_l[b], 1e-12);
        const double distance = std::sqrt(r2);
        std::size_t k = 0;
        for (auto p : other.basis[b])
        {
            const double radius = right.radii[b][k++];
            std::copy_n(delta, 3, p.center);
            if (r2 / (1. / p.alpha + 2 * atom.rloc * atom.rloc) < 34.)
            {
                images.push_back({p, nu, r2, radius});
            }
            if (offsite && p.alpha < limit && distance <= radius + GapwSpecies::radius(atom.z))
            {
                // Dualization can amplify a distant primitive. Apply the
                // individual radial supports before summing each dual.
                for (int a = 0; a < kind.local->count; ++a)
                {
                    double value = 0;
                    for (std::size_t u = 0; u < kind.projectors[a].size(); ++u)
                    {
                        if (distance <= radius + kind.projector_radii[a][u])
                        {
                            value += prim_overlap(kind.projectors[a][u], p);
                        }
                    }
                    center.hard(a, nu) += value;
                    center.soft(a, nu) += value;
                }
            }
        }
    }
}
// Match the rounded PW92 fit and PBE gradient constants of the atomic
// quadrature. Padded tiles let the same SIMD kernel handle any grid size.
double add_smooth_xc(const UniformGrid& grid, const std::vector<double>& rho, std::vector<double>& potential)
{
    auto flux = gradient(grid, rho);
    constexpr int tile = 512;
    constexpr int width = xsimd::batch<double>::size;
    const auto tiles = (rho.size() + tile - 1) / tile;
    std::vector<double> energies(tiles);
    const double scale = std::sqrt(GapwXc::gradient_scale_squared);
#pragma omp parallel for schedule(static)
    for (std::size_t t = 0; t < tiles; ++t)
    {
        const auto start = t * tile;
        const int n = static_cast<int>(std::min<std::size_t>(tile, rho.size() - start));
        double values[tile] = {};
        double derivatives[3][tile] = {};
        double* g[] = {derivatives[0], derivatives[1], derivatives[2]};
        double e[tile];
        for (int k = 0; k < n; ++k)
        {
            if (rho[start + k] > 1e-10)
            {
                values[k] = rho[start + k];
                for (int d = 0; d < 3; ++d)
                {
                    g[d][k] = scale * flux[d][start + k];
                }
            }
        }
        xc::restricted_pbe_batches((n + width - 1) / width * width, values, g, e, values, g, true);
        energies[t] = std::accumulate(e, e + n, 0.);
        for (int k = 0; k < n; ++k)
        {
            potential[start + k] += values[k];
            for (int d = 0; d < 3; ++d)
            {
                flux[d][start + k] = scale * g[d][k];
            }
        }
    }
    const auto div = divergence(grid, flux);
    for (std::size_t i = 0; i < rho.size(); ++i)
    {
        potential[i] -= div[i];
    }
    return grid.weight() * std::accumulate(energies.begin(), energies.end(), 0.);
}
} // namespace

GapwKs::GapwKs(const Frame& frame, double cutoff)
{
    const auto cell = cell_from_box(frame.box);
    const int count = frame.nlocal();
    if (count < 1 || frame.nghost() != 0 || !frame.has("atoms", "atomic_number") ||
        frame.box.periodic() != std::array{true, true, true})
    {
        throw std::invalid_argument("GapwRks needs local atoms with atomic_number and a periodic orthorhombic cell");
    }
    grids = make_multigrid(cell.data(), cutoff, 4);
    std::vector<GpwAtom> atoms;
    std::vector<int> offset;
    int nb = 0;
    double alpha = 0;
    const auto numbers = frame.span(kAtom_atomic_number);
    const auto x = frame.span(kAtom_x);
    const auto y = frame.span(kAtom_y);
    const auto z = frame.span(kAtom_z);
    for (int i = 0; i < count; ++i)
    {
        double pos[3] = {x[i], y[i], z[i]};
        for (int d = 0; d < 3; ++d)
        {
            if (!std::isfinite(pos[d]))
            {
                throw std::invalid_argument("GapwRks needs finite positions");
            }
            pos[d] = std::remainder(pos[d] * units::kAngstromInBohr, cell[d]);
            if (pos[d] < 0)
            {
                pos[d] += cell[d];
            }
        }
        const int charge = numbers[i];
        if (charge != 1 && charge != 6 && charge != 8)
        {
            throw std::invalid_argument("GapwRks requires H, C or O");
        }
        atoms.emplace_back(pos, static_cast<molrs::Element>(charge));
        electrons += charge;
        offset.push_back(nb);
        nb += static_cast<int>(atoms.back().basis.size());
        alpha = std::max(alpha, std::ceil(10 * GapwSpecies::threshold(charge, 2, 1e-10)) / 10);
        // Unit-norm AOs make density changes and the rank threshold comparable
        // across contractions. The same scale feeds both projection maps.
        for (auto& orbital : atoms.back().basis)
        {
            const double scale = 1. / std::sqrt(overlap(orbital, orbital));
            for (auto& p : orbital)
            {
                p.coeff *= scale;
            }
        }
    }
    if (electrons % 2)
    {
        throw std::invalid_argument("GapwRks needs an even neutral electron count");
    }
    const GpwAoBasis ao(atoms, cell.data(), true, eps);
    overlap_matrix = xt::zeros<double>({nb, nb});
    core = overlap_matrix;
    nuclear = -core_self_energy(atoms);
    std::map<int, GapwSpecies> species;
    std::vector<GridBasisFunction> soft;
    std::vector<GridBasisFunction> profiles;
    for (int i = 0; i < count; ++i)
    {
        const auto& atom = atoms[i];
        const auto& kind = species.try_emplace(atom.z, atom, alpha).first->second;
        centers.emplace_back(kind, nb, offset[i]);
        for (auto orbital : kind.soft)
        {
            for (auto& p : orbital)
            {
                std::copy_n(atom.pos, 3, p.center);
            }
            soft.push_back(std::move(orbital));
        }
        for (int l = 0; l <= 2; ++l)
        {
            // Each profile has unit moment in the 4 pi/(2l+1) convention.
            const double scale = (2 * l + 1) * std::pow(alpha, l + 1.5) / (2 * std::numbers::pi * std::tgamma(l + 1.5));
            for (const auto& harmonic : real_spherical_harmonics_normalized(l))
            {
                auto& profile = profiles.emplace_back();
                for (const auto& t : harmonic)
                {
                    profile.push_back(
                        {alpha, {atom.pos[0], atom.pos[1], atom.pos[2]}, {t.lx, t.ly, t.lz}, scale * t.coeff});
                }
            }
        }
    }
    assemble(frame, atoms, ao, species, offset);
    products = build_products(grids, soft, cell.data(), 60., eps, true, true);
    compensation = build_compact_basis_grid(grids.levels.front(), profiles, true, eps);
}

void GapwKs::assemble(const Frame& frame, const std::vector<GpwAtom>& atoms, const GpwAoBasis& ao,
                      const std::map<int, GapwSpecies>& species, const std::vector<int>& offset)
{
    const int count = frame.nlocal();
    // A single full list supplies the physical images for the nuclear,
    // overlap and projection operators, including periodic self images.
    const double reach = std::max(8., 2 * ao.rmax);
    NeighborList<> provider(reach * units::kBohrInAngstrom, 0.);
    FramePairs snapshot(frame, provider);
    const auto ctx = snapshot.context();
    const auto* pairs = ctx.runtime.md.full_pair_list;
    const auto* owners = ctx.runtime.md.image_owner;
    if (!pairs || pairs->inum != count || (ctx.frame.nghost() && !owners))
    {
        throw std::runtime_error("GapwRks requires a full NeighborList with periodic image owners");
    }
    const auto rx = ctx.frame.span(kAtom_x);
    const auto ry = ctx.frame.span(kAtom_y);
    const auto rz = ctx.frame.span(kAtom_z);
    for (int i = 0; i < count; ++i)
    {
        const auto& atom = atoms[i];
        const auto& kind = species.at(atom.z);
        std::vector<OrbitalImage> images;

        for (int k = -1; k < pairs->numneigh[i]; ++k)
        {
            const int row = k < 0 ? i : pairs->neighbors[pairs->firstneigh[i] + k];
            const int j = row < count ? row : owners[row];
            const auto& other = atoms.at(j);
            double delta[3] = {rx[row] - rx[i], ry[row] - ry[i], rz[row] - rz[i]};
            for (double& r : delta)
            {
                r *= units::kAngstromInBohr;
            }
            const double r2 = std::inner_product(delta, delta + 3, delta, 0.);
            if (k >= 0 && r2 < 64.)
            {
                if (r2 == 0)
                {
                    throw std::invalid_argument("GapwRks requires distinct nuclei");
                }
                nuclear +=
                    0.5 * gaussian_core::evaluate_pair({i,
                                                        j,
                                                        {delta[0], delta[1], delta[2]},
                                                        atom.z_val * other.z_val,
                                                        1. / (std::numbers::sqrt2 * std::hypot(atom.rloc, other.rloc))})
                              .energy;
            }
            const auto& right = species.at(other.z);
            if (j <= i)
            {
                add_kinetic(atom, other, kind, right, offset[i], offset[j], delta, std::sqrt(r2), overlap_matrix, core);
            }
            project_image(atom, other, kind, right, offset[j], delta, r2, k >= 0, images, centers[i]);
        }
        add_attraction(core, atom, images);
    }
}
double GapwKs::evaluate(const linalg::RealMatrix& density, linalg::RealMatrix& hamiltonian)
{
    const int nb = static_cast<int>(density.shape(0));
    const auto& fine = grids.levels.front();
    auto rho = multigrid_collocate_rho(grids, products, nb, to_rows(density), eps);
    double smooth_charge = std::inner_product(overlap_matrix.begin(), overlap_matrix.end(), density.begin(), 0.);
    population = 0;
    double energy = nuclear + std::inner_product(core.begin(), core.end(), density.begin(), 0.);
    std::vector<double> q(modes * centers.size());
    std::vector<double> dual(q.size());
#pragma omp parallel for schedule(static)
    for (std::size_t i = 0; i < centers.size(); ++i)
    {
        centers[i].project(density, std::span(q).subspan(modes * i, modes));
    }
    for (const auto& site : centers)
    {
        const auto& c = site.center;
        population += c.hard - c.soft;
        smooth_charge -= c.monopole;
        energy += c.e_h + c.e_z - c.e_s - c.e_0 + site.exc;
    }
    // The finite dual expansion loses a small amount of charge in the
    // overlap of neighboring orbital tails. Impose the exact G=0 sum
    // rule before Poisson and PBE, keeping the shape of the smooth density.
    // The empty starting density only generates the bare nuclear field.
    const double integral = std::accumulate(rho.begin(), rho.end(), 0.) * fine.weight();
    const double scale = integral == 0. && smooth_charge == 0. ? 1. : smooth_charge / integral;
    if (!std::isfinite(scale) || scale <= 0.)
    {
        throw std::runtime_error("Unresolved GAPW smooth charge");
    }
    for (double& v : rho)
    {
        v *= scale;
    }
    population += std::accumulate(rho.begin(), rho.end(), 0.) * fine.weight();
    // The signed compensation already includes the nuclei.
    auto total = rho;
    for (std::size_t i = 0; i < compensation.gidx.size(); ++i)
    {
        for (auto k = compensation.off[i]; k < compensation.off[i + 1]; ++k)
        {
            total[compensation.gidx[i]] += compensation.fv[k] * q[compensation.fu[k]];
        }
    }
    auto grid = solve_poisson(fine, total);
    for (std::size_t i = 0; i < compensation.gidx.size(); ++i)
    {
        const double v = fine.weight() * grid.v_r[compensation.gidx[i]];
        for (auto k = compensation.off[i]; k < compensation.off[i + 1]; ++k)
        {
            dual[compensation.fu[k]] += compensation.fv[k] * v;
        }
    }
    const double exc = add_smooth_xc(fine, rho, grid.v_r);
    energy += grid.e_hartree + exc;
    // For n=a*r, a=(Tr(PS)-sum M_0)/integral(r), the first variation is
    // a <v-mean, dr> + mean (Tr(S dP)-sum dM_0), mean=<v,n>/integral(n).
    const double mean =
        smooth_charge == 0.
            ? 0.
            : fine.weight() * std::inner_product(rho.begin(), rho.end(), grid.v_r.begin(), 0.) / smooth_charge;
    for (auto& v : grid.v_r)
    {
        v = scale * (v - mean);
    }
    const auto smooth = multigrid_integrate_veff(grids, products, nb, grid.v_r, eps);
    hamiltonian = core;
    for (int i = 0; i < nb; ++i)
    {
        for (int j = 0; j < nb; ++j)
        {
            hamiltonian(i, j) += smooth[i * nb + j] + mean * overlap_matrix(i, j);
        }
    }
    for (std::size_t i = 0; i < centers.size(); ++i)
    {
        dual[modes * i] -= mean / std::sqrt(4 * std::numbers::pi);
        centers[i].integrate(std::span(dual).subspan(modes * i, modes), hamiltonian);
    }
    // The density varies in the symmetric subspace. The derivative
    // there is (F+F^T)/2 even when the two windows differ by screening.
    double skew = 0.;
    for (int i = 0; i < nb; ++i)
    {
        for (int j = 0; j < i; ++j)
        {
            skew = std::max(skew, std::abs(hamiltonian(i, j) - hamiltonian(j, i)));
            const double v = 0.5 * (hamiltonian(i, j) + hamiltonian(j, i));
            hamiltonian(i, j) = hamiltonian(j, i) = v;
        }
    }
    if (ATV::detail::environment("ATV_GPW_TRACE"))
    {
        ATV_INFO_CAT("gpw", "GAPW core={:.12f} grid J={:.12f} XC={:.12f} asymmetry={:.3e}",
                     std::inner_product(core.begin(), core.end(), density.begin(), 0.), grid.e_hartree, exc, skew);
    }
    return energy;
}
} // namespace ATV::cpu::gpw::internal
