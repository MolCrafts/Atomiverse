/// @file Dual Gaussian expansion of the orbital neighborhood (Lippert, Hutter
/// and Parrinello, Theor. Chem. Acc. 103, 124–140, 1999).
#include "atomiverse/cpu/gpw/internal/gapw_projection.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/gpw/basis_data/gapw_tables.h"
#include "atomiverse/cpu/gpw/internal/one_electron.h"
#include "atomiverse/cpu/gpw/internal/product_collint.h"
#include "atomiverse/cpu/linalg/internal/blas.h"
#include <algorithm>
#include <cmath>
#include <numbers>
#include <xtensor-blas/xlinalg.hpp>

namespace ATV::cpu::gpw::internal
{
using linalg::RealMatrix;
using linalg::internal::gemm;

double GapwSpecies::radius(int z) { return z == 1 ? 1.2 : 0.8 * units::kAngstromInBohr; }

double GapwSpecies::threshold(int z, int l, double eps)
{
    const double r = radius(z);
    return (l * std::log(r) - std::log(eps)) / (r * r);
}

GapwSpecies::GapwSpecies(const GpwAtom& atom, double compensation)
    : kind{atom.z, {}, atom.z_val, 0.5 / (atom.rloc * atom.rloc), compensation, 2}, soft(atom.basis)
{
    const auto& basis = basis_data::dzvp_all(static_cast<molrs::Element>(atom.z)).orbitals;
    std::vector<int> offsets;
    int n = 0;
    for (const auto& set : basis.sets)
    {
        for (double a : set.exps)
        {
            offsets.push_back(n);
            kind.shells.emplace_back(set.lmin, a);
            n += 2 * set.lmin + 1;
        }
    }
    local = std::make_shared<GapwLocal>(kind, 160);
    const int nb = static_cast<int>(atom.basis.size());
    onsite = xt::zeros<double>({n, nb});
    diffuse = xt::zeros<double>({n, nb});
    projectors.resize(n);
    projector_radii.resize(n);
    radii.resize(nb);
    for (int i = 0; i < nb; ++i)
    {
        for (const auto& p : atom.basis[i])
        {
            radii[i].push_back(gaussian_tail_radius(p.coeff, p.alpha, atom.basis_l[i], 1e-6));
        }
    }

    // Each segmented contraction multiplies one solid harmonic. Recover the
    // scale in normalized Y_lm from its first Cartesian monomial. Never
    // renormalize after dropping tight primitives from the smooth basis.
    int column = 0;
    int shell = 0;
    for (const auto& set : basis.sets)
    {
        const int l = set.lmin;
        const auto harmonics = real_spherical_harmonics_normalized(l);
        const double limit = std::min(100., threshold(atom.z, l, 1e-6));
        for (int m = 0; m <= 2 * l; ++m, ++column)
        {
            auto& orbital = soft[column];
            const auto& harmonic = harmonics[m];
            for (int k = 0; k < set.nexp(); ++k)
            {
                const double scale = orbital[k * harmonic.size()].coeff / harmonic.front().coeff;
                onsite(offsets[shell + k] + m, column) = scale;
                if (set.exps[k] <= limit)
                {
                    diffuse(offsets[shell + k] + m, column) = scale;
                }
            }
            std::erase_if(orbital, [limit](const auto& p) { return p.alpha > limit; });
        }
        shell += set.nexp();
    }
    dualize(offsets);
}

void GapwSpecies::dualize(std::span<const int> offsets)
{
    const int shell = static_cast<int>(offsets.size());
    // The isolated functions have an exact on-site expansion and no
    // translated projector. For each remaining l block invert A_ij =
    // int r^(2l+2) exp(-(b_i+a_j)r^2) dr using the truncated SVD.
    for (int l = 0; l <= 2; ++l)
    {
        std::vector<int> active;
        for (int k = 0; k < shell; ++k)
        {
            if (kind.shells[k].first == l && kind.shells[k].second < threshold(kind.atomic_number, l, 1e-12))
            {
                active.push_back(k);
            }
        }
        const int size = static_cast<int>(active.size());
        if (!size)
        {
            continue;
        }
        const auto harmonics = real_spherical_harmonics_normalized(l);
        const double start = threshold(kind.atomic_number, l, 1e-6);
        const double ratio = size > 3 ? std::min(2., std::pow(80. / start, 1. / (size - 1))) : 2.;
        std::vector<double> exponents(size);
        RealMatrix metric = xt::zeros<double>({size, size});
        for (int i = 0; i < size; ++i)
        {
            exponents[i] = start * std::pow(ratio, i);
            for (int j = 0; j < size; ++j)
            {
                metric(i, j) =
                    0.5 * std::tgamma(l + 1.5) / std::pow(exponents[i] + kind.shells[active[j]].second, l + 1.5);
            }
        }
        auto [u, sigma, vt] = xt::linalg::svd(metric, false);
        for (int i = 0; i < size; ++i)
        {
            for (int j = 0; j < size; ++j)
            {
                double weight = 0;
                for (int k = 0; k < size; ++k)
                {
                    if (sigma(k) >= 1e-8)
                    {
                        weight += vt(k, j) * u(i, k) / sigma(k);
                    }
                }
                const double support = gaussian_tail_radius(1., exponents[i], l, 1e-6);
                for (int m = 0; m <= 2 * l; ++m)
                {
                    for (const auto& t : harmonics[m])
                    {
                        projector_radii[offsets[active[j]] + m].push_back(support);
                        projectors[offsets[active[j]] + m].push_back(
                            {exponents[i], {0, 0, 0}, {t.lx, t.ly, t.lz}, t.coeff * weight});
                    }
                }
            }
        }
    }
}

GapwProjection::GapwProjection(const GapwSpecies& species, int nb, int offset) : local(species.local)
{
    const int n = local->count();
    hard = xt::zeros<double>({n, nb});
    soft = xt::zeros<double>({n, nb});
    for (std::size_t j = 0; j < species.onsite.shape(1); ++j)
    {
        for (int i = 0; i < n; ++i)
        {
            hard(i, offset + j) = species.onsite(i, j);
            soft(i, offset + j) = species.diffuse(i, j);
        }
    }
    product.resize(hard.shape());
    op.resize({hard.shape(0), hard.shape(0)});
    h.resize(n * (n + 1) / 2);
    s.resize(h.size());
    vh.resize(h.size());
    vs.resize(h.size());
}

// Dualization amplifies some distant primitives. Screen each term
// against its radial support before accumulating the translated map.
void GapwProjection::add_image(const GapwSpecies& species, const GridPrimitive& primitive, int column,
                               double separation)
{
    for (int a = 0; a < local->count(); ++a)
    {
        double value = 0;
        for (std::size_t u = 0; u < species.projectors[a].size(); ++u)
        {
            if (separation <= species.projector_radii[a][u])
                value += prim_overlap(species.projectors[a][u], primitive);
        }
        hard(a, column) += value;
        soft(a, column) += value;
    }
}

void GapwProjection::project(const RealMatrix& density, std::span<double> moments)
{
    const int n = local->count();
    const int nb = static_cast<int>(hard.shape(1));
    const auto branch = [&](const RealMatrix& map, std::vector<double>& triangle, std::vector<double>& potential) {
        gemm('N', 'N', n, nb, nb, 1., map.data(), n, density.data(), nb, 0., product.data(), n);
        gemm('N', 'T', n, n, nb, 1., product.data(), n, map.data(), n, 0., op.data(), n);
        int k = 0;
        for (int i = 0; i < n; ++i)
        {
            for (int j = 0; j <= i; ++j)
            {
                triangle[k++] = op(i, j);
            }
        }
        return local->xc().evaluate(triangle, potential, scratch);
    };
    exc = branch(hard, h, vh) - branch(soft, s, vs);
    center_ = local->hartree(h, s, scratch, moments, vh, vs);
}

void GapwProjection::integrate(std::span<const double> dual, RealMatrix& fock)
{
    local->add_grid_adjoint(dual, vh, vs);
    const int n = local->count();
    const int nb = static_cast<int>(hard.shape(1));
    const auto branch = [&](const RealMatrix& map, const std::vector<double>& triangle, double sign) {
        int k = 0;
        for (int i = 0; i < n; ++i)
        {
            for (int j = 0; j <= i; ++j)
            {
                op(i, j) = op(j, i) = sign * triangle[k++];
            }
        }
        gemm('N', 'N', n, nb, n, 1., op.data(), n, map.data(), n, 0., product.data(), n);
        gemm('T', 'N', nb, nb, n, 1., map.data(), n, product.data(), n, 1., fock.data(), nb);
    };
    branch(hard, vh, 1.);
    branch(soft, vs, -1.);
}
} // namespace ATV::cpu::gpw::internal
