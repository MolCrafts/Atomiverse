/// @file src/cpu/gpw/internal/gamma_matrices.cpp
/// @brief Lattice sums of the analytic matrices at Γ (see header).
#include "atomiverse/cpu/gpw/internal/gamma_matrices.h"

#include <algorithm>
#include <cmath>
#include <utility>

#include "atomiverse/core/internal/environment.h"
#include "atomiverse/cpu/device/chunked_range.h"
#include "atomiverse/cpu/gpw/internal/one_electron.h"

namespace ATV::cpu::gpw::internal
{
namespace
{

using linalg::RealMatrix;

/// Points sorted into the bins of the cell. A query visits the points of the
/// bins within a radius, each one once, instead of all points.
class PointBins
{
  public:
    /// @param cell Orthorhombic edges [Bohr].
    /// @param width Smallest bin edge [Bohr].
    PointBins(const double cell[3], double width, bool periodic) : periodic_(periodic)
    {
        // One bin per axis turns every query into a scan of all points, to
        // check that the bins lose nothing.
        if (ATV::detail::environment("ATV_GPW_NOCELLS") != nullptr)
            width = 1e30;
        std::size_t total = 1;
        for (int d = 0; d < 3; ++d)
        {
            cell_[d] = cell[d];
            bins_[d] = std::max(1, static_cast<int>(std::floor(cell_[d] / width)));
            width_[d] = cell_[d] / bins_[d];
            total *= static_cast<std::size_t>(bins_[d]);
        }
        points_.resize(total);
    }

    void insert(int index, const double x[3])
    {
        points_[bin_(axis_bin_(x[0], 0), axis_bin_(x[1], 1), axis_bin_(x[2], 2))].push_back(index);
    }

    template <class Visit>
    void query(const double center[3], double radius, Visit visit) const
    {
        AxisBins axes[3];
        for (int d = 0; d < 3; ++d)
            axes[d] = bins_near_(center[d], radius, d);
        for (int i = 0; i < axes[0].count; ++i)
        {
            for (int j = 0; j < axes[1].count; ++j)
            {
                for (int k = 0; k < axes[2].count; ++k)
                {
                    for (const int p : points_[bin_(axes[0].bin[i], axes[1].bin[j], axes[2].bin[k])])
                        visit(p);
                }
            }
        }
    }

  private:
    static constexpr int kMaxAxisBins = 256;
    struct AxisBins
    {
        int bin[kMaxAxisBins];
        int count = 0;
        void add(int b)
        {
            if (count < kMaxAxisBins)
                bin[count++] = b;
        }
    };

    [[nodiscard]] std::size_t bin_(int i, int j, int k) const
    {
        return (static_cast<std::size_t>(i) * bins_[1] + j) * bins_[2] + k;
    }

    [[nodiscard]] int axis_bin_(double x, int d) const
    {
        if (periodic_ && cell_[d] > 0.0)
            x -= cell_[d] * std::floor(x / cell_[d]);
        return std::min(bins_[d] - 1, std::max(0, static_cast<int>(x / width_[d])));
    }

    [[nodiscard]] AxisBins bins_near_(double x, double radius, int d) const
    {
        AxisBins near;
        const int center = axis_bin_(x, d);
        const int n = bins_[d];
        // One more bin than the radius covers: both positions are rounded down.
        const int span = static_cast<int>(std::ceil(radius / width_[d])) + 1;
        if (!periodic_)
        {
            for (int b = std::max(0, center - span); b <= std::min(n - 1, center + span); ++b)
                near.add(b);
        }
        else if (2 * span + 1 >= n)
        {
            for (int b = 0; b < n; ++b)
                near.add(b);
        }
        else
        {
            for (int t = -span; t <= span; ++t)
                near.add(((center + t) % n + n) % n);
        }
        return near;
    }

    bool periodic_;
    double cell_[3];
    int bins_[3];
    double width_[3];
    std::vector<std::vector<int>> points_;
};

double widest_projector(const GpwAtom& atom)
{
    double r = 0.0;
    for (const auto& channel : atom.nonlocal)
        r = std::max(r, channel.r);
    return r;
}

double widest_potential(const GpwAtom& atom) { return std::max(atom.rloc, widest_projector(atom)); }

/// Call visit(t) for every lattice image with |t_d| ≤ m[d].
template <class Visit>
void for_each_image(const int m[3], Visit visit)
{
    for (int x = -m[0]; x <= m[0]; ++x)
    {
        for (int y = -m[1]; y <= m[1]; ++y)
        {
            for (int z = -m[2]; z <= m[2]; ++z)
            {
                const int t[3] = {x, y, z};
                visit(t);
            }
        }
    }
}

/// The atoms as centers of the analytic local potential.
struct LocalPotential
{
    const std::vector<GpwAtom>& atoms;
    const double* cell;
    bool periodic;
    PointBins bins;
    double widest = 0.0; ///< Largest width of any atom [Bohr].

    LocalPotential(const std::vector<GpwAtom>& centers, const double* edges, bool repeats)
        : atoms(centers), cell(edges), periodic(repeats), bins(edges, 3.0, repeats)
    {
        for (std::size_t a = 0; a < atoms.size(); ++a)
        {
            bins.insert(static_cast<int>(a), atoms[a].pos);
            widest = std::max(widest, widest_potential(atoms[a]));
        }
    }

    /// Visit c ⟨p|V|q⟩ of one atom at the image nearest to the product center P,
    /// unless its largest possible magnitude is below the screen.
    template <class Visit>
    void visit_atom(int index, const Prim& p, const Prim& q, const double P[3], double bound, double c,
                    Visit visit) const
    {
        const auto& atom = atoms[index];
        if (atom.cloc.empty())
            return;
        const double width = widest_potential(atom);
        const double kappa = 1.0 / (2.0 * width * width);
        const double g = p.alpha + q.alpha;
        double center[3];
        double distance2 = 0.0;
        for (int d = 0; d < 3; ++d)
        {
            center[d] = atom.pos[d];
            if (cell[d] > 0.0 && periodic)
                center[d] -= cell[d] * std::nearbyint((atom.pos[d] - P[d]) / cell[d]);
            const double e = P[d] - center[d];
            distance2 += e * e;
        }
        if (bound * std::exp(-(g * kappa / (g + kappa)) * distance2) < kBuildScreen)
            return;
        visit(index, c * gth_local_sr(p, q, center, atom.rloc, atom.cloc));
    }

    /// Visit c ⟨p|V|q⟩ for the atoms near the product of p and q.
    template <class Visit>
    void visit_pair(const GridPrimitive& bra, const GridPrimitive& ket, double c, Visit visit) const
    {
        const double a = bra.alpha;
        const double b = ket.alpha;
        const double g = a + b;
        double separation2 = 0.0;
        double P[3];
        for (int d = 0; d < 3; ++d)
        {
            const double diff = bra.center[d] - ket.center[d];
            separation2 += diff * diff;
            P[d] = (a * bra.center[d] + b * ket.center[d]) / g;
        }
        const double bound = std::abs(c) * std::exp(-a * b / g * separation2);
        if (bound < kBuildScreen)
            return;
        const Prim p = gaussian_of(bra);
        const Prim q = gaussian_of(ket);
        // The widest potential decays slowest, so no atom outside this radius
        // passes its own screen.
        const double kappa = 1.0 / (2.0 * widest * widest);
        const double radius = std::sqrt(std::max(0.0, std::log(bound / kBuildScreen) * (g + kappa) / (g * kappa)));
        bins.query(P, radius, [&](int atom) { visit_atom(atom, p, q, P, bound, c, visit); });
    }

    /// ⟨μ|V|ν⟩ with the ket summed over its images. The potential is short, so
    /// each atom needs only the image nearest to the product.
    template <class Visit>
    void for_each_term(const GridBasisFunction& mu, const GridBasisFunction& nu, const int m[3], double reach,
                       Visit visit) const
    {
        for (const GridPrimitive& p : mu)
        {
            for (const GridPrimitive& q : nu)
            {
                const double c = p.coeff * q.coeff;
                if (c == 0.0)
                    continue;
                for_each_image(m, [&](const int t[3]) {
                    const double shift[3] = {t[0] * cell[0], t[1] * cell[1], t[2] * cell[2]};
                    const double x = mu[0].center[0] - nu[0].center[0] - shift[0];
                    const double y = mu[0].center[1] - nu[0].center[1] - shift[1];
                    const double z = mu[0].center[2] - nu[0].center[2] - shift[2];
                    if (x * x + y * y + z * z > reach * reach)
                        return;
                    GridPrimitive image = q;
                    for (int d = 0; d < 3; ++d)
                        image.center[d] += shift[d];
                    visit_pair(p, image, c, visit);
                });
            }
        }
    }
};

/// Position of every projector (channel, m, i) of one atom in a flat list.
struct ProjectorSlots
{
    const std::vector<GthNonlocalChannel>& channels;
    std::vector<int> first; ///< First slot of each channel.
    int count = 0;

    explicit ProjectorSlots(const GpwAtom& atom) : channels(atom.nonlocal)
    {
        for (const auto& channel : channels)
        {
            first.push_back(count);
            count += (2 * channel.l + 1) * channel.nproj;
        }
    }

    /// overlaps += c ⟨g|projector⟩.
    void add_overlaps(const Prim& g, const double center[3], double c, std::vector<double>& overlaps) const
    {
        for (std::size_t k = 0; k < channels.size(); ++k)
        {
            const auto& channel = channels[k];
            int slot = first[k];
            for (int m = 0; m <= 2 * channel.l; ++m)
            {
                for (int i = 1; i <= channel.nproj; ++i)
                    overlaps[slot++] += c * gth_projector_overlap(g, center, channel.l, i, channel.r, m);
            }
        }
    }

    /// Multiply by the coupling matrix h of each channel.
    [[nodiscard]] std::vector<double> couple(const std::vector<double>& overlaps) const
    {
        std::vector<double> coupled(overlaps.size(), 0.0);
        for (std::size_t k = 0; k < channels.size(); ++k)
        {
            const auto& channel = channels[k];
            for (int m = 0; m <= 2 * channel.l; ++m)
            {
                const int base = first[k] + m * channel.nproj;
                for (int i = 0; i < channel.nproj; ++i)
                {
                    double s = 0.0;
                    for (int j = 0; j < channel.nproj; ++j)
                        s += channel.hij(i, j) * overlaps[base + j];
                    coupled[base + i] = s;
                }
            }
        }
        return coupled;
    }
};

/// The nonlocal matrix of one atom on the basis functions that reach it.
struct AtomBlock
{
    std::vector<int> functions;
    std::vector<double> values; ///< Row-major square over `functions`.
};

AtomBlock nonlocal_block(const GpwAtom& atom, const GpwAoBasis& ao, const double cell[3], const PointBins& bins)
{
    AtomBlock block;
    const ProjectorSlots slots(atom);
    const double projector_reach = widest_projector(atom) * std::sqrt(2.0 * std::log(1.0 / kBuildScreen));
    std::vector<std::vector<double>> overlaps;
    std::vector<std::vector<double>> coupled;
    bins.query(atom.pos, ao.rmax + projector_reach, [&](int mu) {
        const double reach = ao.radii[mu] + projector_reach;
        std::vector<double> o(static_cast<std::size_t>(slots.count), 0.0);
        bool reaches = false;
        for (const GridPrimitive& p : ao.basis[mu])
        {
            if (p.coeff == 0.0)
                continue;
            for_each_image(ao.mimg, [&](const int t[3]) {
                Prim g = gaussian_of(p);
                double distance2 = 0.0;
                for (int d = 0; d < 3; ++d)
                {
                    g.center[d] += t[d] * cell[d];
                    const double e = g.center[d] - atom.pos[d];
                    distance2 += e * e;
                }
                if (distance2 > reach * reach)
                    return;
                slots.add_overlaps(g, atom.pos, p.coeff, o);
                reaches = true;
            });
        }
        if (!reaches)
            return;
        block.functions.push_back(mu);
        coupled.push_back(slots.couple(o));
        overlaps.push_back(std::move(o));
    });
    const std::size_t n = block.functions.size();
    block.values.resize(n * n);
    for (std::size_t i = 0; i < n; ++i)
    {
        for (std::size_t j = 0; j < n; ++j)
        {
            double s = 0.0;
            for (std::size_t t = 0; t < overlaps[i].size(); ++t)
                s += overlaps[i][t] * coupled[j][t];
            block.values[i * n + j] = s;
        }
    }
    return block;
}

/// Add the separable (Kleinman-Bylander) nonlocal potential
///   V(μ,ν) = Σ_A Σ_{l,m} Σ_{ij} ⟨μ|A,l,m,i⟩ h^l_ij ⟨A,l,m,j|ν⟩.
/// The projections are taken once per function and atom, not per pair.
void add_nonlocal(RealMatrix& V, const GpwAoBasis& ao, const std::vector<GpwAtom>& atoms, const double cell[3],
                  const PointBins& bins)
{
    const int n_atoms = static_cast<int>(atoms.size());
    std::vector<AtomBlock> blocks(atoms.size());
#pragma omp parallel for schedule(dynamic, 1)
    for (int a = 0; a < n_atoms; ++a)
    {
        if (!atoms[a].nonlocal.empty())
            blocks[a] = nonlocal_block(atoms[a], ao, cell, bins);
    }
    // Adding in the order of the atoms keeps the sum the same for any thread
    // schedule.
    for (const AtomBlock& block : blocks)
    {
        const std::size_t n = block.functions.size();
        for (std::size_t i = 0; i < n; ++i)
        {
            for (std::size_t j = 0; j < n; ++j)
                V(block.functions[i], block.functions[j]) += block.values[i * n + j];
        }
    }
}

/// Bins of the basis function centers. Two functions overlap only within the
/// sum of their radii, so a row visits its neighbors instead of all functions.
PointBins bin_functions(const GpwAoBasis& ao, const double cell[3], bool periodic)
{
    PointBins bins(cell, ao.rmax, periodic);
    for (int i = 0; i < ao.nb(); ++i)
    {
        if (!ao.basis[i].empty())
            bins.insert(i, ao.basis[i][0].center);
    }
    return bins;
}

/// Call visit(i, j, reach) for every pair with a Gaussian product above the
/// screen. The product bounds the overlap, the kinetic energy and the
/// potential alike. Rows run in parallel.
template <class Visit>
void for_each_pair(const GpwAoBasis& ao, const double cell[3], bool periodic, const PointBins& bins, Visit visit)
{
    const int n = ao.nb();
#pragma omp parallel for schedule(dynamic, 8)
    for (int i = 0; i < n; ++i)
    {
        if (ao.basis[i].empty())
            continue;
        bins.query(ao.basis[i][0].center, ao.radii[i] + ao.rmax, [&](int j) {
            if (!(pair_overlap_bound(ao.basis[i], ao.basis[j], cell, periodic) < kGammaPairScreen))
                visit(i, j, ao.radii[i] + ao.radii[j]);
        });
    }
}

} // namespace

GammaMatrices gamma_matrices(const GpwAoBasis& ao, const std::vector<GpwAtom>& atoms, const double cell[3],
                             bool periodic, bool local_on_grid)
{
    const int n = ao.nb();
    GammaMatrices m{xt::zeros<double>({n, n}), xt::zeros<double>({n, n}), xt::zeros<double>({n, n})};
    const LocalPotential local(atoms, cell, periodic);
    const PointBins bins = bin_functions(ao, cell, periodic);
    for_each_pair(ao, cell, periodic, bins, [&](int i, int j, double reach) {
        contracted_ST_periodic(ao.basis[i], ao.basis[j], cell, ao.mimg, reach, m.S(i, j), m.T(i, j));
        if (!local_on_grid)
        {
            double sum = 0.0;
            local.for_each_term(ao.basis[i], ao.basis[j], ao.mimg, reach, [&](int, double term) { sum += term; });
            m.V_pseudo(i, j) = sum;
        }
    });
    add_nonlocal(m.V_pseudo, ao, atoms, cell, bins);
    return m;
}

void add_local_gamma_forces(const GpwGeometry& geometry, std::span<const std::array<GridBasisFunction, 3>> derivatives,
                            std::span<const std::array<double, 3>> radii, std::span<const int> owner,
                            const int images[3], const linalg::RealMatrix& density,
                            std::vector<std::array<double, 3>>& forces)
{
    const auto& ao = geometry.ao;
    const bool periodic = images[0] != 0 || images[1] != 0 || images[2] != 0;
    const LocalPotential local(geometry.atoms, geometry.cell.data(), periodic);
    // Each surviving derivative integral contributes once to each moving center.
    // Fixed chunks bound scratch space and preserve the sum order at any thread count.
    const device::ChunkedRange rows(ao.nb(), device::block_reduce_chunks(forces.size() * sizeof(forces.front())));
    using Forces = std::vector<std::array<double, 3>>;
    std::vector<Forces> partial(rows.chunks(), Forces(forces.size()));
#pragma omp parallel for schedule(dynamic, 1)
    for (long chunk = 0; chunk < rows.chunks(); ++chunk)
    {
        auto& delta = partial[chunk];
        for (long mu = rows.begin(chunk); mu < rows.end(chunk); ++mu)
        {
            const int bra = owner[mu];
            for (int nu = 0; nu < ao.nb(); ++nu)
            {
                const double weight = 2.0 * density(mu, nu);
                if (weight == 0.0)
                    continue;
                for (int d = 0; d < 3; ++d)
                {
                    // Translational invariance gives ∂_C V = −(∂_A + ∂_B) V.
                    // Symmetry of P accounts for the ket in the factor two.
                    local.for_each_term(derivatives[mu][d], ao.basis[nu], images, radii[mu][d] + ao.radii[nu],
                                        [&](int center, double term) {
                                            if (center == bra)
                                                return;
                                            const double f = weight * term;
                                            delta[bra][d] -= f;
                                            delta[center][d] += f;
                                        });
                }
            }
        }
    }
    for (const auto& delta : partial)
    {
        for (std::size_t a = 0; a < forces.size(); ++a)
        {
            for (int d = 0; d < 3; ++d)
                forces[a][d] += delta[a][d];
        }
    }
}

RealMatrix gamma_overlap(const GpwAoBasis& ao, const double cell[3], bool periodic)
{
    const int n = ao.nb();
    RealMatrix S = xt::zeros<double>({n, n});
    for_each_pair(ao, cell, periodic, bin_functions(ao, cell, periodic), [&](int i, int j, double reach) {
        S(i, j) = overlap(ao.basis[i], ao.basis[j], cell, ao.mimg, reach);
    });
    return S;
}

} // namespace ATV::cpu::gpw::internal
