/// @file src/cpu/gpw/internal/gpw_forces.cpp
/// @brief Analytic GPW forces (see header).
///
/// The derivatives of the matrix elements sum over the lattice images like the
/// energy does, and the grid term uses the same collocation as the density of
/// the solver. With k points the matrices carry Bloch phases (see
/// internal/kpoints.h).

#include "atomiverse/cpu/gpw/internal/gpw_forces.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <numbers>
#include <span>
#include <stdexcept>
#include <vector>

#include "atomiverse/cpu/gpw/internal/collocate.h"
#include "atomiverse/cpu/gpw/internal/core_overlap.h"
#include "atomiverse/cpu/gpw/internal/dft_plus_u.h"
#include "atomiverse/cpu/gpw/internal/gamma_matrices.h"
#include "atomiverse/cpu/gpw/internal/geometry_dispersion.h"
#include "atomiverse/cpu/gpw/internal/gpw_geometry.h"
#include "atomiverse/cpu/gpw/internal/gth_integrals.h"
#include "atomiverse/cpu/gpw/internal/kpoints.h"
#include "atomiverse/cpu/gpw/internal/ks_grid_build.h"
#include "atomiverse/cpu/gpw/internal/local_pp.h"
#include "atomiverse/cpu/gpw/internal/multigrid.h"
#include "atomiverse/cpu/gpw/internal/one_electron.h"
#include "atomiverse/cpu/gpw/internal/periodic.h"
#include "atomiverse/cpu/gpw/internal/plus_u_shells.h"
#include "atomiverse/cpu/gpw/internal/spin_densities.h"
#include "atomiverse/cpu/gpw/internal/stage_timer.h"
#include "atomiverse/cpu/linalg/matrix.h"

#include <xtensor-blas/xlinalg.hpp>
#include <xtensor/views/xview.hpp>

namespace ATV::cpu::gpw::internal
{

namespace
{

using linalg::RealMatrix;
using Cplx = std::complex<double>;
using Forces = std::vector<std::array<double, 3>>; ///< [Hartree/Bohr] per atom.

/// The +U shells whose occupation changes when a basis function moves against
/// another one. The two centers of a net population move together.
PlusUShells moving_shells(const std::vector<GpwAtom>& atoms, std::vector<PlusU> plus_u)
{
    std::erase_if(plus_u, [](const PlusU& u) { return u.projector == PlusUProjector::NetMulliken; });
    return plus_u_shells(atoms, plus_u);
}

} // namespace

// d φ / d(center_k) = 2α φ_{l_k+1} − l_k φ_{l_k−1}  (Gaussian center derivative).
GridBasisFunction deriv_bf(const GridBasisFunction& bf, int k)
{
    GridBasisFunction d;
    d.reserve(bf.size() * 2);
    for (const auto& p : bf)
    {
        GridPrimitive up = p;
        up.l[k] += 1;
        up.coeff = p.coeff * 2.0 * p.alpha;
        d.push_back(up);
        if (p.l[k] > 0)
        {
            GridPrimitive dn = p;
            dn.coeff = p.coeff * (-static_cast<double>(p.l[k]));
            dn.l[k] -= 1;
            d.push_back(dn);
        }
    }
    return d;
}

namespace
{

/// c ⟨a|V|b⟩ summed over the pseudopotential centers, added to @p sum. Each
/// center counts at its image nearest to the center of the product a·b.
void add_pseudopotential(const Prim& a, const Prim& b, double c, const std::vector<const GpwAtom*>& centers,
                         const double L[3], bool periodic, bool with_local, bool with_nonlocal, double& sum)
{
    const double g = a.alpha + b.alpha;
    double product[3];
    for (int d = 0; d < 3; ++d)
        product[d] = (a.alpha * a.center[d] + b.alpha * b.center[d]) / g;
    for (const GpwAtom* atom : centers)
    {
        double at[3];
        for (int d = 0; d < 3; ++d)
        {
            at[d] = atom->pos[d];
            if (periodic && L[d] > 0.0)
                at[d] -= L[d] * std::nearbyint((atom->pos[d] - product[d]) / L[d]);
        }
        if (with_local && !atom->cloc.empty())
            sum += c * gth_local_sr(a, b, at, atom->rloc, atom->cloc);
        if (!with_nonlocal)
            continue;
        for (const auto& channel : atom->nonlocal)
            sum += c * gth_nonlocal(a, b, at, channel);
    }
}

/// Lattice vectors T with |a − b − T| ≤ reach, for the image counts @p m.
std::vector<std::array<int, 3>> images_in_reach(const double a[3], const double b[3], const double L[3], const int m[3],
                                                double reach)
{
    std::vector<std::array<int, 3>> images;
    for (int tx = -m[0]; tx <= m[0]; ++tx)
    {
        for (int ty = -m[1]; ty <= m[1]; ++ty)
        {
            for (int tz = -m[2]; tz <= m[2]; ++tz)
            {
                const double dx = a[0] - b[0] - tx * L[0];
                const double dy = a[1] - b[1] - ty * L[1];
                const double dz = a[2] - b[2] - tz * L[2];
                if (dx * dx + dy * dy + dz * dz <= reach * reach)
                    images.push_back({tx, ty, tz});
            }
        }
    }
    return images;
}

GridPrimitive shifted(GridPrimitive p, const std::array<int, 3>& image, const double L[3])
{
    for (int d = 0; d < 3; ++d)
        p.center[d] += image[d] * L[d];
    return p;
}

} // namespace

double vpp_images(const GridBasisFunction& a, const GridBasisFunction& b, const std::vector<const GpwAtom*>& centers,
                  const double L[3], const int m[3], double reach, bool with_local, bool with_nonlocal)
{
    if (centers.empty() || a.empty() || b.empty())
        return 0.0;
    const bool periodic = m[0] != 0 || m[1] != 0 || m[2] != 0;
    const auto images = images_in_reach(a[0].center, b[0].center, L, m, reach);
    double sum = 0.0;
    for (const GridPrimitive& pa : a)
    {
        for (const GridPrimitive& pb : b)
        {
            const double c = pa.coeff * pb.coeff;
            if (c == 0.0)
                continue;
            for (const auto& image : images)
            {
                add_pseudopotential(gaussian_of(pa), gaussian_of(shifted(pb, image, L)), c, centers, L, periodic,
                                    with_local, with_nonlocal, sum);
            }
        }
    }
    return sum;
}

std::vector<const GpwAtom*> vpp_centers(const std::vector<GpwAtom>& atoms, bool analytic_loc)
{
    std::vector<const GpwAtom*> centers;
    for (const auto& atom : atoms)
    {
        if (!atom.nonlocal.empty() || (analytic_loc && !atom.cloc.empty()))
            centers.push_back(&atom);
    }
    return centers;
}

namespace
{

/// Derivatives of the basis functions with respect to their own centers.
struct BasisGradient
{
    std::vector<int> owner;                                  ///< Atom of each function.
    std::vector<std::array<GridBasisFunction, 3>> functions; ///< dφ/dR per axis.
    std::vector<std::array<double, 3>> radii;                ///< Their radii [Bohr].
    int images[3];                                           ///< Images that cover every pair below.

    BasisGradient(const GpwGeometry& geometry, const GpwDft& cfg)
        : functions(geometry.ao.basis.size()), radii(geometry.ao.basis.size())
    {
        for (std::size_t a = 0; a < geometry.atoms.size(); ++a)
            owner.insert(owner.end(), geometry.atoms[a].basis.size(), static_cast<int>(a));
        double largest = 0.0;
        for (std::size_t u = 0; u < functions.size(); ++u)
        {
            for (int d = 0; d < 3; ++d)
            {
                functions[u][d] = deriv_bf(geometry.ao.basis[u], d);
                radii[u][d] = basis_function_radius(functions[u][d], cfg.eps_default());
                largest = std::max(largest, radii[u][d]);
            }
        }
        // A derivative reaches farther than its function, so the images of the
        // energy do not cover it.
        const double rmax = geometry.ao.rmax;
        pair_image_counts(geometry.cell.data(), !cfg.nonperiodic(), std::max(2.0 * rmax, largest + rmax), images);
    }
};

/// Potentials of the density @p rho.
GpwWorkspace grid_potentials(const GpwGeometry& geometry, const GpwDft& cfg, const GridDensity& rho)
{
    std::vector<double> v_local;
    const auto n_ion =
        ionic_density(geometry.grid, geometry.atoms, !cfg.nonperiodic(), cfg.local_pp_on_grid() ? &v_local : nullptr);
    const auto nonlocal = nonlocal_correlation(cfg.dispersion());
    GpwWorkspace potentials;
    if (rho.spin_resolved())
    {
        auto ks = ks_grid_build_uks(geometry.grid, rho.channel(0), rho.channel(1), n_ion, v_local, cfg.xc(),
                                    cfg.nonperiodic(), nonlocal);
        potentials.v_es = std::move(ks.v_es);
        potentials.veff_a = std::move(ks.veff_a);
        potentials.veff_b = std::move(ks.veff_b);
    }
    else
    {
        auto ks = ks_grid_build_rks(geometry.grid, rho.total(), n_ion, v_local, cfg.xc(), cfg.nonperiodic(), nonlocal);
        potentials.v_es = std::move(ks.v_es);
        potentials.veff = std::move(ks.veff);
    }
    return potentials;
}

/// Whether @p workspace holds the potentials of a solve on this grid.
bool has_potentials(const GpwWorkspace& workspace, std::size_t npts, bool uks)
{
    return workspace.v_es.size() == npts &&
           (uks ? workspace.veff_a.size() == npts && workspace.veff_b.size() == npts : workspace.veff.size() == npts);
}

/// Effective potential of channel @p s.
const std::vector<double>& effective_potential(const GpwWorkspace& potentials, bool uks, int s)
{
    if (!uks)
        return potentials.veff;
    return s == 0 ? potentials.veff_a : potentials.veff_b;
}

void subtract(Forces& forces, const Forces& gradient)
{
    for (std::size_t a = 0; a < forces.size(); ++a)
    {
        for (int d = 0; d < 3; ++d)
            forces[a][d] -= gradient[a][d];
    }
}

/// Forces of the ions in the electrostatic potential, and the terms that
/// depend on the atoms alone.
void add_ion_forces(const GpwGeometry& geometry, const GpwDft& cfg, const std::vector<double>& v_es,
                    const GridDensity& rho, Forces& forces)
{
    const bool periodic = !cfg.nonperiodic();
    add_ionic_grid_forces(geometry.grid, geometry.atoms, periodic, v_es,
                          cfg.local_pp_on_grid() ? &rho.total() : nullptr, forces);
    add_core_overlap_forces(make_core_overlap_model(geometry.atoms, geometry.cell.data(), periodic), forces);
    require_fixed_volumes(cfg.dispersion());
    add_geometry_dispersion_forces(geometry.atoms, geometry.cell, periodic, cfg.dispersion(), forces);
}

// ── Γ point ─────────────────────────────────────────────────────────────────

/// Densities of a state at Γ.
struct GammaState
{
    const RealMatrix* P[2];        ///< Per channel; the second one is null for a closed shell.
    const RealMatrix& W;           ///< Energy-weighted density of all electrons [Hartree].
    const GpwWorkspace* workspace; ///< Potentials of this state, or null.
    [[nodiscard]] bool uks() const { return P[1] != nullptr; }
    [[nodiscard]] int spins() const { return uks() ? 2 : 1; }
};

/// W with the +U term folded in. The occupations depend on the geometry
/// through S, so at fixed P the +U energy changes by Tr[M dS] with
/// M = ½(V P + P V). The matrix W − M then carries it in the overlap term.
RealMatrix overlap_weights(const GpwGeometry& geometry, const GpwDft& cfg, const GammaState& state, const int images[3])
{
    RealMatrix W = state.W;
    const PlusUShells shells = moving_shells(geometry.atoms, cfg.plus_u());
    if (shells.empty())
        return W;
    const auto& ao = geometry.ao;
    const int nb = ao.nb();
    RealMatrix S = xt::zeros<double>({nb, nb});
    for (int mu = 0; mu < nb; ++mu)
    {
        for (int nu = 0; nu < nb; ++nu)
        {
            S(mu, nu) = overlap(ao.basis[mu], ao.basis[nu], geometry.cell.data(), images, ao.radii[mu] + ao.radii[nu]);
        }
    }
    for (int s = 0; s < state.spins(); ++s)
    {
        // A closed shell is two equal channels with half the density each.
        const RealMatrix P = state.uks() ? *state.P[s] : RealMatrix(0.5 * *state.P[0]);
        subtract_dftu_pulay(W, P, S, state.uks() ? 1.0 : 2.0, shells.tags, shells.z_of_atom, shells.slots,
                            shells.z_keys);
    }
    return W;
}

/// Overlap, kinetic and analytic local terms: 2 Σ_ν W dS − P dT − P dV.
void add_pulay_forces(const GpwGeometry& geometry, const BasisGradient& gradient, const RealMatrix& P,
                      const RealMatrix& W, bool analytic_local, Forces& forces)
{
    const auto& basis = geometry.ao.basis;
    const auto& radii = geometry.ao.radii;
    const double* cell = geometry.cell.data();
    const int nb = geometry.ao.nb();
    std::vector<const GpwAtom*> centers;
    for (const auto& atom : geometry.atoms)
    {
        if (analytic_local && !atom.cloc.empty())
            centers.push_back(&atom);
    }
    const auto local = [&](int mu, int nu, int d, const std::vector<const GpwAtom*>& at) {
        return 2.0 * P(mu, nu) *
               vpp_images(gradient.functions[mu][d], basis[nu], at, cell, gradient.images,
                          gradient.radii[mu][d] + radii[nu], true, false);
    };
    const auto moved_function = [&](int mu, int d) {
        double f = 0.0;
        for (int nu = 0; nu < nb; ++nu)
        {
            double s = 0.0;
            double t = 0.0;
            contracted_ST_periodic(gradient.functions[mu][d], basis[nu], cell, gradient.images,
                                   gradient.radii[mu][d] + radii[nu], s, t);
            f += 2.0 * W(mu, nu) * s;
            f -= 2.0 * P(mu, nu) * t;
            if (analytic_local)
                f -= local(mu, nu, d, centers);
        }
        return f;
    };
    // Translating a local potential reverses both derivatives of the functions.
    const auto moved_potential = [&](const GpwAtom& atom, int d) {
        double f = 0.0;
        for (int mu = 0; mu < nb; ++mu)
        {
            for (int nu = 0; nu < nb; ++nu)
                f += local(mu, nu, d, {&atom});
        }
        return f;
    };
    // One task per function or atom and axis; the sums below run in a fixed
    // order, so the result does not depend on the number of threads.
    Forces of_function(nb);
#pragma omp parallel for collapse(2) schedule(dynamic, 1)
    for (int mu = 0; mu < nb; ++mu)
    {
        for (int d = 0; d < 3; ++d)
            of_function[mu][d] = moved_function(mu, d);
    }
    for (int mu = 0; mu < nb; ++mu)
    {
        for (int d = 0; d < 3; ++d)
            forces[gradient.owner[mu]][d] += of_function[mu][d];
    }
    if (!analytic_local)
        return;
    const int na = static_cast<int>(geometry.atoms.size());
#pragma omp parallel for collapse(2) schedule(static, 1)
    for (int a = 0; a < na; ++a)
    {
        for (int d = 0; d < 3; ++d)
        {
            if (!geometry.atoms[a].cloc.empty())
                forces[a][d] += moved_potential(geometry.atoms[a], d);
        }
    }
}

/// Grid term on the compact table of a single grid. Each task collocates the
/// three derivatives of one function: all of them at once would need several
/// times the memory of the table itself.
Forces compact_grid_forces(const GpwGeometry& geometry, const BasisGradient& gradient, const GammaState& state,
                           const std::vector<std::vector<double>>& P, const GpwWorkspace& potentials, double eps,
                           bool periodic)
{
    const auto& cbg = geometry.cbg;
    const int nb = geometry.ao.nb();
    const double weight = geometry.grid.weight();
    std::vector<long> active(static_cast<std::size_t>(geometry.grid.npts()), -1);
    for (std::size_t a = 0; a < cbg.gidx.size(); ++a)
        active[cbg.gidx[a]] = static_cast<long>(a);

    // Σ_s v_s(g) Σ_ν P_s(u,ν) χ_ν(g)
    const auto potential_density = [&](int u, long g, long a) {
        double sum = 0.0;
        for (int s = 0; s < state.spins(); ++s)
        {
            const double* row = &P[s][static_cast<std::size_t>(u) * nb];
            double p_chi = 0.0;
            for (std::size_t i = cbg.off[a]; i < cbg.off[a + 1]; ++i)
                p_chi += row[cbg.fu[i]] * cbg.fv[i];
            sum += effective_potential(potentials, state.uks(), s)[g] * p_chi;
        }
        return sum;
    };
    Forces of_function(nb, {0.0, 0.0, 0.0});
#pragma omp parallel for schedule(dynamic, 1)
    for (int u = 0; u < nb; ++u)
    {
        const auto& functions = gradient.functions[u];
        const CompactBasisGrid table =
            build_compact_basis_grid(geometry.grid, {functions[0], functions[1], functions[2]}, periodic, eps);
        for (std::size_t p = 0; p < table.gidx.size(); ++p)
        {
            const long g = table.gidx[p];
            if (active[g] < 0)
                continue; // Every function is zero here.
            const double v = potential_density(u, g, active[g]);
            for (std::size_t i = table.off[p]; i < table.off[p + 1]; ++i)
                of_function[u][table.fu[i]] -= 2.0 * weight * table.fv[i] * v;
        }
    }
    return of_function;
}

/// Force of the effective potential on the basis functions.
void add_grid_forces(const GpwGeometry& geometry, const GpwDft& cfg, const BasisGradient& gradient,
                     const GammaState& state, const std::vector<std::vector<double>>& P, const GpwWorkspace& potentials,
                     Forces& forces)
{
    const double eps = cfg.eps_default();
    const int nb = geometry.ao.nb();
    if (geometry.cbg.npts == 0)
    {
        for (int s = 0; s < state.spins(); ++s)
        {
            subtract(forces, multigrid_density_center_gradient(geometry.product_grid, geometry.products, nb, P[s],
                                                               effective_potential(potentials, state.uks(), s),
                                                               gradient.owner, static_cast<int>(forces.size()), eps));
        }
        return;
    }
    const Forces of_function =
        geometry.cbg.tiles.empty()
            ? compact_grid_forces(geometry, gradient, state, P, potentials, eps, !cfg.nonperiodic())
            : panel_forces(geometry.grid, geometry.cbg, gradient.functions, P[0], potentials.veff, eps);
    for (int u = 0; u < nb; ++u)
    {
        for (int d = 0; d < 3; ++d)
            forces[gradient.owner[u]][d] += of_function[u][d];
    }
}

/// Forces at a fixed electronic state.
Forces gamma_forces(const GpwGeometry& geometry, const GpwDft& cfg, const GammaState& state)
{
    const int nb = geometry.ao.nb();
    const auto fits = [nb](const RealMatrix& m) {
        return std::cmp_equal(m.shape(0), nb) && std::cmp_equal(m.shape(1), nb);
    };
    if (!fits(*state.P[0]) || !fits(state.W) || (state.uks() && !fits(*state.P[1])))
        throw std::invalid_argument("GPW forces: a density matrix does not match the basis");
    const bool product_grid = geometry.cbg.npts == 0 && !geometry.product_grid.levels.empty();
    if (!product_grid && geometry.cbg.npts != geometry.grid.npts())
        throw std::logic_error("GPW forces need the basis functions on the grid");
    StageTimer timer("[gpw forces]");

    const BasisGradient gradient(geometry, cfg);
    const RealMatrix W = overlap_weights(geometry, cfg, state, gradient.images);
    std::vector<std::vector<double>> P;
    P.reserve(state.spins());
    for (int s = 0; s < state.spins(); ++s)
        P.push_back(to_rows(*state.P[s]));
    const GridDensity rho(state.spins(), [&](int s) {
        return product_grid
                   ? multigrid_collocate_rho(geometry.product_grid, geometry.products, nb, P[s], cfg.eps_default())
                   : collocate_density(geometry.cbg, nb, P[s]);
    });
    // A density that did not come from a solve has no potentials to take.
    const bool solved = state.workspace != nullptr && has_potentials(*state.workspace, rho.total().size(), state.uks());
    if (product_grid && state.workspace != nullptr && !solved)
        throw std::logic_error("GPW forces on product grids need the potentials of the solve");
    const GpwWorkspace rebuilt = solved ? GpwWorkspace{} : grid_potentials(geometry, cfg, rho);
    const GpwWorkspace& potentials = solved ? *state.workspace : rebuilt;
    timer.mark("setup");

    Forces forces(geometry.atoms.size(), {0.0, 0.0, 0.0});
    const RealMatrix total = state.uks() ? RealMatrix(*state.P[0] + *state.P[1]) : *state.P[0];
    add_nonlocal_kb_k_forces(geometry, gradient.functions, gradient.owner, std::span<const RealMatrix>(&total, 1),
                             kBuildScreen, forces);
    add_pulay_forces(geometry, gradient, total, W, !cfg.local_pp_on_grid(), forces);
    timer.mark("matrices");
    add_grid_forces(geometry, cfg, gradient, state, P, potentials, forces);
    timer.mark("grid");
    add_ion_forces(geometry, cfg, potentials.v_es, rho, forces);
    timer.mark("ions");
    if (state.workspace != nullptr)
        state.workspace->add_d2_forces(forces);
    return forces;
}

// ── k points ────────────────────────────────────────────────────────────────

/// Phase factors exp(2πi κ·T) of one lattice image per k point.
void bloch_phases(const std::vector<electronic::KPoint>& kpoints, const std::array<int, 3>& image,
                  std::vector<Cplx>& phases)
{
    phases.clear();
    for (const electronic::KPoint& k : kpoints)
    {
        const double arg =
            2.0 * std::numbers::pi * (k.frac[0] * image[0] + k.frac[1] * image[1] + k.frac[2] * image[2]);
        phases.emplace_back(std::cos(arg), std::sin(arg));
    }
}

/// Overlap and kinetic matrix elements of one pair for every k point.
struct BlochPair
{
    std::vector<Cplx> s;
    std::vector<Cplx> t;
    std::vector<Cplx> phases;

    void evaluate(const GridBasisFunction& a, const GridBasisFunction& b, const double L[3], const int m[3],
                  double reach, const std::vector<electronic::KPoint>& kpoints, const OrbitalSupport& support)
    {
        s.assign(kpoints.size(), Cplx(0, 0));
        t.assign(kpoints.size(), Cplx(0, 0));
        if (a.empty() || b.empty())
            return;
        for (const auto& image : images_in_reach(a[0].center, b[0].center, L, m, reach))
        {
            double s_image = 0.0;
            double t_image = 0.0;
            add_image_(a, b, image, L, support, s_image, t_image);
            bloch_phases(kpoints, image, phases);
            for (std::size_t k = 0; k < kpoints.size(); ++k)
            {
                s[k] += phases[k] * s_image;
                t[k] += phases[k] * t_image;
            }
        }
    }

  private:
    static void add_image_(const GridBasisFunction& a, const GridBasisFunction& b, const std::array<int, 3>& image,
                           const double L[3], const OrbitalSupport& support, double& s_sum, double& t_sum)
    {
        double r2 = 0.0;
        for (int d = 0; d < 3; ++d)
        {
            const double x = a[0].center[d] - b[0].center[d] - image[d] * L[d];
            r2 += x * x;
        }
        for (const GridPrimitive& pa : a)
        {
            for (const GridPrimitive& pb : b)
            {
                if (!support.radii.empty())
                {
                    const double r = support.radius(pa) + support.radius(pb);
                    if (r2 > r * r)
                        continue;
                }
                double s_pair = 0.0;
                double t_pair = 0.0;
                prim_ST(pa, shifted(pb, image, L), s_pair, t_pair);
                s_sum += s_pair;
                t_sum += t_pair;
            }
        }
    }
};

/// Subtract the +U term from the energy-weighted densities (see
/// `overlap_weights`), with occupations averaged over the k points.
void subtract_plus_u(const GpwGeometry& geometry, const GpwDft& cfg, const BlochDensities& densities,
                     const int images[3], std::vector<CplxMatrix>& W)
{
    const PlusUShells shells = moving_shells(geometry.atoms, cfg.plus_u());
    if (shells.empty())
        return;
    std::vector<CplxMatrix> S;
    std::vector<CplxMatrix> T;
    build_overlap_kinetic_k(geometry.ao.basis, geometry.ao.radii, geometry.cell.data(), images, kBuildScreen,
                            geometry.kpoints, S, T, cfg.local_pp_on_grid() ? 0 : cfg.eps_default());
    std::vector<double> weights;
    weights.reserve(geometry.kpoints.size());
    for (const electronic::KPoint& k : geometry.kpoints)
        weights.push_back(k.weight);
    const auto fold = [&](const std::vector<CplxMatrix>& P, double scale) {
        subtract_dftu_pulay_k(W, P, S, weights, scale, shells.tags, shells.z_of_atom, shells.slots, shells.z_keys);
    };
    if (densities.spins() == 2)
    {
        fold(densities.channel(0), 1.0);
        fold(densities.channel(1), 1.0);
        return;
    }
    // A closed shell is two equal channels with half the density each.
    std::vector<CplxMatrix> half;
    for (const CplxMatrix& P : densities.total())
        half.emplace_back(0.5 * P);
    fold(half, 2.0);
}

/// Overlap and kinetic terms: 2 Σ_k w_k Re Σ_ν (W* dS − P* dT).
void add_bloch_pulay_forces(const GpwGeometry& geometry, const GpwDft& cfg, const BasisGradient& gradient,
                            const std::vector<CplxMatrix>& P, const std::vector<CplxMatrix>& W, Forces& forces)
{
    const auto& basis = geometry.ao.basis;
    const auto& radii = geometry.ao.radii;
    const auto& kpoints = geometry.kpoints;
    const int nb = geometry.ao.nb();
    const OrbitalSupport support(basis, cfg.local_pp_on_grid() ? 0 : cfg.eps_default());
    const auto force_of = [&](int mu, int d, BlochPair& pair) {
        const double radius = cfg.local_pp_on_grid() ? gradient.radii[mu][d] : radii[mu];
        double f = 0.0;
        for (int nu = 0; nu < nb; ++nu)
        {
            pair.evaluate(gradient.functions[mu][d], basis[nu], geometry.cell.data(), gradient.images,
                          radius + radii[nu], kpoints, support);
            for (std::size_t k = 0; k < kpoints.size(); ++k)
            {
                f += 2.0 * kpoints[k].weight * std::real(std::conj(W[k](mu, nu)) * pair.s[k]);
                f -= 2.0 * kpoints[k].weight * std::real(std::conj(P[k](mu, nu)) * pair.t[k]);
            }
        }
        return f;
    };
    Forces of_function(nb);
#pragma omp parallel
    {
        BlochPair pair;
#pragma omp for collapse(2) schedule(dynamic)
        for (int mu = 0; mu < nb; ++mu)
        {
            for (int d = 0; d < 3; ++d)
                of_function[mu][d] = force_of(mu, d, pair);
        }
    }
    for (int mu = 0; mu < nb; ++mu)
    {
        for (int d = 0; d < 3; ++d)
            forces[gradient.owner[mu]][d] += of_function[mu][d];
    }
}

/// Grid term of one k point on a single grid:
/// −2 w_k Σ_g w Σ_s v_s Re[dχ_u (P_s χ†)_u].
/// @param chi Basis functions per grid point.
/// @param dchi Their derivatives, three per function.
void add_bloch_grid_forces(const GpwGeometry& geometry, const BlochDensities& densities, const GpwWorkspace& potentials,
                           const std::vector<int>& owner, std::size_t k, const std::vector<Cplx>& chi,
                           const std::vector<Cplx>& dchi, Forces& forces)
{
    const int nb = geometry.ao.nb();
    const long npts = geometry.grid.npts();
    const int spins = densities.spins();
    const double weight = geometry.grid.weight();
    // Σ_s v_s P_s χ† at one grid point.
    const auto potential_density = [&](long g, std::vector<Cplx>& y) {
        const Cplx* v = chi.data() + static_cast<std::size_t>(g) * nb;
        std::ranges::fill(y, Cplx(0, 0));
        for (int s = 0; s < spins; ++s)
        {
            const double potential = effective_potential(potentials, spins == 2, s)[g] * weight;
            const CplxMatrix& P = densities.channel(s)[k];
            for (int mu = 0; mu < nb; ++mu)
            {
                Cplx sum(0, 0);
                for (int nu = 0; nu < nb; ++nu)
                    sum += P(mu, nu) * std::conj(v[nu]);
                y[mu] += potential * sum;
            }
        }
    };
#pragma omp parallel
    {
        Forces local(forces.size(), {0.0, 0.0, 0.0});
        std::vector<Cplx> y(nb);
#pragma omp for schedule(static) nowait
        for (long g = 0; g < npts; ++g)
        {
            potential_density(g, y);
            const Cplx* dv = dchi.data() + static_cast<std::size_t>(g) * nb * 3;
            for (int u = 0; u < nb; ++u)
            {
                for (int d = 0; d < 3; ++d)
                    local[owner[u]][d] += 2.0 * geometry.kpoints[k].weight * std::real(dv[u * 3 + d] * y[u]);
            }
        }
#pragma omp critical
        subtract(forces, local);
    }
}

/// Forces of a converged solution on a k-point sampling. With smearing they
/// are the derivative of the free energy.
Forces bloch_forces(const GpwGeometry& geometry, const GpwDft& cfg, const GpwResult& scf, const GpwWorkspace& workspace)
{
    if (std::cmp_not_equal(scf.n_kpts, geometry.kpoints.size()) || cfg.nonperiodic())
        throw std::logic_error("GPW forces: the result does not belong to this k-point sampling");
    const bool product_grid = !geometry.product_grid.levels.empty();
    const auto& kbg = geometry.kbg;
    if (!product_grid && (kbg.panels.empty() ? kbg.chi.size() : kbg.panels.size()) != geometry.kpoints.size())
        throw std::logic_error("GPW forces need the Bloch functions on the grid");
    const double eps = cfg.eps_default();
    const int nb = geometry.ao.nb();

    const BlochDensities densities(geometry, cfg, scf, workspace);
    const bool uks = densities.spins() == 2;
    const BasisGradient gradient(geometry, cfg);
    std::vector<CplxMatrix> W = densities.energy_weighted();
    subtract_plus_u(geometry, cfg, densities, gradient.images, W);

    std::vector<std::vector<double>> cells[2];
    const GridDensity rho(densities.spins(),
                          [&](int s) { return bloch_density_on_grid(geometry, densities.channel(s), eps, cells[s]); });
    const bool solved = has_potentials(workspace, rho.total().size(), uks);
    if ((densities.accepted() || product_grid) && !solved)
        throw std::logic_error("GPW forces need the potentials of the solve");
    const GpwWorkspace rebuilt = solved ? GpwWorkspace{} : grid_potentials(geometry, cfg, rho);
    const GpwWorkspace& potentials = solved ? workspace : rebuilt;

    Forces forces(geometry.atoms.size(), {0.0, 0.0, 0.0});
    if (!cfg.local_pp_on_grid())
        add_local_k_forces(geometry, gradient.functions, gradient.owner, densities.total(), eps, forces);
    add_nonlocal_kb_k_forces(geometry, gradient.functions, gradient.owner, std::span(densities.total()), kBuildScreen,
                             forces, cfg.local_pp_on_grid() ? 0 : eps);
    add_bloch_pulay_forces(geometry, cfg, gradient, densities.total(), W, forces);
    if (product_grid)
    {
        for (int s = 0; s < densities.spins(); ++s)
        {
            subtract(forces,
                     multigrid_density_center_gradient_cells(geometry.product_grid, geometry.products, nb, cells[s],
                                                             effective_potential(potentials, uks, s), gradient.owner,
                                                             static_cast<int>(forces.size()), eps));
        }
    }
    else
    {
        std::vector<GridBasisFunction> derivatives;
        for (const auto& functions : gradient.functions)
            derivatives.insert(derivatives.end(), functions.begin(), functions.end());
        const auto table = build_kpoint_basis_grid(geometry.grid, derivatives, geometry.kpoints, eps);
        for (std::size_t k = 0; k < geometry.kpoints.size(); ++k)
        {
            const auto values = kbg.panels.empty() ? std::vector<Cplx>{} : kbg.unpack(k);
            const auto& chi = kbg.panels.empty() ? kbg.chi[k] : values;
            add_bloch_grid_forces(geometry, densities, potentials, gradient.owner, k, chi, table.chi[k], forces);
        }
    }
    add_ion_forces(geometry, cfg, potentials.v_es, rho, forces);
    workspace.add_d2_forces(forces);
    return forces;
}

} // namespace

/// Energy-weighted density W = Σ_i n_i ε_i c_i c_iᵀ for one spin channel.
RealMatrix energy_weighted_gamma(const RealMatrix& C, const std::vector<double>& eps, int n_occ, double occ)
{
    const int nb = static_cast<int>(C.shape(0));
    RealMatrix W = xt::zeros<double>({nb, nb});
    for (int i = 0; i < n_occ; ++i)
    {
        const double w = occ * eps[static_cast<std::size_t>(i)];
        for (int mu = 0; mu < nb; ++mu)
        {
            const double cmu = w * C(mu, i);
            for (int nu = 0; nu < nb; ++nu)
                W(mu, nu) += cmu * C(nu, i);
        }
    }
    return W;
}

std::vector<std::array<double, 3>> gpw_forces_from_scf(const GpwGeometry& geometry, const GpwDft& cfg,
                                                       const GpwResult& scf, const GpwWorkspace& workspace)
{
    if (!scf.converged)
        throw std::runtime_error("gpw_forces_from_scf: SCF did not converge");

    if (cfg.uses_kpath() || scf.n_kpts > 0)
        return bloch_forces(geometry, cfg, scf, workspace);

    if (scf.P.size() == 0 || scf.C.size() == 0 || scf.eps.empty())
        throw std::runtime_error("gpw_forces_from_scf: converged result missing P/C/eps");

    if (cfg.is_uks())
    {
        // W = Wα + Wβ with occupancy 1 per spin orbital.
        RealMatrix W = energy_weighted_gamma(scf.C, scf.eps, cfg.n_alpha(), 1.0);
        if (cfg.n_beta() > 0)
        {
            if (scf.C_beta.size() == 0 || scf.eps_beta.empty() || scf.P_beta.size() == 0)
            {
                throw std::runtime_error("gpw_forces_from_scf: UKS result "
                                         "missing β orbitals/density");
            }
            W += energy_weighted_gamma(scf.C_beta, scf.eps_beta, cfg.n_beta(), 1.0);
        }
        return gamma_forces(geometry, cfg, {{&scf.P, &scf.P_beta}, W, &workspace});
    }

    // Closed-shell RKS: W_μν = Σ_i 2 ε_i C_μi C_νi (occupied).
    const int n_occ = cfg.n_occ() > 0 ? cfg.n_occ() : static_cast<int>(scf.eps.size());
    RealMatrix W = energy_weighted_gamma(scf.C, scf.eps, n_occ, 2.0);
    return gamma_forces(geometry, cfg, {{&scf.P, nullptr}, W, &workspace});
}

std::vector<std::array<double, 3>> gpw_forces_at_density(const GpwGeometry& geometry, const GpwDft& cfg,
                                                         const linalg::RealMatrix& P, const linalg::RealMatrix& C_occ,
                                                         const linalg::RealMatrix& H, const GpwResult* matching_density,
                                                         const GpwWorkspace* workspace)
{
    if (cfg.is_uks())
    {
        throw std::invalid_argument("gpw_forces_at_density: UKS requires the dual-spin overload "
                                    "(P_a, C_a, H_a, P_b, C_b, H_b)");
    }
    const int nb = static_cast<int>(P.shape(0));
    const int no = static_cast<int>(C_occ.shape(1));
    if (static_cast<int>(C_occ.shape(0)) != nb)
        throw std::invalid_argument("gpw_forces_at_density: C_occ rows must equal AO dimension");
    if (static_cast<int>(H.shape(0)) != nb || static_cast<int>(H.shape(1)) != nb)
        throw std::invalid_argument("gpw_forces_at_density: H shape must be nb × nb");
    if (no < 1)
        throw std::invalid_argument("gpw_forces_at_density: C_occ has no occupied columns");

    // Off-BO energy-weighted density: W = 2 C (C† H C) C†
    // (at the SCF fixed point this recovers W = 2 C ε C†).
    const RealMatrix HC = xt::linalg::dot(H, C_occ);
    const RealMatrix Lambda = xt::linalg::dot(xt::transpose(C_occ), HC);
    const RealMatrix W = 2.0 * xt::linalg::dot(C_occ, xt::linalg::dot(Lambda, xt::transpose(C_occ)));
    if (matching_density && &P != &matching_density->P)
        throw std::invalid_argument("fixed-density force payload does not own P");
    return gamma_forces(geometry, cfg, {{&P, nullptr}, W, matching_density ? workspace : nullptr});
}

namespace
{
/// Off-BO energy-weighted density for one spin channel (occ=1):
/// W = C (C† H C) C†. Empty C (n_occ=0) → zero W.
RealMatrix energy_weighted_fixed(const RealMatrix& C, const RealMatrix& H, int nb)
{
    if (C.size() == 0 || static_cast<int>(C.shape(1)) < 1)
        return xt::zeros<double>({static_cast<std::size_t>(nb), static_cast<std::size_t>(nb)});
    const RealMatrix HC = xt::linalg::dot(H, C);
    const RealMatrix Lambda = xt::linalg::dot(xt::transpose(C), HC);
    return xt::linalg::dot(C, xt::linalg::dot(Lambda, xt::transpose(C)));
}
} // namespace

std::vector<std::array<double, 3>> gpw_forces_at_density(const GpwGeometry& geometry, const GpwDft& cfg,
                                                         const linalg::RealMatrix& P_a, const linalg::RealMatrix& C_a,
                                                         const linalg::RealMatrix& H_a, const linalg::RealMatrix& P_b,
                                                         const linalg::RealMatrix& C_b, const linalg::RealMatrix& H_b,
                                                         const GpwResult* matching_density,
                                                         const GpwWorkspace* workspace)
{
    if (!cfg.is_uks())
    {
        throw std::invalid_argument("gpw_forces_at_density (UKS): cfg is not UKS — use the RKS "
                                    "overload");
    }
    const int nb = static_cast<int>(P_a.shape(0));
    if (static_cast<int>(P_a.shape(1)) != nb || static_cast<int>(P_b.shape(0)) != nb ||
        static_cast<int>(P_b.shape(1)) != nb)
        throw std::invalid_argument("gpw_forces_at_density (UKS): P_a/P_b must be nb × nb");
    if (static_cast<int>(H_a.shape(0)) != nb || static_cast<int>(H_a.shape(1)) != nb ||
        static_cast<int>(H_b.shape(0)) != nb || static_cast<int>(H_b.shape(1)) != nb)
        throw std::invalid_argument("gpw_forces_at_density (UKS): H_a/H_b must be nb × nb");
    if (C_a.size() > 0 && static_cast<int>(C_a.shape(0)) != nb)
        throw std::invalid_argument("gpw_forces_at_density (UKS): C_a rows must equal nb");
    if (C_b.size() > 0 && static_cast<int>(C_b.shape(0)) != nb)
        throw std::invalid_argument("gpw_forces_at_density (UKS): C_b rows must equal nb");
    if (cfg.n_alpha() > 0 && (C_a.size() == 0 || static_cast<int>(C_a.shape(1)) != cfg.n_alpha()))
        throw std::invalid_argument("gpw_forces_at_density (UKS): C_a must be nb × n_alpha");
    if (cfg.n_beta() > 0 && (C_b.size() == 0 || static_cast<int>(C_b.shape(1)) != cfg.n_beta()))
        throw std::invalid_argument("gpw_forces_at_density (UKS): C_b must be nb × n_beta");

    RealMatrix W = energy_weighted_fixed(C_a, H_a, nb);
    W += energy_weighted_fixed(C_b, H_b, nb);
    if (matching_density && (&P_a != &matching_density->P || &P_b != &matching_density->P_beta))
        throw std::invalid_argument("fixed-density UKS payload does not own both densities");
    return gamma_forces(geometry, cfg, {{&P_a, &P_b}, W, matching_density ? workspace : nullptr});
}

} // namespace ATV::cpu::gpw::internal
