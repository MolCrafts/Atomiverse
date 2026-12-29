/// @file cpu/gpw/internal/gpw_stress.cpp
/// @brief GPW cell stress at a fixed density, and by converged finite
///        differences.
///
/// At the solution, the derivative of the total energy with respect to a
/// strain is the one of
///
///   L(ε) = Tr P (T + V_pp) + E_es[ρ_P] + E_xc[ρ_P] + E_disp + E_U − Tr W S
///
/// at fixed density matrix P and energy-weighted density W, with every other
/// quantity taken in the strained cell at fixed fractional coordinates
/// (Hellmann-Feynman and Pulay terms). `gpw_stress_at_state_impl` evaluates L
/// at ±h per axis without a new solve. With k points L is summed over them.
/// This is the Gaussian form of the cell theorem of Nielsen and Martin,
/// Phys. Rev. B 32, 3780 (1985).
///
/// `gpw_stress_fd_impl` converges the energy at ±h instead, as a check.
///
/// The cell is orthorhombic, so the shear components are 0.
/// σ_aa = −(1/Ω) ∂E/∂ε_aa.

#include "atomiverse/cpu/gpw/internal/gpw_stress.h"

#include <array>
#include <complex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/gpw/internal/collocate.h"
#include "atomiverse/cpu/gpw/internal/core_overlap.h"
#include "atomiverse/cpu/gpw/internal/dft_plus_u.h"
#include "atomiverse/cpu/gpw/internal/gamma_matrices.h"
#include "atomiverse/cpu/gpw/internal/geometry_dispersion.h"
#include "atomiverse/cpu/gpw/internal/gpw_forces.h"
#include "atomiverse/cpu/gpw/internal/gpw_geometry.h"
#include "atomiverse/cpu/gpw/internal/kpoints.h"
#include "atomiverse/cpu/gpw/internal/local_pp.h"
#include "atomiverse/cpu/gpw/internal/mt_poisson.h"
#include "atomiverse/cpu/gpw/internal/multigrid.h"
#include "atomiverse/cpu/gpw/internal/one_electron.h"
#include "atomiverse/cpu/gpw/internal/plus_u_shells.h"
#include "atomiverse/cpu/gpw/internal/poisson_fft.h"
#include "atomiverse/cpu/gpw/internal/spin_densities.h"
#include "atomiverse/cpu/gpw/internal/vdw_df.h"
#include "atomiverse/cpu/gpw/internal/xc_grid.h"
#include "atomiverse/cpu/gpw/internal/xc_grid_gga.h"
#include "atomiverse/cpu/linalg/matrix.h"
#include "atomiverse/cpu/units/frame.h"

namespace ATV::cpu::gpw
{
namespace internal
{
namespace
{

using linalg::RealMatrix;

/// Cell with the edge @p axis scaled by @p s [Bohr].
std::array<double, 3> strained_cell(std::array<double, 3> cell, int axis, double s)
{
    cell[axis] *= s;
    return cell;
}

/// Atoms at fixed fractional coordinates in that cell.
std::vector<GpwAtom> strained_atoms(std::vector<GpwAtom> atoms, int axis, double s)
{
    for (auto& atom : atoms)
    {
        atom.pos[axis] *= s;
        for (auto& function : atom.basis)
        {
            for (auto& primitive : function)
                primitive.center[axis] *= s;
        }
    }
    return atoms;
}

/// Converged energy at @p atoms, started from the density of @p reference.
double scf_energy_ha(const std::vector<GpwAtom>& atoms, const GpwDft& method, const GpwResult& reference)
{
    GpwDft solver = GpwDftAccess::clone(method);
    GpwDftAccess::build(solver, atoms);
    const bool kpath = method.uses_kpath();
    const bool uks = method.is_uks();
    const GpwResult& r = GpwDftAccess::run(
        solver, atoms, nullptr, kpath ? nullptr : &reference.P, !kpath && uks ? &reference.P_beta : nullptr,
        kpath ? &reference.P_k : nullptr, kpath && uks ? &reference.P_k_beta : nullptr);
    if (!r.converged)
        throw std::runtime_error("gpw_stress_fd: SCF did not converge");
    return r.energy_ha;
}

/// Terms of L that depend on the density on the grid [Hartree].
struct GridEnergy
{
    double local = 0.0;
    double electrostatic = 0.0;
    double xc = 0.0;
    double dispersion = 0.0;
};

double xc_energy(const UniformGrid& grid, const GridDensity& rho, xc::XCType xc)
{
    using ATV::electronic::XcOrder;
    if (rho.spin_resolved())
    {
        return xc == xc::XCType::PADE
                   ? xc_grid_pade_lsd(grid, rho.channel(0), rho.channel(1)).e_xc
                   : xc_grid_gga_spin(grid, rho.channel(0), rho.channel(1), xc, XcOrder::Energy).e_xc;
    }
    return xc == xc::XCType::PADE ? xc_grid_pade(grid, rho.total()).e_xc
                                  : xc_grid_gga(grid, rho.total(), xc, XcOrder::Energy).e_xc;
}

GridEnergy grid_energy(const GpwGeometry& geometry, const GpwDft& cfg, const GridDensity& density)
{
    const auto& grid = geometry.grid;
    const auto& rho = density.total();
    const bool periodic = !cfg.nonperiodic();
    std::vector<double> v_local;
    const auto n_ion = ionic_density(grid, geometry.atoms, periodic, cfg.local_pp_on_grid() ? &v_local : nullptr);
    std::vector<double> charge(rho.size());
    for (std::size_t g = 0; g < rho.size(); ++g)
        charge[g] = rho[g] - n_ion[g];

    GridEnergy e;
    for (std::size_t g = 0; g < v_local.size(); ++g)
        e.local += rho[g] * v_local[g];
    e.local *= grid.weight();
    const PoissonResult es = periodic ? solve_poisson(grid, charge) : solve_poisson_mt(grid, charge);
    e.electrostatic = es.e_hartree - core_self_energy(geometry.atoms) +
                      core_overlap_energy(geometry.atoms, geometry.cell.data(), periodic);
    e.xc = xc_energy(grid, density, cfg.xc());
    const auto nonlocal = nonlocal_correlation(cfg.dispersion());
    e.dispersion = nonlocal ? nonlocal_vdw_on_grid(grid, rho, *nonlocal, /*potential=*/false).energy
                            : geometry_dispersion_energy(geometry.atoms, geometry.cell, periodic, cfg.dispersion());
    return e;
}

/// Terms of L from the matrices [Hartree].
struct MatrixEnergy
{
    double kinetic = 0.0;
    double pseudopotential = 0.0;
    double overlap = 0.0; ///< Tr W S.
    double plus_u = 0.0;
};

/// L from its terms. The constant part of Tr W S cancels in the difference of
/// two strains.
double lagrangian(const MatrixEnergy& m, const GridEnergy& g)
{
    return m.kinetic + m.pseudopotential + g.local + g.electrostatic + g.xc + g.dispersion + m.plus_u - m.overlap;
}

// ── k points ────────────────────────────────────────────────────────────────

double trace_of_product(const CplxMatrix& A, const CplxMatrix& B)
{
    double sum = 0.0;
    for (std::size_t i = 0; i < A.shape(0); ++i)
    {
        for (std::size_t j = 0; j < A.shape(1); ++j)
            sum += (A(i, j) * B(j, i)).real();
    }
    return sum;
}

/// +U energy with the occupations averaged over the k points.
double plus_u_energy_k(const GpwGeometry& geometry, const GpwDft& cfg, const BlochDensities& densities,
                       const std::vector<CplxMatrix>& S)
{
    const PlusUShells shells = plus_u_shells(geometry.atoms, cfg.plus_u());
    if (shells.empty())
        return 0.0;
    std::vector<double> weights;
    weights.reserve(geometry.kpoints.size());
    for (const electronic::KPoint& k : geometry.kpoints)
        weights.push_back(k.weight);
    const auto energy = [&](const std::vector<CplxMatrix>& P) {
        RealMatrix potential;
        return build_dftu_potential_k(P, S, weights, /*ik_begin=*/0, /*ik_stride=*/1, /*allreduce_occ=*/false,
                                      shells.tags, shells.z_of_atom, shells.slots, shells.z_keys, potential);
    };
    if (densities.spins() == 2)
        return energy(densities.channel(0)) + energy(densities.channel(1));
    // A closed shell is two equal channels with half the density each.
    std::vector<CplxMatrix> half;
    for (const CplxMatrix& P : densities.total())
        half.emplace_back(0.5 * P);
    return 2.0 * energy(half);
}

double bloch_lagrangian(const GpwGeometry& geometry, const GpwDft& cfg, const BlochDensities& densities)
{
    const auto& ao = geometry.ao;
    const auto& kpoints = geometry.kpoints;
    const double* cell = geometry.cell.data();
    const double eps = cfg.eps_default();
    const double orbital_eps = cfg.local_pp_on_grid() ? 0 : eps;
    const int nb = ao.nb();
    std::vector<CplxMatrix> S;
    std::vector<CplxMatrix> T;
    build_overlap_kinetic_k(ao.basis, ao.radii, cell, ao.mimg, kBuildScreen, kpoints, S, T, orbital_eps);
    std::vector<CplxMatrix> V(kpoints.size(), CplxMatrix(xt::zeros<std::complex<double>>({nb, nb})));
    add_nonlocal_kb_k(V, ao.basis, geometry.atoms, ao.radii, cell, ao.mimg, kBuildScreen, kpoints, orbital_eps);
    if (!cfg.local_pp_on_grid())
        add_local_k(V, ao.basis, geometry.atoms, cell, kpoints, eps);

    MatrixEnergy m;
    for (std::size_t k = 0; k < kpoints.size(); ++k)
    {
        const double w = kpoints[k].weight;
        m.kinetic += w * trace_of_product(densities.total()[k], T[k]);
        m.pseudopotential += w * trace_of_product(densities.total()[k], V[k]);
        m.overlap += w * trace_of_product(densities.energy_weighted()[k], S[k]);
    }
    m.plus_u = plus_u_energy_k(geometry, cfg, densities, S);
    const GridDensity rho(densities.spins(), [&](int s) {
        std::vector<std::vector<double>> cells;
        return bloch_density_on_grid(geometry, densities.channel(s), eps, cells);
    });
    return lagrangian(m, grid_energy(geometry, cfg, rho));
}

// ── Γ point ─────────────────────────────────────────────────────────────────

/// Densities of a state at Γ, per channel and with the energy weights summed.
struct GammaDensities
{
    std::vector<const RealMatrix*> P;
    RealMatrix total;
    RealMatrix energy_weighted;
};

GammaDensities gamma_densities(const GpwDft& cfg, const GpwResult& scf)
{
    const auto channel = [&](const RealMatrix& P, const RealMatrix& C, const std::vector<double>& eps, int n_occ,
                             double degeneracy) -> RealMatrix {
        const std::size_t nb = P.shape(0);
        if (P.size() == 0)
            throw std::runtime_error("GPW stress: the result has no density matrix");
        if (n_occ == 0)
            return xt::zeros<double>({nb, nb});
        if (C.shape(0) != nb || std::cmp_less(C.shape(1), n_occ) || std::cmp_less(eps.size(), n_occ))
            throw std::runtime_error("GPW stress: the result has no orbitals for its density matrix");
        return energy_weighted_gamma(C, eps, n_occ, degeneracy);
    };
    GammaDensities d;
    d.P.push_back(&scf.P);
    if (!cfg.is_uks())
    {
        d.energy_weighted = channel(scf.P, scf.C, scf.eps, cfg.n_occ(), 2.0);
        d.total = scf.P;
        return d;
    }
    d.P.push_back(&scf.P_beta);
    d.energy_weighted = channel(scf.P, scf.C, scf.eps, cfg.n_alpha(), 1.0);
    d.energy_weighted += channel(scf.P_beta, scf.C_beta, scf.eps_beta, cfg.n_beta(), 1.0);
    d.total = scf.P + scf.P_beta;
    return d;
}

/// Kinetic, pseudopotential and overlap terms. @p S receives the overlap when
/// it is not null.
MatrixEnergy gamma_matrix_energy(const GpwGeometry& geometry, const GpwDft& cfg, const GammaDensities& d, RealMatrix* S)
{
    const auto& ao = geometry.ao;
    const double* cell = geometry.cell.data();
    const bool analytic_local = !cfg.local_pp_on_grid();
    const auto centers = vpp_centers(geometry.atoms, analytic_local);
    const int nb = ao.nb();
    // Every row has its own sums, which are added in the order of the basis.
    std::vector<MatrixEnergy> rows(nb);
#pragma omp parallel for schedule(dynamic, 1)
    for (int mu = 0; mu < nb; ++mu)
    {
        for (int nu = 0; nu < nb; ++nu)
        {
            const double reach = ao.radii[mu] + ao.radii[nu];
            double s = 0.0;
            double t = 0.0;
            contracted_ST_periodic(ao.basis[mu], ao.basis[nu], cell, ao.mimg, reach, s, t);
            rows[mu].kinetic += d.total(mu, nu) * t;
            rows[mu].pseudopotential +=
                d.total(mu, nu) * vpp_images(ao.basis[mu], ao.basis[nu], centers, cell, ao.mimg, reach, analytic_local);
            rows[mu].overlap += d.energy_weighted(mu, nu) * s;
            if (S != nullptr)
                (*S)(mu, nu) = s;
        }
    }
    MatrixEnergy sum;
    for (const MatrixEnergy& row : rows)
    {
        sum.kinetic += row.kinetic;
        sum.pseudopotential += row.pseudopotential;
        sum.overlap += row.overlap;
    }
    return sum;
}

double gamma_lagrangian(const GpwGeometry& geometry, const GpwDft& cfg, const GammaDensities& d)
{
    const int nb = geometry.ao.nb();
    if (std::cmp_not_equal(d.total.shape(0), nb))
        throw std::invalid_argument("GPW stress: the density matrix does not match the basis");
    const PlusUShells shells = plus_u_shells(geometry.atoms, cfg.plus_u());
    RealMatrix S;
    if (!shells.empty())
        S = xt::zeros<double>({nb, nb});
    MatrixEnergy m = gamma_matrix_energy(geometry, cfg, d, shells.empty() ? nullptr : &S);
    if (!shells.empty())
    {
        const auto energy = [&](const RealMatrix& P) {
            return dft_plus_u_energy(P, S, shells.tags, shells.z_of_atom, shells.slots, shells.z_keys);
        };
        // A closed shell is two equal channels with half the density each.
        m.plus_u = d.P.size() == 2 ? energy(*d.P[0]) + energy(*d.P[1]) : 2.0 * energy(0.5 * *d.P[0]);
    }
    const GridDensity rho(static_cast<int>(d.P.size()), [&](int s) {
        const auto P = to_rows(*d.P[s]);
        return geometry.product_grid.levels.empty()
                   ? collocate_density(geometry.cbg, nb, P)
                   : multigrid_collocate_rho(geometry.product_grid, geometry.products, nb, P, cfg.eps_default());
    });
    return lagrangian(m, grid_energy(geometry, cfg, rho));
}

// ── Strain ──────────────────────────────────────────────────────────────────

void validate_stress_projector(const GpwDft& method)
{
    for (const auto& pu : method.plus_u())
    {
        if (pu.projector == PlusUProjector::NetMulliken)
            throw std::invalid_argument("Net Mulliken image strain is unsupported");
    }
}

void validate_stress_args(const std::vector<GpwAtom>& atoms, const std::array<double, 3>& cell, double h,
                          const std::array<bool, 3>& axes, const char* tag)
{
    if (atoms.empty())
        throw std::invalid_argument(std::string(tag) + ": empty atom list");
    if (!(h > 0.0) || !(h < 0.1))
        throw std::invalid_argument(std::string(tag) + ": strain step h out of range");
    if (!axes[0] && !axes[1] && !axes[2])
        throw std::invalid_argument(std::string(tag) + ": all axes masked");
    if (!(cell[0] * cell[1] * cell[2] > 0.0))
        throw std::invalid_argument(std::string(tag) + ": non-positive cell volume");
}

/// −(1/Ω) dE/dε per axis from E(axis, scale) at the scales 1 ± h.
template <class Energy>
std::array<double, 6> central_differences(const std::array<double, 3>& cell, double h, const std::array<bool, 3>& axes,
                                          const Energy& energy)
{
    const double volume = cell[0] * cell[1] * cell[2];
    std::array<double, 6> stress{};
    for (int axis = 0; axis < 3; ++axis)
    {
        if (!axes[axis])
            continue;
        const double plus = energy(axis, 1.0 + h);
        const double minus = energy(axis, 1.0 - h);
        stress[axis] = -(plus - minus) / (2.0 * h) / volume;
    }
    return stress;
}

/// The strained copy of @p geometry with the same kind of density tables.
GpwGeometry strained_geometry(const GpwGeometry& geometry, const GpwDft& method, int axis, double scale)
{
    const auto& levels = geometry.product_grid.levels;
    GpwGridTables tables = GpwGridTables::products;
    if (!geometry.kpoints.empty())
    {
        if (!method.local_pp_on_grid())
        {
            tables = GpwGridTables::screened_products;
        }
        else if (levels.empty())
        {
            tables = GpwGridTables::none;
        }
    }
    else if (geometry.cbg.npts > 0)
    {
        tables = GpwGridTables::compact;
    }
    GpwGeometry strained(strained_atoms(geometry.atoms, axis, scale), strained_cell(geometry.cell, axis, scale),
                         method.cutoff_ry(), method.eps_default(), !method.nonperiodic(), tables,
                         static_cast<int>(levels.size()), geometry.product_rel_cutoff, method.progression_factor(),
                         method.subgrid_cutoffs_ry(), method.commensurate(), method.mt_wrap_products());
    if (!geometry.kpoints.empty())
        strained.assemble_bloch_grid(geometry.kpoints, method.eps_default());
    return strained;
}

} // namespace

std::array<double, 6> gpw_stress_at_state_impl(const GpwGeometry& geometry, const GpwDft& method, const GpwResult& scf,
                                               const GpwWorkspace& workspace, double h, const std::array<bool, 3>& axes)
{
    validate_stress_projector(method);
    validate_stress_args(geometry.atoms, geometry.cell, h, axes, "gpw_stress");
    require_fixed_volumes(method.dispersion());
    if (!scf.converged)
        throw std::invalid_argument("gpw_stress: the given state did not converge, so its stress is not a derivative");

    const auto differences = [&](const auto& densities, const auto& energy) {
        return central_differences(geometry.cell, h, axes, [&](int axis, double scale) {
            return energy(strained_geometry(geometry, method, axis, scale), method, densities);
        });
    };
    auto stress = geometry.kpoints.empty()
                      ? differences(gamma_densities(method, scf), gamma_lagrangian)
                      : differences(BlochDensities(geometry, method, scf, workspace), bloch_lagrangian);
    workspace.add_d2_stress(stress, geometry.cell, axes);
    return stress;
}

std::array<double, 6> gpw_stress_fd_impl(const std::vector<GpwAtom>& atoms, const GpwDft& method, double h,
                                         const std::array<bool, 3>& axes, const linalg::RealMatrix* guess_C)
{
    validate_stress_projector(method);
    validate_stress_args(atoms, method.cell_bohr(), h, axes, "gpw_stress_fd");
    if (ATV::gpw::xdm_references(method.dispersion()))
        require_fixed_volumes(method.dispersion());

    // Every strained solve starts from the same converged reference with the
    // densities of both spins, so the result does not depend on the order.
    GpwDft reference_solver = GpwDftAccess::clone(method);
    GpwDftAccess::build(reference_solver, atoms);
    const GpwResult& reference = GpwDftAccess::run(reference_solver, atoms, guess_C);
    if (!reference.converged)
        throw std::runtime_error("gpw_stress_fd: reference SCF did not converge");
    return central_differences(method.cell_bohr(), h, axes, [&](int axis, double scale) {
        GpwDft strained = GpwDftAccess::clone(method);
        GpwDftAccess::set_cell(strained, strained_cell(method.cell_bohr(), axis, scale));
        return scf_energy_ha(strained_atoms(atoms, axis, scale), strained, reference);
    });
}

} // namespace internal

namespace
{
/// Unbuilt copy of `method` in the Frame's cell, plus the Frame's atoms.
std::pair<GpwDft, std::vector<internal::GpwAtom>> method_at_frame(const Frame& frame, const GpwDft& method)
{
    GpwDft m = internal::GpwDftAccess::clone(method);
    internal::GpwDftAccess::set_cell(m, internal::cell_from_box(frame.box));
    std::vector<internal::GpwAtom> atoms = internal::GpwDftAccess::atoms_from_frame(m, frame);
    return {std::move(m), std::move(atoms)};
}
} // namespace

std::array<double, 6> gpw_stress_fd(const Frame& frame, const GpwDft& method, double h, const std::array<bool, 3>& axes)
{
    if (units::needs_conversion(frame, "electronic"))
    {
        auto native = units::convert(frame, "electronic");
        auto result = gpw_stress_fd(native, method, h, axes);
        const auto source =
            units::PhysicalUnits::from_style(units::frame_profile(frame), units::reduced_reference(frame));
        const auto e = units::PhysicalUnits::from_style("electronic");
        const units::Conversion scale(e.energy() / (e.length() * e.length() * e.length()), source.pressure());
        for (auto& v : result)
            v = scale(v);
        return result;
    }
    auto [m, atoms] = method_at_frame(frame, method);
    std::array<double, 6> sigma = internal::gpw_stress_fd_impl(atoms, m, h, axes);
    for (double& v : sigma)
        v *= units::kHartreePerBohr3InEvPerAngstrom3;
    return sigma;
}

std::array<double, 6> GpwDft::calc_stress(Frame& frame)
{
    if (treatment_ == DensityTreatment::GAPW)
        throw std::logic_error("Frozen GAPW supports only calc_energy(frame)");
    internal::validate_stress_projector(*this);
    if (units::needs_conversion(frame, "electronic"))
    {
        const auto source =
            units::PhysicalUnits::from_style(units::frame_profile(frame), units::reduced_reference(frame));
        const auto e = units::PhysicalUnits::from_style("electronic");
        auto result = units::evaluate_in(frame, "electronic", [&](Frame& native) { return calc_stress(native); });
        const units::Conversion scale(e.energy() / (e.length() * e.length() * e.length()), source.pressure());
        for (auto& v : result)
            v = scale(v);
        return result;
    }
    const GpwResult& scf = calc_energy(std::as_const(frame));
    if (!scf.converged)
    {
        throw std::runtime_error("GpwDft::calc_stress: SCF did not converge — raise max_iter or "
                                 "loosen "
                                 "tol; a stress at an unconverged density is not a derivative of "
                                 "anything");
    }
    std::array<double, 6> sigma = internal::gpw_stress_at_state_impl(internal::GpwDftAccess::geometry(*this), *this,
                                                                     scf, workspace_, stress_strain_h(), stress_axes());
    // kStress is the extensive virial W = σΩ [eV] (core/frame_schema.h).
    const double vol = frame.box.volume();
    auto& st = frame.meta.get(kStress);
    for (std::size_t k = 0; k < 6; ++k)
    {
        sigma[k] *= units::kHartreePerBohr3InEvPerAngstrom3;
        st[k] = sigma[k] * vol;
    }
    frame.meta.get(kEnergy) = scf.energy_ha * units::kHartreeInEv;
    if (ATV::units::has_frame_units(frame))
    {
        const auto source = ATV::units::PhysicalUnits::from_style(ATV::units::frame_profile(frame),
                                                                  ATV::units::reduced_reference(frame));
        const auto native = ATV::units::PhysicalUnits::from_style("electronic");
        const ATV::units::Conversion pressure(native.pressure(), source.pressure());
        for (auto& value : sigma)
            value = pressure(value);
    }
    return sigma;
}

} // namespace ATV::cpu::gpw
