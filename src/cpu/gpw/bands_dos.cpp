/// @file cpu/gpw/bands_dos.cpp
/// @brief Band-structure and multi-k DOS post-processing on GPW.

#include "atomiverse/cpu/gpw/bands_dos.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "atomiverse/cpu/electronic/spectrum.h"
#include "atomiverse/cpu/gpw/internal/dft_plus_u.h"
#include "atomiverse/cpu/gpw/internal/gamma_matrices.h"
#include "atomiverse/cpu/gpw/internal/geometry_dispersion.h"
#include "atomiverse/cpu/gpw/internal/gpw_geometry.h"
#include "atomiverse/cpu/gpw/internal/gpw_workspace.h"
#include "atomiverse/cpu/gpw/internal/kpoints.h"
#include "atomiverse/cpu/gpw/internal/multigrid.h"
#include "atomiverse/cpu/units/frame.h"

namespace ATV::cpu::gpw
{

namespace
{

using internal::CplxMatrix;
using Cplx = std::complex<double>;

/// Gives a method other k points and takes them back at the end of the scope,
/// unless `keep` is called.
class KPointLoan
{
  public:
    KPointLoan(GpwDft& method, KSampling sampling)
        : method_(method), own_(internal::GpwDftAccess::exchange_k_points(method, std::move(sampling)))
    {
    }
    ~KPointLoan()
    {
        if (own_)
            internal::GpwDftAccess::exchange_k_points(method_, std::move(*own_));
    }
    KPointLoan(const KPointLoan&) = delete;
    KPointLoan& operator=(const KPointLoan&) = delete;
    KPointLoan(KPointLoan&&) = delete;
    KPointLoan& operator=(KPointLoan&&) = delete;

    void keep() { own_.reset(); }

  private:
    GpwDft& method_;
    std::optional<KSampling> own_;
};

bool is_gamma_mesh(const GpwDft& method)
{
    const auto* mesh = std::get_if<ATV::electronic::MonkhorstPack>(&method.k_points());
    return mesh != nullptr && mesh->mesh == std::array{1, 1, 1};
}

/// The points of a path. Their weights do not matter for a spectrum.
std::vector<electronic::KPoint> kpoints_from_frac(const std::vector<std::array<double, 3>>& kfrac)
{
    std::vector<electronic::KPoint> kpoints;
    kpoints.reserve(kfrac.size());
    for (const auto& k : kfrac)
        kpoints.push_back({{k[0], k[1], k[2]}, 1.0 / static_cast<double>(kfrac.size())});
    return kpoints;
}

void reject_unsupported(const GpwDft& m)
{
    if (m.nonperiodic())
    {
        throw std::invalid_argument("gpw::Bands: nonperiodic (MT) cells are not supported "
                                    "(need a periodic orthorhombic cell)");
    }
    if (m.ngrids() > 1)
    {
        throw std::invalid_argument("gpw::Bands: multigrid NSCF is not product yet "
                                    "(set_grid(1))");
    }
    // A geometry-only term shifts the SCF total once and has zero density derivative.
    if (internal::nonlocal_correlation(m.dispersion()))
    {
        throw std::invalid_argument("gpw::Bands: the frozen Hamiltonian does not include nonlocal correlation");
    }
    if (internal::needs_volumes(m.dispersion()))
    {
        throw std::invalid_argument("gpw::Bands: Hirshfeld volumes depend on the density. "
                                    "Use TS or MBD with hirshfeld=false for fixed free-atom volumes");
    }
}

/// Occupied orbitals per k point, of the fuller spin channel.
int occupied_bands(const GpwDft& m) { return m.is_uks() ? std::max(m.n_alpha(), m.n_beta()) : m.n_occ(); }

/// Refuse a band count that leaves out occupied orbitals.
void require_bands(const GpwDft& m, int n_bands)
{
    if (m.is_uks() && (m.n_alpha() < 1 || m.n_beta() < 1))
        throw std::invalid_argument("gpw::Bands::compute: UKS requires n_alpha, n_beta >= 1");
    if (n_bands < occupied_bands(m))
        throw std::invalid_argument("gpw::Bands::compute: n_bands must cover the occupied orbitals");
}

/// The Hamiltonians of a converged potential at k points of a path.
class PathHamiltonian
{
  public:
    PathHamiltonian(const GpwDft& method, const std::vector<electronic::KPoint>& path)
        : geometry_(internal::GpwDftAccess::geometry(method)), nb_(geometry_.ao.nb()),
          plus_u_(internal::GpwDftAccess::workspace(method).plus_u),
          net_(!method.plus_u().empty() && method.plus_u().front().projector == PlusUProjector::NetMulliken)
    {
        const auto& ao = geometry_.ao;
        const double* cell = geometry_.cell.data();
        const double eps = method.eps_default();
        const double orbital_eps = method.local_pp_on_grid() ? 0 : eps;
        internal::build_overlap_kinetic_k(ao.basis, ao.radii, cell, ao.mimg, internal::kBuildScreen, path, S_, T_,
                                          orbital_eps);
        V_.assign(path.size(), CplxMatrix(xt::zeros<Cplx>({nb_, nb_})));
        internal::add_nonlocal_kb_k(V_, ao.basis, geometry_.atoms, ao.radii, cell, ao.mimg, internal::kBuildScreen,
                                    path, orbital_eps);
        if (!method.local_pp_on_grid())
            internal::add_local_k(V_, ao.basis, geometry_.atoms, cell, path, eps);

        const auto& ws = internal::GpwDftAccess::workspace(method);
        if (method.is_uks())
        {
            potentials_ = {&ws.veff_a, &ws.veff_b};
        }
        else
        {
            potentials_ = {&ws.veff};
        }
        const auto integrate = [&](const MultiGrid& grid, const ProductSet& products) {
            phases_ = internal::build_bloch_cell_phases(path, products.cells);
            for (const auto* potential : potentials_)
                cells_.push_back(multigrid_integrate_veff_cells(grid, products, nb_, *potential, eps));
        };
        if (!geometry_.product_grid.levels.empty())
        {
            integrate(geometry_.product_grid, geometry_.products);
        }
        else if (!method.local_pp_on_grid())
        {
            // Native Γ has compact AO tables. Integrate each image once on
            // the same fine grid, then only the phases change along the path.
            const auto grid = make_multigrid(cell, method.cutoff_ry(), 1);
            integrate(grid, build_products(grid, ao.basis, cell, method.cutoff_ry(), eps, true, true));
        }
        else
        {
            functions_ = internal::build_kpoint_basis_grid(geometry_.grid, ao.basis, path, eps);
        }
    }

    [[nodiscard]] const CplxMatrix& overlap(int k) const { return S_[k]; }

    [[nodiscard]] CplxMatrix at(int k, int spin) const
    {
        CplxMatrix H = T_[k] + V_[k] +
                       (cells_.empty() ? internal::integrate_potential_k(functions_, k, *potentials_[spin])
                                       : internal::phase_bloch_potential(nb_, cells_[spin], phases_[k]));
        if (!plus_u_.empty())
        {
            if (net_)
            {
                H += plus_u_[spin];
            }
            else
            {
                internal::add_dftu_potential_cplx(H, plus_u_[spin], S_[k]);
            }
        }
        return H;
    }

  private:
    const internal::GpwGeometry& geometry_;
    int nb_;
    const std::vector<linalg::RealMatrix>& plus_u_;
    bool net_;
    std::vector<CplxMatrix> S_;
    std::vector<CplxMatrix> T_;
    std::vector<CplxMatrix> V_; ///< Pseudopotential matrices.
    std::vector<const std::vector<double>*> potentials_;
    internal::KpointBasisGrid functions_;                 ///< Single grid.
    std::vector<std::vector<Cplx>> phases_;               ///< Product grids.
    std::vector<std::vector<std::vector<double>>> cells_; ///< Product grids: [spin][cell].
};

/// Write the edges [Ha]. A spectrum without empty states has no gap.
void publish(const electronic::BandEdges& edges, auto& out)
{
    out.e_vbm_ha = edges.valence.energy;
    out.e_cbm_ha = edges.conduction.k < 0 ? edges.valence.energy : edges.conduction.energy;
    out.gap_ha = out.e_cbm_ha - out.e_vbm_ha;
}

} // namespace

void Bands::set_n_bands(int count)
{
    if (count < 2)
        throw std::invalid_argument("gpw::Bands: n_bands must be >= 2 (got " + std::to_string(count) + ")");
    n_bands_ = count;
}

void Bands::set_path(std::vector<std::array<double, 3>> kfrac)
{
    if (kfrac.empty())
        throw std::invalid_argument("gpw::Bands: the path needs at least one k point");
    for (std::size_t i = 0; i < kfrac.size(); ++i)
    {
        if (!std::ranges::all_of(kfrac[i], [](double coordinate) { return std::isfinite(coordinate); }))
            throw std::invalid_argument("gpw::Bands: kfrac[" + std::to_string(i) + "] must have finite coordinates");
    }
    kfrac_ = std::move(kfrac);
}

void Bands::set_diamond_path(int n_seg) { kfrac_ = electronic::fcc_band_path(n_seg); }

BandsResult Bands::compute(GpwDft& method, Frame& frame) const
{
    if (units::needs_conversion(frame, "electronic"))
        return units::evaluate_in(frame, "electronic", [&](Frame& native) { return compute(method, native); });
    internal::GpwDftAccess::require_built(method, "gpw::Bands::compute");
    const bool uks = method.is_uks();
    const bool use_smear = (method.smearing() != ATV::electronic::Smearing::none);
    require_bands(method, n_bands_);
    reject_unsupported(method);

    // Keep native Γ for Hubbard occupations, initial atomic moments and level shifting.
    std::optional<KPointLoan> gamma;
    if (is_gamma_mesh(method) && method.plus_u().empty())
        gamma.emplace(method, ATV::electronic::KPointList{{{0.0, 0.0, 0.0}}, {1.0}});
    const GpwResult& scf = method.calc_energy(frame);
    gamma.reset();

    const std::vector<electronic::KPoint> path = kpoints_from_frac(kfrac_);
    const PathHamiltonian hamiltonian(method, path);
    const int nk = static_cast<int>(path.size());
    BandsResult out;
    out.kfrac = kfrac_;
    out.nspin = uks ? 2 : 1;
    out.scf_converged = scf.converged;
    out.energy_ha = scf.energy_ha;
    out.e_fermi_ha = use_smear ? scf.e_fermi : 0.0;
    out.eigenvalues_ha.resize(path.size());
    if (uks)
        out.eigenvalues_beta_ha.resize(path.size());

    const int n_occ_min = occupied_bands(method);
    internal::for_each_k(0, nk, 1, [&](int ik) {
        const internal::KOrth orth(hamiltonian.overlap(ik), method.lindep_threshold());
        for (int s = 0; s < out.nspin; ++s)
        {
            std::vector<double> levels = internal::diagonalize_k(hamiltonian.at(ik, s), orth).first;
            if (std::cmp_less(levels.size(), n_occ_min))
            {
                throw std::runtime_error("gpw::Bands::compute: only " + std::to_string(levels.size()) +
                                         " independent directions at path k #" + std::to_string(ik) +
                                         " but need >= " + std::to_string(n_occ_min));
            }
            levels.resize(std::min(levels.size(), static_cast<std::size_t>(n_bands_)));
            (s == 0 ? out.eigenvalues_ha : out.eigenvalues_beta_ha)[ik] = std::move(levels);
        }
    });

    // Gap character for fixed-occupation paths only (metallic: E_F is the pin).
    if (!use_smear)
    {
        electronic::BandEdges edges;
        edges.scan(out.eigenvalues_ha, uks ? method.n_alpha() : method.n_occ());
        if (uks)
            edges.scan(out.eigenvalues_beta_ha, method.n_beta(), 1);
        publish(edges, out);
        out.vbm_k = edges.valence.k;
        out.vbm_band = edges.valence.band;
        out.cbm_k = edges.conduction.k;
        out.cbm_band = edges.conduction.band;
    }
    return out;
}

namespace
{

std::vector<std::vector<double>> cap_bands(const std::vector<std::vector<double>>& evals, int n_bands)
{
    if (n_bands <= 0)
        return evals;
    std::vector<std::vector<double>> out(evals.size());
    for (std::size_t ik = 0; ik < evals.size(); ++ik)
    {
        const int m = static_cast<int>(evals[ik].size());
        const int take = std::min(n_bands, m);
        out[ik].assign(evals[ik].begin(), evals[ik].begin() + static_cast<std::ptrdiff_t>(take));
    }
    return out;
}

void flatten_spectrum(const std::vector<std::vector<double>>& evals, const std::vector<double>& k_weights,
                      int n_bands_use, std::vector<double>& flat_e, std::vector<double>& flat_w)
{
    const int nk = static_cast<int>(evals.size());
    flat_e.clear();
    flat_w.clear();
    flat_e.reserve(evals.size() * std::max(n_bands_use, 1));
    flat_w.reserve(flat_e.capacity());
    for (int ik = 0; ik < nk; ++ik)
    {
        const double w = k_weights[static_cast<std::size_t>(ik)];
        const int m = static_cast<int>(evals[static_cast<std::size_t>(ik)].size());
        const int take = (n_bands_use > 0) ? std::min(n_bands_use, m) : m;
        for (int b = 0; b < take; ++b)
        {
            flat_e.push_back(evals[static_cast<std::size_t>(ik)][static_cast<std::size_t>(b)]);
            flat_w.push_back(w);
        }
    }
}

} // namespace

void Dos::set_k_points(std::optional<ATV::electronic::MonkhorstPack> mesh)
{
    if (mesh)
        (void)electronic::sample_kpoints(*mesh);
    k_points_ = mesh;
}

void Dos::set_n_bands(std::optional<int> count)
{
    if (count && *count < 1)
        throw std::invalid_argument("gpw::Dos: n_bands must be >= 1 (got " + std::to_string(*count) + ")");
    n_bands_ = count;
}

void Dos::set_broadening(double sigma_ha)
{
    if (!(sigma_ha > 0) || !std::isfinite(sigma_ha))
    {
        throw std::invalid_argument("gpw::Dos: the broadening must be finite and > 0 [Ha] (got " +
                                    std::to_string(sigma_ha) + ")");
    }
    sigma_ha_ = sigma_ha;
}

void Dos::set_energy_axis(int n_bins, std::optional<std::array<double, 2>> window_ha)
{
    if (n_bins < 2)
        throw std::invalid_argument("gpw::Dos: n_bins must be >= 2 (got " + std::to_string(n_bins) + ")");
    if (window_ha && (!((*window_ha)[1] > (*window_ha)[0]) || !std::isfinite((*window_ha)[1] - (*window_ha)[0])))
        throw std::invalid_argument("gpw::Dos: the energy window [Ha] must be finite and ascending");
    n_bins_ = n_bins;
    window_ha_ = window_ha;
}

DosResult Dos::compute(GpwDft& method, Frame& frame) const
{
    if (units::needs_conversion(frame, "electronic"))
        return units::evaluate_in(frame, "electronic", [&](Frame& native) { return compute(method, native); });
    std::optional<KPointLoan> mesh;
    if (k_points_)
        mesh.emplace(method, *k_points_);
    if (is_gamma_mesh(method))
    {
        throw std::invalid_argument("gpw::Dos::compute: needs more than one k point, from Dos::set_k_points or "
                                    "GpwDft::set_k_points");
    }
    internal::GpwDftAccess::require_built(method, "gpw::Dos::compute");

    const GpwResult& scf = method.calc_energy(frame);

    if (scf.eps_k.empty() || scf.k_weights.empty() || scf.n_kpts < 1)
    {
        throw std::runtime_error("gpw::Dos::compute: multi-k SCF left empty eps_k / k_weights "
                                 "(internal multi-k payload missing)");
    }
    if (static_cast<int>(scf.eps_k.size()) != scf.n_kpts || static_cast<int>(scf.k_weights.size()) != scf.n_kpts)
        throw std::runtime_error("gpw::Dos::compute: eps_k / k_weights length mismatch vs n_kpts");

    DosResult out;
    out.scf_converged = scf.converged;
    out.scf_energy_ha = scf.energy_ha;
    out.n_kpts = scf.n_kpts;
    out.e_fermi_ha = scf.e_fermi;

    const bool uks = method.is_uks();
    const bool use_smear = (method.smearing() != ATV::electronic::Smearing::none);
    out.nspin = uks ? 2 : 1;

    // Cap band count; GPW diagonalizes the full AO spectrum.
    const int m0 = static_cast<int>(scf.eps_k[0].size());
    const int n_use = std::min(n_bands_.value_or(m0), m0);
    if (n_use < 1)
        throw std::runtime_error("gpw::Dos::compute: no bands in eps_k");
    out.n_bands = n_use;

    auto evals = cap_bands(scf.eps_k, n_use);

    if (!uks)
    {
        // ── Restricted (RKS) ───────────────────────────────────────────
        if (n_use < method.n_occ())
        {
            throw std::invalid_argument("gpw::Dos::compute: n_bands (" + std::to_string(n_use) + ") < n_occ (" +
                                        std::to_string(method.n_occ()) + ")");
        }

        electronic::BandEdges edges;
        edges.scan(evals, method.n_occ());
        publish(edges, out);

        std::vector<double> flat_e;
        std::vector<double> flat_w;
        flatten_spectrum(evals, scf.k_weights, n_use, flat_e, flat_w);

        const auto [emin, emax] = window_ha_.value_or(std::array{*std::ranges::min_element(flat_e) - 4.0 * sigma_ha_,
                                                                 *std::ranges::max_element(flat_e) + 4.0 * sigma_ha_});

        electronic::gaussian_dos(flat_e, flat_w, emin, emax, n_bins_, sigma_ha_, out.energy_ha, out.dos,
                                 /*spin_degeneracy=*/2.0);

        const double e_cut = use_smear ? out.e_fermi_ha : out.e_vbm_ha;
        out.n_elec_to_vbm = electronic::integrate_dos_to(out.energy_ha, out.dos, e_cut);
        if (mesh)
            mesh->keep();
        return out;
    }

    // ── Collinear UKS multi-k ───────────────────────────────────────────
    if (scf.eps_k_beta.empty() || static_cast<int>(scf.eps_k_beta.size()) != scf.n_kpts)
        throw std::runtime_error("gpw::Dos::compute: UKS multi-k missing eps_k_beta payload");
    if (method.n_alpha() < 1 || method.n_beta() < 1)
        throw std::invalid_argument("gpw::Dos::compute: UKS requires n_alpha, n_beta >= 1");

    auto evals_b = cap_bands(scf.eps_k_beta, n_use);
    if (n_use < method.n_alpha() || n_use < method.n_beta())
        throw std::invalid_argument("gpw::Dos::compute: n_bands must cover max(n_alpha, n_beta)");

    electronic::BandEdges edges;
    edges.scan(evals, method.n_alpha());
    edges.scan(evals_b, method.n_beta(), 1);
    publish(edges, out);

    std::vector<double> flat_a;
    std::vector<double> flat_b;
    std::vector<double> flat_w;
    std::vector<double> flat_all;
    std::vector<double> flat_w_all;
    flatten_spectrum(evals, scf.k_weights, n_use, flat_a, flat_w);
    flatten_spectrum(evals_b, scf.k_weights, n_use, flat_b, flat_w);
    flat_all.reserve(flat_a.size() + flat_b.size());
    flat_w_all.reserve(flat_a.size() + flat_b.size());
    for (std::size_t i = 0; i < flat_a.size(); ++i)
    {
        flat_all.push_back(flat_a[i]);
        flat_w_all.push_back(flat_w[i]);
        flat_all.push_back(flat_b[i]);
        flat_w_all.push_back(flat_w[i]);
    }

    const auto [emin, emax] = window_ha_.value_or(std::array{*std::ranges::min_element(flat_all) - 4.0 * sigma_ha_,
                                                             *std::ranges::max_element(flat_all) + 4.0 * sigma_ha_});

    electronic::gaussian_dos(flat_a, flat_w, emin, emax, n_bins_, sigma_ha_, out.energy_ha, out.dos_alpha,
                             /*spin_degeneracy=*/1.0);
    std::vector<double> e_beta;
    electronic::gaussian_dos(flat_b, flat_w, emin, emax, n_bins_, sigma_ha_, e_beta, out.dos_beta,
                             /*spin_degeneracy=*/1.0);
    electronic::gaussian_dos(flat_all, flat_w_all, emin, emax, n_bins_, sigma_ha_, out.energy_ha, out.dos,
                             /*spin_degeneracy=*/1.0);

    const double e_cut = use_smear ? out.e_fermi_ha : out.e_vbm_ha;
    out.n_elec_to_vbm = electronic::integrate_dos_to(out.energy_ha, out.dos, e_cut);
    if (mesh)
        mesh->keep();
    return out;
}

} // namespace ATV::cpu::gpw
