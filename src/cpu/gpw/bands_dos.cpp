#include "atomiverse/cpu/units/frame.h"
/// @file cpu/gpw/bands_dos.cpp
/// @brief Band-structure and multi-k DOS post-processing on GPW.

#include "atomiverse/cpu/gpw/bands_dos.h"

#include "atomiverse/cpu/electronic/spectrum.h"
#include "atomiverse/cpu/gpw/internal/gpw_geometry.h"
#include "atomiverse/cpu/gpw/internal/gpw_workspace.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace ATV::cpu::gpw
{

namespace
{

using internal::CplxMatrix;
using internal::KPoint;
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

constexpr double kBuildScreen = 1e-12;

std::vector<KPoint> kpoints_from_frac(const std::vector<std::array<double, 3>>& kfrac,
                                      const std::vector<double>& weights)
{
    std::vector<KPoint> kpts;
    kpts.reserve(kfrac.size());
    for (std::size_t i = 0; i < kfrac.size(); ++i)
    {
        KPoint kp;
        kp.frac[0] = kfrac[i][0];
        kp.frac[1] = kfrac[i][1];
        kp.frac[2] = kfrac[i][2];
        kp.weight = weights.empty() ? 1.0 / static_cast<double>(kfrac.size()) : weights[i];
        kpts.push_back(kp);
    }
    return kpts;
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
    if (!m.plus_u().empty())
    {
        throw std::invalid_argument("gpw::Bands: DFT+U on the band path is not product yet "
                                    "(set_plus_u({}))");
    }
    if (!std::holds_alternative<std::monostate>(m.dispersion()) && !std::holds_alternative<ATV::pw::D2>(m.dispersion()))
    {
        throw std::invalid_argument("gpw::Bands: the band path supports D2 dispersion only");
    }
}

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
    if (!uks)
    {
        if (n_bands_ < method.n_occ())
        {
            throw std::invalid_argument("gpw::Bands::compute: n_bands must be >= n_occ so the gap is "
                                        "defined");
        }
    }
    else
    {
        if (method.n_alpha() < 1 || method.n_beta() < 1)
            throw std::invalid_argument("gpw::Bands::compute: UKS requires n_alpha, n_beta >= 1");
        const int n_need = std::max(method.n_alpha(), method.n_beta());
        if (n_bands_ < n_need)
            throw std::invalid_argument("gpw::Bands::compute: n_bands must cover max(n_alpha, n_beta)");
    }
    reject_unsupported(method);

    const auto& path = kfrac_;

    // ── 1. Multi-k SCF density ──────────────────────────────────────────
    // The Γ path leaves no P_k; the same point as an explicit list does.
    std::optional<KPointLoan> gamma;
    if (is_gamma_mesh(method))
        gamma.emplace(method, ATV::electronic::KPointList{{{0.0, 0.0, 0.0}}, {1.0}});
    const GpwResult& scf = method.calc_energy(frame);
    gamma.reset();

    if (scf.P_k.empty() || scf.k_frac.empty() || static_cast<int>(scf.P_k.size()) != scf.n_kpts)
    {
        throw std::runtime_error("gpw::Bands::compute: SCF did not populate multi-k P_k");
    }
    if (uks && (scf.P_k_beta.empty() || static_cast<int>(scf.P_k_beta.size()) != scf.n_kpts))
        throw std::runtime_error("gpw::Bands::compute: UKS SCF did not populate multi-k P_k_beta");

    // Freeze the same KS potential used for the accepted mesh orbitals.
    const auto& geometry = internal::GpwDftAccess::geometry(method);
    const auto& ws = internal::GpwDftAccess::workspace(method);
    const auto& atoms = geometry.atoms;
    const auto& basis = geometry.ao.basis;
    const auto& radii = geometry.ao.radii;
    const auto* mimg = geometry.ao.mimg;
    const int nb = geometry.ao.nb();
    const auto& grid = geometry.grid;
    const auto& veff = ws.veff;
    const auto& veff_a = ws.veff_a;
    const auto& veff_b = ws.veff_b;

    // ── 3. NSCF diagonalization on the path ─────────────────────────────
    std::vector<double> path_w(path.size(), 1.0 / static_cast<double>(path.size()));
    std::vector<KPoint> path_kpts = kpoints_from_frac(path, path_w);
    const int nk = static_cast<int>(path_kpts.size());

    std::vector<CplxMatrix> S_k;
    std::vector<CplxMatrix> T_k;
    internal::build_overlap_kinetic_k(basis, radii, method.cell_bohr().data(), mimg, kBuildScreen, path_kpts, S_k, T_k,
                                      method.local_pp_on_grid() ? 0 : method.eps_default());
    std::vector<CplxMatrix> Vnl_k(static_cast<std::size_t>(nk), CplxMatrix(xt::zeros<Cplx>({nb, nb})));
    internal::add_nonlocal_kb_k(Vnl_k, basis, atoms, radii, method.cell_bohr().data(), mimg, kBuildScreen, path_kpts,
                                method.local_pp_on_grid() ? 0 : method.eps_default());

    if (!method.local_pp_on_grid())
        internal::add_local_k(Vnl_k, basis, atoms, method.cell_bohr().data(), path_kpts, method.eps_default());
    const bool products = !geometry.product_grid.levels.empty();
    internal::KpointBasisGrid kbg_path;
    std::vector<std::vector<Cplx>> phases;
    using Blocks = std::vector<std::vector<double>>;
    Blocks alpha;
    Blocks beta;
    if (products)
    {
        phases = internal::build_bloch_cell_phases(path_kpts, geometry.products.cells);
        auto integrate = [&](const auto& potential) {
            return multigrid_integrate_veff_cells(geometry.product_grid, geometry.products, nb, potential,
                                                  method.eps_default());
        };
        alpha = integrate(uks ? veff_a : veff);
        if (uks)
            beta = integrate(veff_b);
    }
    else
    {
        kbg_path = internal::build_kpoint_basis_grid(grid, basis, path_kpts, method.eps_default());
    }

    BandsResult out;
    out.kfrac = path;
    out.nspin = uks ? 2 : 1;
    out.scf_converged = scf.converged;
    out.energy_ha = scf.e_total;
    out.e_fermi_ha = use_smear ? scf.e_fermi : 0.0;
    out.eigenvalues_ha.resize(static_cast<std::size_t>(nk));
    if (uks)
        out.eigenvalues_beta_ha.resize(static_cast<std::size_t>(nk));

    const int n_occ_min = uks ? std::max(method.n_alpha(), method.n_beta()) : method.n_occ();

    internal::for_each_k(0, nk, 1, [&](int ik) {
        internal::KOrth orth(S_k[static_cast<std::size_t>(ik)], method.lindep_threshold());
        auto diag_channel = [&](const std::vector<double>& v_eff, const Blocks& blocks, std::vector<double>& row) {
            const CplxMatrix Vg = products ? internal::phase_bloch_potential(nb, blocks, phases[ik])
                                           : internal::integrate_potential_k(kbg_path, ik, v_eff);
            const CplxMatrix H = T_k[static_cast<std::size_t>(ik)] + Vnl_k[static_cast<std::size_t>(ik)] + Vg;
            auto [eps, C] = internal::diagonalize_k(H, orth);
            (void)C;
            const int m = static_cast<int>(eps.size());
            const int nrep = std::min(n_bands_, m);
            if (nrep < n_occ_min)
            {
                throw std::runtime_error("gpw::Bands::compute: only " + std::to_string(m) +
                                         " independent directions at path k #" + std::to_string(ik) +
                                         " but need >= " + std::to_string(n_occ_min));
            }
            row.assign(eps.begin(), eps.begin() + nrep);
        };

        if (uks)
        {
            diag_channel(veff_a, alpha, out.eigenvalues_ha[static_cast<std::size_t>(ik)]);
            diag_channel(veff_b, beta, out.eigenvalues_beta_ha[static_cast<std::size_t>(ik)]);
        }
        else
        {
            diag_channel(veff, alpha, out.eigenvalues_ha[static_cast<std::size_t>(ik)]);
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
    flat_e.reserve(static_cast<std::size_t>(nk * std::max(n_bands_use, 1)));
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
        (void)internal::sample_kpoints(*mesh);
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
    out.scf_energy_ha = scf.e_total;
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
