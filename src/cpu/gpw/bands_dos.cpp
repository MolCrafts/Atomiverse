#include "atomiverse/cpu/units/frame.h"
/// @file cpu/gpw/bands_dos.cpp
/// @brief Band-structure and multi-k DOS post-processing on GPW.

#include "atomiverse/cpu/gpw/bands_dos.h"

#include "atomiverse/cpu/gpw/internal/gpw_geometry.h"
#include "atomiverse/cpu/gpw/internal/gpw_workspace.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace ATV {
namespace cpu {
namespace gpw {

using internal::GpwAtom;

namespace {

using internal::CplxMatrix;
using internal::KPoint;
using Cplx = std::complex<double>;

// Bands always borrows the mesh. Dos commits its replacement on success.
struct MeshOverride {
    GpwDft& method;
    int mesh[3];
    std::vector<std::array<double, 3>> points;
    std::vector<double> weights;
    bool commit = false;

    explicit MeshOverride(GpwDft& m)
        : method(m), mesh{m.k_mesh[0], m.k_mesh[1], m.k_mesh[2]} {
        points.swap(m.k_points);
        weights.swap(m.k_point_weights);
    }
    ~MeshOverride() {
        if (!commit) {
            std::copy_n(mesh, 3, method.k_mesh);
            points.swap(method.k_points);
            weights.swap(method.k_point_weights);
        }
    }
    MeshOverride(const MeshOverride&) = delete;
    MeshOverride& operator=(const MeshOverride&) = delete;
};

constexpr double kBuildScreen = 1e-12;

std::vector<KPoint>
kpoints_from_frac(const std::vector<std::array<double, 3>>& kfrac,
                  const std::vector<double>& weights) {
    std::vector<KPoint> kpts;
    kpts.reserve(kfrac.size());
    for (std::size_t i = 0; i < kfrac.size(); ++i) {
        KPoint kp;
        kp.frac[0] = kfrac[i][0];
        kp.frac[1] = kfrac[i][1];
        kp.frac[2] = kfrac[i][2];
        kp.weight = weights.empty() ? 1.0 / static_cast<double>(kfrac.size())
                                    : weights[i];
        kpts.push_back(kp);
    }
    return kpts;
}

std::vector<std::array<double, 3>> lerp_segment(const std::array<double, 3>& a,
                                                const std::array<double, 3>& b,
                                                int n_seg, bool include_start) {
    std::vector<std::array<double, 3>> pts;
    if (n_seg < 2)
        n_seg = 2;
    const int start = include_start ? 0 : 1;
    for (int i = start; i < n_seg; ++i) {
        const double t =
            static_cast<double>(i) / static_cast<double>(n_seg - 1);
        pts.push_back({a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]),
                       a[2] + t * (b[2] - a[2])});
    }
    return pts;
}

void reject_unsupported(const GpwDft& m) {
    if (m.nonperiodic)
        throw std::invalid_argument(
            "gpw::Bands: nonperiodic (MT) cells are not supported "
            "(need a periodic orthorhombic cell)");
    if (m.ngrids > 1)
        throw std::invalid_argument(
            "gpw::Bands: multigrid NSCF is not product yet "
            "(set ngrids=1)");
    if (!m.plus_u.empty())
        throw std::invalid_argument(
            "gpw::Bands: DFT+U on the band path is not product yet "
            "(clear plus_u)");
    if (m.d3 || m.d3bj || m.d4 || m.ts || m.xdm || m.mbd || m.vdw_df
        || m.vdw_df2 || m.rvv10)
        throw std::invalid_argument(
            "gpw::Bands: dispersion on the band path is not product yet "
            "(clear d3/d3bj/d4/ts/xdm/mbd/vdw_df/vdw_df2/rvv10)");
}

struct Edge {
    double energy = 0;
    int k = -1;
    int band = -1;
};

struct SpectralEdges {
    Edge valence, conduction;

    void scan(const std::vector<std::vector<double>>& evals, int n_occ) {
        if (evals.empty() || n_occ < 1)
            throw std::invalid_argument(
                "GPW spectrum requires occupied states");
        const auto occ = static_cast<std::size_t>(n_occ);
        for (std::size_t i = 0; i < evals.size(); ++i) {
            const auto& row = evals[i];
            if (row.size() < occ)
                throw std::invalid_argument(
                    "GPW spectrum: band count < n_occ at a k-point");
            if (valence.k < 0 || row[occ - 1] > valence.energy)
                valence = {row[occ - 1], static_cast<int>(i), n_occ - 1};
            if (row.size() > occ
                && (conduction.k < 0 || row[occ] < conduction.energy))
                conduction = {row[occ], static_cast<int>(i), n_occ};
        }
    }

    void publish(auto& out) const {
        out.e_vbm_ha = valence.energy;
        out.e_cbm_ha = conduction.k < 0 ? valence.energy : conduction.energy;
        out.gap_ha = out.e_cbm_ha - out.e_vbm_ha;
    }
};

} // namespace

double gap_from_spectrum(const std::vector<std::vector<double>>& evals,
                         int n_occ, double& e_vbm, double& e_cbm, int& vbm_k,
                         int& cbm_k, int& vbm_b, int& cbm_b) {
    SpectralEdges edges;
    edges.scan(evals, n_occ);
    if (edges.conduction.k < 0)
        throw std::invalid_argument(
            "gpw::gap_from_spectrum: need occupied and empty states "
            "(raise n_bands above n_occ)");
    e_vbm = edges.valence.energy;
    e_cbm = edges.conduction.energy;
    vbm_k = edges.valence.k;
    cbm_k = edges.conduction.k;
    vbm_b = edges.valence.band;
    cbm_b = edges.conduction.band;
    return e_cbm - e_vbm;
}

void Bands::set_diamond_path(int n_seg) {
    if (n_seg < 2)
        n_seg = 2;
    // Same FCC/diamond SPECIAL_POINT list as cpu::pw::Bands / CP2K twins.
    const std::array<double, 3> G{0.0, 0.0, 0.0};
    const std::array<double, 3> X{0.5, 0.0, 0.5};
    const std::array<double, 3> W{0.5, 0.25, 0.75};
    const std::array<double, 3> L{0.5, 0.5, 0.5};
    const std::array<double, 3> K{0.375, 0.375, 0.75};

    std::vector<std::array<double, 3>> path;
    auto append = [&](const std::array<double, 3>& a,
                      const std::array<double, 3>& b, bool include_start) {
        auto seg = lerp_segment(a, b, n_seg, include_start);
        path.insert(path.end(), seg.begin(), seg.end());
    };
    append(G, X, true);
    append(X, W, false);
    append(W, L, false);
    append(L, G, false);
    append(G, K, false);

    kfrac = std::move(path);
}

BandsResult Bands::compute(GpwDft& method, Frame& frame) const {
    if (units::needs_conversion(frame, "electronic"))
        return units::evaluate_in(frame, "electronic", [&](Frame& native) {
            return compute(method, native);
        });
    if (n_bands < 2)
        throw std::invalid_argument(
            "gpw::Bands::compute: n_bands must be >= 2");
    const bool uks = method.is_uks();
    const bool use_smear = (method.smearing != ATV::electronic::Smearing::none);
    if (!uks) {
        if (method.n_occ < 1)
            throw std::invalid_argument(
                "gpw::Bands::compute: method.n_occ must be >= 1 "
                "(closed-shell RKS)");
        if (n_bands < method.n_occ)
            throw std::invalid_argument(
                "gpw::Bands::compute: n_bands must be >= n_occ so the gap is "
                "defined");
    } else {
        if (method.n_alpha < 1 || method.n_beta < 1)
            throw std::invalid_argument(
                "gpw::Bands::compute: UKS requires n_alpha, n_beta >= 1");
        const int n_need = std::max(method.n_alpha, method.n_beta);
        if (n_bands < n_need)
            throw std::invalid_argument(
                "gpw::Bands::compute: n_bands must cover max(n_alpha, n_beta)");
    }
    reject_unsupported(method);

    for (std::size_t i = 0; i < kfrac.size(); ++i)
        for (double coordinate : kfrac[i])
            if (!std::isfinite(coordinate))
                throw std::invalid_argument("gpw::Bands::compute: kfrac["
                                            + std::to_string(i)
                                            + "] must have finite coordinates");

    Bands defaults;
    if (kfrac.empty())
        defaults.set_diamond_path();
    const auto& path = kfrac.empty() ? defaults.kfrac : kfrac;

    // ── 1. Multi-k SCF density ──────────────────────────────────────────
    // Pure Γ (k_mesh={1,1,1} and empty k_points) has no P_k payload — force
    // the k path via an explicit Γ point so the density lives on P_k.
    const bool pure_gamma = method.k_points.empty() && method.k_mesh[0] == 1
                            && method.k_mesh[1] == 1 && method.k_mesh[2] == 1;
    std::optional<MeshOverride> override_mesh;
    if (pure_gamma) {
        override_mesh.emplace(method);
        method.k_points = {{0.0, 0.0, 0.0}};
        method.k_point_weights = {1.0};
    }
    const GpwResult& scf = method.run(frame);
    override_mesh.reset();

    if (scf.P_k.empty() || scf.k_frac.empty()
        || static_cast<int>(scf.P_k.size()) != scf.n_kpts)
        throw std::runtime_error(
            "gpw::Bands::compute: SCF did not populate multi-k P_k "
            "(need k_mesh / k_points on the method for the density)");
    if (uks
        && (scf.P_k_beta.empty()
            || static_cast<int>(scf.P_k_beta.size()) != scf.n_kpts))
        throw std::runtime_error(
            "gpw::Bands::compute: UKS SCF did not populate multi-k P_k_beta");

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
    std::vector<double> path_w(path.size(),
                               1.0 / static_cast<double>(path.size()));
    std::vector<KPoint> path_kpts = kpoints_from_frac(path, path_w);
    const int nk = static_cast<int>(path_kpts.size());

    std::vector<CplxMatrix> S_k, T_k;
    internal::build_overlap_kinetic_k(
        basis, radii, method.cell_bohr().data(), mimg, kBuildScreen, path_kpts,
        S_k, T_k, method.local_pp_on_grid ? 0 : method.eps_default);
    std::vector<CplxMatrix> Vnl_k(static_cast<std::size_t>(nk),
                                  CplxMatrix(xt::zeros<Cplx>({nb, nb})));
    internal::add_nonlocal_kb_k(
        Vnl_k, basis, atoms, radii, method.cell_bohr().data(), mimg,
        kBuildScreen, path_kpts,
        method.local_pp_on_grid ? 0 : method.eps_default);

    if (!method.local_pp_on_grid)
        internal::add_local_k(Vnl_k, basis, atoms, method.cell_bohr().data(),
                              path_kpts, method.eps_default);
    const bool products = !geometry.product_grid.levels.empty();
    internal::KpointBasisGrid kbg_path;
    std::vector<std::vector<Cplx>> phases;
    using Blocks = std::vector<std::vector<double>>;
    Blocks alpha, beta;
    if (products) {
        phases = internal::build_bloch_cell_phases(path_kpts,
                                                   geometry.products.cells);
        auto integrate = [&](const auto& potential) {
            return multigrid_integrate_veff_cells(
                geometry.product_grid, geometry.products, nb, potential,
                method.eps_default);
        };
        alpha = integrate(uks ? veff_a : veff);
        if (uks)
            beta = integrate(veff_b);
    } else
        kbg_path = internal::build_kpoint_basis_grid(grid, basis, path_kpts,
                                                     method.eps_default);

    BandsResult out;
    out.kfrac = path;
    out.nspin = uks ? 2 : 1;
    out.scf_converged = scf.converged;
    out.energy_ha = scf.e_total;
    out.e_fermi_ha = use_smear ? scf.e_fermi : 0.0;
    out.eigenvalues_ha.resize(static_cast<std::size_t>(nk));
    if (uks)
        out.eigenvalues_beta_ha.resize(static_cast<std::size_t>(nk));

    const int n_occ_min =
        uks ? std::max(method.n_alpha, method.n_beta) : method.n_occ;

    internal::for_each_k(0, nk, 1, [&](int ik) {
        internal::KOrth orth(S_k[static_cast<std::size_t>(ik)],
                             method.lindep_threshold);
        auto diag_channel = [&](const std::vector<double>& v_eff,
                                const Blocks& blocks,
                                std::vector<double>& row) {
            const CplxMatrix Vg =
                products
                    ? internal::phase_bloch_potential(nb, blocks, phases[ik])
                    : internal::integrate_potential_k(kbg_path, ik, v_eff);
            const CplxMatrix H = T_k[static_cast<std::size_t>(ik)]
                                 + Vnl_k[static_cast<std::size_t>(ik)] + Vg;
            auto [eps, C] = internal::diagonalize_k(H, orth);
            (void)C;
            const int m = static_cast<int>(eps.size());
            const int nrep = std::min(n_bands, m);
            if (nrep < n_occ_min)
                throw std::runtime_error(
                    "gpw::Bands::compute: only " + std::to_string(m)
                    + " independent directions at path k #" + std::to_string(ik)
                    + " but need >= " + std::to_string(n_occ_min));
            row.assign(eps.begin(), eps.begin() + nrep);
        };

        if (uks) {
            diag_channel(veff_a, alpha,
                         out.eigenvalues_ha[static_cast<std::size_t>(ik)]);
            diag_channel(veff_b, beta,
                         out.eigenvalues_beta_ha[static_cast<std::size_t>(ik)]);
        } else {
            diag_channel(veff, alpha,
                         out.eigenvalues_ha[static_cast<std::size_t>(ik)]);
        }
    });

    // Gap character for fixed-occupation paths only (metallic: E_F is the pin).
    if (!use_smear) {
        SpectralEdges edges;
        edges.scan(out.eigenvalues_ha, uks ? method.n_alpha : method.n_occ);
        if (uks)
            edges.scan(out.eigenvalues_beta_ha, method.n_beta);
        edges.publish(out);
        out.vbm_k = edges.valence.k;
        out.vbm_band = edges.valence.band;
        out.cbm_k = edges.conduction.k;
        out.cbm_band = edges.conduction.band;
    }
    return out;
}

void gaussian_dos(const std::vector<double>& evals,
                  const std::vector<double>& weights, double e_min,
                  double e_max, int n_bins, double sigma,
                  std::vector<double>& energy, std::vector<double>& dos,
                  double spin_degeneracy) {
    if (evals.size() != weights.size())
        throw std::invalid_argument(
            "gaussian_dos: evals/weights size mismatch");
    if (n_bins < 2)
        throw std::invalid_argument("gaussian_dos: n_bins < 2");
    if (!(sigma > 0.0))
        throw std::invalid_argument("gaussian_dos: sigma must be > 0");
    if (!(e_max > e_min))
        throw std::invalid_argument("gaussian_dos: need e_max > e_min");
    if (!(spin_degeneracy > 0.0))
        throw std::invalid_argument(
            "gaussian_dos: spin_degeneracy must be > 0");

    energy.resize(static_cast<std::size_t>(n_bins));
    dos.assign(static_cast<std::size_t>(n_bins), 0.0);
    const double de = (e_max - e_min) / static_cast<double>(n_bins - 1);
    const double pref =
        spin_degeneracy / (std::sqrt(2.0 * 3.14159265358979323846) * sigma);
    const double inv_2s2 = 1.0 / (2.0 * sigma * sigma);

    for (int i = 0; i < n_bins; ++i)
        energy[static_cast<std::size_t>(i)] =
            e_min + de * static_cast<double>(i);

    for (std::size_t n = 0; n < evals.size(); ++n) {
        const double e = evals[n];
        const double w = weights[n];
        for (int i = 0; i < n_bins; ++i) {
            const double x = energy[static_cast<std::size_t>(i)] - e;
            dos[static_cast<std::size_t>(i)] +=
                w * pref * std::exp(-x * x * inv_2s2);
        }
    }
}

double integrate_dos_to(const std::vector<double>& energy,
                        const std::vector<double>& dos, double e_cut) {
    if (energy.size() != dos.size())
        throw std::invalid_argument(
            "integrate_dos_to: energy/dos size mismatch");
    if (energy.size() < 2)
        throw std::invalid_argument("integrate_dos_to: need >= 2 bins");

    if (std::isnan(e_cut))
        throw std::invalid_argument("integrate_dos_to: NaN cutoff");
    for (std::size_t i = 0; i < energy.size(); ++i) {
        if (!std::isfinite(energy[i]) || (i && energy[i] <= energy[i - 1]))
            throw std::invalid_argument("integrate_dos_to: expected finite, "
                                        "strictly increasing energies");
        if (!std::isfinite(dos[i]))
            throw std::invalid_argument(
                "integrate_dos_to: expected finite DOS");
    }
    double integ = 0;
    for (std::size_t i = 0; i + 1 < energy.size(); ++i) {
        if (energy[i] > e_cut)
            break;
        const double e1 = energy[i];
        const double e2 = energy[i + 1];
        const double d1 = dos[i];
        const double d2 = dos[i + 1];
        if (e2 <= e_cut) {
            integ += 0.5 * (d1 + d2) * (e2 - e1);
        } else {
            const double t = (e_cut - e1) / (e2 - e1);
            const double d_c = d1 + t * (d2 - d1);
            integ += 0.5 * (d1 + d_c) * (e_cut - e1);
            break;
        }
    }
    return integ;
}

namespace {

std::vector<std::vector<double>>
cap_bands(const std::vector<std::vector<double>>& evals, int n_bands) {
    if (n_bands <= 0)
        return evals;
    std::vector<std::vector<double>> out(evals.size());
    for (std::size_t ik = 0; ik < evals.size(); ++ik) {
        const int m = static_cast<int>(evals[ik].size());
        const int take = std::min(n_bands, m);
        out[ik].assign(evals[ik].begin(),
                       evals[ik].begin() + static_cast<std::ptrdiff_t>(take));
    }
    return out;
}

void flatten_spectrum(const std::vector<std::vector<double>>& evals,
                      const std::vector<double>& k_weights, int n_bands_use,
                      std::vector<double>& flat_e,
                      std::vector<double>& flat_w) {
    const int nk = static_cast<int>(evals.size());
    flat_e.clear();
    flat_w.clear();
    flat_e.reserve(static_cast<std::size_t>(nk * std::max(n_bands_use, 1)));
    flat_w.reserve(flat_e.capacity());
    for (int ik = 0; ik < nk; ++ik) {
        const double w = k_weights[static_cast<std::size_t>(ik)];
        const int m =
            static_cast<int>(evals[static_cast<std::size_t>(ik)].size());
        const int take = (n_bands_use > 0) ? std::min(n_bands_use, m) : m;
        for (int b = 0; b < take; ++b) {
            flat_e.push_back(evals[static_cast<std::size_t>(ik)]
                                  [static_cast<std::size_t>(b)]);
            flat_w.push_back(w);
        }
    }
}

} // namespace

DosResult Dos::compute(GpwDft& method, Frame& frame) const {
    if (units::needs_conversion(frame, "electronic"))
        return units::evaluate_in(frame, "electronic", [&](Frame& native) {
            return compute(method, native);
        });
    internal::GpwDftAccess::set_cell(method,
                                     internal::cell_from_box(frame.box));
    const std::vector<GpwAtom> atoms =
        internal::GpwDftAccess::atoms_from_frame(method, frame);
    if (k_mesh < 1 && !use_method_k_list)
        throw std::invalid_argument("Dos::compute: k_mesh must be >= 1");
    if (!(sigma_ha > 0.0))
        throw std::invalid_argument("Dos::compute: sigma_ha must be > 0");
    if (n_bins < 2)
        throw std::invalid_argument("Dos::compute: n_bins must be >= 2");
    if (n_bands < 0)
        throw std::invalid_argument("Dos::compute: n_bands must be >= 0");

    std::optional<MeshOverride> override_mesh;
    if (!use_method_k_list) {
        override_mesh.emplace(method);
        method.k_mesh[0] = k_mesh;
        method.k_mesh[1] = k_mesh;
        method.k_mesh[2] = k_mesh;
    }

    // Multi-k path requires a non-Γ mesh or an explicit list.
    const bool has_explicit = !method.k_points.empty();
    const bool multi = has_explicit || method.k_mesh[0] != 1
                       || method.k_mesh[1] != 1 || method.k_mesh[2] != 1;
    if (!multi)
        throw std::invalid_argument(
            "Dos::compute: multi-k mesh required (set Dos::k_mesh >= 2, or "
            "pass use_method_k_list with a non-Γ GpwDft::k_mesh / k_points). "
            "Example: dos.k_mesh = 2; dos.compute(method, frame);");

    const GpwResult& scf = method.run(frame);

    if (scf.eps_k.empty() || scf.k_weights.empty() || scf.n_kpts < 1)
        throw std::runtime_error(
            "Dos::compute: multi-k SCF left empty eps_k / k_weights "
            "(internal multi-k payload missing)");
    if (static_cast<int>(scf.eps_k.size()) != scf.n_kpts
        || static_cast<int>(scf.k_weights.size()) != scf.n_kpts)
        throw std::runtime_error(
            "Dos::compute: eps_k / k_weights length mismatch vs n_kpts");

    DosResult out;
    out.scf_converged = scf.converged;
    out.scf_energy_ha = scf.e_total;
    out.n_kpts = scf.n_kpts;
    out.e_fermi_ha = scf.e_fermi;

    const bool uks = method.is_uks();
    const bool use_smear = (method.smearing != ATV::electronic::Smearing::none);
    out.nspin = uks ? 2 : 1;

    // Cap band count; GPW diagonalizes the full AO spectrum.
    const int m0 = static_cast<int>(scf.eps_k[0].size());
    const int n_use = (n_bands > 0) ? std::min(n_bands, m0) : m0;
    if (n_use < 1)
        throw std::runtime_error("Dos::compute: no bands in eps_k");
    out.n_bands = n_use;

    auto evals = cap_bands(scf.eps_k, n_use);

    if (!uks) {
        // ── Restricted (RKS) ───────────────────────────────────────────
        if (method.n_occ < 1)
            throw std::invalid_argument(
                "Dos::compute: RKS requires method.n_occ >= 1");
        if (n_use < method.n_occ)
            throw std::invalid_argument("Dos::compute: n_bands ("
                                        + std::to_string(n_use) + ") < n_occ ("
                                        + std::to_string(method.n_occ) + ")");

        SpectralEdges edges;
        edges.scan(evals, method.n_occ);
        edges.publish(out);

        std::vector<double> flat_e, flat_w;
        flatten_spectrum(evals, scf.k_weights, n_use, flat_e, flat_w);

        double emin = e_min_ha;
        double emax = e_max_ha;
        if (!(emax > emin)) {
            emin = *std::min_element(flat_e.begin(), flat_e.end())
                   - 4.0 * sigma_ha;
            emax = *std::max_element(flat_e.begin(), flat_e.end())
                   + 4.0 * sigma_ha;
        }

        gaussian_dos(flat_e, flat_w, emin, emax, n_bins, sigma_ha,
                     out.energy_ha, out.dos, /*spin_degeneracy=*/2.0);

        const double e_cut = use_smear ? out.e_fermi_ha : out.e_vbm_ha;
        out.n_elec_to_vbm = integrate_dos_to(out.energy_ha, out.dos, e_cut);
        if (override_mesh)
            override_mesh->commit = true;
        return out;
    }

    // ── Collinear UKS multi-k ───────────────────────────────────────────
    if (scf.eps_k_beta.empty()
        || static_cast<int>(scf.eps_k_beta.size()) != scf.n_kpts)
        throw std::runtime_error(
            "Dos::compute: UKS multi-k missing eps_k_beta payload");
    if (method.n_alpha < 1 || method.n_beta < 1)
        throw std::invalid_argument(
            "Dos::compute: UKS requires n_alpha, n_beta >= 1");

    auto evals_b = cap_bands(scf.eps_k_beta, n_use);
    if (n_use < method.n_alpha || n_use < method.n_beta)
        throw std::invalid_argument(
            "Dos::compute: n_bands must cover max(n_alpha, n_beta)");

    SpectralEdges edges;
    edges.scan(evals, method.n_alpha);
    edges.scan(evals_b, method.n_beta);
    edges.publish(out);

    std::vector<double> flat_a, flat_b, flat_w, flat_all, flat_w_all;
    flatten_spectrum(evals, scf.k_weights, n_use, flat_a, flat_w);
    flatten_spectrum(evals_b, scf.k_weights, n_use, flat_b, flat_w);
    flat_all.reserve(flat_a.size() + flat_b.size());
    flat_w_all.reserve(flat_a.size() + flat_b.size());
    for (std::size_t i = 0; i < flat_a.size(); ++i) {
        flat_all.push_back(flat_a[i]);
        flat_w_all.push_back(flat_w[i]);
        flat_all.push_back(flat_b[i]);
        flat_w_all.push_back(flat_w[i]);
    }

    double emin = e_min_ha;
    double emax = e_max_ha;
    if (!(emax > emin)) {
        emin = *std::min_element(flat_all.begin(), flat_all.end())
               - 4.0 * sigma_ha;
        emax = *std::max_element(flat_all.begin(), flat_all.end())
               + 4.0 * sigma_ha;
    }

    gaussian_dos(flat_a, flat_w, emin, emax, n_bins, sigma_ha, out.energy_ha,
                 out.dos_alpha, /*spin_degeneracy=*/1.0);
    std::vector<double> e_beta;
    gaussian_dos(flat_b, flat_w, emin, emax, n_bins, sigma_ha, e_beta,
                 out.dos_beta, /*spin_degeneracy=*/1.0);
    gaussian_dos(flat_all, flat_w_all, emin, emax, n_bins, sigma_ha,
                 out.energy_ha, out.dos, /*spin_degeneracy=*/1.0);

    const double e_cut = use_smear ? out.e_fermi_ha : out.e_vbm_ha;
    out.n_elec_to_vbm = integrate_dos_to(out.energy_ha, out.dos, e_cut);
    if (override_mesh)
        override_mesh->commit = true;
    return out;
}

} // namespace gpw
} // namespace cpu
} // namespace ATV
