/// @file src/cpu/gpw/correlation.cpp
/// @brief `GpwDft::mp2`, `GpwDft::direct_rpa` and `GpwDft::g0w0` on the
///        orbitals of the last converged energy.

#include "atomiverse/cpu/gpw/internal/correlation.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "atomiverse/core/units.h"
#include "atomiverse/cpu/gpw/gpw.h"
#include "atomiverse/cpu/gpw/internal/gpw_geometry.h"
#include "atomiverse/cpu/gpw/internal/ks_grid_build.h"

namespace ATV::cpu::gpw
{

using internal::CorrelationOrbitals;
using internal::OrbitalChannel;
using internal::PairAssembly;

namespace
{

using Cplx = std::complex<double>;

/// Which orbitals a method takes from the reference.
struct OrbitalRequest
{
    const char* caller; ///< Name for the messages.
    std::optional<int> max_virt;
    bool all_levels = false; ///< Also the orbitals beyond `max_virt`.
};

/// One channel from the results of its k points.
/// @param evaluate Called as evaluate(k, C, count) for the values on the grid.
template <class T, class Matrix, class Evaluate>
OrbitalChannel<T> make_channel(const OrbitalRequest& request, int n_occ, const std::vector<const Matrix*>& C,
                               const std::vector<const std::vector<double>*>& eps, const Evaluate& evaluate)
{
    constexpr double kMinGap = 1e-6; // [Hartree]
    // A nearly dependent basis can leave fewer orbitals at some k points.
    auto n_orb = static_cast<int>(C.front()->shape(1));
    for (const Matrix* matrix : C)
        n_orb = std::min(n_orb, static_cast<int>(matrix->shape(1)));
    if (n_orb <= n_occ)
        throw std::invalid_argument(std::string(request.caller) + ": the reference has no virtual orbitals");

    OrbitalChannel<T> channel;
    channel.n_occ = n_occ;
    channel.n_virt = std::min(n_orb - n_occ, request.max_virt.value_or(n_orb));
    const int count = request.all_levels ? n_orb : n_occ + channel.n_virt;
    for (std::size_t k = 0; k < C.size(); ++k)
    {
        const std::vector<double>& levels = *eps[k];
        if (n_occ > 0 && levels[n_occ] - levels[n_occ - 1] < kMinGap)
            throw std::invalid_argument(std::string(request.caller) + ": the HOMO-LUMO gap is below 1e-6 Ha");
        channel.energies.emplace_back(levels.begin(), levels.begin() + count);
        channel.values.push_back(evaluate(static_cast<int>(k), *C[k], count));
    }
    return channel;
}

CorrelationOrbitals<double> gamma_orbitals(const GpwDft& method, const OrbitalRequest& request)
{
    const GpwResult& result = method.last_result();
    const internal::GpwGeometry& geometry = internal::GpwDftAccess::geometry(method);
    CorrelationOrbitals<double> out;
    out.grid = make_uniform_grid(geometry.cell.data(), method.cutoff_ry());
    out.isolated = method.nonperiodic();
    out.k_frac = {{0.0, 0.0, 0.0}};
    const CompactBasisGrid basis =
        build_compact_basis_grid(out.grid, geometry.ao.basis, !out.isolated, method.eps_default());
    const auto add = [&](int n_occ, const linalg::RealMatrix& C, const std::vector<double>& eps) {
        out.channels.push_back(make_channel<double, linalg::RealMatrix>(
            request, n_occ, {&C}, {&eps}, [&](int /*k*/, const linalg::RealMatrix& matrix, int count) {
                return internal::orbitals_on_grid(basis, matrix, 0, count);
            }));
    };
    if (!method.is_uks())
    {
        add(method.n_occ(), result.C, result.eps);
        return out;
    }
    if (result.eps_beta.empty())
        throw std::logic_error(std::string(request.caller) + ": the reference has no beta orbitals");
    add(method.n_alpha(), result.C, result.eps);
    add(method.n_beta(), result.C_beta, result.eps_beta);
    return out;
}

CorrelationOrbitals<Cplx> bloch_orbitals(const GpwDft& method, const OrbitalRequest& request)
{
    const GpwResult& result = method.last_result();
    const internal::GpwGeometry& geometry = internal::GpwDftAccess::geometry(method);
    // Momentum conservation needs both points of a pair ±k.
    const auto equal = [&](double w) { return std::abs(w * static_cast<double>(result.k_frac.size()) - 1.0) < 1e-8; };
    const auto* mesh = std::get_if<ATV::electronic::MonkhorstPack>(&method.k_points());
    if (!std::ranges::all_of(result.k_weights, equal) ||
        (mesh != nullptr && std::cmp_less(result.k_frac.size(), mesh->mesh[0] * mesh->mesh[1] * mesh->mesh[2])))
    {
        throw std::invalid_argument(std::string(request.caller) +
                                    " needs all points of a uniform mesh with equal weights (time_reversal = false)");
    }
    CorrelationOrbitals<Cplx> out;
    out.grid = make_uniform_grid(geometry.cell.data(), method.cutoff_ry());
    out.k_frac = result.k_frac;
    std::vector<electronic::KPoint> kpoints(result.k_frac.size());
    for (std::size_t k = 0; k < kpoints.size(); ++k)
    {
        std::ranges::copy(result.k_frac[k], kpoints[k].frac);
        kpoints[k].weight = result.k_weights[k];
    }
    const internal::KpointBasisGrid basis =
        internal::build_kpoint_basis_grid(out.grid, geometry.ao.basis, kpoints, method.eps_default());
    const auto add = [&](int n_occ, const std::vector<linalg::CplxMatrix>& C_k,
                         const std::vector<std::vector<double>>& eps_k) {
        if (C_k.size() != kpoints.size() || eps_k.size() != kpoints.size())
        {
            throw std::invalid_argument(std::string(request.caller) +
                                        ": the reference has no orbitals at the k points");
        }
        std::vector<const linalg::CplxMatrix*> C;
        std::vector<const std::vector<double>*> eps;
        for (std::size_t k = 0; k < kpoints.size(); ++k)
        {
            C.push_back(&C_k[k]);
            eps.push_back(&eps_k[k]);
        }
        out.channels.push_back(make_channel<Cplx, linalg::CplxMatrix>(
            request, n_occ, C, eps, [&](int k, const linalg::CplxMatrix& matrix, int count) {
                return internal::orbitals_on_grid(basis, k, matrix, 0, count);
            }));
    };
    if (!method.is_uks())
    {
        add(method.n_occ(), result.C_k, result.eps_k);
        return out;
    }
    add(method.n_alpha(), result.C_k, result.eps_k);
    add(method.n_beta(), result.C_k_beta, result.eps_k_beta);
    return out;
}

template <class T>
int count_occupied(const CorrelationOrbitals<T>& orbitals)
{
    int n = 0;
    for (const OrbitalChannel<T>& channel : orbitals.channels)
        n += channel.n_occ;
    return n;
}

template <class T>
int count_virtual(const CorrelationOrbitals<T>& orbitals)
{
    int n = 0;
    for (const OrbitalChannel<T>& channel : orbitals.channels)
        n += channel.n_virt;
    return n;
}

/// Density of the occupied orbitals of a channel [e/Bohr³].
template <class T>
std::vector<double> occupied_density(const CorrelationOrbitals<T>& orbitals, const OrbitalChannel<T>& channel)
{
    std::vector<double> rho(static_cast<std::size_t>(orbitals.grid.npts()), 0.0);
    for (int k = 0; k < orbitals.nk(); ++k)
    {
        const double occupation = orbitals.degeneracy() / orbitals.nk();
        for (int i = 0; i < channel.n_occ; ++i)
        {
            const T* psi = channel.orbital(k, i);
            for (std::size_t g = 0; g < rho.size(); ++g)
                rho[g] += occupation * std::norm(psi[g]);
        }
    }
    return rho;
}

/// Local exchange-correlation potential of the first channel.
template <class T>
std::vector<double> xc_potential(const CorrelationOrbitals<T>& orbitals, xc::XCType xc)
{
    const std::vector<double> rho = occupied_density(orbitals, orbitals.channels.front());
    if (orbitals.channels.size() == 1)
        return internal::evaluate_xc_rks(orbitals.grid, rho, xc).vxc_r;
    return internal::evaluate_xc_uks(orbitals.grid, rho, occupied_density(orbitals, orbitals.channels.back()), xc)
        .vxc_a;
}

} // namespace

G0W0Result internal::report_levels(Quasiparticles levels, std::vector<std::vector<double>> reference, int n_occ)
{
    const int homo = n_occ - 1;
    const int lumo = n_occ;
    const auto smallest_gap = [&](const std::vector<std::vector<double>>& energies) {
        return std::ranges::min_element(energies, {}, [&](const std::vector<double>& e) { return e[lumo] - e[homo]; });
    };
    const auto best = smallest_gap(levels.energies);
    const auto best_reference = smallest_gap(reference);
    const auto k = best - levels.energies.begin();

    G0W0Result out;
    out.qp_energy_ha = *best;
    out.mf_energy_ha = reference[k];
    out.sigma_x_ha = levels.exchange[k];
    out.vxc_ha = levels.xc[k];
    out.gap_ev = ((*best)[lumo] - (*best)[homo]) * units::kHartreeInEv;
    out.mf_gap_ev = ((*best_reference)[lumo] - (*best_reference)[homo]) * units::kHartreeInEv;
    out.ip_ev = -(*best)[homo] * units::kHartreeInEv;
    out.ea_ev = (*best)[lumo] * units::kHartreeInEv;
    out.n_occ = n_occ;
    out.converged = levels.converged;
    out.direct_k = static_cast<int>(k);
    out.k_indices.resize(levels.energies.size());
    std::iota(out.k_indices.begin(), out.k_indices.end(), 0);
    out.qp_energy_k_ha = std::move(levels.energies);
    out.mf_energy_k_ha = std::move(reference);
    out.sigma_x_k_ha = std::move(levels.exchange);
    out.vxc_k_ha = std::move(levels.xc);

    // Corrections can reorder levels inside either KS occupation sector.
    out.cbm_band = n_occ;
    const auto& qp = out.qp_energy_k_ha;
    for (const int row : out.k_indices)
    {
        for (int band = 0; band < n_occ; ++band)
        {
            if (qp[row][band] > qp[out.vbm_k][out.vbm_band])
            {
                out.vbm_k = row;
                out.vbm_band = band;
            }
        }
        for (int band = n_occ; std::cmp_less(band, qp[row].size()); ++band)
        {
            if (qp[row][band] < qp[out.cbm_k][out.cbm_band])
            {
                out.cbm_k = row;
                out.cbm_band = band;
            }
        }
    }
    out.indirect_gap_ev = (qp[out.cbm_k][out.cbm_band] - qp[out.vbm_k][out.vbm_band]) * units::kHartreeInEv;
    return out;
}

void GpwDft::check_correlation_(const std::string& caller, std::optional<int> max_virt, bool ri) const
{
    if (max_virt && *max_virt < 1)
        throw std::invalid_argument(caller + ": max_virt must be >= 1 (got " + std::to_string(*max_virt) + ")");
    if (!built_)
        throw std::logic_error(caller + " called before build(): validate the configuration first");
    if (use_ot())
        throw std::invalid_argument(caller + ": OT has no virtual orbitals; use diagonalization");
    if (!has_reference_() || cell_ != internal::GpwDftAccess::geometry(*this).cell)
        throw std::logic_error(caller + " needs a converged calc_energy() of the current method and cell first");
    if (result_.n_kpts > 0 && !ri)
        throw std::invalid_argument(caller + ": k points need ri = true");
}

void GpwDft::require_fixed_occupations_(const std::string& caller) const
{
    if (smearing() != ATV::electronic::Smearing::none || !result_.f_k.empty() || !result_.f_k_beta.empty())
        throw std::invalid_argument(caller + " requires fixed occupations: run the SCF again without smearing");
}

const Mp2Result& GpwDft::mp2(std::optional<int> max_virt, bool ri, double os_scale, double ss_scale)
{
    if (!std::isfinite(os_scale) || !std::isfinite(ss_scale))
        throw std::invalid_argument("GpwDft::mp2: os_scale and ss_scale must be finite");
    check_correlation_("GpwDft::mp2", max_virt, ri);
    require_fixed_occupations_("GpwDft::mp2");
    const OrbitalRequest request{"GpwDft::mp2", max_virt};
    const bool use_ri = ri && !nonperiodic();
    const auto evaluate = [&](const auto& orbitals) {
        const internal::Mp2Energies e = mp2_energies(orbitals, use_ri ? PairAssembly::stored : PairAssembly::direct);
        const double e_corr = os_scale * e.opposite_spin + ss_scale * e.same_spin;
        mp2_result_ = {.e_corr = e_corr,
                       .e_corr_os = e.opposite_spin,
                       .e_corr_ss = e.same_spin,
                       .e_scf = result_.energy_ha,
                       .e_total = result_.energy_ha + e_corr,
                       .n_occ = count_occupied(orbitals),
                       .n_virt = count_virtual(orbitals),
                       .ri = use_ri,
                       .n_kpts = result_.n_kpts};
    };
    if (result_.n_kpts > 0)
    {
        evaluate(bloch_orbitals(*this, request));
    }
    else
    {
        evaluate(gamma_orbitals(*this, request));
    }
    return mp2_result_;
}

const RpaResult& GpwDft::direct_rpa(std::optional<int> max_virt, bool ri)
{
    check_correlation_("GpwDft::direct_rpa", max_virt, ri);
    require_fixed_occupations_("GpwDft::direct_rpa");
    const OrbitalRequest request{"GpwDft::direct_rpa", max_virt};
    const bool use_ri = ri && !nonperiodic();
    const auto evaluate = [&](const auto& orbitals) {
        internal::RpaEnergy e = rpa_energy(orbitals, use_ri ? PairAssembly::stored : PairAssembly::direct);
        rpa_result_ = {.e_corr = e.correlation,
                       .e_scf = result_.energy_ha,
                       .e_total = result_.energy_ha + e.correlation,
                       .tr_A = e.trace,
                       .n_occ = count_occupied(orbitals),
                       .n_virt = count_virtual(orbitals),
                       .ri = use_ri,
                       .n_kpts = result_.n_kpts,
                       .omega_ha = std::move(e.excitations)};
    };
    if (result_.n_kpts > 0)
    {
        evaluate(bloch_orbitals(*this, request));
    }
    else
    {
        evaluate(gamma_orbitals(*this, request));
    }
    return rpa_result_;
}

const G0W0Result& GpwDft::g0w0(std::optional<int> max_virt, bool ri, G0W0Exchange exchange)
{
    check_correlation_("GpwDft::g0w0", max_virt, ri);
    require_fixed_occupations_("GpwDft::g0w0");
    if (is_uks() && n_alpha() < 1)
        throw std::invalid_argument("GpwDft::g0w0: the reported alpha channel has no electrons");
    const OrbitalRequest request{"GpwDft::g0w0", max_virt, true};
    const auto evaluate = [&](auto orbitals) {
        auto levels = quasiparticles(orbitals, xc_potential(orbitals, xc()), exchange);
        auto& channel = orbitals.channels.front();
        g0w0_result_ = internal::report_levels(std::move(levels), std::move(channel.energies), channel.n_occ);
        g0w0_result_.k_frac = std::move(orbitals.k_frac);
        g0w0_result_.n_virt = count_virtual(orbitals);
    };
    if (result_.n_kpts > 0)
    {
        evaluate(bloch_orbitals(*this, request));
    }
    else
    {
        evaluate(gamma_orbitals(*this, request));
    }
    g0w0_result_.ri = ri && !nonperiodic();
    g0w0_result_.n_kpts = result_.n_kpts;
    return g0w0_result_;
}

} // namespace ATV::cpu::gpw
