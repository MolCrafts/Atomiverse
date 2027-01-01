/// @file src/cpu/semiempirical/td_dftb2.cpp
/// @brief Linear-response TD-DFTB (Casida) on the DFTB2 ground state.
///
/// Niehaus, Suhai, Della Sala, Lugli, Elstner, Seifert, Frauenheim,
/// Phys. Rev. B 63, 085108 (2001).
#include "dftb2_workspace.h"
#include "td_dftb.h"
#include "td_dftb2_kmesh.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "atomiverse/core/units.h"
#include "atomiverse/cpu/frame/internal/open_positions.h"
#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/cpu/linalg/internal/lapack.h"
#include "atomiverse/cpu/semiempirical/internal/dftb2.h"

namespace ATV::cpu::semiempirical
{
using basis_data::DftbElementRow;
using internal::dftb2::build_gamma;
using internal::dftb2::element_row;
using internal::dftb2::kDftbSpinHowto;
using internal::dftb2::Occupancy;
using internal::dftb2::resolve_occupancy;
using internal::dftb2::SccResult;

internal::CasidaRoots::CasidaRoots(const TdDftbResult& response, int n_states)
{
    const int n_pair = response.n_pair;
    const bool singlet = response.channel == TdDftbChannel::singlet;
    constexpr double zero = 0.0;
    // DSYEVR overwrites its input. Keep the public matrix intact and read
    // its row-major lower triangle as column-major upper.
    // For a majority of roots, let DSYEVR use its full-spectrum solver
    // instead of bisecting each selected eigenvalue. This computes fewer
    // than twice the requested roots and keeps small windows selective.
    const int last = n_states > n_pair / 2 ? n_pair : n_states;
    auto omega = response.casida_ev2;
    const char job = singlet ? 'V' : 'N';
    constexpr int first = 1;
    constexpr int query = -1;
    lambda.resize(n_pair);
    if (singlet)
        vectors.resize(static_cast<std::size_t>(n_pair) * last);
    double unused = 0;
    double* F = singlet ? vectors.data() : &unused;
    std::vector<int> support(2 * static_cast<std::size_t>(last));
    int found = 0;
    int info = 0;
    int liwork = 0;
    double worksize = 0;
    dsyevr_(&job, "I", "U", &n_pair, omega.data(), &n_pair, &zero, &zero, &first, &last, &zero, &found, lambda.data(),
            F, &n_pair, support.data(), &worksize, &query, &liwork, &query, &info);
    if (info)
        throw std::runtime_error("TD-DFTB: DSYEVR workspace query failed");
    const int lwork = static_cast<int>(worksize);
    std::vector<double> work(lwork);
    std::vector<int> iwork(liwork);
    dsyevr_(&job, "I", "U", &n_pair, omega.data(), &n_pair, &zero, &zero, &first, &last, &zero, &found, lambda.data(),
            F, &n_pair, support.data(), work.data(), &lwork, iwork.data(), &liwork, &info);
    if (info || found != last)
        throw std::runtime_error("TD-DFTB: DSYEVR failed to return requested roots");
    lambda.resize(n_states);
    if (singlet)
        vectors.resize(static_cast<std::size_t>(n_pair) * n_states);
}

namespace
{

/// @throws std::runtime_error for a reference state without linear response,
///         std::invalid_argument for a value out of range.
void require_casida_support(const DFTB2& method, TdDftbChannel channel, double coupling_scale)
{
    if (method.sk_set() != DftbSkSet::MioSketch)
    {
        throw std::runtime_error("DFTB2::td_casida: MioSketch SK path only (linear response is not "
                                 "implemented on the 3ob tables)");
    }
    if (method.multiplicity() != 1)
    {
        throw std::runtime_error("DFTB2::td_casida: closed-shell reference only (multiplicity must "
                                 "be 1); spin-polarized TD-DFTB is not implemented");
    }
    if (!std::isfinite(coupling_scale) || coupling_scale < 0.0)
        throw std::invalid_argument("DFTB2::td_casida: coupling_scale must be finite and >= 0");
    if (channel == TdDftbChannel::triplet)
    {
        if (method.shell_resolved_spin())
        {
            throw std::runtime_error("DFTB2::td_casida: the triplet kernel has no shell-resolved "
                                     "spin; call set_spin without it");
        }
        if (method.spin_w_ha().empty())
        {
            throw std::invalid_argument(std::string("DFTB2::td_casida: a triplet needs spin constants") +
                                        kDftbSpinHowto);
        }
    }
}

/// Pair transition dipoles μ_ia = Σ_A q^{ia}_A R_A [e·Å].
std::vector<double> pair_dipoles(const std::vector<double>& transition_charge, int n_pair, const Frame& frame)
{
    const int n_at = frame.nlocal();
    const auto x = frame.span(kAtom_x);
    const auto y = frame.span(kAtom_y);
    const auto z = frame.span(kAtom_z);
    std::vector<double> mu_pair(3 * static_cast<std::size_t>(n_pair));
    for (int p = 0; p < n_pair; ++p)
    {
        double* mu = mu_pair.data() + 3 * static_cast<std::size_t>(p);
        for (int a = 0; a < n_at; ++a)
        {
            const double q = transition_charge[static_cast<std::size_t>(p) * n_at + a];
            mu[0] += q * x[a];
            mu[1] += q * y[a];
            mu[2] += q * z[a];
        }
    }
    return mu_pair;
}

/// Ω = D² + 4 λ √D K √D [eV²] from the transition charges of `out`, with
/// D = diag(Δε). K uses the SCC charge Hessian for singlets and the spin constants W for triplets.
void fill_casida_matrix(TdDftbResult& out, const std::vector<double>& de, std::span<const double> kernel_ev,
                        std::span<const double> spin_w_ev)
{
    const int n_at = out.n_atoms;
    const int n_pair = out.n_pair;
    const auto nat = static_cast<std::size_t>(n_at);
    const auto pairs = static_cast<std::size_t>(n_pair);
    // Pair-major buffers are column-major X^T, Y^T to BLAS. X = sqrt(D) Q, Y =
    // X G. Restricted full response has A+B = D+4K. Compute both triangles.
    auto weighted = out.transition_charge;
    for (std::size_t p = 0; p < pairs; ++p)
    {
        const double scale = std::sqrt(de[p]);
        for (std::size_t a = 0; a < nat; ++a)
            weighted[p * nat + a] *= scale;
    }
    std::vector<double> coupled(weighted.size());
    constexpr double one = 1.0;
    constexpr double zero = 0.0;
    if (out.channel == TdDftbChannel::singlet)
    {
        // The charge Hessian is symmetric, so its rows serve as columns.
        dgemm_("N", "N", &n_at, &n_pair, &n_at, &one, kernel_ev.data(), &n_at, weighted.data(), &n_at, &zero,
               coupled.data(), &n_at);
    }
    else
    {
        for (std::size_t p = 0; p < pairs; ++p)
        {
            for (std::size_t a = 0; a < nat; ++a)
                coupled[p * nat + a] = weighted[p * nat + a] * spin_w_ev[a];
        }
    }
    const double factor = 4.0 * out.coupling_scale;
    out.casida_ev2.resize(pairs * pairs);
    dgemm_("T", "N", &n_pair, &n_pair, &n_at, &factor, weighted.data(), &n_at, coupled.data(), &n_at, &zero,
           out.casida_ev2.data(), &n_pair);
    for (std::size_t p = 0; p < pairs; ++p)
        out.casida_ev2[p * pairs + p] += de[p] * de[p];
}

} // namespace

TdDftbResult DFTB2::td_casida(const Frame& frame, int n_states, TdDftbChannel channel, int n_occ_window,
                              int n_virt_window, double coupling_scale) const
{
    if (range_separation_)
        throw std::invalid_argument("LC-DFTB requires a range-separated response kernel");
    if (solvation())
        throw std::invalid_argument("DFTB2: remove GBSA before computing excitations");
    if (shell_resolved_scc_)
        throw std::invalid_argument("DFTB2: TD response needs atomic SCC");
    if (!hubbard_correction_.empty())
        throw std::invalid_argument("DFTB2: TD response does not support FLL");
    if (onsite_)
        throw std::invalid_argument("DFTB2: TD response does not support on-site correction");
    if (electronic_temperature_ > 0)
        throw std::invalid_argument("TD-DFTB requires zero electronic temperature");
    if (units::needs_conversion(frame, "electronic"))
    {
        return td_casida(units::convert(frame, "electronic"), n_states, channel, n_occ_window, n_virt_window,
                         coupling_scale);
    }

    require_casida_support(*this, channel, coupling_scale);

    const bool mesh = !k_points_.is_gamma_only();
    if (mesh && has_hubbard_u())
        throw std::runtime_error("DFTB2::td_casida: multi-k not supported with u_eff");

    const int n_at = frame.nlocal();
    if (n_at < 1)
        throw std::invalid_argument("DFTB2::td_casida: empty frame");
    // The dipoles need every molecule whole, and so does the Hamiltonian of a cluster.
    Frame whole(frame);
    const cpu::internal::OpenPositions open(whole);
    const Frame& hamiltonian = boundary_ == DftbBoundary::cluster ? whole : frame;
    const int* type = hamiltonian.span(kAtom_atomic_number).data();
    const StorageReal* x = hamiltonian.span(kAtom_x).data();
    const StorageReal* y = hamiltonian.span(kAtom_y).data();
    const StorageReal* z = hamiltonian.span(kAtom_z).data();

    // Element rows + atomic-orbital offsets: the same walk launch_mio does.
    std::vector<const DftbElementRow*> el(static_cast<std::size_t>(n_at));
    std::vector<int> ao0(static_cast<std::size_t>(n_at) + 1, 0);
    double n_elec = -static_cast<double>(charge_);
    for (int a = 0; a < n_at; ++a)
    {
        el[static_cast<std::size_t>(a)] = &element_row(type[a]);
        if (el[a]->n_ao > 4)
            throw std::invalid_argument("TD-DFTB needs an s/p basis (H/C/N/O)");
        n_elec += el[static_cast<std::size_t>(a)]->n_val;
        ao0[static_cast<std::size_t>(a) + 1] = ao0[static_cast<std::size_t>(a)] + el[static_cast<std::size_t>(a)]->n_ao;
    }
    const int n_ao = ao0[static_cast<std::size_t>(n_at)];
    if (n_ao < 1)
        throw std::runtime_error("DFTB2::td_casida: no basis functions");

    std::vector<double> spin_w_ev(static_cast<std::size_t>(n_at), 0.0);
    if (channel == TdDftbChannel::triplet)
    {
        internal::collapse_spin_w_ev(spin_w_ha_, {type, static_cast<std::size_t>(n_at)}, spin_w_ev);
    }

    const Occupancy occ = resolve_occupancy(n_elec, multiplicity_);
    if (occ.unrestricted)
    {
        throw std::runtime_error("DFTB2::td_casida: odd electron count — closed-shell reference "
                                 "required");
    }
    const int n_occ = occ.n_alpha;
    TdDftbResult out;
    out.n_atoms = n_at;
    out.channel = channel;
    out.coupling_scale = coupling_scale;
    const int pairs_per_k =
        internal::select_casida_pairs(out, n_states, n_occ, n_ao, n_occ_window, n_virt_window, k_points_.mesh);

    // Ground state at THIS geometry — no cached state, no launch-order coupling.
    const internal::GammaLattice gam =
        build_gamma(el, x, y, z, frame.box, boundary_ == DftbBoundary::lattice, ewald_cutoff_, ewald_accuracy_);
    DFTB2 reference(sk_set_, boundary_, charge_, multiplicity_);
    reference.set_electric_field(electric_field_);
    if (mesh)
    {
        internal::dftb2::BlochOrbitals orbitals;
        const auto gs = reference.workspace_->scc_energy_restricted_kmesh(n_at, n_ao, n_occ, el, ao0, type, x, y, z,
                                                                          frame.box, gam, tol(), max_iter(), mix_beta(),
                                                                          nullptr, k_points_, nullptr, &orbitals);
        internal::dftb2::solve_bloch_casida(out, n_states, pairs_per_k, gs, orbitals, ao0, gam, spin_w_ev);
        return out;
    }
    const SccResult gs = reference.workspace_->scc_energy_restricted(n_at, n_ao, n_occ, el, ao0, type, x, y, z,
                                                                     frame.box, gam, tol(), max_iter(), mix_beta(),
                                                                     /*dq_guess=*/nullptr);

    internal::solve_real_casida(out, n_states, whole, ao0, reference.workspace_->S, *gs.C, *gs.eps,
                                {gam.row(0), static_cast<std::size_t>(n_at) * n_at}, spin_w_ev);
    return out;
}

int internal::select_casida_pairs(TdDftbResult& out, int n_states, int n_occ, int n_ao, int n_occ_window,
                                  int n_virt_window, std::array<int, 3> mesh)
{
    if (n_states < 1)
        throw std::invalid_argument("TD-DFTB: n_states must be >= 1");
    if (n_occ_window < 0 || n_virt_window < 0)
        throw std::invalid_argument("TD-DFTB: occupied/virtual window must be >= 0 (0 = all)");
    const int n_virt = n_ao - n_occ;
    if (n_occ < 1 || n_virt < 1)
    {
        throw std::runtime_error("TD-DFTB: need at least one occupied and one virtual "
                                 "orbital (n_occ=" +
                                 std::to_string(n_occ) + ", n_virt=" + std::to_string(n_virt) + ")");
    }

    // Dense Casida path only; matches the RKS::tddft n_ov cap.
    constexpr int kMaxPairs = 512;
    // Active window: the n_o highest occupied and n_v lowest virtual orbitals.
    const int n_o = (n_occ_window == 0) ? n_occ : std::min(n_occ_window, n_occ);
    const int n_v = (n_virt_window == 0) ? n_virt : std::min(n_virt_window, n_virt);
    // Limit each multiplication before allocating or enumerating a large mesh.
    int n_pair = n_o;
    for (int factor : {n_v, mesh[0], mesh[1], mesh[2]})
    {
        if (n_pair > kMaxPairs / factor)
        {
            throw std::runtime_error("TD-DFTB: pair space exceeds the dense cap " + std::to_string(kMaxPairs) +
                                     " — narrow n_occ_window / n_virt_window (no iterative solver)");
        }
        n_pair *= factor;
    }
    if (n_states > n_pair)
    {
        throw std::invalid_argument("TD-DFTB: n_states " + std::to_string(n_states) + " exceeds the " +
                                    std::to_string(n_pair) + " occupied->virtual pairs in the window");
    }

    out.n_pair = n_pair;
    out.pair_occ.resize(static_cast<std::size_t>(n_pair));
    out.pair_virt.resize(static_cast<std::size_t>(n_pair));
    const int pairs_per_k = n_o * n_v;
    for (int p = 0; p < n_pair; ++p)
    {
        out.pair_occ[p] = n_occ - n_o + (p % pairs_per_k) / n_v;
        out.pair_virt[p] = n_occ + p % n_v;
    }

    return pairs_per_k;
}

void internal::solve_real_casida(TdDftbResult& out, int n_states, const Frame& whole, const std::vector<int>& ao0,
                                 const linalg::RealMatrix& overlap, const linalg::RealMatrix& coefficients,
                                 const linalg::RealVector& eps_ev, std::span<const double> kernel_ev,
                                 std::span<const double> spin_w_ev)
{
    const int n_pair = out.n_pair;
    const int n_at = out.n_atoms;
    std::vector<double> de(static_cast<std::size_t>(n_pair));
    for (int p = 0; p < n_pair; ++p)
    {
        const int i = out.pair_occ[p];
        const int a = out.pair_virt[p];
        de[p] = eps_ev(a) - eps_ev(i);
        if (!(de[p] > 0.0))
        {
            throw std::runtime_error("TD-DFTB: non-positive orbital gap eps_" + std::to_string(a) + " - eps_" +
                                     std::to_string(i) + " = " + std::to_string(de[p]) +
                                     " eV — the Casida sqrt(eps_a - eps_i) form requires a "
                                     "gapped closed-shell reference");
        }
    }

    // Mulliken transition charges q^{ia}_A = 1/2 sum_{mu in A}
    //   (c_{mu i} (S c_a)_mu + c_{mu a} (S c_i)_mu).
    // The selected occupied and virtual columns are adjacent in C. Form
    // S C only for these B columns in O(M² B) work and O(M B) storage.
    const int first_band = out.pair_occ.front();
    const int bands = out.pair_virt.back() + 1 - first_band;
    const int m = ao0.back();
    auto SC = linalg::RealMatrix::from_shape({overlap.shape(0), static_cast<std::size_t>(bands)});
    linalg::internal::gemm('N', 'N', m, bands, m, 1., overlap.data(), m, &coefficients(0, first_band), m, 0., SC.data(),
                           m);
    out.transition_charge.assign(static_cast<std::size_t>(n_pair) * n_at, 0.0);
    for (int p = 0; p < n_pair; ++p)
    {
        const int i = out.pair_occ[static_cast<std::size_t>(p)];
        const int a = out.pair_virt[static_cast<std::size_t>(p)];
        double* qp = out.transition_charge.data() + static_cast<std::size_t>(p) * n_at;
        for (int atom = 0; atom < n_at; ++atom)
        {
            for (int mu = ao0[atom]; mu < ao0[atom + 1]; ++mu)
            {
                qp[atom] +=
                    0.5 * (coefficients(mu, i) * SC(mu, a - first_band) + coefficients(mu, a) * SC(mu, i - first_band));
            }
        }
    }

    fill_casida_matrix(out, de, kernel_ev, spin_w_ev);

    const bool singlet = out.channel == TdDftbChannel::singlet;
    const internal::CasidaRoots roots(out, n_states);

    const std::vector<double> mu_pair =
        singlet ? pair_dipoles(out.transition_charge, n_pair, whole) : std::vector<double>{};

    out.energy_ev.resize(static_cast<std::size_t>(n_states));
    out.oscillator_strength.assign(static_cast<std::size_t>(n_states), 0.0);
    out.transition_dipole.assign(static_cast<std::size_t>(n_states) * 3, 0.0);
    for (int s = 0; s < n_states; ++s)
    {
        const double lam = roots.lambda[s];
        if (!(lam > 0.0))
        {
            throw std::runtime_error("TD-DFTB: non-positive Casida root omega^2 = " + std::to_string(lam) +
                                     " eV^2 (zero mode or imaginary excitation)");
        }
        const double w = std::sqrt(lam);
        out.energy_ev[static_cast<std::size_t>(s)] = w;

        // Triplet is spin-forbidden for electric dipole → f = 0.
        if (!singlet)
            continue;
        // t_α = Σ_p √2 F_{p s} √Δε_p μ_{p,α};  μ_s = t / √ω
        // (Casida ΩF=ω²F normalisation, length form).
        double t[3] = {0, 0, 0};
        for (int p = 0; p < n_pair; ++p)
        {
            const double amp = std::numbers::sqrt2 * roots.vectors[static_cast<std::size_t>(s) * n_pair + p] *
                               std::sqrt(de[static_cast<std::size_t>(p)]);
            for (int axis = 0; axis < 3; ++axis)
                t[axis] += amp * mu_pair[3 * static_cast<std::size_t>(p) + axis];
        }
        const double inv_sqrt_w = 1.0 / std::sqrt(w);
        for (int axis = 0; axis < 3; ++axis)
            out.transition_dipole[static_cast<std::size_t>(s) * 3 + axis] = t[axis] * inv_sqrt_w;
        // f = (2/3) ω |μ_s|² in atomic units. |t|² is in eV Å².
        const double t2 = t[0] * t[0] + t[1] * t[1] + t[2] * t[2];
        out.oscillator_strength[static_cast<std::size_t>(s)] =
            (2.0 / 3.0) * t2 * units::kEvInHartree * units::kAngstromInBohr * units::kAngstromInBohr;
    }

    std::ranges::sort(de);
    de.resize(n_states);
    out.ks_gap_ev = std::move(de);
}

} // namespace ATV::cpu::semiempirical
