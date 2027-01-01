/// @file src/cpu/semiempirical/dftb2_lc.cpp
/// @brief Molecular LC-DFTB, Lutsker, Aradi and Niehaus, JCP 143, 184107 (2015).
#include "dftb2_forces_common.h"
#include "dftb2_workspace.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/cpu/neighbor/pair_list.h"
#include "atomiverse/cpu/semiempirical/basis_data/dftb_ob2_tables.h"
#include "atomiverse/cpu/semiempirical/internal/dftb_gamma.h"
#include "atomiverse/cpu/semiempirical/internal/mio_sk_block.h"
#include "atomiverse/cpu/semiempirical/internal/mio_sk_table.h"

namespace ATV::cpu::semiempirical
{
namespace
{
namespace ob2 = basis_data::ob2;

// Integral of exp(-omega*r)/r between normalized spherical Slater densities
// [atomic units]. In Fourier space each density contributes t^4/(k^2+t^2)^2.
// Partial fractions give two double poles or one fourth-order pole.
template <bool Derivative = false>
double yukawa(double a, double b, double r)
{
    constexpr double w = ob2::omega;
    const double da = a * a - w * w;
    const double db = b * b - w * w;
    const double scale = a * a * b * b / (da * db);
    if (a == b)
    {
        const double x = a * r;
        const double u = da / (a * a);
        const double polynomial = a * u * (0.5 + u * ((1 + x) / 8 + u * (3 + 3 * x + x * x) / 48));
        const double difference = r == 0 ? a - w : (std::exp(-w * r) - std::exp(-x)) / r;
        if constexpr (Derivative)
        {
            // Only off-site terms move. Differentiate in Bohr.
            const double dp = a * a * u * u * (1. / 8 + u * (3 + 2 * x) / 48);
            const double dd = (a * std::exp(-x) - w * std::exp(-w * r) - difference) / r;
            return scale * scale * (dd + std::exp(-x) * (a * polynomial - dp));
        }
        return scale * scale * (difference - std::exp(-x) * polynomial);
    }
    const auto pole = [r](double t, double other, double d) {
        const double diff = other * other - t * t;
        const double p = t * t * other * other / diff;
        const double tail = (1 / d - 2 / diff) / r;
        const double factor = p * p * std::exp(-t * r) / d;
        if constexpr (Derivative)
            return factor * (-t * (0.5 / t + tail) - tail / r);
        return factor * (0.5 / t + tail);
    };
    double leading = scale * scale * std::exp(-w * r) / r;
    if constexpr (Derivative)
        leading *= -w - 1. / r;
    return leading - pole(a, b, da) - pole(b, a, db);
}

using linalg::RealMatrix;

// D = P - P0, G is the long-range gamma lifted to AO indices, * denotes
// elementwise multiplication. K = -[G*(SDS) + sym((S(G*D)+2G*(SD))S)]/8.
// The two scratch matrices are available again for the eigensolve.
void fock(const RealMatrix& d, const RealMatrix& g, const RealMatrix& s, RealMatrix& t, RealMatrix& k, RealMatrix& u,
          RealMatrix& v)
{
    const int n = static_cast<int>(s.shape(0));
    auto multiply = [n](const RealMatrix& a, const RealMatrix& b, RealMatrix& c) {
        linalg::internal::gemm('N', 'N', n, n, n, 1., a.data(), n, b.data(), n, 0., c.data(), n);
    };
    multiply(s, d, t);
    multiply(t, s, k);
    for (std::size_t i = 0; i < g.size(); ++i)
        u.data()[i] = d.data()[i] * g.data()[i];
    multiply(s, u, v);
    for (std::size_t i = 0; i < g.size(); ++i)
        v.data()[i] += 2 * g.data()[i] * t.data()[i];
    multiply(v, s, u);
    for (int j = 0; j < n; ++j)
    {
        for (int i = j; i < n; ++i)
            k(j, i) = k(i, j) = -0.125 * (g(i, j) * k(i, j) + 0.5 * (u(i, j) + u(j, i)));
    }
}

// The parent list may contain only a periodic image of a partner, or
// several. Each owner contributes once, at its unwrapped position.
int molecular_owner(const LaunchContext* mounted, int row, int atoms)
{
    if (row >= atoms)
    {
        if (!mounted || !mounted->runtime.md.image_owner || row >= mounted->runtime.md.image_owner_rows)
            throw std::runtime_error("LC-DFTB requires local owners for every image");
        row = mounted->runtime.md.image_owner[row];
    }
    if (row < 0 || row >= atoms)
        throw std::runtime_error("LC-DFTB requires all atoms on one process");
    return row;
}
} // namespace

void DFTB2::set_range_separation(std::optional<double> omega)
{
    if (omega)
    {
        if (solvation())
            throw std::invalid_argument("LC-DFTB requires vacuum without GBSA");
        if (!hubbard_correction_.empty())
            throw std::invalid_argument("LC-DFTB does not support FLL");
        if (*omega != ob2::omega)
            throw std::invalid_argument("LC-DFTB: OB2 base requires omega = 0.3 per Bohr");
        if (sk_set_ != DftbSkSet::MioSketch || boundary_ != DftbBoundary::cluster || multiplicity_ != 1 ||
            electronic_temperature_ > 0 || onsite_ || has_hubbard_u() || shell_resolved_spin_ || !spin_w_ha_.empty() ||
            predictor_order() || (d3() && d3()->periodic) || d4() || shell_resolved_scc_ ||
            electric_field_ != std::array<double, 3>{})
        {
            throw std::invalid_argument("LC-DFTB: switch from a restricted mio cluster at 0 K without spin, on-site "
                                        "terms, u_eff, shell SCC, field, D4, periodic D3 or predictor");
        }
    }
    range_separation_ = omega;
    workspace_->lc.reset();
    workspace_->spin_species.clear();
    invalidate_results();
}

void DFTB2::Workspace::prepare_lc(const Frame& frame)
{
    if (!lc)
        lc.emplace();
    auto& state = *lc;
    const auto species = frame.span(kAtom_atomic_number);
    const auto atoms = static_cast<std::size_t>(frame.nlocal());
    state.element.resize(atoms);
    state.seen.resize(atoms);
    state.offsets.assign(1, 0);
    state.reference.clear();
    double electrons = -static_cast<double>(owner->charge_);
    for (std::size_t a = 0; a < atoms; ++a)
    {
        const auto* row = std::ranges::find(ob2::elements, species[a], &basis_data::DftbElementRow::z);
        if (row == std::end(ob2::elements))
            throw std::invalid_argument("LC-DFTB: OB2 base supports H, C, N and O");
        state.element[a] = static_cast<int>(row - ob2::elements);
        state.offsets.push_back(state.offsets.back() + row->n_ao);
        electrons += row->n_val;
        state.reference.push_back(row->n_ao == 1 ? 1. : 2.);
        if (row->n_ao == 4)
            state.reference.insert(state.reference.end(), 3, (row->n_val - 2.) / 3.);
    }
    const auto n = state.reference.size();
    if (electrons < 0 || electrons > 2. * n)
        throw std::invalid_argument("LC-DFTB: electron count outside orbital capacity");
    pairs = internal::dftb2::resolve_occupancy(electrons, 1).n_alpha;
    prepare_gamma(frame.nlocal(), state.offsets.back(), false);
    state.gamma.resize({atoms, atoms});
    for (auto* matrix : {&state.long_range, &state.delta, &state.product, &state.exchange})
        matrix->resize({n, n});
    const auto size = n * (n + 1) / 2;
    state.input.resize(size);
    state.output.resize(size);
    mixer.reset(size, owner->mix_beta());
    owner->last_dq_.reserve(atoms);
    owner->last_spin_.reserve(atoms);
}

double DFTB2::Workspace::assemble_lc(const Frame& frame, const LaunchContext* mounted, const PairList& list,
                                     LcDensity& state)
{
    const auto& offset = state.offsets;
    const int atoms = frame.nlocal();
    if (list.inum != atoms)
        throw std::runtime_error("LC-DFTB needs a full NeighborList spanning the molecule");
    const auto x = frame.span(kAtom_x);
    const auto y = frame.span(kAtom_y);
    const auto z = frame.span(kAtom_z);
    H0.fill(0.);
    S.fill(0.);
    double repulsive = 0.;
    std::ranges::fill(state.seen, -1);
    auto set_kernel = [&](int a, int b, double r) {
        const double ua = ob2::elements[state.element[a]].hubbard_u;
        const double ub = ob2::elements[state.element[b]].hubbard_u;
        const double full = a == b ? ua : internal::dftb_gamma::gamma_eV(r, ua, ub);
        state.gamma(a, b) = full;
        const double lr =
            full - units::kHartreeInEv * yukawa(3.2 * ua * units::kEvInHartree, 3.2 * ub * units::kEvInHartree,
                                                r * units::kAngstromInBohr);
        for (int j = offset[b]; j < offset[b + 1]; ++j)
            std::fill_n(&state.long_range(offset[a], j), offset[a + 1] - offset[a], lr);
    };
    for (int a = 0; a < atoms; ++a)
    {
        const auto& row = ob2::elements[state.element[a]];
        for (int i = offset[a]; i < offset[a + 1]; ++i)
        {
            H0(i, i) = i == offset[a] ? row.e_s : row.e_p;
            S(i, i) = 1.;
        }
        set_kernel(a, a, 0.);
        int count = 0;
        for (int index = 0; index < list.numneigh[a]; ++index)
        {
            const int b = molecular_owner(mounted, list.neighbors[list.firstneigh[a] + index], atoms);
            if (b == a || state.seen[b] == a)
                continue;
            state.seen[b] = a;
            ++count;
            const double dx = x[b] - x[a];
            const double dy = y[b] - y[a];
            const double dz = z[b] - z[a];
            const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
            if (!(r > 1e-10))
                throw std::invalid_argument("LC-DFTB requires distinct atom positions");
            set_kernel(a, b, r);
            if (r > row.r_cut)
                continue;
            constexpr auto stride = std::size(ob2::elements);
            const internal::MioSkTable ab(ob2::pairs[state.element[a] * stride + state.element[b]]);
            const internal::MioSkTable ba(ob2::pairs[state.element[b] * stride + state.element[a]]);
            internal::MioSketchPair(row, ob2::elements[state.element[b]])
                .add_block(dx, dy, dz, r, H0, S, offset[a], offset[b], ab, ba);
            if (b > a)
                repulsive += ab.repulsive(r);
        }
        if (count != atoms - 1)
            throw std::runtime_error("LC-DFTB needs a full NeighborList spanning the molecule");
    }
    return repulsive;
}

double DFTB2::Workspace::launch_lc(const Frame& frame, const LaunchContext* context,
                                   internal::dftb2::EnergyTerms& terms, Runtime* host, bool forces, bool stress)
{
    if (stress)
        throw std::invalid_argument("LC-DFTB does not support stress");
    if (!context || !context->runtime.md.full_pair_list)
        throw std::invalid_argument("LC-DFTB needs a full NeighborList spanning the molecule");
    if (!lc)
        throw std::logic_error("LC-DFTB: prepare the molecular basis before launch");
    auto& state = *lc;
    const auto& offset = state.offsets;
    const int n = offset.back();
    const int atoms = frame.nlocal();
    terms.repulsive = assemble_lc(frame, context, *context->runtime.md.full_pair_list, state);
    eigen->factor(S);
    auto& dq = owner->last_dq_;
    auto& d = state.delta;
    std::ranges::fill(state.input, 0.);
    dq.resize(atoms);
    owner->last_spin_.assign(atoms, 0.);
    mixer.reset(state.input.size(), owner->mix_beta());
    auto potentials = [&] {
        for (int a = 0; a < atoms; ++a)
        {
            const double v = std::inner_product(dq.begin(), dq.end(), &state.gamma(0, a), 0.);
            std::fill(shift_a.begin() + offset[a], shift_a.begin() + offset[a + 1], v);
        }
    };
    auto populations = [&](const RealMatrix& density, bool absolute) {
        internal::ps_diagonal(density, S, n, ps_diag);
        for (int a = 0; a < atoms; ++a)
        {
            dq[a] = std::accumulate(ps_diag.begin() + offset[a], ps_diag.begin() + offset[a + 1], 0.) -
                    (absolute ? ob2::elements[state.element[a]].n_val : 0.);
        }
    };
    const auto result = solve(
        host, owner->max_iter(), owner->tol(),
        [&] {
            std::size_t index = 0;
            for (int j = 0; j < n; ++j)
            {
                for (int i = j; i < n; ++i)
                    d(j, i) = d(i, j) = state.input[index++];
            }
            populations(d, false);
            potentials();
            fock(d, state.long_range, S, state.product, state.exchange, H, P);
            internal::dftb2::apply_shift(H0, S, shift_a, H);
            for (std::size_t i = 0; i < H.size(); ++i)
                H.data()[i] += state.exchange.data()[i];
        },
        [&] {
            eigen->diagonalize(H, eps, [&](const auto&) { return pairs; });
            eigen->backtransform(H, pairs);
            internal::build_density(H, n, pairs, 2., P);
        },
        [&] {
            double error = 0.;
            std::size_t index = 0;
            for (int j = 0; j < n; ++j)
            {
                for (int i = j; i < n; ++i)
                {
                    state.output[index] = P(i, j) - (i == j ? state.reference[i] : 0.);
                    error = std::max(error, std::abs(state.output[index] - state.input[index]));
                    ++index;
                }
            }
            mix_in = dq;
            populations(P, true);
            for (int a = 0; a < atoms; ++a)
                error = std::max(error, std::abs(dq[a] - mix_in[a]));
            set_residual(error);
        },
        [] {}, [&] { state.input = mixer.next(state.input, state.output); });
    internal::dftb2::require_scc_converged(result.converged, result.residual, owner->tol(), owner->max_iter());
    owner->mutable_scc_iterations_() = result.iterations;
    owner->scc_residual_ = result.residual;
    potentials();
    for (int a = 0; a < atoms; ++a)
        terms.scc += 0.5 * dq[a] * shift_a[offset[a]];
    for (int i = 0; i < pairs; ++i)
        terms.band += 2. * eps(i);
    owner->gap_.reset();
    if (pairs > 0 && pairs < n)
        owner->gap_ = eps(pairs) - eps(pairs - 1);
    const double h0 = internal::trace_product(P, H0);
    d = P;
    for (int i = 0; i < n; ++i)
        d(i, i) -= state.reference[i];
    // H0 has contributed its energy. Reuse it here to keep the occupied eigenvectors in H.
    fock(d, state.long_range, S, state.product, state.exchange, H0, P);
    owner->e_exchange_ = 0.5 * internal::trace_product(d, state.exchange);
    if (forces)
        forces_lc(frame, *context, state);
    return h0 + terms.scc + terms.repulsive + owner->e_exchange_;
}

void DFTB2::Workspace::forces_lc(const Frame& frame, const LaunchContext& context, LcDensity& state)
{
    const auto& offset = state.offsets;
    const int n = offset.back();
    const auto& d = state.delta;
    const auto& g = state.long_range;
    const auto& t = state.product; // S D from the final Fock build.
    if (!force_3ob || !force_3ob->fits(n, pairs))
        throw std::logic_error("LC-DFTB: prepare force buffers before launch");
    auto& scratch = *force_3ob;
    internal::weighted_density(H, eps, n, pairs, 2., scratch.W, scratch.scaled);

    // E_x = -sum_ij G_ij [D_ij (SDS)_ij + T_ij T_ji] / 8.
    // Its overlap derivative is -sym[(G*D) T + D (G*T)] / 4, where
    // * is elementwise. Reuse the spent Fock and eigensolver buffers.
    auto& overlap = state.exchange;
    for (std::size_t i = 0; i < g.size(); ++i)
        P.data()[i] = g.data()[i] * d.data()[i];
    linalg::internal::gemm('N', 'N', n, n, n, 1., P.data(), n, t.data(), n, 0., overlap.data(), n);
    for (std::size_t i = 0; i < g.size(); ++i)
        P.data()[i] = g.data()[i] * t.data()[i];
    linalg::internal::gemm('N', 'N', n, n, n, 1., d.data(), n, P.data(), n, 1., overlap.data(), n);
    auto& sds = H;
    linalg::internal::gemm('N', 'N', n, n, n, 1., t.data(), n, S.data(), n, 0., sds.data(), n);

    const auto& list = *context.runtime.md.full_pair_list;
    const auto& dq = owner->last_dq_;
    const auto x = frame.span(kAtom_x);
    const auto y = frame.span(kAtom_y);
    const auto z = frame.span(kAtom_z);
    std::ranges::fill(state.seen, -1);
    for (int a = 0; a < frame.nlocal(); ++a)
    {
        const auto& ea = ob2::elements[state.element[a]];
        for (int index = 0; index < list.numneigh[a]; ++index)
        {
            const int b = molecular_owner(&context, list.neighbors[list.firstneigh[a] + index], frame.nlocal());
            if (b <= a || state.seen[b] == a)
                continue;
            state.seen[b] = a;
            const auto& eb = ob2::elements[state.element[b]];
            const double dx = x[b] - x[a];
            const double dy = y[b] - y[a];
            const double dz = z[b] - z[a];
            const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
            const double dg = internal::dftb_gamma::dgamma_dr_eV(r, ea.hubbard_u, eb.hubbard_u);
            const double dlr =
                dg - units::kHartreePerBohrInEvPerAngstrom * yukawa<true>(3.2 * ea.hubbard_u * units::kEvInHartree,
                                                                          3.2 * eb.hubbard_u * units::kEvInHartree,
                                                                          r * units::kAngstromInBohr);
            // Both directions contribute. The screened interaction extends beyond the SK grids.
            double weight = 0.;
            for (int j = offset[b]; j < offset[b + 1]; ++j)
            {
                for (int i = offset[a]; i < offset[a + 1]; ++i)
                    weight += d(i, j) * sds(i, j) + t(i, j) * t(j, i);
            }
            double radial = dq[a] * dq[b] * dg - 0.25 * weight * dlr;
            double bond[3]{};
            if (r <= ea.r_cut)
            {
                constexpr auto stride = std::size(ob2::elements);
                const internal::MioSkTable ab(ob2::pairs[state.element[a] * stride + state.element[b]]);
                const internal::MioSkTable ba(ob2::pairs[state.element[b] * stride + state.element[a]]);
                radial += ab.d_repulsive_dr(r);
                internal::MioSketchPair(ea, eb).set_block_derivative(dx, dy, dz, r, scratch.dH0, scratch.dS, 0, 0, ab,
                                                                     ba);
                const double shift = 0.5 * (shift_a[offset[a]] + shift_a[offset[b]]);
                for (int j = offset[b]; j < offset[b + 1]; ++j)
                {
                    for (int i = offset[a]; i < offset[a + 1]; ++i)
                    {
                        // The neutral reference is diagonal, so P_ij = D_ij on this block.
                        const double ds = shift * d(i, j) - scratch.W(i, j) - 0.125 * (overlap(i, j) + overlap(j, i));
                        for (int k = 0; k < 3; ++k)
                        {
                            bond[k] += 2. * (d(i, j) * scratch.dH0[k](i - offset[a], j - offset[b]) +
                                             ds * scratch.dS[k](i - offset[a], j - offset[b]));
                        }
                    }
                }
            }
            bond[0] += radial * dx / r;
            bond[1] += radial * dy / r;
            bond[2] += radial * dz / r;
            internal::dftb2::add_pair_force(bond, a, b, force[0].data(), force[1].data(), force[2].data());
        }
    }
}
} // namespace ATV::cpu::semiempirical
