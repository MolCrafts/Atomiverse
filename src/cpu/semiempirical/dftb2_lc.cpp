/// @file src/cpu/semiempirical/dftb2_lc.cpp
/// @brief Molecular LC-DFTB, Lutsker, Aradi and Niehaus, JCP 143, 184107 (2015).
#include "dftb2_workspace.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/cpu/neighbor/frame_pairs.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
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
        return scale * scale * (difference - std::exp(-x) * polynomial);
    }
    const auto pole = [r](double t, double other, double d) {
        const double diff = other * other - t * t;
        const double p = t * t * other * other / diff;
        return p * p * std::exp(-t * r) / d * (0.5 / t + (1 / d - 2 / diff) / r);
    };
    return scale * scale * std::exp(-w * r) / r - pole(a, b, da) - pole(b, a, db);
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
        if (*omega != ob2::omega)
            throw std::invalid_argument("LC-DFTB: OB2 base requires omega = 0.3 per Bohr");
        if (sk_set_ != DftbSkSet::MioSketch || boundary_ != DftbBoundary::cluster || multiplicity_ != 1 ||
            electronic_temperature_ > 0 || onsite_ || has_hubbard_u() || shell_resolved_spin_ || !spin_w_ha_.empty() ||
            predictor_order() || (dispersion_ && dispersion_->periodic))
        {
            throw std::invalid_argument("LC-DFTB: switch from a restricted mio cluster at 0 K without spin, on-site "
                                        "terms, u_eff, periodic D3 or predictor");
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

double DFTB2::Workspace::assemble_lc(const Frame& frame, const LaunchContext* mounted, LcDensity& state)
{
    const auto& offset = state.offsets;
    const int atoms = frame.nlocal();
    // Gamma has no radial cutoff. Standalone calls register a full list
    // on the unwrapped molecule without generating any periodic images.
    std::optional<Frame> whole;
    std::optional<NeighborList<>> provider;
    std::optional<FramePairs> snapshot;
    const PairList* list = mounted ? mounted->runtime.md.full_pair_list : nullptr;
    if (!mounted)
    {
        whole.emplace(atoms);
        double diameter2 = 0.;
        for (const auto key : {kAtom_x, kAtom_y, kAtom_z})
        {
            const auto column = frame.span(key);
            std::copy_n(column.data(), atoms, whole->span(key).data());
            const auto [lo, hi] = std::minmax_element(column.data(), column.data() + atoms);
            const double width = static_cast<double>(*hi) - *lo;
            diameter2 += width * width;
        }
        if (!std::isfinite(diameter2))
            throw std::invalid_argument("LC-DFTB: invalid molecular diameter");
        provider.emplace(std::sqrt(diameter2) * 1.001 + .01, .01);
        snapshot.emplace(*whole, *provider);
        list = snapshot->context().runtime.md.full_pair_list;
    }
    if (!list || list->inum != atoms)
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
        for (int index = 0; index < list->numneigh[a]; ++index)
        {
            const int b = molecular_owner(mounted, list->neighbors[list->firstneigh[a] + index], atoms);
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

double DFTB2::Workspace::launch_lc(const Frame& frame, const LaunchContext* mounted,
                                   internal::dftb2::EnergyTerms& terms, Runtime* host, bool forces, bool stress)
{
    if (forces || stress)
        throw std::invalid_argument("LC-DFTB supports energy only, without forces or stress");
    if (!lc)
        throw std::logic_error("LC-DFTB: prepare the molecular basis before launch");
    auto& state = *lc;
    const auto& offset = state.offsets;
    const int n = offset.back();
    const int atoms = frame.nlocal();
    terms.repulsive = assemble_lc(frame, mounted, state);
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
    fock(d, state.long_range, S, state.product, state.exchange, H, P);
    owner->e_exchange_ = 0.5 * internal::trace_product(d, state.exchange);
    return h0 + terms.scc + terms.repulsive + owner->e_exchange_;
}
} // namespace ATV::cpu::semiempirical
