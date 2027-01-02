/// @file src/cpu/semiempirical/dftb2_lc.cpp
/// @brief Molecular LC-DFTB, Lutsker, Aradi and Niehaus, JCP 143, 184107 (2015).
#include "dftb2_forces_common.h"
#include "dftb2_term_exchange.h"
#include "dftb2_workspace.h"
#include "dftb2_workspace_scf.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <span>
#include <stdexcept>

#include "atomiverse/core/units.h"
#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/cpu/semiempirical/basis_data/dftb_ob2_tables.h"
#include "atomiverse/cpu/semiempirical/internal/dftb_gamma.h"

namespace ATV::cpu::semiempirical
{
namespace
{
namespace ob2 = basis_data::ob2;
using linalg::RealMatrix;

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

/// The long-range part of gamma [eV] is gamma minus this screened integral.
double screened(double ua_eV, double ub_eV, double r)
{
    return units::kHartreeInEv *
           yukawa(3.2 * ua_eV * units::kEvInHartree, 3.2 * ub_eV * units::kEvInHartree, r * units::kAngstromInBohr);
}

double distance(const StorageReal* x, const StorageReal* y, const StorageReal* z, int a, int b)
{
    return std::hypot(static_cast<double>(x[b]) - x[a], static_cast<double>(y[b]) - y[a],
                      static_cast<double>(z[b]) - z[a]);
}

double screened_slope(double ua_eV, double ub_eV, double r)
{
    return units::kHartreePerBohrInEvPerAngstrom * yukawa<true>(3.2 * ua_eV * units::kEvInHartree,
                                                                3.2 * ub_eV * units::kEvInHartree,
                                                                r * units::kAngstromInBohr);
}
} // namespace

namespace internal::dftb2
{
void DensityChange::resize(std::size_t orbitals)
{
    matrix.resize({orbitals, orbitals});
    input.resize(orbitals * (orbitals + 1) / 2);
    output.resize(input.size());
}

void DensityChange::unpack()
{
    const auto n = reference.size();
    std::size_t index = 0;
    for (std::size_t j = 0; j < n; ++j)
    {
        for (std::size_t i = j; i < n; ++i)
            matrix(j, i) = matrix(i, j) = input[index++];
    }
}

void ExchangeTerm::Storage::resize(std::size_t orbitals)
{
    for (auto* m : {&kernel, &half, &exchange, &scratch, &product})
        m->resize({orbitals, orbitals});
}

ExchangeTerm::ExchangeTerm(const ScfBasis& basis, const GammaLattice& gamma, std::span<const double> hardness,
                           const DensityChange& density, const RealMatrix& overlap, Storage& storage,
                           const StorageReal* x, const StorageReal* y, const StorageReal* z)
    : basis_(basis), gamma_(gamma), hardness_(hardness), density_(density), overlap_(overlap), storage_(storage), x_(x),
      y_(y), z_(z)
{
    for (int b = 0; b < basis.atoms(); ++b)
    {
        auto block = [&](int a) {
            const double r = a == b ? 0. : distance(x, y, z, a, b);
            const double value = gamma.pair(a, b) - screened(hardness[a], hardness[b], r);
            for (int j = basis.first[b]; j < basis.first[b + 1]; ++j)
                std::fill_n(&storage.kernel(basis.first[a], j), basis.first[a + 1] - basis.first[a], value);
        };
        block(b);
        for (int a : gamma.partners(b))
            block(a);
    }
}

void ExchangeTerm::build() const
{
    fock(density_.matrix, storage_.kernel, overlap_, storage_.half, storage_.exchange, storage_.scratch,
         storage_.product);
}

void ExchangeTerm::add_hamiltonian(const RealMatrix& /*overlap*/, RealMatrix& h) const
{
    build();
    for (std::size_t i = 0; i < h.size(); ++i)
        h.data()[i] += storage_.exchange.data()[i];
}

double ExchangeTerm::energy(const ScfPopulations& /*in*/)
{
    build();
    return 0.5 * trace_product(density_.matrix, storage_.exchange);
}

// E = -sum_ij G_ij [D_ij (SDS)_ij + T_ij T_ji] / 8 with T = SD from the last
// build. Its overlap derivative is -sym[(G*D) T + D (G*T)] / 4, where * is elementwise.
void ExchangeTerm::add_overlap_gradient(const RealMatrix& /*p*/, RealMatrix& m) const
{
    const auto& d = density_.matrix;
    const auto& g = storage_.kernel;
    const auto& t = storage_.half;
    const int n = basis_.orbitals();
    auto& u = storage_.scratch;
    auto& w = storage_.product;
    for (std::size_t i = 0; i < g.size(); ++i)
        u.data()[i] = g.data()[i] * d.data()[i];
    linalg::internal::gemm('N', 'N', n, n, n, 1., u.data(), n, t.data(), n, 0., w.data(), n);
    for (std::size_t i = 0; i < g.size(); ++i)
        u.data()[i] = g.data()[i] * t.data()[i];
    linalg::internal::gemm('N', 'N', n, n, n, 1., d.data(), n, u.data(), n, 1., w.data(), n);
    for (int j = 0; j < n; ++j)
    {
        for (int i = 0; i < n; ++i)
            m(i, j) -= 0.125 * (w(i, j) + w(j, i));
    }
    // The orbitals use up S before add_gradient, which needs SDS.
    linalg::internal::gemm('N', 'N', n, n, n, 1., t.data(), n, overlap_.data(), n, 0., w.data(), n);
}

// The screened interaction extends beyond the Slater-Koster grids, to every pair.
void ExchangeTerm::add_gradient(const ScfPopulations& /*in*/, const ScfGradient& out) const
{
    if (out.strain)
        throw std::invalid_argument("LC-DFTB does not support stress");
    if (!out.force)
        return;
    const auto& d = density_.matrix;
    const auto& t = storage_.half;
    const auto& sds = storage_.product;
    for (int a = 0; a < basis_.atoms(); ++a)
    {
        for (int b : gamma_.upper_neighbors(a))
        {
            double weight = 0.;
            for (int j = basis_.first[b]; j < basis_.first[b + 1]; ++j)
            {
                for (int i = basis_.first[a]; i < basis_.first[a + 1]; ++i)
                    weight += d(i, j) * sds(i, j) + t(i, j) * t(j, i);
            }
            const double r = distance(x_, y_, z_, a, b);
            const double slope =
                dftb_gamma::dgamma_dr_eV(r, hardness_[a], hardness_[b]) - screened_slope(hardness_[a], hardness_[b], r);
            const double radial = -0.25 * weight * slope / r;
            const double bond[3] = {radial * (static_cast<double>(x_[b]) - x_[a]),
                                    radial * (static_cast<double>(y_[b]) - y_[a]),
                                    radial * (static_cast<double>(z_[b]) - z_[a])};
            add_pair_force(bond, a, b, (*out.force)[0].data(), (*out.force)[1].data(), (*out.force)[2].data());
        }
    }
}
} // namespace internal::dftb2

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
            predictor_order() || (d3() && d3()->periodic) || d4() || shell_resolved_scc_ || external_potential_ ||
            !point_charges_.empty() || electric_field_ != std::array<double, 3>{})
        {
            throw std::invalid_argument(
                "LC-DFTB: switch from a restricted mio cluster at 0 K without spin, on-site "
                "terms, u_eff, shell SCC, external potential, point charges, field, D4, periodic D3 or predictor");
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
    auto& [density, storage] = *lc;
    density.reference.clear();
    double electrons = -static_cast<double>(owner->charge_);
    const auto* numbers = frame.span(kAtom_atomic_number).data();
    for (int z : std::span(numbers, static_cast<std::size_t>(frame.nlocal())))
    {
        const auto& row = internal::dftb2::ob2_row(z);
        electrons += row.n_val;
        density.reference.push_back(row.n_ao == 1 ? 1. : 2.);
        if (row.n_ao == 4)
            density.reference.insert(density.reference.end(), 3, (row.n_val - 2.) / 3.);
    }
    const auto n = density.reference.size();
    if (electrons < 0 || electrons > 2. * static_cast<double>(n))
        throw std::invalid_argument("LC-DFTB: electron count outside orbital capacity");
    pairs = internal::dftb2::resolve_occupancy(electrons, 1).n_alpha;
    prepare_gamma(frame.nlocal(), static_cast<int>(n), false);
    density.resize(n);
    storage.resize(n);
    mixer.reset(density.input.size(), owner->mix_beta());
    owner->last_dq_.reserve(frame.nlocal());
    owner->last_spin_.reserve(frame.nlocal());
}

DFTB2::Workspace::DensityVariables::DensityVariables(Workspace& workspace, internal::dftb2::DensityChange& density,
                                                     double mix)
    : w_(workspace), density_(density)
{
    // Start from neutral atoms.
    std::ranges::fill(density_.input, 0.);
    density_.unpack();
    std::ranges::fill(w_.mix_in, 0.);
    w_.mixer.reset(density_.input.size(), mix);
}

internal::dftb2::ScfPopulations DFTB2::Workspace::DensityVariables::populations() const { return {w_.mix_in, {}}; }

void DFTB2::Workspace::DensityVariables::charges(const RealMatrix& change, std::vector<double>& out)
{
    internal::ps_diagonal(change, w_.S, w_.basis.orbitals(), w_.ps_diag);
    std::ranges::fill(out, 0.);
    for (std::size_t i = 0; i < w_.ps_diag.size(); ++i)
        out[w_.basis.charge_site[i]] += w_.ps_diag[i];
}

double DFTB2::Workspace::DensityVariables::measure(internal::dftb2::ScfOrbitals& /*orbitals*/)
{
    const auto& neutral = density_.reference;
    const auto n = neutral.size();
    double error = 0.;
    std::size_t index = 0;
    for (std::size_t j = 0; j < n; ++j)
    {
        for (std::size_t i = j; i < n; ++i, ++index)
        {
            density_.output[index] = w_.P(i, j) - (i == j ? neutral[i] : 0.);
            error = std::max(error, std::abs(density_.output[index] - density_.input[index]));
        }
    }
    charges(w_.P, w_.mix_out);
    for (std::size_t s = 0; s < w_.mix_out.size(); ++s)
    {
        w_.mix_out[s] -= w_.basis.valence[s];
        error = std::max(error, std::abs(w_.mix_out[s] - w_.mix_in[s]));
    }
    return error;
}

void DFTB2::Workspace::DensityVariables::accept()
{
    density_.input = density_.output;
    density_.unpack();
    w_.mix_in = w_.mix_out;
}

void DFTB2::Workspace::DensityVariables::mix(internal::dftb2::ScfOrbitals& /*orbitals*/)
{
    density_.input = w_.mixer.next(density_.input, density_.output);
    density_.unpack();
    charges(density_.matrix, w_.mix_in);
}

const basis_data::DftbElementRow& internal::dftb2::ob2_row(int z)
{
    const auto* row = std::ranges::find(ob2::elements, z, &basis_data::DftbElementRow::z);
    if (row == std::end(ob2::elements))
        throw std::invalid_argument("LC-DFTB: OB2 base supports H, C, N and O");
    return *row;
}

internal::MioSkTable internal::dftb2::ob2_table(int za, int zb)
{
    constexpr auto stride = std::size(ob2::elements);
    return MioSkTable(ob2::pairs[(&ob2_row(za) - ob2::elements) * stride + (&ob2_row(zb) - ob2::elements)]);
}

} // namespace ATV::cpu::semiempirical
