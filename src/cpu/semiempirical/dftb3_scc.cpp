/// @file src/cpu/semiempirical/dftb3_scc.cpp
/// DFTB3 second-/third-order SCC energy + atomic potential (private workspace).
#include "atomiverse/cpu/semiempirical/internal/dftb3_scc.h"

#include "atomiverse/cpu/neighbor/frame_pairs.h"
#include "atomiverse/cpu/neighbor/nearest_pairs.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/semiempirical/internal/dftb3_damped_gamma.h"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>

#include "atomiverse/cpu/semiempirical/internal/dftb_gamma.h"

namespace ATV::cpu::semiempirical::internal
{

Dftb3Scc::Dftb3Scc(std::vector<double> hubbard_u, std::vector<double> hubbard_derivative, std::vector<double> distance)
    : u_(std::move(hubbard_u)), ud_(std::move(hubbard_derivative)), r_(std::move(distance))
{
    if (u_.empty())
        throw std::invalid_argument("Dftb3Scc: empty Hubbard U vector");
    if (ud_.size() != u_.size())
    {
        throw std::invalid_argument("Dftb3Scc: Hubbard derivative size " + std::to_string(ud_.size()) +
                                    " != Hubbard U size " + std::to_string(u_.size()));
    }
    if (r_.size() != u_.size() * u_.size())
    {
        throw std::invalid_argument("Dftb3Scc: distance matrix size " + std::to_string(r_.size()) +
                                    " != n^2 = " + std::to_string(u_.size() * u_.size()));
    }
    for (double ud : ud_)
    {
        if (ud == 0.0 || !std::isfinite(ud))
            throw std::invalid_argument("Dftb3Scc: Hubbard derivative must be filled and all nonzero");
    }
    n_ = static_cast<int>(u_.size());
}

Dftb3Scc::Dftb3Scc(const std::vector<double>& u, const std::vector<double>& du, const std::vector<double>& distance,
                   const std::vector<int>& species, std::optional<double> exponent)
    : Dftb3Scc(static_cast<int>(u.size()))
{
    refresh(u, du, distance, species, exponent);
}

Dftb3Scc::Dftb3Scc(int atoms) : n_(atoms)
{
    if (atoms <= 0)
        throw std::invalid_argument("DFTB3: empty frame");
    pairs_.resize(static_cast<std::size_t>(atoms) * atoms);
}

void Dftb3Scc::bind_cluster(const Frame& frame)
{
    // No images in an isolated molecule. Bound its diameter by the box
    // diagonal and pad the strict search radius in the input length units.
    if (frame.nlocal() != n_)
        throw std::invalid_argument("DFTB3: cluster size mismatch");
    Frame open(n_);
    double diameter = 0;
    for (auto key : {kAtom_x, kAtom_y, kAtom_z})
    {
        const auto source = frame.span(key);
        auto positions = open.span(key);
        for (int a = 0; a < n_; ++a)
        {
            positions[a] = source[a] - source[0];
            if (!std::isfinite(positions[a]))
                throw std::invalid_argument("DFTB3: nonfinite distance");
        }
        const auto [lo, hi] = std::minmax_element(positions.data(), positions.data() + n_);
        diameter = std::hypot(diameter, *hi - *lo);
    }
    const double reach = diameter > 0 ? 1.01 * diameter : 1.;
    if (!std::isfinite(reach))
        throw std::invalid_argument("DFTB3: nonfinite cluster diameter");
    NeighborList<> neighbor(reach, 0.);
    FramePairs snapshot(open, neighbor);
    const NearestPairs pairs(snapshot.context(), NeighborListMode::Full, reach, "DFTB3");
    // Retain only row identities. The complete graph stays valid through
    // permutations and motion. Distances are refreshed on every launch.
    cluster_ = pairs.list();
}

std::span<const int> Dftb3Scc::cluster_neighbors(int a) const
{
    if (cluster_.inum != n_ || cluster_.numneigh[a] != n_ - 1)
        throw std::runtime_error("DFTB3: a full NeighborList must cover the cluster");
    return std::span(cluster_.neighbors).subspan(cluster_.firstneigh[a], cluster_.numneigh[a]);
}

double Dftb3Scc::screening_cutoff(double ua, double ub)
{
    auto short_range = [&](double r) { return dftb_gamma::exp_gamma_au(r, ua, ub); };
    double hi = 1;
    while (short_range(hi) > 1e-10)
        hi *= 2;
    double lo = hi * 0.5;
    hi += 0.1;
    while (short_range(lo) - short_range(hi) > 1e-10)
    {
        const double mid = (lo + hi) * 0.5;
        if (short_range(mid) > 1e-10)
        {
            lo = mid;
        }
        else
        {
            hi = mid;
        }
    }
    return hi;
}

void Dftb3Scc::refresh(const std::vector<double>& u, const std::vector<double>& du, const std::vector<double>& distance,
                       const std::vector<int>& species, std::optional<double> exponent, bool diagonal)
{
    if (species.size() != static_cast<std::size_t>(n_) || u.size() != species.size() || du.size() != species.size() ||
        distance.size() != pairs_.size() || pairs_.empty())
        throw std::invalid_argument("DFTB3: molecular workspace size mismatch");
    for (double value : du)
    {
        if (!std::isfinite(value))
            throw std::invalid_argument("Dftb3Scc: Hubbard derivative must be finite");
    }
    // Bracket the 1e-10 Ha crossing and stop when the variation across the
    // bracket is below 1e-10. Cache this once per species pair. The unscreened
    // tail never ends.
    GammaScreening screening[9][9]{};
    for (int z : species)
    {
        if (z != 1 && z != 6 && z != 7 && z != 8)
            throw std::invalid_argument("DFTB3: molecular 3ob requires CHNO");
    }
    for (int a = 0; a < n_; ++a)
    {
        for (int b = 0; b < n_; ++b)
        {
            const auto i = a * u.size() + b;
            if (a == b)
            {
                pairs_[i] = {u[a], 0, 0.5 * du[a], 0};
                continue;
            }
            if (!(distance[i] > dftb_gamma::kTolSameDist) || !std::isfinite(distance[i]))
                throw std::invalid_argument("DFTB3: invalid interatomic distance");
            auto& entry = screening[species[a]][species[b]];
            if (entry.cutoff == 0)
            {
                entry = screening[species[b]][species[a]] =
                    GammaScreening(species[a], species[b], u[a], u[b], exponent);
            }
            if (distance[i] > entry.cutoff)
            {
                const double inv = 1 / distance[i];
                pairs_[i] = {inv, -inv * inv, 0, 0};
                continue;
            }
            const DampedGamma g(distance[i], u[a], u[b], entry.damping, diagonal);
            pairs_[i] = {g.value, g.radial, g.u * du[a], g.ur * du[a]};
        }
    }
}

void Dftb3Scc::molecular_potential(const std::vector<double>& q, std::vector<double>& v) const
{
    require_size(q);
    require_size(v);
    if (pairs_.empty())
        throw std::logic_error("DFTB3: molecular kernel required");
    std::ranges::fill(v, 0.);
    for (int a = 0; a < n_; ++a)
    {
        const double qa = q[a];
        const double square = qa * qa / 3;
        const auto* row = pairs_.data() + a * q.size();
        double shift = 0;
        for (int b = 0; b < n_; ++b)
        {
            shift += (row[b].gamma + (2. / 3) * qa * row[b].directed) * q[b];
            v[b] += square * row[b].directed;
        }
        v[a] += shift;
    }
}

std::vector<double> Dftb3Scc::molecular_hessian(const std::vector<double>& q) const
{
    require_size(q);
    if (pairs_.empty())
        throw std::logic_error("DFTB3: molecular kernel required");
    // Differentiate molecular_potential at fixed geometry. Each unordered pair
    // contributes to both diagonal entries through Gq and once to the mixed
    // derivative. G_aa = U'_a/2 gives an isolated-site correction q_a U'_a.
    const auto n = q.size();
    std::vector<double> f(pairs_.size());
    for (std::size_t a = 0; a < n; ++a)
    {
        const auto aa = a * n + a;
        f[aa] += pairs_[aa].gamma + 2 * q[a] * pairs_[aa].directed;
        for (std::size_t b = a + 1; b < n; ++b)
        {
            const auto ab = a * n + b;
            const auto ba = b * n + a;
            const double gab = (2. / 3) * pairs_[ab].directed;
            const double gba = (2. / 3) * pairs_[ba].directed;
            f[aa] += gab * q[b];
            f[b * n + b] += gba * q[a];
            f[ab] = f[ba] = pairs_[ab].gamma + gab * q[a] + gba * q[b];
        }
    }
    return f;
}

void Dftb3Scc::require_size(const std::vector<double>& dq) const
{
    if (dq.size() != static_cast<std::size_t>(n_))
    {
        throw std::invalid_argument("Dftb3Scc: charge fluctuation size " + std::to_string(dq.size()) +
                                    " != atom count " + std::to_string(static_cast<std::size_t>(n_)));
    }
}

double Dftb3Scc::gamma(int a, int b) const
{
    if (!pairs_.empty())
        return pairs_[a * static_cast<std::size_t>(n_) + b].gamma;
    const auto ia = static_cast<std::size_t>(a);
    const auto ib = static_cast<std::size_t>(b);
    if (a == b)
        return u_[ia];
    // Elstner form (same kernel as DFTB2) — see internal/dftb_gamma.h.
    return dftb_gamma::gamma_eV(r_[ia * static_cast<std::size_t>(n_) + ib], u_[ia], u_[ib]);
}

double Dftb3Scc::gamma_charge_derivative(int a, int b) const
{
    if (!pairs_.empty())
        return pairs_[a * static_cast<std::size_t>(n_) + b].directed;
    const auto ia = static_cast<std::size_t>(a);
    const auto ib = static_cast<std::size_t>(b);
    if (a == b)
        return ud_[ia]; // γ_AA = U_A ⇒ ∂γ_AA/∂q_A = dU_A/dq_A
    return dftb_gamma::gamma_charge_eV(r_[ia * static_cast<std::size_t>(n_) + ib], u_[ia], u_[ib], ud_[ia]);
}

double Dftb3Scc::gamma_distance_derivative(int a, int b) const
{
    if (!pairs_.empty())
        return pairs_[a * static_cast<std::size_t>(n_) + b].radial;
    if (a == b)
        return 0.0; // γ_AA = U_A carries no geometry
    const auto ia = static_cast<std::size_t>(a);
    const auto ib = static_cast<std::size_t>(b);
    return dftb_gamma::dgamma_dr_eV(r_[ia * static_cast<std::size_t>(n_) + ib], u_[ia], u_[ib]);
}

double Dftb3Scc::gamma_charge_distance_derivative(int a, int b) const
{
    if (!pairs_.empty())
        return pairs_[a * static_cast<std::size_t>(n_) + b].mixed;
    if (a == b)
        return 0.0; // Γ_AA = U^d_A carries no geometry
    const auto ia = static_cast<std::size_t>(a);
    const auto ib = static_cast<std::size_t>(b);
    return dftb_gamma::gamma_charge_dr_eV(r_[ia * static_cast<std::size_t>(n_) + ib], u_[ia], u_[ib], ud_[ia]);
}

double Dftb3Scc::pair_energy_distance_derivative(int a, int b, const std::vector<double>& dq) const
{
    require_size(dq);
    if (a == b)
        return 0.0;
    const double dqa = dq[static_cast<std::size_t>(a)];
    const double dqb = dq[static_cast<std::size_t>(b)];
    // E²: the ordered double sum contributes ½·2 = 1 × γ_AB Δq_A Δq_B.
    // E³: the two orderings are NOT the same term — Γ_AB ≠ Γ_BA.
    return dqa * dqb * gamma_distance_derivative(a, b) +
           (1.0 / 3.0) * (dqa * dqa * dqb * gamma_charge_distance_derivative(a, b) +
                          dqb * dqb * dqa * gamma_charge_distance_derivative(b, a));
}

double Dftb3Scc::second_order_energy(const std::vector<double>& dq) const
{
    require_size(dq);
    double e2 = 0;
    for (int a = 0; a < n_; ++a)
    {
        for (int b = 0; b < n_; ++b)
            e2 += 0.5 * gamma(a, b) * dq[static_cast<std::size_t>(a)] * dq[static_cast<std::size_t>(b)];
    }
    return e2;
}

double Dftb3Scc::third_order_energy(const std::vector<double>& dq) const
{
    require_size(dq);
    double e3 = 0;
    for (int a = 0; a < n_; ++a)
    {
        const double dqa = dq[static_cast<std::size_t>(a)];
        for (int b = 0; b < n_; ++b)
            e3 += (1.0 / 3.0) * gamma_charge_derivative(a, b) * dqa * dqa * dq[static_cast<std::size_t>(b)];
    }
    return e3;
}

std::vector<double> Dftb3Scc::second_order_potential(const std::vector<double>& dq) const
{
    require_size(dq);
    std::vector<double> v(static_cast<std::size_t>(n_), 0.0);
    for (int a = 0; a < n_; ++a)
    {
        double s = 0;
        for (int b = 0; b < n_; ++b)
            s += gamma(a, b) * dq[static_cast<std::size_t>(b)];
        v[static_cast<std::size_t>(a)] = s;
    }
    return v;
}

std::vector<double> Dftb3Scc::third_order_potential(const std::vector<double>& dq) const
{
    require_size(dq);
    std::vector<double> v(static_cast<std::size_t>(n_), 0.0);
    // V³_C = ⅔ Δq_C Σ_B Γ_CB Δq_B + ⅓ Σ_B Δq_B² Γ_BC.
    for (int c = 0; c < n_; ++c)
    {
        const double dqc = dq[static_cast<std::size_t>(c)];
        double s = 0;
        for (int b = 0; b < n_; ++b)
        {
            const double dqb = dq[static_cast<std::size_t>(b)];
            s += (2.0 / 3.0) * dqc * gamma_charge_derivative(c, b) * dqb;
            s += (1.0 / 3.0) * dqb * dqb * gamma_charge_derivative(b, c);
        }
        v[static_cast<std::size_t>(c)] = s;
    }
    return v;
}

std::vector<double> Dftb3Scc::potential(const std::vector<double>& dq) const
{
    std::vector<double> v = second_order_potential(dq);
    const std::vector<double> v3 = third_order_potential(dq);
    for (std::size_t a = 0; a < v.size(); ++a)
        v[a] += v3[a];
    return v;
}

} // namespace ATV::cpu::semiempirical::internal
