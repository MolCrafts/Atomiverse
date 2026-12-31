/// @file cpu/observe/widom_mixture.cpp
/// @brief Widom insertions of one probe species in a typed LJ host.

#include "atomiverse/core/random.h"
#include "atomiverse/cpu/observe/widom.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

#include "atomiverse/core/lj_type_table.h"
#include "atomiverse/cpu/device/team.h"
#include "atomiverse/cpu/neighbor/frame_pairs.h"
#include "atomiverse/cpu/neighbor/nearest_pairs.h"
#include "atomiverse/cpu/units/frame.h"

namespace ATV::cpu
{

Widom::Widom(double temperature_in, int probe_type, const std::vector<LJTypeCoeff>& coeffs, double cutoff_in,
             int n_trials_in, std::uint64_t seed_in)
    : mixture_(std::in_place, probe_type, coeffs), temperature_(temperature_in), n_trials_(n_trials_in), seed_(seed_in),
      potential_(WidomPotential::lj_cut), epsilon_(0), sigma_(0), cutoff_(cutoff_in)
{
    validate_params_();
    if (probe_type < 0)
        throw std::invalid_argument("Widom: probe_type must be nonnegative");
    // Use the row checks only. Table completion would mix missing pairs and
    // allocate a square matrix indexed by potentially sparse type IDs.
    (void)LJTypeTable(coeffs, cutoff_);
    for (const auto& row : coeffs)
    {
        if (row.type_i != probe_type && row.type_j != probe_type)
            throw std::invalid_argument("Widom: each coefficient must include probe_type");
        const int host = row.type_i == probe_type ? row.type_j : row.type_i;
        const double rc = row.cutoff.value_or(cutoff_);
        const double sigma2 = row.sigma * row.sigma;
        const double ratio = sigma2 / (rc * rc);
        const double qc = ratio * ratio * ratio;
        const double scale = 4 * row.epsilon;
        const Interaction pair{scale, sigma2 * sigma2 * sigma2, rc * rc, scale * qc * (qc - 1)};
        if (!mixture_->rows.emplace(host, pair).second)
            throw std::invalid_argument("Widom: duplicate probe-host coefficient");
        mixture_->reach = std::max(mixture_->reach, rc);
    }
    reset();
}

void Widom::set_neighbor(NeighborList<> neighbor)
{
    if (!mixture_)
        throw std::invalid_argument("Widom: set_neighbor requires typed insertion");
    (void)neighbor.validated_skin();
    if (neighbor.supported_cutoff() < mixture_->reach)
        throw std::invalid_argument("Widom: NeighborList cutoff must cover every probe-host cutoff without skin");
    mixture_->neighbor.emplace(std::move(neighbor));
}

const Widom::Mixture& Widom::typed_model_() const
{
    if (!mixture_)
        throw std::logic_error("Widom: this property requires typed insertion");
    return *mixture_;
}

int Widom::probe_type() const { return typed_model_().probe_type; }
const std::vector<LJTypeCoeff>& Widom::coeffs() const { return typed_model_().coeffs; }
const std::vector<double>& Widom::trial_energies() const { return typed_model_().last.energies; }
const std::vector<double>& Widom::trial_weights() const { return typed_model_().last.weights; }
const std::vector<std::array<double, 3>>& Widom::trial_forces() const { return typed_model_().last.forces; }

void Widom::sample(const Frame& host, const Frame& sites)
{
    if (!mixture_)
        throw std::invalid_argument("Widom: explicit sites require typed insertion");
    sample_mixture_(*mixture_, host, &sites);
}

void Widom::sample_mixture_(Mixture& model, const Frame& host, const Frame* sites)
{
    if (!model.neighbor)
        throw std::invalid_argument("Widom: call set_neighbor with a NeighborList before sampling");
    const auto check = [this](const Frame& frame) {
        units::require_frame_units(frame, units::Style::lj);
        validate_snapshot_(frame);
        if (std::ranges::find(frame.box.periodic(), false) != frame.box.periodic().end())
            throw std::invalid_argument("Widom: use a fully periodic box");
    };
    check(host);
    if (sites)
    {
        check(*sites);
        if (!sites->nlocal())
            throw std::invalid_argument("Widom: provide at least one insertion site");
        for (int d = 0; d < 3; ++d)
        {
            if (sites->box.length(d) != host.box.length(d))
                throw std::invalid_argument("Widom: host and sites must have the same box");
        }
    }

    const int n = host.nlocal();
    std::vector<const Interaction*> pairs;
    bool interacting = false;
    if (n)
    {
        if (!host.has("atoms", kAtom_type.key))
            throw std::invalid_argument("Widom: supply atoms.type_id for every host atom");
        const auto types = host.span(kAtom_type);
        pairs.reserve(n);
        for (int i = 0; i < n; ++i)
        {
            const auto row = model.rows.find(types[i]);
            if (row == model.rows.end())
            {
                throw std::invalid_argument("Widom: supply a probe coefficient for host type " +
                                            std::to_string(types[i]));
            }
            pairs.push_back(&row->second);
            interacting |= row->second.four_epsilon != 0;
        }
    }

    const int count = sites ? sites->nlocal() : n_trials_;
    Trials batch;
    batch.energies.resize(count);
    batch.weights.resize(count);
    batch.forces.resize(count);
    auto rng = rng_;
    random::UniformReal uniform;
    // Bound the extra list rows and trial-trial neighbors. One full list per
    // batch, then one traversal per site, with no host energy subtraction.
    // In small boxes a large cloud of sites would put quadratic numbers of
    // irrelevant site-site pairs in the list. Scale it with the host count.
    const int max_batch = std::clamp(n, 256, 16384);
    for (int start = 0; start < count;)
    {
        const int size = std::min(max_batch, count - start);
        if (n > std::numeric_limits<int>::max() - size)
            throw std::length_error("Widom: too many host and trial rows");
        Frame combined(n + size);
        combined.box = host.box;
        for (const auto key : {kAtom_x, kAtom_y, kAtom_z})
        {
            auto out = combined.span(key);
            if (n)
                std::copy_n(host.span(key).data(), n, out.data());
            if (sites)
                std::copy_n(sites->span(key).data() + start, size, out.data() + n);
        }
        if (!sites)
        {
            auto x = combined.span(kAtom_x);
            auto y = combined.span(kAtom_y);
            auto z = combined.span(kAtom_z);
            for (int i = n; i < n + size; ++i)
            {
                x[i] = static_cast<StorageReal>(uniform(rng) * host.box.length(0));
                y[i] = static_cast<StorageReal>(uniform(rng) * host.box.length(1));
                z[i] = static_cast<StorageReal>(uniform(rng) * host.box.length(2));
            }
        }
        if (interacting)
        {
            FramePairs snapshot(combined, *model.neighbor);
            const NearestPairs neighbors(snapshot.context(), NeighborListMode::Full, model.reach, "Widom");
            evaluate_sites_(neighbors, pairs, start, size, batch);
        }
        start += size;
    }

    // Commit only after every list succeeded. Merge in site order, including
    // exclusions in the denominator, independently of the thread count.
    const observe::internal::MergeWidomWeights merge{temperature_};
    for (int s = 0; s < count; ++s)
    {
        const double energy = batch.energies[s];
        batch.weights[s] = std::exp(-energy / temperature_);
        if (std::isfinite(energy))
            weights_ = merge(weights_, {energy, 1.0});
    }
    n_insertions_ += count;
    model.last = std::move(batch);
    rng_ = rng;
}

void Widom::evaluate_sites_(const NearestPairs& neighbors, const std::vector<const Interaction*>& pairs, int start,
                            int size, Trials& batch)
{
    const int n = static_cast<int>(pairs.size());
#pragma omp parallel for schedule(static) if (device::team_for(size, 128) > 1)
    for (int s = 0; s < size; ++s)
    {
        double energy = 0;
        auto& force = batch.forces[start + s];
        neighbors.for_each(n + s, [&](int j, double dx, double dy, double dz, double r2) {
            if (j >= n)
                return;
            const auto& pair = *pairs[j];
            if (pair.four_epsilon == 0 || r2 >= pair.cutoff_sq)
                return;
            if (r2 == 0)
            {
                energy = std::numeric_limits<double>::infinity();
                force.fill(std::numeric_limits<double>::quiet_NaN());
                return;
            }
            // U = 4ε q(q−1) − U(rc), q = (σ/r)^6. The constant
            // shift contributes nothing to −∇U on the probe.
            const double inv = 1 / r2;
            const double q = pair.sigma6 * inv * inv * inv;
            energy += pair.four_epsilon * q * (q - 1) - pair.shift;
            const double factor = 6 * pair.four_epsilon * q * (2 * q - 1) * inv;
            force[0] += factor * dx;
            force[1] += factor * dy;
            force[2] += factor * dz;
        });
        batch.energies[start + s] = energy;
    }
}
} // namespace ATV::cpu
