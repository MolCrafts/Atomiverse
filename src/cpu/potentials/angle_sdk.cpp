/// @brief Harmonic angle with the repulsive part of its endpoints' pair law.
#include "atomiverse/cpu/potentials/angle_sdk.h"
#include "atomiverse/core/internal/angle_harmonic.h"
#include "atomiverse/cpu/device/team.h"
#include "atomiverse/cpu/potentials/force_scratch.h"
#include "internal/local_partner.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <stdexcept>

namespace ATV::cpu
{
AngleSDK::AngleSDK(std::vector<double> K, std::vector<double> theta0, const Coefficients& coeffs,
                   const std::vector<double>& repscale)
    : K_(std::move(K)), theta0_(std::move(theta0))
{
    ATV::internal::validate_angle_harmonic(K_, theta0_);
    if (!repscale.empty() && repscale.size() != K_.size())
        throw std::invalid_argument("AngleSDK: supply one repscale per angle type");
    bool enabled = repscale.empty();
    for (double s : repscale)
    {
        if (!std::isfinite(s))
            throw std::invalid_argument("AngleSDK: repscale must be finite");
        enabled |= s > 0;
    }
    for (const auto& [key, values] : coeffs)
    {
        auto [i, j] = key;
        if (i < 0 || j < 0 || (i != j && coeffs.contains({j, i})))
            throw std::invalid_argument("AngleSDK: use unique unordered nonnegative type pairs");
        width_ = std::max(width_, static_cast<std::size_t>(std::max(i, j)) + 1);
    }
    if ((enabled && coeffs.empty()) || coeffs.size() != width_ * (width_ + 1) / 2)
        throw std::invalid_argument("AngleSDK: supply every unordered atom type pair from zero");
    if (enabled)
        table_.resize(width_ * width_);
    for (const auto& [key, values] : coeffs)
    {
        auto [i, j] = key;
        const auto& [label, epsilon, sigma] = values;
        if (!(epsilon >= 0 && sigma > 0 && std::isfinite(epsilon) && std::isfinite(sigma)))
            throw std::invalid_argument("AngleSDK: require finite epsilon >= 0 and sigma > 0");
        struct Form
        {
            Power power;
            int n, m;
            double scale;
        };
        static const std::map<std::string, Form> forms{{"lj9_6", {Power::lj96, 9, 6, 6.75}},
                                                       {"lj12_4", {Power::lj124, 12, 4, 2.59807621135332}},
                                                       {"lj12_5", {Power::lj125, 12, 5, 3.20377984125109}},
                                                       {"lj12_6", {Power::lj126, 12, 6, 4}}};
        const auto it = forms.find(label);
        if (it == forms.end())
            throw std::invalid_argument("AngleSDK: expected lj9_6, lj12_4, lj12_5 or lj12_6");
        auto [power, n, m, scale] = it->second;
        const double r = sigma * std::pow(static_cast<double>(n) / m, 1. / (n - m));
        const double a = scale * epsilon * std::pow(sigma, n);
        const double b = scale * epsilon * std::pow(sigma, m);
        const double shift = a / std::pow(r, n) - b / std::pow(r, m);
        Entry e{r * r, shift, a, b, n * a, m * b, power};
        if (!std::isnormal(e.minimum2) || !std::isfinite(shift) || !std::isfinite(e.na) || !std::isfinite(e.mb) ||
            (epsilon > 0 && (!std::isnormal(a) || !std::isnormal(b))))
            throw std::invalid_argument("AngleSDK: cannot represent derived coefficients");
        if (enabled)
        {
            table_[i * width_ + j] = table_[j * width_ + i] = e;
            if (power_ == Power::off)
            {
                power_ = power;
            }
            else if (power_ != power)
            {
                power_ = Power::mixed;
            }
        }
    }
}

std::span<const GhostField> AngleSDK::declare_ghosts() const
{
    static constexpr std::array fields = {GhostField::read_stable(kAtom_type, "AngleSDK")};
    if (power_ != Power::off)
        return fields;
    return {};
}

void AngleSDK::build(const BuildContext& ctx)
{
    cache_.flat.reserve(4ULL * ctx.frame.capacity() * ctx.frame.meta.get(kAnglePerAtom));
    if (md::ChunkForces* arena = ctx.runtime.md.chunk_forces)
        arena->reserve(device::max_team(), ctx.frame.capacity());
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): one hot loop over the angles
void AngleSDK::launch(const LaunchContext& ctx)
{
    auto& f = ctx.frame;

    // Tuple cache: tag→local hash resolution happens only when row
    // indices may have moved (migration / halo full rebuild), not every
    // step. Layout: {i, j, k, type} per angle (j = centre/owner).
    std::string invalid;
    if (cache_.stale(ctx))
    {
        const auto num_angle = f.span(kAtom_num_angle);
        const auto angle_atom = f.span(kAtom_angle_atom);
        const auto angle_type = f.span(kAtom_angle_type);
        const md::ResolveView rv(ctx);
        const int nlocal = rv.n_local();
        const auto resolve = internal::local_partner(ctx, rv);
        cache_.flat.clear();
        cache_.dropped_at_build = 0;
        const auto slots = f.meta.get(kAnglePerAtom);
        for (int j = 0; j < nlocal && invalid.empty(); ++j)
        {
            const int na = num_angle[j];
            if (na < 0 || na > slots)
            {
                invalid = "invalid angle count on Frame";
                break;
            }
            for (int m = 0; m < na; ++m)
            {
                const int type = angle_type(j, m);
                if (type < 0 || static_cast<std::size_t>(type) >= K_.size())
                {
                    invalid = "angle type " + std::to_string(type) + " outside coefficient tables";
                    break;
                }
                const int i = resolve(angle_atom(j, 2 * m + 0));
                const int k = resolve(angle_atom(j, 2 * m + 1));
                if (i < 0 || k < 0)
                {
                    ++cache_.dropped_at_build;
                    continue;
                }
                if (cache_.flat.size() + 4 > cache_.flat.capacity())
                {
                    invalid = "topology outgrew storage, start a new run";
                    break;
                }
                cache_.flat.push_back(i);
                cache_.flat.push_back(j);
                cache_.flat.push_back(k);
                cache_.flat.push_back(type);
            }
        }
        if (invalid.empty())
            cache_.mark_built(ctx);
    }

    const int* types = nullptr;
    if (power_ != Power::off)
    {
        if (!f.has("atoms", kAtom_type.key))
        {
            invalid = "supply atoms.type_id for endpoint repulsion";
        }
        else
        {
            types = f.span(kAtom_type).data();
            const int n_total = f.n_total();
            for (int i = 0; i < n_total; ++i)
            {
                if (static_cast<std::size_t>(types[i]) >= width_)
                {
                    invalid = "supply coefficients for every atoms.type_id";
                    break;
                }
            }
        }
    }
    cache_.require_complete(ctx, "AngleSDK", invalid);
    const int n_tuples = static_cast<int>(cache_.flat.size()) / 4;
    if (n_tuples == 0)
        return;
    const int* __restrict tup = cache_.flat.data();
    const StorageReal* __restrict x_ptr = f.span(kAtom_x);
    const StorageReal* __restrict y_ptr = f.span(kAtom_y);
    const StorageReal* __restrict z_ptr = f.span(kAtom_z);

    md::ForcePass forces(ctx);
    const bool do_force = ctx.forces_requested;
    const bool do_virial = ctx.stress_requested;
    const bool need_gradient = do_force || do_virial;

    // Each chunk keeps its own energy and virial and stores them once;
    // ForcePass sums the chunks in order (deterministic per thread count).
    std::atomic<bool> zero_leg{false};
    std::atomic<bool> coincident_endpoints{false};
    // NOLINTNEXTLINE(readability-function-cognitive-complexity): one hot loop over the angles
    auto evaluate = [&]<Power Mode> {
        // NOLINTNEXTLINE(readability-function-cognitive-complexity): one hot loop over the angles
        forces.for_each_chunk(n_tuples, [&](int c, int t_begin, int t_end, md::ForceRows tf) {
            double energy_total = 0;
            md::Voigt6 vir_local;

            for (int t = t_begin; t < t_end; ++t)
            {
                const int i = tup[4 * t + 0];
                const int j = tup[4 * t + 1];
                const int k = tup[4 * t + 2];
                const int type = tup[4 * t + 3];

                double d1[3] = {static_cast<double>(x_ptr[i]) - static_cast<double>(x_ptr[j]),
                                static_cast<double>(y_ptr[i]) - static_cast<double>(y_ptr[j]),
                                static_cast<double>(z_ptr[i]) - static_cast<double>(z_ptr[j])};
                f.box.min_image(d1[0], d1[1], d1[2]);
                double d2[3] = {static_cast<double>(x_ptr[k]) - static_cast<double>(x_ptr[j]),
                                static_cast<double>(y_ptr[k]) - static_cast<double>(y_ptr[j]),
                                static_cast<double>(z_ptr[k]) - static_cast<double>(z_ptr[j])};
                f.box.min_image(d2[0], d2[1], d2[2]);

                double fi[3] = {};
                double fk[3] = {};
                if (K_[type] != 0)
                {
                    const double aa = d1[0] * d1[0] + d1[1] * d1[1] + d1[2] * d1[2];
                    const double bb = d2[0] * d2[0] + d2[1] * d2[1] + d2[2] * d2[2];
                    if (aa == 0 || bb == 0)
                    {
                        zero_leg.store(true, std::memory_order_relaxed);
                        continue;
                    }
                    const double ab = std::sqrt(aa) * std::sqrt(bb);
                    const double cosine = std::clamp((d1[0] * d2[0] + d1[1] * d2[1] + d1[2] * d2[2]) / ab, -1., 1.);
                    const double delta = std::acos(cosine) - theta0_[type];
                    const double kd = K_[type] * delta;
                    energy_total += kd * delta;
                    if (need_gradient)
                    {
                        const double a = -2 * kd / std::max(0.001, std::sqrt(1 - cosine * cosine));
                        const double a11 = a * cosine / aa;
                        const double a22 = a * cosine / bb;
                        const double a12 = -a / ab;
                        for (int l = 0; l < 3; ++l)
                        {
                            fi[l] = a11 * d1[l] + a12 * d2[l];
                            fk[l] = a22 * d2[l] + a12 * d1[l];
                        }
                    }
                }

                // Endpoint distance uses the same molecular image as the legs.
                // Keep the centre force independent of endpoint cancellation.
                double fj[3] = {};
                if (do_force)
                {
                    for (int l = 0; l < 3; ++l)
                        fj[l] = -fi[l] - fk[l];
                }
                if constexpr (Mode != Power::off)
                {
                    const auto& e = table_[types[i] * width_ + types[k]];
                    const double d[] = {d1[0] - d2[0], d1[1] - d2[1], d1[2] - d2[2]};
                    const double r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                    if (r2 < e.minimum2 && e.a != 0)
                    {
                        if (r2 == 0)
                        {
                            coincident_endpoints.store(true, std::memory_order_relaxed);
                            continue;
                        }
                        const double q = 1 / r2;
                        const double q2 = q * q;
                        const double q3 = q2 * q;
                        const Power power = Mode == Power::mixed ? e.power : Mode;
                        const double rn = power == Power::lj96 ? q3 * q * std::sqrt(q) : q3 * q3;
                        const double rm = power == Power::lj124 ? q2 : power == Power::lj125 ? q2 * std::sqrt(q) : q3;
                        energy_total += e.a * rn - e.b * rm - e.shift;
                        if (need_gradient)
                        {
                            const double factor = (e.na * rn - e.mb * rm) * q;
                            for (int l = 0; l < 3; ++l)
                            {
                                fi[l] += factor * d[l];
                                fk[l] -= factor * d[l];
                            }
                        }
                    }
                }
                if (do_force)
                {
                    tf.fx[i] += fi[0];
                    tf.fy[i] += fi[1];
                    tf.fz[i] += fi[2];
                    tf.fx[k] += fk[0];
                    tf.fy[k] += fk[1];
                    tf.fz[k] += fk[2];
                    tf.fx[j] += fj[0];
                    tf.fy[j] += fj[1];
                    tf.fz[j] += fj[2];
                }
                if (do_virial)
                {
                    vir_local.add_pair(d1[0], d1[1], d1[2], fi[0], fi[1], fi[2]);
                    vir_local.add_pair(d2[0], d2[1], d2[2], fk[0], fk[1], fk[2]);
                }
            }
            forces.store(c, energy_total, vir_local);
        });
    };

    switch (power_)
    {
    case Power::off:
        evaluate.operator()<Power::off>();
        break;
    case Power::lj96:
        evaluate.operator()<Power::lj96>();
        break;
    case Power::lj124:
        evaluate.operator()<Power::lj124>();
        break;
    case Power::lj125:
        evaluate.operator()<Power::lj125>();
        break;
    case Power::lj126:
        evaluate.operator()<Power::lj126>();
        break;
    case Power::mixed:
        evaluate.operator()<Power::mixed>();
        break;
    }
    if (zero_leg.load(std::memory_order_relaxed))
    {
        throw std::runtime_error("AngleSDK: zero-length minimum-image angle "
                                 "leg with nonzero stiffness");
    }
    if (coincident_endpoints.load(std::memory_order_relaxed))
        throw std::runtime_error("AngleSDK: coincident endpoints with active repulsion");
    const double energy_total = forces.energy();

    f.meta.get(kEnergy) += energy_total;
    f.meta.get(kEnergyAngle) += energy_total;
    if (do_virial)
        forces.virial().flush_to(f.meta.get(kStress));
}

void AngleSDK::destroy(const DestroyContext& /*ctx*/) { cache_.clear(); }
} // namespace ATV::cpu
