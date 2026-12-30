/// @file cpu/potentials/eam_cd.cpp
/// @brief One-site concentration-dependent EAM, Stukowski et al., MSMSE 17, 075005 (2009), Eq. 21.
#ifdef ATV_HAS_MOLPY
#include "atomiverse/cpu/potentials/eam.h"

#include "atomiverse/cpu/component/owned_range.h"
#include "atomiverse/cpu/neighbor/pair_list.h"
#include <atomic>
#include <cctype>

namespace ATV::cpu
{
EAM::EAM(const std::string& text, const std::map<int, std::string>& mapping, std::string_view format)
    : EAM(std::istringstream(text), mapping, format)
{
}

EAM::EAM(std::istringstream stream, const std::map<int, std::string>& mapping, std::string_view format)
    : pot_(std::in_place_type<internal::Setfl>, stream, mapping), cutoff_(std::get<internal::Setfl>(pot_).cutoff())
{
    if (format != "cdeam")
        throw std::invalid_argument("EAM: specify format='cdeam' for one-site concentration dependence");
    std::array<bool, 2> mapped{};
    for (const auto& entry : mapping)
    {
        const int a = std::get<internal::Setfl>(pot_).element(entry.first);
        if (a >= 0 && a < 2)
            mapped[a] = true;
    }
    if (!mapped[0] || !mapped[1])
        throw std::invalid_argument("EAM: map both of the first two cdeam labels");
    std::string comment;
    while ((stream >> std::ws).peek() == '#')
        std::getline(stream, comment);
    int degree{};
    if (!(stream >> degree) || degree < 0 || !std::isspace(stream.peek()))
        throw std::invalid_argument("EAM: supply a nonnegative polynomial degree and coefficients");
    for (int k = degree; k >= 0; --k)
    {
        double value{};
        if (!(stream >> value) || !std::isfinite(value))
            throw std::invalid_argument("EAM: supply degree + 1 finite coefficients in ascending order");
        coefficients_.push_back(value);
    }
    if (!(stream >> std::ws).eof())
        throw std::invalid_argument("EAM: unexpected data after the concentration polynomial");
}

void EAM::prepare_neighbor_cell(const Frame& frame) const
{
    if (coefficients_.empty())
        return;
    const auto capacity = static_cast<std::size_t>(frame.capacity());
    sums_.resize(capacity * device::max_team());
    response_.resize(capacity);
}

// Each thread owns one slice of the density sums. Report bad distances
// after the team has completed both communication phases.
bool EAM::accumulate_cd(const LaunchContext& ctx, Sums* local) const
{
    const auto& frame = ctx.frame;
    const auto& table = std::get<internal::Setfl>(pot_);
    const auto& list = *ctx.runtime.md.pair_list;
    const auto* species = frame.span(kAtom_atomic_number).data();
    const auto* x = frame.span(kAtom_x).data();
    const auto* y = frame.span(kAtom_y).data();
    const auto* z = frame.span(kAtom_z).data();
    const double limit = cutoff_ * cutoff_;
    bool valid = true;
    // Sum_AB phi*(h_i+h_j)/2 = sum_i S_i*h_i/2. S needs no
    // concentrations, so it travels with the two density sums.
#pragma omp for schedule(static)
    for (int row = 0; row < list.inum; ++row)
    {
        const int i = list.ilist[row];
        const int a = table.element(species[i]);
        const int start = list.firstneigh[i];
        auto center = local[i];
        for (int k = start; k < start + list.numneigh[i]; ++k)
        {
            const int j = list.neighbors[k];
            const double dx = x[i] - x[j];
            const double dy = y[i] - y[j];
            const double dz = z[i] - z[j];
            const double rr = dx * dx + dy * dy + dz * dz;
            if (!(rr > 0) || !std::isfinite(rr))
            {
                valid = false;
                continue;
            }
            if (rr >= limit)
                continue;
            const double r = std::sqrt(rr);
            const auto p = table.radius(r);
            const int b = table.element(species[j]);
            const double fi = table.density(a).sample(p).value;
            const double fj = a == b ? fi : table.density(b).sample(p).value;
            center[0] += fj;
            local[j][0] += fi;
            if (b == 1)
                center[1] += fj;
            if (a == 1)
                local[j][1] += fi;
            if (a + b == 1)
            {
                const double phi = table.pair(1).sample(p).value / r;
                center[2] += phi;
                local[j][2] += phi;
            }
        }
        local[i] = center;
    }
    return valid;
}

template <bool Forces, bool Stress>
double EAM::pair_cd(const LaunchContext& ctx, md::ForceRows force, md::Voigt6& virial) const
{
    const auto& frame = ctx.frame;
    const auto& table = std::get<internal::Setfl>(pot_);
    const auto& list = *ctx.runtime.md.pair_list;
    const auto* species = frame.span(kAtom_atomic_number).data();
    const auto* x = frame.span(kAtom_x).data();
    const auto* y = frame.span(kAtom_y).data();
    const auto* z = frame.span(kAtom_z).data();
    const double limit = cutoff_ * cutoff_;
    double energy = 0;
#pragma omp for schedule(static)
    for (int row = 0; row < list.inum; ++row)
    {
        const int i = list.ilist[row];
        const int a = table.element(species[i]);
        const auto site = response_[i];
        const int start = list.firstneigh[i];
        double fx = 0;
        double fy = 0;
        double fz = 0;
        for (int k = start; k < start + list.numneigh[i]; ++k)
        {
            const int j = list.neighbors[k];
            const double dx = x[i] - x[j];
            const double dy = y[i] - y[j];
            const double dz = z[i] - z[j];
            const double rr = dx * dx + dy * dy + dz * dz;
            if (!(rr > 0 && rr < limit))
                continue;
            const double r = std::sqrt(rr);
            const double inv = 1 / r;
            const auto p = table.radius(r);
            const int b = table.element(species[j]);
            const auto& other = response_[j];
            const auto radial = table.pair(internal::Setfl::pair_index(a, b)).sample(p);
            const double phi = radial.value * inv;
            const double w = a + b == 1 && site[3] != 0 && other[3] != 0 ? .5 * (site[2] + other[2]) : 1;
            energy += w * phi;
            if constexpr (Forces || Stress)
            {
                const double fi = table.density(a).sample(p).derivative;
                const double fj = a == b ? fi : table.density(b).sample(p).derivative;
                const double g = w * (radial.derivative - phi) * inv + site[b == 1] * fj + other[a == 1] * fi;
                const double scale = -g * inv;
                const double sx = scale * dx;
                const double sy = scale * dy;
                const double sz = scale * dz;
                if constexpr (Forces)
                {
                    fx += sx;
                    fy += sy;
                    fz += sz;
                    force.fx[j] -= sx;
                    force.fy[j] -= sy;
                    force.fz[j] -= sz;
                }
                if constexpr (Stress)
                    virial.add_pair(dx, dy, dz, sx, sy, sz);
            }
        }
        if constexpr (Forces)
        {
            force.fx[i] += fx;
            force.fy[i] += fy;
            force.fz[i] += fz;
        }
    }
    return energy;
}

template <bool Forces, bool Stress>
void EAM::evaluate_cd(const LaunchContext& ctx, bool distributed)
{
    auto& frame = ctx.frame;
    const auto& table = std::get<internal::Setfl>(pot_);
    const auto& list = *ctx.runtime.md.pair_list;
    const int active = force_count(ctx);
    const int owned = owned_count(ctx);
    if (!frame.has("atoms", kAtom_atomic_number.key))
        throw std::invalid_argument("EAM: supply atomic_number on every atom");
    const auto* species = frame.span(kAtom_atomic_number).data();
    for (int i = 0; i < active; ++i)
    {
        if (table.element(species[i]) < 0)
            throw std::invalid_argument("EAM: map every atomic_number to a file label");
    }
    md::ForcePass pass(ctx);
    const int team = pass.team(list.total_pairs);
    const auto stride = static_cast<std::size_t>(active);
    if (sums_.size() < stride * team || response_.size() < stride)
        throw std::logic_error("EAM: rebuild after changing the frame capacity or thread count");
    pass.open(team);
    std::atomic<bool> invalid{false};
#pragma omp parallel num_threads(team) if (team > 1)
    {
        int tid = 0;
        int workers = 1;
#ifdef _OPENMP
        tid = omp_get_thread_num();
        workers = omp_get_num_threads();
#endif
        double energy = 0;
        md::Voigt6 virial;
        auto* local = sums_.data() + stride * tid;
        std::fill_n(local, active, Sums{});
        if (!accumulate_cd(ctx, local))
            invalid.store(true, std::memory_order_relaxed);
        if (workers > 1)
        {
#pragma omp for schedule(static)
            for (int i = 0; i < active; ++i)
            {
                for (int t = 1; t < workers; ++t)
                {
                    for (int d = 0; d < 3; ++d)
                        sums_[i][d] += sums_[stride * t + i][d];
                }
            }
        }
#pragma omp master
        {
            if (distributed)
                ctx.runtime.md.comm->reverse_comm(static_cast<ReversePacker&>(*this));
        }
#pragma omp barrier
#pragma omp for schedule(static)
        for (int i = 0; i < owned; ++i)
        {
            const auto [rho, partial, cross] = sums_[i];
            const int a = table.element(species[i]);
            const auto embedding = table.embedding(a, rho);
            energy += embedding.value;
            if (rho == 0 || a > 1)
            {
                response_[i] = {embedding.derivative, embedding.derivative, 1, 0};
                continue;
            }
            const double fraction = partial / rho;
            double h = coefficients_.back();
            double derivative = 0;
            for (auto it = coefficients_.rbegin() + 1; it != coefficients_.rend(); ++it)
            {
                derivative = derivative * fraction + h;
                h = h * fraction + *it;
            }
            // dx/df_j = ([j=B]-x)/rho. Both donor derivatives act even on like bonds.
            const double q = .5 * cross * derivative / rho;
            const double u = embedding.derivative - fraction * q;
            response_[i] = {u, u + q, h, 1};
        }
#pragma omp master
        {
            if (distributed)
                ctx.runtime.md.comm->forward_comm(static_cast<ForwardPacker&>(*this));
        }
#pragma omp barrier
        energy += pair_cd<Forces, Stress>(ctx, pass.rows(tid), virial);
        pass.store(tid, energy, virial);
    }
    if (invalid.load(std::memory_order_relaxed))
        throw std::invalid_argument("EAM: supply positive finite pair distances");
    const double energy = pass.energy();
    frame.meta.get(kEnergy) += energy;
    frame.meta.get(kEnergyPair) += energy;
    if constexpr (Stress)
        pass.virial().flush_to(frame.meta.get(kStress));
}
void EAM::launch_cd(const LaunchContext& ctx, bool distributed)
{
    if (ctx.forces_requested && ctx.stress_requested)
    {
        evaluate_cd<true, true>(ctx, distributed);
    }
    else if (ctx.forces_requested)
    {
        evaluate_cd<true, false>(ctx, distributed);
    }
    else if (ctx.stress_requested)
    {
        evaluate_cd<false, true>(ctx, distributed);
    }
    else
    {
        evaluate_cd<false, false>(ctx, distributed);
    }
}
} // namespace ATV::cpu
#endif
