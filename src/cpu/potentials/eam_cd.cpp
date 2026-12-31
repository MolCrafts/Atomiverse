/// @file cpu/potentials/eam_cd.cpp
/// @brief One-site concentration-dependent EAM, Stukowski et al., MSMSE 17, 075005 (2009), Eq. 21.
#ifdef ATV_HAS_MOLPY
#include "atomiverse/core/internal/read_finite.h"
#include "atomiverse/cpu/potentials/eam.h"

#include "atomiverse/cpu/component/owned_range.h"
#include "atomiverse/cpu/neighbor/pair_list.h"
#include <atomic>
#include <cctype>

namespace ATV::cpu
{
EAM::EAM(const std::string& text, const std::map<int, std::string>& mapping, std::string_view format)
    : pot_(std::in_place_type<Alloy>, std::istringstream(text), mapping, format),
      cutoff_(std::get<Alloy>(pot_).table.cutoff())
{
}

EAM::Alloy::Alloy(std::istringstream stream, const std::map<int, std::string>& mapping, std::string_view format)
    : table(stream, mapping)
{
    if (format != "cdeam")
        throw std::invalid_argument("EAM: specify format='cdeam' for one-site concentration dependence");
    std::array<bool, 2> mapped{};
    for (const auto& entry : mapping)
    {
        const int a = table.element(entry.first);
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
        if (!detail::read_finite(stream, value))
            throw std::invalid_argument("EAM: supply degree + 1 finite coefficients in ascending order");
        coefficients.push_back(value);
    }
    if (!(stream >> std::ws).eof())
        throw std::invalid_argument("EAM: unexpected data after the concentration polynomial");
}

void EAM::prepare_neighbor_cell(const Frame& frame) const
{
    if (!std::holds_alternative<Alloy>(pot_))
        return;
    const auto capacity = static_cast<std::size_t>(frame.capacity());
    sums_.resize(capacity * device::max_team());
    response_.resize(capacity);
}

// Resolve checked Frame columns and the potential variant once, outside OpenMP.
struct EAM::AlloyRows
{
    const internal::Setfl& table;
    const PairList& list;
    const int* species;
    const StorageReal* x;
    const StorageReal* y;
    const StorageReal* z;
    double limit;

    static bool weighted(int a, int b, int i, int j, const Response* sites)
    {
        return a + b == 1 && (sites == nullptr || (sites[i][3] != 0 && sites[j][3] != 0));
    }
};

// Each thread owns one slice of the density sums. Report bad distances
// after the team has completed both communication phases.
bool EAM::accumulate_cd(const AlloyRows& rows, Sums* local, const Response* sites) noexcept
{
    bool valid = true;
    // S_i sums phi only on bonds whose weight depends on composition.
#pragma omp for schedule(static)
    for (int row = 0; row < rows.list.inum; ++row)
    {
        const int i = rows.list.ilist[row];
        const int a = rows.table.element(rows.species[i]);
        const int start = rows.list.firstneigh[i];
        auto center = local[i];
        for (int k = start; k < start + rows.list.numneigh[i]; ++k)
        {
            const int j = rows.list.neighbors[k];
            const double dx = rows.x[i] - rows.x[j];
            const double dy = rows.y[i] - rows.y[j];
            const double dz = rows.z[i] - rows.z[j];
            const double rr = dx * dx + dy * dy + dz * dz;
            if (!(rr > 0) || !std::isfinite(rr))
            {
                valid = false;
                continue;
            }
            if (rr >= rows.limit)
                continue;
            const double r = std::sqrt(rr);
            const auto p = rows.table.radius(r);
            const int b = rows.table.element(rows.species[j]);
            const double fi = rows.table.density(a).sample(p).value;
            const double fj = a == b ? fi : rows.table.density(b).sample(p).value;
            center[0] += fj;
            local[j][0] += fi;
            if (b == 1)
                center[1] += fj;
            if (a == 1)
                local[j][1] += fi;
            if (AlloyRows::weighted(a, b, i, j, sites))
            {
                const double phi = rows.table.pair(1).sample(p).value / r;
                center[2] += phi;
                local[j][2] += phi;
            }
        }
        local[i] = center;
    }
    return valid;
}

template <bool Forces, bool Stress>
double EAM::pair_cd(const AlloyRows& rows, md::ForceRows force, md::Voigt6& virial) const noexcept
{
    const double max_radius = rows.table.max_radius();
    double energy = 0;
#pragma omp for schedule(static)
    for (int row = 0; row < rows.list.inum; ++row)
    {
        const int i = rows.list.ilist[row];
        const int a = rows.table.element(rows.species[i]);
        const auto site = response_[i];
        const int start = rows.list.firstneigh[i];
        double fx = 0;
        double fy = 0;
        double fz = 0;
        for (int k = start; k < start + rows.list.numneigh[i]; ++k)
        {
            const int j = rows.list.neighbors[k];
            const double dx = rows.x[i] - rows.x[j];
            const double dy = rows.y[i] - rows.y[j];
            const double dz = rows.z[i] - rows.z[j];
            const double rr = dx * dx + dy * dy + dz * dz;
            if (!(rr > 0 && rr < rows.limit))
                continue;
            const double r = std::sqrt(rr);
            const double inv = 1 / r;
            auto p = rows.table.radius(r);
            // Beyond the last knot, f and r*phi are constant. Only the explicit 1/r varies.
            if (r > max_radius)
                p.inverse_step = 0;
            const int b = rows.table.element(rows.species[j]);
            const auto& other = response_[j];
            const auto radial = rows.table.pair(internal::Setfl::pair_index(a, b)).sample(p);
            const double phi = radial.value * inv;
            const double w = AlloyRows::weighted(a, b, i, j, response_.data()) ? .5 * (site[2] + other[2]) : 1;
            energy += w * phi;
            if constexpr (Forces || Stress)
            {
                const double fi = rows.table.density(a).sample(p).derivative;
                const double fj = a == b ? fi : rows.table.density(b).sample(p).derivative;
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

bool EAM::sum_cd(const AlloyRows& rows, Comm* comm, int active, int tid, int workers, const Response* sites)
{
    const auto stride = static_cast<std::size_t>(active);
    auto* local = sums_.data() + stride * tid;
    std::fill_n(local, active, Sums{});
    const bool valid = accumulate_cd(rows, local, sites);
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
        if (comm)
            comm->reverse_comm(static_cast<ReversePacker&>(*this));
    }
#pragma omp barrier
    return valid;
}

template <bool Forces, bool Stress>
void EAM::evaluate_cd(const LaunchContext& ctx, bool distributed)
{
    auto& frame = ctx.frame;
    const auto& alloy = std::get<Alloy>(pot_);
    const auto& table = alloy.table;
    const auto& coefficients = alloy.coefficients;
    const double max_density = table.max_density();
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
    const AlloyRows rows{table,
                         list,
                         species,
                         frame.span(kAtom_x).data(),
                         frame.span(kAtom_y).data(),
                         frame.span(kAtom_z).data(),
                         cutoff_ * cutoff_};
    md::ForcePass pass(ctx);
    const int team = pass.team(list.total_pairs);
    const auto stride = static_cast<std::size_t>(active);
    if (sums_.size() < stride * team || response_.size() < stride)
        throw std::logic_error("EAM: rebuild after changing the frame capacity or thread count");
    pass.open(team);
    std::atomic<bool> invalid{false};
    auto* comm = distributed ? ctx.runtime.md.comm : nullptr;
    bool filter = false;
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
        if (!sum_cd(rows, comm, active, tid, workers, nullptr))
            invalid.store(true, std::memory_order_relaxed);
        if constexpr (Forces || Stress)
        {
            // The provisional cross sums are exact when all sites have density.
            // Otherwise replay with owner flags, including periodic images.
            // All ranks must participate in the same exchanges.
#pragma omp master
            {
                filter = multi_rank_dd(ctx.runtime) || std::any_of(sums_.begin(), sums_.begin() + owned,
                                                                   [](const Sums& site) { return site[0] == 0; });
                if (filter)
                {
                    for (int i = 0; i < owned; ++i)
                        response_[i] = {0, 0, 0, sums_[i][0] != 0 ? 1.0 : 0.0};
                    if (comm)
                        comm->forward_comm(static_cast<ForwardPacker&>(*this));
                }
            }
#pragma omp barrier
            if (filter && !sum_cd(rows, comm, active, tid, workers, response_.data()))
                invalid.store(true, std::memory_order_relaxed);
        }
#pragma omp for schedule(static)
        for (int i = 0; i < owned; ++i)
        {
            const auto [rho, partial, cross] = sums_[i];
            const int a = table.element(species[i]);
            const auto embedding = table.embedding(a, rho);
            energy += embedding.value + std::max(0.0, rho - max_density) * embedding.derivative;
            if (rho == 0 || a > 1)
            {
                response_[i] = {embedding.derivative, embedding.derivative, 1, 0};
                continue;
            }
            const double fraction = partial / rho;
            double h = coefficients.back();
            double derivative = 0;
            for (auto it = coefficients.rbegin() + 1; it != coefficients.rend(); ++it)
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
            if (comm)
                comm->forward_comm(static_cast<ForwardPacker&>(*this));
        }
#pragma omp barrier
        energy += pair_cd<Forces, Stress>(rows, pass.rows(tid), virial);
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
