#pragma once
#include "atomiverse/cpu/potentials/bonded_cache.h"
#include "atomiverse/cpu/potentials/force_scratch.h"
#include "atomiverse/cpu/potentials/resolve_view.h"
#include "atomiverse/potentials/class2/terms.h"
#include <algorithm>
#include <limits>
#include <utility>

namespace ATV::cpu::internal
{
inline void reserve_bonded_forces(const BuildContext& ctx)
{
    if (auto* arena = ctx.runtime.md.chunk_forces)
    {
        int threads = 1;
#ifdef _OPENMP
        threads = omp_get_max_threads();
#endif
        arena->reserve(threads, ctx.frame.capacity());
    }
}

// Store ordered local atom indices and a compact coefficient row per tuple.
// A sparse file ID is resolved only on a topology change.
template <class Row, class Counts, class Types, class Endpoints>
void resolve_class2(const LaunchContext& ctx, md::BondedTupleCache& cache, const std::vector<Row>& rows, Counts counts,
                    Types types, Endpoints endpoints)
{
    const bool stale = cache.stale(ctx);
    constexpr long long valid = std::numeric_limits<long long>::min();
    long long error[2] = {0, valid};
    if (stale)
    {
        cache.invalidate();
        cache.flat.clear();
        cache.rows = 0;
        const md::ResolveView view(ctx);
        for (int owner = 0; owner < view.n_local(); ++owner)
        {
            for (int m = 0; m < counts[owner]; ++m)
            {
                const auto key = cache.coefficient(types(owner, m));
                if (!key)
                    continue;
                const int id = *key;
                const auto row = std::ranges::lower_bound(rows, id, {}, &Row::type_id);
                if (row == rows.end() || row->type_id != id)
                {
                    error[1] = std::max(error[1], static_cast<long long>(id));
                    continue;
                }
                const auto atoms = endpoints(view, owner, m);
                if (std::ranges::find(atoms, -1) != atoms.end())
                {
                    error[0] = 1;
                    continue;
                }
                cache.flat.insert(cache.flat.end(), atoms.begin(), atoms.end());
                cache.rows = std::max(cache.rows, *std::ranges::max_element(atoms) + 1);
                cache.flat.push_back(static_cast<int>(row - rows.begin()));
            }
        }
    }
#ifdef ATV_HAS_MPI
    if (multi_rank_dd(ctx.runtime))
        MPI_Allreduce(MPI_IN_PLACE, error, 2, MPI_LONG_LONG_INT, MPI_MAX, ctx.runtime.md.dd->cart_comm);
#endif
    if (error[0] || error[1] != valid)
        cache.clear(); // A failed rebuild must invalidate the previous Frame identity.
    if (error[0])
    {
        throw std::runtime_error("class2 bonded endpoint missing: check atom "
                                 "tags and communication halo");
    }
    if (error[1] != valid)
        throw std::invalid_argument("class2: supply coefficients for topology type " + std::to_string(error[1]));
    if (stale)
        cache.mark_built(ctx);
}

struct BondedPositions
{
    const Frame& frame;
    const StorageReal* x = frame.span(kAtom_x);
    const StorageReal* y = frame.span(kAtom_y);
    const StorageReal* z = frame.span(kAtom_z);

    [[nodiscard]] potentials::class2::Vec displacement(int i, int j) const
    {
        potentials::class2::Vec d{static_cast<double>(x[i]) - x[j], static_cast<double>(y[i]) - y[j],
                                  static_cast<double>(z[i]) - z[j]};
        frame.box.min_image(d.x, d.y, d.z);
        return d;
    }
};

inline void tally_leg(const LaunchContext& ctx, md::ForceRows rows, md::Voigt6& virial, int end, int center,
                      const potentials::class2::Vec& d, const potentials::class2::Vec& f)
{
    if (ctx.forces_requested)
    {
        rows.fx[end] += f.x;
        rows.fy[end] += f.y;
        rows.fz[end] += f.z;
        rows.fx[center] -= f.x;
        rows.fy[center] -= f.y;
        rows.fz[center] -= f.z;
    }
    if (ctx.stress_requested)
        virial.add_pair(d.x, d.y, d.z, f.x, f.y, f.z);
}

// Tuples that repay a thread. ForcePass::kMinTermsPerThread suits a ~10 ns
// term; one class2 tuple costs about 9 (bond), 40 (angle), 160 (dihedral)
// and 80 ns (improper) on one EPYC 9255 core.
template <class Row>
inline constexpr int kTermsPerThread = md::ForcePass::kMinTermsPerThread;
template <>
inline constexpr int kTermsPerThread<AngleClass2Coeff> = 512;
template <>
inline constexpr int kTermsPerThread<DihedralClass2Coeff> = 128;
template <>
inline constexpr int kTermsPerThread<ImproperClass2Coeff> = 256;

// Each chunk owns its partial forces, energy and virial, as in the other CPU
// bonded styles, over the rows the tuples touch.
template <int Stride, class EnergyKey, class Row, class Term>
void evaluate_bonded(const LaunchContext& ctx, const md::BondedTupleCache& cache, EnergyKey parent,
                     const std::string& style, const std::vector<Row>& rows, Term term)
{
    md::ForcePass pass(ctx);
    const int count = static_cast<int>(cache.flat.size() / Stride);
    // A chunk's tuples are owners in row order, so their atoms span a band.
    auto window = [&](int begin, int end) {
        std::pair<int, int> span{cache.rows, 0};
        for (int t = begin; t < end; ++t)
        {
            const int* tuple = cache.flat.data() + static_cast<size_t>(t) * Stride;
            for (int k = 0; k < Stride - 1; ++k)
            {
                span.first = std::min(span.first, tuple[k]);
                span.second = std::max(span.second, tuple[k] + 1);
            }
        }
        return span.first < span.second ? span : std::pair<int, int>{0, 0};
    };
    pass.for_each_chunk(count, cache.rows, kTermsPerThread<Row>, window,
                        [&](int chunk, int begin, int end, md::ForceRows force) {
                            md::Voigt6 virial;
                            double energy = 0;
                            int tuple = -1;
                            for (int t = begin; t < end; ++t)
                            {
                                energy += term(cache.flat.data() + static_cast<size_t>(t) * Stride, force, virial);
                                if (!std::isfinite(energy))
                                {
                                    tuple = t;
                                    break;
                                }
                            }
                            pass.store(chunk, energy, virial, tuple);
                        });
    const double energy = pass.energy();
    std::array<long long, Stride> identity{};
    int invalid = !std::isfinite(energy);
    if (invalid)
    {
        double sum = 0;
        for (int c = 0; c < pass.chunks(); ++c)
        {
            sum += pass.sums(c)[md::ForcePass::kEnergy];
            if (std::isfinite(sum))
                continue;
            int t = static_cast<int>(pass.sums(c)[md::ForcePass::kExtra]);
            // If finite chunk totals overflow only on reduction, name the
            // last tuple included in the overflowing partial sum.
            if (t < 0)
                t = static_cast<int>(static_cast<long long>(count) * (c + 1) / pass.chunks()) - 1;
            const int* tuple = cache.flat.data() + static_cast<size_t>(t) * Stride;
            const auto tags = std::as_const(ctx.frame).span(kAtom_tag);
            for (int i = 0; i < Stride - 1; ++i)
                identity[i] = tags[tuple[i]];
            identity.back() = rows[tuple[Stride - 1]].type_id;
            break;
        }
    }
#ifdef ATV_HAS_MPI
    if (multi_rank_dd(ctx.runtime))
    {
        auto comm = ctx.runtime.md.dd->cart_comm;
        int rank;
        MPI_Comm_rank(comm, &rank);
        int reporter = invalid ? rank : -1;
        MPI_Allreduce(MPI_IN_PLACE, &reporter, 1, MPI_INT, MPI_MAX, comm);
        invalid = reporter >= 0;
        if (invalid)
            MPI_Bcast(identity.data(), Stride, MPI_LONG_LONG_INT, reporter, comm);
    }
#endif
    if (invalid)
    {
        std::string tags;
        for (int i = 0; i < Stride - 1; ++i)
            tags += (i ? ", " : "") + std::to_string(identity[i]);
        throw std::runtime_error(style + ": nonfinite energy at ordered atom tags [" + tags + "], type ID " +
                                 std::to_string(identity.back()) +
                                 "; check coordinates and degenerate bonded geometry");
    }
    ctx.frame.meta.get(parent) += energy;
    ctx.frame.meta.get(kEnergy) += energy;
    if (ctx.stress_requested)
        pass.virial().flush_to(ctx.frame.meta.get(kStress));
}

struct NoTermHook
{
    template <class Term>
    void operator()(const int* /*unused*/, const Term& /*unused*/) const
    {
    }
};

// One class2 style over its resolved tuples: legs, law and leg tally from
// potentials::class2::Tuple<Row>; `on_term` sees each finite tuple result.
template <class EnergyKey, class Row, class OnTerm = NoTermHook>
void evaluate_class2(const LaunchContext& ctx, const md::BondedTupleCache& cache, EnergyKey parent,
                     const std::string& style, const std::vector<Row>& rows, OnTerm on_term = {})
{
    using T = potentials::class2::Tuple<Row>;
    const BondedPositions pos{ctx.frame};
    evaluate_bonded<T::kAtoms + 1>(
        ctx, cache, parent, style, rows, [&](const int* t, md::ForceRows forces, md::Voigt6& virial) {
            potentials::class2::Vec leg[T::kLegs];
            for (int l = 0; l < T::kLegs; ++l)
                leg[l] = pos.displacement(t[T::end(l)], t[T::near(l)]);
            const auto term = T::eval(rows[t[T::kAtoms]], leg);
            if (!potentials::class2::finite(term.energy))
                return term.energy;
            on_term(t, term);
            for (int l = 0; l < T::kLegs; ++l)
                tally_leg(ctx, forces, virial, t[T::end(l)], t[T::near(l)], leg[l], term.f[l]);
            return term.energy;
        });
}
} // namespace ATV::cpu::internal
