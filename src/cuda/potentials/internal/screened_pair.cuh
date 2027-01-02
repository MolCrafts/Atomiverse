/// @file cuda/potentials/internal/screened_pair.cuh
/// @brief The typed LJ + real-space Ewald pair with special-bond exceptions,
///        shared by `cuda::PairLJCutCoulLong` and
///        `cuda::PairLJClass2CoulLong` (the CUDA twin of the CPU
///        `ScreenedLJWalk`): the device table, the exception pass and the
///        tile engine. `Repulsion` selects the LJ form (`tile::typed_lj`).
///
/// A pair whose nearest bond-graph shell (1, 2, 3) has weights ≠ (1, 1)
/// (or any weights when the ordinary LJ interaction is switched) leaves the
/// tiles and is evaluated here, with minimum image: factor_lj · LJ inside the
/// pair's LJ cutoff and, inside the Coulomb cutoff only, qq (factor_coul −
/// erf(αr))/r — the unscaled erfc part minus the (1 − factor_coul) plain share
/// the reciprocal sum added. A bonded pair beyond every cutoff contributes
/// nothing, as on the CPU, whose neighbor list never offers it.
#pragma once

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/lj_type_table.h"
#include "atomiverse/cuda/component/context.cuh"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/graph_ring.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/frame/energy_term.cuh"
#include "atomiverse/cuda/frame/precision.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/potentials/pair_kernel.cuh"
#include "cluster_tile.cuh"

#include <atomiverse/cuda/device/compat/cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <map>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace ATV::cuda::internal
{
// NOLINTNEXTLINE(misc-anonymous-namespace-in-header): every file that includes it compiles its own kernels.
namespace
{

struct ScreenedException
{
    int i, j, ab; // atom rows and table index of (type_i, type_j)
    force_t lj_scale, coul_scale;
};

template <bool Energy, bool Virial, class Repulsion, class Coeff>
__global__ void screened_exceptions(const ScreenedException* pairs, int count, const pos_t* x, const pos_t* y,
                                    const pos_t* z, const force_t* q, const Coeff* table, Box box_arg, force_t alpha,
                                    force_t qqrd2e, force_t coul_cut2, fixed_t* fx, fixed_t* fy, fixed_t* fz,
                                    ForceFault* fault, acc_t* partial, int partial_stride, int partial_offset)
{
    const BoxGeometry<force_t> box = box_arg.current().as<force_t>();
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    acc_t e = 0;
    acc_t v[6] = {};
    DeferredForceAdds<6> adds;
    if (p < count)
    {
        const ScreenedException t = pairs[p];
        const int i = t.i;
        const int j = t.j;
        force_t dx = x[j] - x[i];
        force_t dy = y[j] - y[i];
        force_t dz = z[j] - z[i];
        box.min_image(dx, dy, dz);
        const force_t r2 = dx * dx + dy * dy + dz * dz;
        if (r2 > 0)
        {
            force_t fr = 0;
            force_t en = 0;
            if constexpr (requires { Repulsion::screened(r2, alpha, t.lj_scale, table[t.ab]); })
            {
                // Even scale zero must subtract the bare attraction supplied
                // by the dispersion mesh. No electrostatic term in this style.
                if (r2 < coul_cut2)
                {
                    const auto lj = Repulsion::screened(r2, alpha, t.lj_scale, table[t.ab]);
                    fr = lj.fpair;
                    en = lj.energy;
                }
            }
            else
            {
                if (t.lj_scale != 0)
                {
                    const tile::Contribution lj = tile::typed_lj<Repulsion>(table + t.ab, r2, t.lj_scale);
                    fr = lj.fpair;
                    en = lj.energy;
                }
                if (r2 < coul_cut2)
                {
                    if (t.coul_scale == 1)
                    {
                        // Match the ordinary tile even when erf(alpha*r) rounds to one.
                        const potentials::CoulKernel coul{qqrd2e, alpha, coul_cut2};
                        const auto c = coul.raw(r2, q[i], q[j]);
                        fr += c.fpair;
                        en += c.energy;
                    }
                    else
                    {
                        const force_t inv2 = 1 / r2;
                        const force_t inv = 1 / sqrt(r2);
                        const force_t ar = alpha / inv;
                        const force_t qq = qqrd2e * q[i] * q[j] * inv;
                        const force_t screened = t.coul_scale - erf(ar);
                        fr += qq *
                              (screened + static_cast<force_t>(potentials::CoulKernel::kEwaldF) * ar * exp(-ar * ar)) *
                              inv2;
                        en += qq * screened;
                    }
                }
            }
            const force_t f[3] = {fr * dx, fr * dy, fr * dz};
            adds.add(0, fx, i, -f[0], fault);
            adds.add(1, fy, i, -f[1], fault);
            adds.add(2, fz, i, -f[2], fault);
            adds.add(3, fx, j, f[0], fault);
            adds.add(4, fy, j, f[1], fault);
            adds.add(5, fz, j, f[2], fault);
            if constexpr (Energy)
                e = static_cast<acc_t>(en);
            if constexpr (Virial)
            {
                v[0] = static_cast<acc_t>(fr * dx * dx);
                v[1] = static_cast<acc_t>(fr * dy * dy);
                v[2] = static_cast<acc_t>(fr * dz * dz);
                v[3] = static_cast<acc_t>(fr * dx * dy);
                v[4] = static_cast<acc_t>(fr * dx * dz);
                v[5] = static_cast<acc_t>(fr * dy * dz);
            }
        }
    }
    if constexpr (Energy || Virial)
        internal::tally<Virial, kDefaultBlock>(e, v, partial, partial_stride, partial_offset + blockIdx.x);
    adds.check(fault);
}

template <class T>
void upload_rows(T*& device, const std::vector<T>& host)
{
    if (host.empty())
        return;
    ATV_CUDA_CHECK(ATV::cuda::device_malloc(&device, host.size() * sizeof(T)));
    ATV_CUDA_CHECK(cudaMemcpy(device, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice));
}

/// @brief The exception pairs of one build and the neighbor-list exclusion
///        CSR (every exception partner of each row) that masks them out of
///        the tiles.
class ScreenedExceptions
{
  public:
    ScreenedExceptions() = default;
    ScreenedExceptions(const ScreenedExceptions&) = delete;
    ScreenedExceptions& operator=(const ScreenedExceptions&) = delete;
    ~ScreenedExceptions()
    {
        cudaFree(offsets_);
        cudaFree(partners_);
        cudaFree(pairs_);
    }

    /// @brief Collect the exception pairs from the frame's bond graph.
    /// @param f Single-GPU frame (bond rows resolved at transfer).
    /// @param types Host copy of the frame type column.
    /// @param n_types Table width (record of (a, b) at a·n_types + b).
    /// @param lj LJ weight by graph distance; index 0 unused.
    /// @param coul Coulomb weight by graph distance; index 0 unused.
    /// @param who Style name for error messages.
    /// @param list_all Keep even unit-weight bonded pairs unswitched.
    void build(const Frame& f, const std::vector<int>& types, int n_types, const double (&lj)[4],
               const double (&coul)[4], const std::string& who, bool list_all)
    {
        const int n = f.n_atoms();
        bool any_special = list_all;
        for (int d = 1; d <= 3; ++d)
            any_special = any_special || lj[d] != 1.0 || coul[d] != 1.0;
        std::vector<std::vector<int>> graph(n);
        if (any_special)
        {
            const int nb = f.n_bonds();
            std::vector<int> bi(nb);
            std::vector<int> bj(nb);
            if (nb)
            {
                ATV_CUDA_CHECK(cudaMemcpy(bi.data(), f.bonds.atomi, nb * sizeof(int), cudaMemcpyDeviceToHost));
                ATV_CUDA_CHECK(cudaMemcpy(bj.data(), f.bonds.atomj, nb * sizeof(int), cudaMemcpyDeviceToHost));
            }
            for (int b = 0; b < nb; ++b)
            {
                if (bi[b] < 0 || bj[b] < 0 || bi[b] >= n || bj[b] >= n)
                    throw std::invalid_argument(who + ": bond index outside Frame");
                graph[bi[b]].push_back(bj[b]);
                graph[bj[b]].push_back(bi[b]);
            }
        }
        std::vector<int> offsets(n + 1);
        std::vector<int> partners;
        std::vector<ScreenedException> pairs;
        for (int i = 0; i < n; ++i)
        {
            std::map<int, int> depth;
            depth[i] = 0;
            std::vector<int> queue{i};
            for (std::size_t p = 0; p < queue.size(); ++p)
            {
                const int u = queue[p];
                const int d = depth[u];
                if (d == 3)
                    continue;
                for (int j : graph[u])
                {
                    if (!depth.contains(j))
                    {
                        depth[j] = d + 1;
                        queue.push_back(j);
                    }
                }
            }
            depth.erase(i);
            for (auto [j, d] : depth)
            {
                if (!list_all && lj[d] == 1.0 && coul[d] == 1.0)
                    continue; // an ordinary pair: stays in the tiles
                partners.push_back(j);
                if (i < j)
                {
                    pairs.push_back({i, j, types[i] * n_types + types[j], static_cast<force_t>(lj[d]),
                                     static_cast<force_t>(coul[d])});
                }
            }
            offsets[i + 1] = static_cast<int>(partners.size());
        }
        upload_rows(offsets_, offsets);
        upload_rows(partners_, partners);
        upload_rows(pairs_, pairs);
        count_ = static_cast<int>(pairs.size());
        blocks_ = count_ > 0 ? grid_size(count_) : 0;
    }

    /// @brief Hand the exclusion CSR to the neighbor list rebuild.
    void publish(const BuildContext& ctx) const
    {
        ctx.runtime.md.excl_offsets = offsets_;
        ctx.runtime.md.excl_partners = partners_;
        ctx.runtime.md.s_excl = 0.0;
        ctx.runtime.md.exclusions_baked = false;
    }

    /// @brief Detach the exclusion CSR if this object published it.
    void retract(const DestroyContext& ctx) const
    {
        if (offsets_ && ctx.runtime.md.excl_offsets == offsets_)
        {
            ctx.runtime.md.excl_offsets = nullptr;
            ctx.runtime.md.excl_partners = nullptr;
            ctx.runtime.md.s_excl = 1.0;
            ctx.runtime.md.exclusions_baked = false;
        }
    }

    /// @brief Partial slots the pass writes after the tiles.
    [[nodiscard]] int blocks() const { return blocks_; }

    /// @brief Enqueue the pass into the engine's extra partial slots.
    template <bool Energy, bool Virial, class Repulsion, class Engine, class Coeff>
    void launch(const LaunchContext& ctx, const Engine& engine, const Coeff* table, double alpha,
                force_t coul_cut2) const
    {
        if (!count_)
            return;
        auto& f = ctx.frame;
        screened_exceptions<Energy, Virial, Repulsion>
            <<<blocks_, kDefaultBlock, 0, static_cast<cudaStream_t>(ctx.runtime.stream)>>>(
                pairs_, count_, f.atoms.x, f.atoms.y, f.atoms.z, f.atoms.charge, table, ctx.runtime.host_box,
                static_cast<force_t>(alpha), static_cast<force_t>(ctx.runtime.units.coulomb_constant()), coul_cut2,
                f.atoms.fx, f.atoms.fy, f.atoms.fz, f.force_fault, engine.partial(), engine.partial_stride(),
                engine.extra_offset());
    }

  private:
    int* offsets_ = nullptr;
    int* partners_ = nullptr;
    ScreenedException* pairs_ = nullptr;
    int count_ = 0;
    int blocks_ = 0;
};

/// @brief Host copy of the frame's type column, refused when absent or
///        negative.
inline std::vector<int> host_types(const Frame& f, const std::string& who)
{
    const int n = f.n_atoms();
    if (f.n_ghost() != 0)
        throw std::invalid_argument(who + ": single GPU required");
    if (n > 0 && !f.atoms.type)
    {
        throw std::invalid_argument(who +
                                    ": the per-type LJ table needs the "
                                    "force-field type column; " +
                                    atom_field_how_to("type"));
    }
    std::vector<int> types(n);
    if (n)
        ATV_CUDA_CHECK(cudaMemcpy(types.data(), f.atoms.type, n * sizeof(int), cudaMemcpyDeviceToHost));
    for (int t : types)
    {
        if (t < 0)
            throw std::invalid_argument(who + ": atom types must be >= 0");
    }
    return types;
}

/// @brief Largest type in `types` plus one (0 when empty).
inline int type_span(const std::vector<int>& types)
{
    int max_type = -1;
    for (int t : types)
        max_type = std::max(max_type, t);
    return max_type + 1;
}

/// @brief Global atom count of each type, for the tail correction.
inline std::vector<double> type_counts(const std::vector<int>& types, int n_types)
{
    std::vector<double> counts(static_cast<std::size_t>(n_types), 0.0);
    for (int t : types)
        counts[static_cast<std::size_t>(t)] += 1.0;
    return counts;
}

/// @brief Device table, exception pass and tile engine of one typed screened
///        pair. `Term` is the tile term; the exceptions evaluate the table
///        with `tile::typed_lj<Repulsion>`.
template <class Term, class Repulsion, bool EstimateGrid = false>
class ScreenedTiles
{
  public:
    ScreenedTiles() = default;
    ScreenedTiles(const ScreenedTiles&) = delete;
    ScreenedTiles& operator=(const ScreenedTiles&) = delete;
    ~ScreenedTiles() { cudaFree(table_); }

    /// @brief Upload the resolved table, collect the exceptions, build the
    ///        tiles and publish the exception masks.
    /// @param make_term Callable `(const tile::TypedPairCoeff*) -> Term`
    ///        given the device table.
    template <class MakeTerm>
    void build(const BuildContext& ctx, const LJTypeTable& table, const std::vector<int>& types, const double (&lj)[4],
               const double (&coul)[4], const std::string& who, MakeTerm make_term, bool list_all = false)
    {
        std::vector<tile::TypedPairCoeff> host(table.pairs().size());
        for (std::size_t k = 0; k < host.size(); ++k)
            host[k] = tile::typed_coeff(table.pairs()[k]);
        upload_rows(table_, host);
        // Exceptions: the nearest bond-graph shell (1, 2, 3) of a pair
        // decides its weights; a force switch also distinguishes
        // unit-weight listed pairs from ordinary pairs.
        exceptions_.build(ctx.frame, types, table.n_types(), lj, coul, who, list_all);
        tiles_.build(ctx, make_term(table_), exceptions_.blocks());
        exceptions_.publish(ctx);
    }

    /// @brief Re-gather the slot parameters (charges) into tile order.
    void gather(cudaStream_t stream) { tiles_.gather(stream); }

    /// @brief Tiles, then the exception pass into the extra partial slots,
    ///        then the reduction into the pair energy and virial, for this
    ///        step's energy / virial requests.
    void compute(const LaunchContext& ctx, force_t cut2, double alpha, force_t coul_cut2)
    {
        auto& f = ctx.frame;
        auto run = [&](auto e, auto v) {
            constexpr bool E = decltype(e)::value;
            constexpr bool V = decltype(v)::value;
            const auto exceptions = [&] {
                exceptions_.template launch<E, V, Repulsion>(ctx, tiles_, table_, alpha, coul_cut2);
            };
#ifndef ATV_GPU_HIP
            // Both passes only add forces, so the sparse one need not wait.
            auto* const stream = static_cast<cudaStream_t>(ctx.runtime.stream);
            if (!E && !V && ctx.concurrent_force && graph_capture::active(stream))
            {
                graph_capture::Fork fork(stream);
                graph_capture::prioritize(stream, ctx.precedence, exceptions);
                fork.join([&] { tiles_.template tiles<E, V, EstimateGrid>(ctx, cut2); });
                return;
            }
#endif
            tiles_.template tiles<E, V, EstimateGrid>(ctx, cut2);
            exceptions();
            tiles_.template reduce<E, V>(ctx, energy_term(f.scalars, EnergyKind::Pair, E),
                                         V ? f.scalars->stress : nullptr);
        };
        using T = std::true_type;
        using F = std::false_type;
        const bool energy = ctx.energy_requested;
        const bool virial = ctx.stress_requested;
        if (energy && virial)
        {
            run(T{}, T{});
        }
        else if (energy)
        {
            run(T{}, F{});
        }
        else if (virial)
        {
            run(F{}, T{});
        }
        else
        {
            run(F{}, F{});
        }
    }

    /// @brief Detach the exception masks while the neighbor list is alive.
    void retract(const DestroyContext& ctx) const { exceptions_.retract(ctx); }

    [[nodiscard]] int packed_tiles() const { return tiles_.packed_tiles(); }
    [[nodiscard]] int listed_pairs() const { return tiles_.listed_pairs(); }

  private:
    tile::TypedPairCoeff* table_ = nullptr;
    ScreenedExceptions exceptions_;
    ClusterTileEngine<Term> tiles_;
};

/// @brief Refuse a force evaluation before the neighbor list ran and baked
///        the exception masks; false when there is nothing to evaluate.
inline bool screened_pair_ready(const LaunchContext& ctx, const std::string& who)
{
    const PairList* p = ctx.runtime.md.pair_list;
    if (!p || p->num_clusters == 0)
        return false;
    if (p->generation == nullptr)
    {
        throw std::runtime_error(who + ": run NeighborList before force "
                                       "evaluation");
    }
    if (!ctx.runtime.md.exclusions_baked)
    {
        throw std::runtime_error(who + ": NeighborList must bake exception masks "
                                       "before force evaluation");
    }
    return true;
}

} // namespace
} // namespace ATV::cuda::internal
