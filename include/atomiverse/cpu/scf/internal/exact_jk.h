/// @file cpu/scf/internal/exact_jk.h
/// @brief Memory-budgeted exact Coulomb/exchange with eightfold ERI storage.
#pragma once

#include <array>
#include <cstddef>
#include <memory>
#include <optional>
#include <span>
#include <vector>

#include "atomiverse/cpu/scf/internal/shell_pair.h"

namespace ATV::cpu::scf::internal
{

struct RysProducts;

/// One density of a multi-density J/K build. A null J or K is not built, so
/// a request can be Coulomb-only, exchange-only or both; `k_scale`
/// multiplies the exchange during contraction (it is not applied to J).
struct JKRequest
{
    const RealMatrix* P = nullptr; ///< Density, working AO basis.
    RealMatrix* J = nullptr;       ///< Out: J_ij = sum_kl (ij|kl) P_lk.
    RealMatrix* K = nullptr;       ///< Out: k_scale sum_jl (ij|kl) P_jl.
    double k_scale = 1.0;          ///< Exchange prefactor.
    int channel = 0;               ///< Incremental-history slot (step only).
};

/// One exact J/K engine: cache s8 integrals when they fit, otherwise evaluate
/// screened shell quartets during contraction. Both routes use the same
/// permutation contraction, including nonsymmetric GHF spin densities. Any
/// number of densities share one integral pass. The operator is 1/r, or
/// erf(omega r)/r for omega > 0 (range-separated exchange).
class ExactJK
{
  public:
    class CoulombStep;
    ExactJK() = default;
    /// @brief Refine a screened molecular Coulomb cache for post-HF use.
    /// @param ints Same geometry and basis as the source cache.
    /// @param source Converged mean-field engine, left unchanged.
    /// @param threshold Tighter Schwarz cutoff in atomic units. Zero recovers every quartet.
    ExactJK(const IntegralView& ints, const ExactJK& source, double threshold);

    enum class Budget
    {
        process,
        direct_rows
    };

    /// Rebuild for a geometry. The process budget admits full storage at 95%.
    /// A direct row budget limits only the retained shell quartets and keeps
    /// the incremental contraction even when all rows fit.
    /// @param memory_mb Memory limit [MB], zero retains no shell quartets.
    /// @param budget Choose process memory or direct row storage.
    /// @param omega Range-separation parameter [1/Bohr]; 0 is bare Coulomb.
    /// @param threshold Schwarz cutoff for shell pairs and quartets.
    /// @param reserve_lr_cache Leave half the direct cache for erf exchange.
    /// @throws std::invalid_argument for a negative/nonfinite budget, cutoff or
    ///         omega, or omega > 0 with only dense ERIs available.
    void prepare(const IntegralView& ints, double memory_mb = 4000.0, bool mpi = false, double omega = 0.0,
                 double threshold = 1e-13, bool reserve_lr_cache = false, Budget budget = Budget::process);

    /// Reserve packing and reduction storage after prepare() for repeated
    /// multi-J contractions with the current OpenMP thread limit.
    void reserve_contraction(std::size_t nj, std::size_t nk);

    /// Contract every request in one integral pass. Inputs and outputs are in
    /// the working AO basis, including spherical AOs.
    // Opt-in diagnostic counters for the complete-call benchmark, never SCF
    // timing policy. Worker seconds are summed across the observed OMP team.
    struct Profile
    {
        double density_s = 0, bounds_s = 0, reorder_s = 0;
        double workspace_s = 0, scheduling_s = 0;
        double tile_worker_s = 0, flush_worker_s = 0;
        double integral_worker_s = 0, digest_worker_s = 0;
        double worker_s = 0, reduction_s = 0, output_s = 0;
        std::size_t candidates = 0, accepted = 0, reused = 0;
        std::size_t block_candidates = 0, block_accepted = 0, flushes = 0;
        int threads = 1;
    };
    void compute(std::span<const JKRequest> requests, Profile* profile = nullptr) const;
    /// Single-density J and K (both built, unit exchange scale).
    void compute(const RealMatrix& P, RealMatrix& J, RealMatrix& K) const;

    /// Size direct contraction scratch, histories and outputs for a fixed
    /// request layout at the current thread count. Starts fresh histories.
    void prepare_step(std::span<const JKRequest> requests);

    /// SCF update: cached ERIs contract full densities; the bounded-memory
    /// route contracts per-channel delta densities and accumulates. A channel
    /// must keep the same J/K/scale shape between calls.
    void step(std::span<const JKRequest> requests) const;
    /// Single-density incremental J and K on one channel.
    void step(const RealMatrix& P, RealMatrix& J, RealMatrix& K, int channel = 0) const;

    /// Integral storage in bytes, including direct row descriptors and flags.
    std::size_t cache_bytes() const { return eri_count_ * sizeof(double) + direct_cache_bytes_; }
    /// Only the full eightfold tensor supports cached contraction.
    bool cached() const { return eri_ != nullptr; }
    /// @brief Check the erf operator and working AO dimension for response.
    bool matches_erf(int n, double mu) const
    {
        return mu > 0 && omega_ == mu && n == (c2s_.size() ? static_cast<int>(c2s_.shape()[1]) : n_);
    }
    bool prepared() const { return n_ > 0; }

    /// Max absolute omitted Cartesian AO integral, or nullopt when there is
    /// no bare Coulomb cache to read. Cached rows use the working AO basis.
    [[nodiscard]] std::optional<double> coulomb_cache_screening_bound() const;

    /// Expand bare Coulomb ERIs [Ha] to (a,b,packed cd), completing Cartesian quartets.
    /// Return false without writing for screened spherical caches, absent
    /// caches or attenuated exchange.
    bool expand_unscreened_coulomb(xt::xtensor<double, 3>& eri, bool spherical) const;

    /// Frobenius bound on discarded Cartesian integrals of a bare cache.
    [[nodiscard]] std::optional<double> coulomb_cache_frobenius_bound() const;

    /// Expand one canonical AO pair's row into an n × n working-basis matrix.
    /// Requires an admitted bare or validated erf cache and space for n² doubles.
    void unpack_coulomb_cache_row(std::size_t pair, double* ao) const;

  private:
    void fill_cache(const IntegralView& ints, double previous_threshold, double* values);
    struct ScreenedCache
    {
        struct ActivePair
        {
            int a, b;
            std::size_t row, group;
        };
        struct Run
        {
            int c, first, last;
            std::size_t base;
        };
        std::vector<double> bounds, p, exchange;
        std::vector<double> panel;
        std::vector<std::vector<double>> partial;
        std::vector<ActivePair> active_pairs;
        std::vector<std::vector<Run>> groups;
        std::size_t skipped = 0;

        void prepare(const ShellBlockPairList& pairs, int n);
        bool contract(int n, int rank, int ranks, std::span<const double> eri, int mj, int mk, const double* pj,
                      const double* pk, const double* sk, std::vector<std::vector<double>>& js,
                      std::vector<std::vector<double>>& ks);
        bool contract_symmetric(int n, int rank, int ranks, std::span<const double> eri, const double* pj,
                                const double* pk, const double* sk, std::vector<std::vector<double>>& js,
                                std::vector<std::vector<double>>& ks);
    };
    mutable ScreenedCache screened_;
    struct History
    {
        RealMatrix P, J, K, delta;
        double k_scale = 1.0;
        bool valid = false;
    };

    // A worker retains at most 16 output tiles per family, independent of
    // molecular n².
    struct Tiles
    {
        std::vector<int> offsets, keys;
        std::vector<double> data;
        std::size_t used = 0;
        int channels = 0;
        void configure(int blocks, int m, std::size_t max_area);
        void flush(std::vector<double>& output, const std::vector<int>& ao, int n, Profile* profile);
        void locate(std::span<const int> needed, std::vector<double>& output, const std::vector<int>& ao, int n,
                    Profile* profile);
    };
    struct Worker
    {
        Tiles j, k;
        std::vector<double> integral, coulomb;
    };
    struct PairBucket
    {
        int a, b;
        double schwarz = 0;
        std::vector<int> pairs;
    };
    // Triangular prefix of Schwarz-ranked pairs. A row stores Cartesian
    // blocks in the orientation of their unique direct task.
    struct QuartetRow
    {
        std::size_t prefix, width;
        std::vector<double> values;
    };
    std::size_t direct_cache_bytes_ = 0;
    mutable std::vector<QuartetRow> quartet_rows_;
    mutable std::vector<unsigned char> quartet_ready_;
    void prepare_direct(double available_bytes);
    void configure_workers(int mj, int mk) const;
    void compute_direct(std::span<const JKRequest> requests, Profile* profile) const;
    std::vector<int> block_ao_, shell_block_;
    std::vector<std::size_t> density_offsets_;
    std::vector<PairBucket> pair_buckets_;
    mutable std::vector<Worker> workers_;
    // Both routes pack the same channels, in AO or shell order respectively.
    mutable std::vector<double> packed_j_, packed_k_, scales_;
    mutable std::vector<std::vector<double>> partial_j_, partial_k_;
    mutable std::vector<const double*> pj_, pk_;
    mutable std::vector<RealMatrix> cartesian_;
    mutable RealMatrix transform_work_, cartesian_output_;
    mutable std::vector<double> direct_j_, direct_k_;
    mutable std::vector<double> shell_dj_, shell_dk_, block_dj_, block_dk_;
    mutable std::vector<std::array<int, 2>> direct_tasks_;

    int n_ = 0;
    double omega_ = 0.0;
    ShellBlockPairList pairs_;
    std::shared_ptr<const RysProducts> direct_products_;
    RealMatrix c2s_;
    std::shared_ptr<const double[]> eri_;
    std::size_t eri_count_ = 0;
    int rank_ = 0, ranks_ = 1;
    mutable std::vector<History> history_;
    mutable std::vector<JKRequest> step_requests_;
};

/// Single-channel Coulomb build with geometry-local reduction and delta buffers.
/// Cached integrals act on the full density. Streamed builds accumulate J(delta P).
class ExactJK::CoulombStep
{
  public:
    CoulombStep(const IntegralView& ints, double memory_mb, double threshold);
    const RealMatrix& step(const RealMatrix& density);

  private:
    ExactJK engine_;
    RealMatrix j_, previous_, delta_, increment_;
};

} // namespace ATV::cpu::scf::internal
