/// @file cuda/minimize/internal/line_search.cuh
/// @brief The device-resident line search that `cuda::minimizer::CG` and
///        `cuda::minimizer::LBFGS` share.
///
/// Strong-Wolfe bracketing and bisection or Armijo backtracking (Nocedal &
/// Wright, *Numerical Optimization* 2e, eqs. 3.6a, 3.7a, 3.7b, algorithms 3.1,
/// 3.5 and 3.6) along a direction the optimizer has written. Every trial is a
/// force evaluation, a parallel reduction of the slope, one thread that decides
/// and a parallel move. The trials are the body of a WHILE node of a CUDA graph,
/// so the device decides how many of them run and the host reads nothing.
///
/// A search that finds no lower energy retries once along steepest descent. If
/// that fails too, the atoms return to the origin and the loop is asked to stop
/// without convergence.
#pragma once

#include <string>

#include "atomiverse/cuda/component/component.cuh"
#include "atomiverse/cuda/device/graph_ring.cuh"
#include "atomiverse/cuda/frame/types.cuh"
#include "atomiverse/cuda/minimize/line_search_mode.cuh"

namespace ATV::cuda::minimizer::internal
{

/// Parameters of one search. The optimizers validate them in `set_line_search`.
struct LineSearchRule
{
    LineSearchMode mode = LineSearchMode::StrongWolfe;
    double c1 = 1e-4;        ///< Sufficient-decrease constant.
    double c2 = 0.9;         ///< Curvature constant.
    double max_step = 0.2;   ///< Largest trial displacement component [Å].
    double min_alpha = 1e-8; ///< Smallest Armijo step.
    int budget = 10;         ///< Force evaluations along one direction.
};

class LineSearch
{
  public:
    /// What the optimizer writes before `begin`, planar 3N each and zero in
    /// the rows of fixed atoms. A restart rewrites the direction.
    struct Vectors
    {
        mixed_t* origin = nullptr;   ///< Positions.
        mixed_t* gradient = nullptr; ///< Energy gradient there.
        mixed_t* direction = nullptr;
    };

    LineSearch() = default;
    LineSearch(LineSearch&&) = default;
    LineSearch& operator=(LineSearch&&) = default;
    LineSearch(const LineSearch&) = delete;
    LineSearch& operator=(const LineSearch&) = delete;
    ~LineSearch() = default;

    /// @param failure Stop reason of a search that finds no lower energy.
    void build(int n, const LineSearchRule& rule, const Vectors& vectors, const char* failure);
    void destroy();

    /// @brief Open the search and place the first trial.
    /// @param history Three words the restart along steepest descent clears
    ///                (the state of the L-BFGS pair ring), or null.
    /// @param hold    Keep a start whose force is roundoff unmoved for its
    ///                first two measurements.
    void begin(const LaunchContext& ctx, int* history, bool hold);

    /// @brief Evaluate trials until the device accepts one or gives up.
    void run(const LaunchContext& ctx);

    /// @brief Let the convergence check of a bounded submission run after the
    ///        force phase was skipped because the forces are those of the
    ///        accepted trial.
    void resume(const LaunchContext& ctx);

    /// @brief Report a failed search of a host-judged loop. Call after the
    ///        measurement, which has waited for the stream.
    void report(const LaunchContext& ctx);

  private:
    void enqueue_trial_(const LaunchContext& ctx, cudaStream_t stream, unsigned long long loop);
    void move_(const LaunchContext& ctx, cudaStream_t stream);

    int n_ = 0;
    LineSearchRule rule_;
    Vectors v_;
    std::string failure_;
    int* history_ = nullptr;
    ImageInt* d_image_ = nullptr; ///< Image flags at the origin.
    void* d_state_ = nullptr;     ///< Device state of the search.
    int* h_outcome_ = nullptr;    ///< Pinned outcome for a host-judged loop.
    cudaStream_t side_ = nullptr; ///< Records the loop body.
    GraphRing loop_;
    std::uint64_t loop_key_ = 0;
};

} // namespace ATV::cuda::minimizer::internal
