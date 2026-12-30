/// @file cpu/minimize/lbfgs_history.h
/// @brief LbfgsHistory — the curvature history and the two-loop recursion.
///
/// Stores the `m` most recent `(s, y)` curvature pairs and recovers a descent direction `-Hg` from
/// them (Nocedal's two-loop recursion). It works on any vector: the owned coordinates of one geometry,
/// or all images of a band.
///
/// Every inner product is global under domain decomposition: a rank holds only its own rows, so `s·q`
/// must be summed over the ranks before it is used, or the ranks take different directions. The
/// `Reducer` given at construction does this; it is the identity for a vector that is complete on
/// every rank.
#pragma once

#include <functional>
#include <vector>

namespace ATV::cpu::minimizer
{

/// @brief Curvature history + two-loop recursion over a plain vector of length `dim`.
class LbfgsHistory
{
  public:
    /// @brief Sums a scalar over all holders of a part of the vector.
    ///
    /// An `MPI_Allreduce` over the spatial communicator under domain decomposition, the identity in a
    /// serial run or for a vector that is complete on this rank. There is no default, because a wrong
    /// identity makes the search directions differ between ranks.
    using Reducer = std::function<double(double)>;

    /// @param memory Number of curvature pairs to retain (`m`).
    /// @param max_dim Capacity: the longest vector this history will ever see.
    /// @param sum Cross-rank scalar reduction. @see Reducer
    ///
    /// @note Under domain decomposition the working length is `owned_rows * 3`, which changes when
    ///   atoms
    /// migrate. Every method below therefore takes the current `dim`, while the buffers stay
    /// allocated at
    /// `max_dim`.
    LbfgsHistory(int memory, int max_dim, Reducer sum);

    /// @brief Grow the capacity, for a rank that received migrated atoms.
    void grow(int max_dim);

    /// @brief Discard the history and the previous point.
    ///
    /// Mandatory after atom migration: every stored `s` and `y` is indexed by local row,
    /// and migration reshuffles what row means. Curvature pairs from before the shuffle
    /// describe a different vector space. Keeping them does not throw — it quietly
    /// produces a garbage direction.
    void clear();

    /// @brief Fold the step just taken into the history.
    ///
    /// `s = x - x_prev`, `y = g - g_prev`, both against the state given to the last
    /// `save()`. A no-op on the first call (there is no previous state to difference).
    ///
    /// The pair is stored only if it passes the curvature condition `yᵀs > eps·‖s‖·‖y‖`, which keeps
    /// the implicit inverse Hessian positive definite. A strong-Wolfe line search guarantees it (N&W
    /// §3.1); Armijo does not.
    void push(const double* x, const double* g, int dim);

    /// @brief Two-loop recursion: `dir = -H g`.
    /// @param g Gradient at the current point (length `dim`).
    /// @param dir_out Descent direction, overwritten (length `dim`).
    /// @param dim Current working length.
    void direction(const double* g, double* dir_out, int dim);

    /// @brief Record the current point as the base for the next `push()`.
    void save(const double* x, const double* g, int dim);

    /// @brief The last saved point — the base point a line search steps out from.
    [[nodiscard]] const std::vector<double>& x_prev() const { return x_prev_; }
    [[nodiscard]] const std::vector<double>& g_prev() const { return g_prev_; }

    /// @brief How many curvature pairs are currently stored (`<= memory`).
    [[nodiscard]] int stored() const { return n_stored_; }

  private:
    int memory_;
    int max_dim_;
    Reducer sum_;

    std::vector<std::vector<double>> s_history_; ///< Position differences.
    std::vector<std::vector<double>> y_history_; ///< Gradient differences.
    std::vector<double> rho_history_;            ///< 1 / (yᵀs).
    std::vector<double> yy_history_;             ///< yᵀy (global), for the eq. 7.20 scaling.
    /// `push()` differences into these and swaps them into the ring only when
    /// the pair passes the curvature test, so a rejected pair never overwrites
    /// the oldest stored one.
    std::vector<double> s_spare_;
    std::vector<double> y_spare_;
    int n_stored_ = 0;
    int oldest_ = 0;

    std::vector<double> x_prev_;
    std::vector<double> g_prev_;
    bool has_prev_ = false;

    // Recursion workspaces — allocated once in the constructor. No allocation on the
    // hot path, same contract as a component's build()/launch() split.
    std::vector<double> q_ws_;
    std::vector<double> alpha_ws_;
};

} // namespace ATV::cpu::minimizer
