#include "atomiverse/cpu/finite_element/linear_solver.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace ATV::cpu::fem
{
namespace
{

// Graph version of nested dissection (George, 1973). Each unvisited vertex of
// the induced subgraph has its position in [tail, end). Moving a neighbor to
// the queue updates both permutations, so no search needs to clear n marks.
class Dissection
{
  public:
    explicit Dissection(const SparseMatrix& matrix)
        : matrix_(matrix), order_(matrix.size()), position_(matrix.size()), level_(matrix.size())
    {
        std::iota(order_.begin(), order_.end(), 0);
        std::iota(position_.begin(), position_.end(), 0);
        split(0, matrix.size());
    }

    [[nodiscard]] int row(int i) const { return order_[i]; }
    [[nodiscard]] int index(int row) const { return position_[row]; }

  private:
    const SparseMatrix& matrix_;
    std::vector<int> order_, position_, level_;

    void exchange(int a, int b)
    {
        std::swap(order_[a], order_[b]);
        std::swap(position_[order_[a]], position_[order_[b]]);
    }

    int sweep(int begin, int end)
    {
        level_[begin] = 0;
        int tail = begin + 1;
        for (int head = begin; head < tail; ++head)
        {
            matrix_.for_row(order_[head], [&](int neighbor, double value) {
                const int slot = position_[neighbor];
                if (value != 0 && slot >= tail && slot < end)
                {
                    exchange(tail, slot);
                    level_[tail++] = level_[head] + 1;
                }
            });
        }
        return tail;
    }

    void split(int begin, int end)
    {
        for (int first = begin; first < end;)
        {
            const int last = sweep(first, end);
            // Start again from the far end of this connected component.
            exchange(first, last - 1);
            sweep(first, last);
            // No edge skips a level. Removing the median level leaves at
            // most half the vertices on either side, bounding recursion.
            const int mid = first + (last - first) / 2;
            int left = mid;
            int right = mid + 1;
            while (left > first && level_[left - 1] == level_[mid])
                --left;
            while (right < last && level_[right] == level_[mid])
                ++right;
            if (left > first && right < last)
            {
                split(first, left);
                split(right, last);
                std::rotate(order_.begin() + left, order_.begin() + right, order_.begin() + last);
                for (int i = left; i < last; ++i)
                    position_[order_[i]] = i;
            }
            first = last;
        }
    }
};

// Elimination-tree reach (Davis, Algorithm 849, 2005). The first row
// touching a column becomes its parent. Count each reached column once
// per row so the strict lower factor can be allocated in one pass.
std::vector<std::size_t> column_offsets(const SparseMatrix& matrix, const Dissection& permutation,
                                        std::vector<int>& parent)
{
    const int n = matrix.size();
    std::vector<int> mark(n, -1);
    std::vector<std::size_t> offsets(parent.size() + 1);
    for (int i = 0; i < n; ++i)
    {
        mark[i] = i;
        matrix.for_row(permutation.row(i), [&](int column, double value) {
            int j = permutation.index(column);
            if (j >= i || value == 0)
                return;
            while (mark[j] != i)
            {
                mark[j] = i;
                if (parent[j] < 0)
                    parent[j] = i;
                ++offsets[j + 1];
                j = parent[j];
            }
        });
    }
    for (int j = 0; j < n; ++j)
    {
        if (offsets[j + 1] > std::numeric_limits<std::size_t>::max() - offsets[j])
            throw std::length_error("SparseCholesky: factor is too large");
        offsets[j + 1] += offsets[j];
    }
    return offsets;
}

} // namespace

linalg::RealVector SparseCholesky::solve(const SparseMatrix& matrix, const linalg::RealVector& load) const
{
    const int n = matrix.size();
    if (load.size() != static_cast<std::size_t>(n))
        throw std::invalid_argument("SparseCholesky: need one load per equation");
    if (n == 0)
        return load;
    for (int i = 0; i < n; ++i)
    {
        if (!std::isfinite(load(i)))
            throw std::invalid_argument("SparseCholesky: nonfinite load");
        matrix.for_row(i, [n](int column, double value) {
            if (column < 0 || column >= n || !std::isfinite(value))
                throw std::invalid_argument("SparseCholesky: invalid matrix entry");
        });
    }

    const Dissection permutation(matrix);
    std::vector<int> parent(n, -1);
    const auto offsets = column_offsets(matrix, permutation, parent);
    auto next = offsets;
    std::vector<int> row(offsets.back());
    std::vector<int> mark(n, -1);
    std::vector<int> reach(n);
    std::vector<double> lower(offsets.back());
    std::vector<double> diagonal(n);
    std::vector<double> work(n);
    for (int i = 0; i < n; ++i)
    {
        // Stack the new part of each path ahead of any shared ancestor.
        int top = n;
        mark[i] = i;
        matrix.for_row(permutation.row(i), [&](int column, double value) {
            int j = permutation.index(column);
            if (j > i || value == 0)
                return;
            work[j] = value;
            const int end = top;
            while (mark[j] != i)
            {
                mark[j] = i;
                reach[--top] = j;
                j = parent[j];
            }
            std::reverse(reach.begin() + top, reach.begin() + end);
        });

        double pivot = work[i];
        const double original = pivot;
        work[i] = 0;
        for (int p = top; p < n; ++p)
        {
            const int j = reach[p];
            // t = L(i,j) D(j). Only previously appended rows k < i
            // contribute to the remaining entries of the Schur complement.
            const double t = work[j];
            work[j] = 0;
            for (std::size_t k = offsets[j]; k < next[j]; ++k)
                work[row[k]] -= t * lower[k];
            const double entry = t / diagonal[j];
            pivot -= t * entry;
            row[next[j]] = i;
            lower[next[j]++] = entry;
        }
        // Allow for division, multiplication and subtraction per update.
        // The nonnegative updates sum to original - pivot. Scale before
        // adding to avoid overflow for large stiffnesses.
        const double roundoff = (3.0 * (n - top) + 1) * std::numeric_limits<double>::epsilon();
        if (!std::isfinite(pivot) || pivot <= 0 || !(pivot > roundoff * original + roundoff * (original - pivot)))
            throw std::runtime_error("SparseCholesky: stiffness is not positive definite or is numerically singular");
        diagonal[i] = pivot;
    }

    // Solve L y = P f, D z = y, Lᵀ v = z and scatter Pᵀ v.
    for (int i = 0; i < n; ++i)
        work[i] = load(permutation.row(i));
    for (int j = 0; j < n; ++j)
    {
        for (std::size_t k = offsets[j]; k < offsets[j + 1]; ++k)
            work[row[k]] -= lower[k] * work[j];
        work[j] /= diagonal[j];
    }
    linalg::RealVector solution = linalg::RealVector::from_shape({load.size()});
    for (int j = n - 1; j >= 0; --j)
    {
        for (std::size_t k = offsets[j]; k < offsets[j + 1]; ++k)
            work[j] -= lower[k] * work[row[k]];
        if (!std::isfinite(work[j]))
            throw std::runtime_error("SparseCholesky: nonfinite solution");
        solution(permutation.row(j)) = work[j];
    }
    return solution;
}

} // namespace ATV::cpu::fem
