#pragma once

#include "../../core/bias/geometry.h"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/frame/box.cuh"
#include "atomiverse/cuda/frame/frame.cuh"
#include "atomiverse/cuda/minimize/internal/batch.cuh"
#include <algorithm>
#include <cfloat>
#include <memory>
#include <numeric>
#include <span>
#include <stdexcept>
#include <vector>

namespace ATV::cuda::minimizer::internal {

// Ordered local rows after tag resolution, in the same convention as transfer.cu.
struct WilsonRow {
    int count, atom[4];

    __device__ double residual(double delta) const {
        return count == 4 ? atan2(sin(delta), cos(delta)) : delta;
    }
};

struct Fragment {
    int first_atom, atoms, first_row, rows;
    size_t scratch;
};

// Setup only. Keep isolated atoms as zero-row fragments: their entire
// gradient is in the Cartesian complement.
struct WilsonLayout {
    std::vector<Fragment> fragments;
    std::vector<int> atoms, offsets, incidence;
    std::vector<WilsonRow> rows;
    size_t workspace = 0;

    // Setup only. The transfer layer has resolved noncontiguous tags and
    // restored the ordered legs around the owner. Never sort a torsion.
    static std::vector<WilsonRow> topology(const Frame& frame) {
        std::vector<WilsonRow> result;
        auto append = [&](int count,
                          std::initializer_list<const int*> columns) {
            if (!count)
                return;
            const auto first = result.size();
            result.resize(first + count);
            std::vector<int> indices(count);
            int leg = 0;
            for (const int* column : columns) {
                ATV_CUDA_CHECK(cudaMemcpy(indices.data(), column,
                                          count * sizeof(int),
                                          cudaMemcpyDeviceToHost));
                for (int i = 0; i < count; ++i) {
                    auto& row = result[first + i];
                    row.count = columns.size();
                    row.atom[leg] = indices[i];
                }
                ++leg;
            }
        };
        const auto& b = frame.bonds;
        const auto& a = frame.angles;
        const auto& d = frame.dihedrals;
        append(frame.n_bonds(), {b.atomi, b.atomj});
        append(frame.n_angles(), {a.atomi, a.atomj, a.atomk});
        append(frame.n_dihedrals(), {d.atomi, d.atomj, d.atomk, d.atoml});
        return result;
    }

    WilsonLayout(int n, std::span<const WilsonRow> ordered,
                 std::span<const int> fixed) {
        if (n < 0 || (!fixed.empty() && fixed.size() != size_t(n)))
            throw std::invalid_argument("Supply one fixed flag per atom");
        std::vector<int> parent(n), group(n, -1), local(n);
        std::iota(parent.begin(), parent.end(), 0);
        auto root = [&](int a) {
            while (a != parent[a]) {
                parent[a] = parent[parent[a]];
                a = parent[a];
            }
            return a;
        };
        for (auto& r : ordered) {
            if (r.count < 2 || r.count > 4)
                throw std::invalid_argument(
                    "Expected a bond, angle or proper torsion");
            for (int j = 0; j < r.count; ++j) {
                int a = r.atom[j];
                if (a < 0 || a >= n)
                    throw std::invalid_argument("Supply local bonded atoms");
                parent[root(a)] = root(r.atom[0]);
            }
        }
        for (int i = 0; i < n; ++i) {
            int& id = group[root(i)];
            if (id < 0) {
                id = fragments.size();
                fragments.push_back({});
            }
            local[i] = fragments[id].atoms++;
        }
        for (auto& r : ordered)
            ++fragments[group[root(r.atom[0])]].rows;
        int a = 0, m = 0;
        for (auto& f : fragments) {
            f.first_atom = a;
            f.first_row = m;
            a += f.atoms;
            m += f.rows;
            f.scratch = workspace;
            workspace += 5 * size_t(std::max(3 * f.atoms, f.rows));
        }
        atoms.resize(n);
        for (int i = 0; i < n; ++i)
            atoms[fragments[group[root(i)]].first_atom + local[i]] = i;
        offsets.resize(n + 1);
        rows.resize(m);
        std::vector<int> next(fragments.size());
        for (auto r : ordered) {
            int id = group[root(r.atom[0])];
            auto& f = fragments[id];
            for (int j = 0; j < r.count; ++j) {
                int i = r.atom[j];
                r.atom[j] = local[i];
                if (fixed.empty() || !fixed[i])
                    ++offsets[f.first_atom + local[i] + 1];
            }
            rows[f.first_row + next[id]++] = r;
        }
        std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
        incidence.resize(offsets.back());
        next = offsets;
        for (auto& f : fragments)
            for (int i = 0; i < f.rows; ++i) {
                auto& r = rows[f.first_row + i];
                for (int j = 0; j < r.count; ++j) {
                    int k = f.first_atom + r.atom[j];
                    if (offsets[k] != offsets[k + 1])
                        incidence[next[k]++] = 4 * i + j;
                }
            }
    }
};

// One cooperative block per fragment. Every operation, including every
// early exit, is collective. offsets are global, encoded legs fragment-local.
struct WilsonBlock {
    static constexpr int threads = 32;
    int n, m; // Cartesian and primitive dimensions
    const WilsonRow* rows;
    const int *offsets, *incidence;
    double *jacobian, *scratch;
    double scale = 0;
    long long iterations = 0;

    template <class Op>
    __device__ static double reduce(double v, Op op) {
        using Reduction = cub::BlockReduce<double, threads>;
        __shared__ typename Reduction::TempStorage storage;
        __shared__ double result;
        double value = Reduction(storage).Reduce(v, op);
        if (!threadIdx.x)
            result = value;
        __syncthreads();
        value = result;
        __syncthreads();
        return value;
    }

    __device__ static double norm(const double* x, int size) {
        double peak = 0;
        for (int i = threadIdx.x; i < size; i += threads)
            peak = isfinite(x[i]) ? fmax(peak, fabs(x[i])) : INFINITY;
        peak = reduce(peak, ::cuda::maximum<>{});
        if (peak == 0 || !isfinite(peak))
            return peak;
        double sum = 0;
        for (int i = threadIdx.x; i < size; i += threads) {
            double v = x[i] / peak;
            sum += v * v;
        }
        return peak
               * sqrt(reduce(sum, [](double a, double b) { return a + b; }));
    }

    template <int N>
    __device__ double evaluate(int i, const Box& box, const double* x,
                               double* q) {
        double r[N][3];
        const auto& row = rows[i];
        for (int j = 0; j < N; ++j)
            for (int d = 0; d < 3; ++d)
                r[j][d] = x[3 * row.atom[j] + d];
        auto image = [&](double& a, double& b, double& c) {
            box.min_image(a, b, c);
        };
        bias::internal::Geometry g{};
        if (!bias::internal::evaluate(r, image, true, g) || !isfinite(g.value)
            || (N == 3 && sin(g.value) < 1e-12))
            return INFINITY;
        q[i] = g.value;
        double sum = 0;
        for (int j = 0; j < N; ++j) {
            int a = row.atom[j];
            for (int d = 0; d < 3; ++d) {
                double v = offsets[a] == offsets[a + 1] ? 0 : g.gradient[j][d];
                jacobian[12 * i + 3 * j + d] = v;
                sum += v * v;
            }
        }
        return isfinite(sum) ? sqrt(sum) : INFINITY;
    }

    __device__ bool update(const Box& box, const double* x, double* q) {
        double peak = 0;
        for (int i = threadIdx.x; i < m; i += threads) {
            int count = rows[i].count;
            double length = count == 2   ? evaluate<2>(i, box, x, q)
                            : count == 3 ? evaluate<3>(i, box, x, q)
                                         : evaluate<4>(i, box, x, q);
            peak = fmax(peak, length);
        }
        scale = reduce(peak, ::cuda::maximum<>{});
        return isfinite(scale);
    }

    // y = A x - coefficient * previous. Each output has a single writer.
    __device__ void apply(bool transpose, const double* x, double* y,
                          const double* previous = nullptr,
                          double coefficient = 0) const {
        for (int i = threadIdx.x; i < (transpose ? n : m); i += threads) {
            double sum = 0;
            if (transpose) {
                for (int k = offsets[i / 3]; k < offsets[i / 3 + 1]; ++k) {
                    int leg = incidence[k];
                    sum += jacobian[3 * leg + i % 3] * x[leg / 4];
                }
            } else {
                for (int j = 0; j < rows[i].count; ++j)
                    sum += bias::internal::dot(jacobian + 12 * i + 3 * j,
                                               x + 3 * rows[i].atom[j]);
            }
            y[i] = previous ? sum - coefficient * previous[i] : sum;
        }
        __syncthreads();
    }

    // Paige and Saunders LSQR, zero start and explicit normal residual as
    // in the CPU WilsonMatrix. A small pivot alone is not convergence.
    __device__ bool solve(bool transpose, const double* b, double* x) {
        int p = transpose ? n : m, l = transpose ? m : n, stride = max(n, m);
        double *u = scratch, *v = u + stride, *w = v + stride, *r = w + stride,
               *normal = r + stride;
        for (int i = threadIdx.x; i < l; i += threads)
            x[i] = 0;
        double beta = norm(b, p);
        if (!isfinite(beta))
            return false;
        if (beta == 0 || scale == 0)
            return true;
        double cutoff = 1e-12 * scale, tolerance = cutoff * beta;
        for (int i = threadIdx.x; i < p; i += threads)
            u[i] = b[i] / beta;
        __syncthreads();
        apply(!transpose, u, v);
        double alpha = norm(v, l);
        if (alpha <= cutoff)
            return true;
        for (int i = threadIdx.x; i < l; i += threads)
            w[i] = v[i] /= alpha;
        __syncthreads();
        double phi = beta, rho = alpha;
        for (int k = 0; k < 256; ++k) {
            ++iterations;
            auto advance = [&](bool t, const double* from, double* to, int size,
                               double a) {
                apply(t, from, to, to, a);
                double length = norm(to, size);
                if (length > 0)
                    for (int i = threadIdx.x; i < size; i += threads)
                        to[i] /= length;
                __syncthreads();
                return length;
            };
            beta = advance(transpose, v, u, p, alpha);
            alpha = advance(!transpose, u, v, l, beta);
            double h = hypot(rho, beta);
            if (!(h > cutoff) || !isfinite(h))
                return false;
            double c = rho / h, s = beta / h;
            rho = -c * alpha;
            for (int i = threadIdx.x; i < l; i += threads) {
                x[i] += c * phi / h * w[i];
                w[i] = v[i] - s * alpha / h * w[i];
            }
            phi *= s;
            __syncthreads();
            apply(transpose, x, r, b, 1);
            apply(!transpose, r, normal);
            if (norm(normal, l) <= tolerance)
                return true;
        }
        return false;
    }
};

// The five Cartesian and four primitive vectors outlive an individual
// solve. Keep origin, dx, q0 and dq intact across every backtracking trial.
struct WilsonStep {
    WilsonBlock matrix;
    double *origin, *g, *dx, *x, *correction;
    double *q0, *dq, *q, *rhs;

    __device__ bool direction(const Box& box, double& peak) {
        auto& b = matrix;
        if (!b.update(box, origin, q0) || !b.solve(true, g, rhs)
            || !b.solve(false, rhs, dx))
            return false;
        b.apply(false, dx, dq);
        b.apply(true, rhs, correction);
        double largest = 0;
        for (int i = threadIdx.x; i < b.n; i += WilsonBlock::threads)
            dx[i] += g[i] - correction[i];
        __syncthreads();
        for (int i = 3 * threadIdx.x; i < b.n; i += 3 * WilsonBlock::threads) {
            largest = fmax(largest, norm3d(g[i], g[i + 1], g[i + 2]));
            largest = fmax(largest, norm3d(dx[i], dx[i + 1], dx[i + 2]));
        }
        for (int i = threadIdx.x; i < b.m; i += WilsonBlock::threads)
            largest = fmax(largest, fabs(dq[i]));
        peak = WilsonBlock::reduce(largest, ::cuda::maximum<>{});
        return isfinite(peak);
    }

    __device__ bool transform(const Box& box, double step, double cap) {
        auto& b = matrix;
        for (int i = threadIdx.x; i < b.n; i += WilsonBlock::threads)
            x[i] = origin[i] - step * dx[i];
        __syncthreads();
        double previous = INFINITY;
        for (int k = 0; k < 24; ++k) {
            if (!b.update(box, x, q))
                return false;
            for (int i = threadIdx.x; i < b.m; i += WilsonBlock::threads)
                rhs[i] = b.rows[i].residual(q0[i] - step * dq[i] - q[i]);
            double error = b.norm(rhs, b.m);
            if (error > 1e-12) {
                if (!b.solve(false, rhs, correction))
                    return false;
                double length = b.norm(correction, b.n);
                if (!isfinite(length))
                    return false;
                if (length > 1e-12) {
                    if (error > previous)
                        return false;
                    previous = error;
                    double factor = fmin(1., cap / length);
                    for (int i = threadIdx.x; i < b.n;
                         i += WilsonBlock::threads)
                        x[i] += factor * correction[i];
                    __syncthreads();
                    continue;
                }
            }
            bool valid = true;
            for (int i = 3 * threadIdx.x; i < b.n;
                 i += 3 * WilsonBlock::threads)
                valid &= norm3d(x[i] - origin[i], x[i + 1] - origin[i + 1],
                                x[i + 2] - origin[i + 2])
                         <= cap;
            return __syncthreads_and(valid);
        }
        return false;
    }
};

// Local backtracking state for the whole system. The caller supplies
// reductions across all fragments. No fragment accepts a step on its own.
struct WilsonSearch {
    double energy, step;
    int attempt = 0;
    bool accepted = false;

    __device__ bool active() const {
        return !accepted && attempt < 24 && step > 0;
    }

    __device__ void retry() {
        if (active()) {
            ++attempt;
            step *= 0.5;
        }
    }

    // Check the actual Cartesian motion before requesting physical forces.
    __device__ bool needs_force(bool transformed, double slope,
                                double displacement) {
        if (!active())
            return false;
        if (transformed && slope == 0 && displacement == 0) {
            step = 0;
            return false;
        }
        if (transformed && isfinite(slope) && slope < 0)
            return true;
        retry();
        return false;
    }

    __device__ void judge(double trial, double slope, double endpoint) {
        if (!active())
            return;
        double noise = 8 * DBL_EPSILON * fmax(1., fabs(energy));
        double change = trial - energy;
        if (isfinite(trial)
            && (change <= 1e-4 * slope
                || (-slope <= noise && fabs(change) <= noise && endpoint <= 0)))
            accepted = true;
        else
            retry();
    }
};

// All arrays are allocated at setup. Coordinates here are in fragment
// order (layout.atoms maps them to Frame rows), with three values per site.
struct WilsonStorage {
    const WilsonRow* rows;
    const int *offsets, *incidence;
    double *jacobian, *scratch, *cartesian, *primitive;

    __device__ WilsonStep view(Fragment f) const {
        int n = 3 * f.atoms, m = f.rows;
        double* c = cartesian + 15 * f.first_atom;
        double* p = primitive + 4 * f.first_row;
        return {{n, m, rows + f.first_row, offsets + f.first_atom, incidence,
                 jacobian + 12 * f.first_row, scratch + f.scratch},
                c,
                c + n,
                c + 2 * n,
                c + 3 * n,
                c + 4 * n,
                p,
                p + m,
                p + 2 * m,
                p + 3 * m};
    }
};

// Device state shared by all fragments. Only evaluate authorizes a force
// phase. The driver consumes failure and iteration counts at its own gates.
struct TrialState {
    WilsonSearch search{};
    SystemScalars origin{};
    double slope = 0;
    long long iterations = 0;
    bool evaluate = false, invalid = false;
};

struct WilsonTrials {
    WilsonTrials(const Frame&, const int* fixed, cudaStream_t);
    ~WilsonTrials();
    void direction(Box, double inverse, double cap, cudaStream_t,
                   State* batch = nullptr);
    const mixed_t* previous() const;
    void propose(Box, double cap, cudaStream_t);
    void judge(cudaStream_t);
    void restore(cudaStream_t);
    TrialState* device() const;

  private:
    struct Storage;
    std::unique_ptr<Storage> storage;
};

} // namespace ATV::cuda::minimizer::internal
