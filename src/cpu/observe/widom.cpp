/// @file src/cpu/observe/widom.cpp
/// @brief Widom test-particle insertion μ_ex estimator.

#include "atomiverse/cpu/observe/widom.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/observe/internal/widom_grid.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/frame/box.h"
#include "atomiverse/cpu/frame/frame.h"

namespace ATV {
namespace cpu {

namespace {
/// @brief Cut-and-shifted LJ pair energy in the run units.
double lj_pair(double r2, double eps, double sig6, double v_shift,
               double rc_sq) {
    if (r2 == 0.0)
        return std::numeric_limits<double>::infinity();
    if (r2 >= rc_sq)
        return 0.0;
    const double r2inv = 1.0 / r2;
    const double r6inv = r2inv * r2inv * r2inv * sig6;
    return 4.0 * eps * (r6inv * r6inv - r6inv) - v_shift;
}
} // namespace

Widom::Widom(double temperature_K, double epsilon_ev, double sigma_a,
             double cutoff_a, int n_trials_in, std::uint64_t seed_in)
    : temperature(temperature_K), n_trials(n_trials_in), seed(seed_in),
      potential(WidomPotential::lj_cut), epsilon(epsilon_ev), sigma(sigma_a),
      cutoff(cutoff_a) {
    validate_params_();
    reset();
}

Widom::Widom(double temperature_K, double diameter_a, int n_trials_in,
             std::uint64_t seed_in, WidomPotential tag)
    : temperature(temperature_K), n_trials(n_trials_in), seed(seed_in),
      potential(tag), epsilon(0.0), sigma(diameter_a), cutoff(diameter_a) {
    if (tag != WidomPotential::hard_sphere)
        throw std::invalid_argument(
            "Widom HS ctor: potential tag must be hard_sphere");
    validate_params_();
    reset();
}

void Widom::validate_params_() const {
    if (!(temperature > 0.0))
        throw std::invalid_argument("Widom: temperature must be > 0");
    if (n_trials <= 0)
        throw std::invalid_argument("Widom: n_trials must be > 0");
    if (!(sigma > 0.0))
        throw std::invalid_argument("Widom: sigma must be > 0");
    if (potential == WidomPotential::lj_cut) {
        if (!(epsilon > 0.0))
            throw std::invalid_argument(
                "Widom: epsilon must be > 0 for lj_cut");
        if (!(cutoff > 0.0))
            throw std::invalid_argument("Widom: cutoff must be > 0 for lj_cut");
    }
}

void Widom::reset() {
    rng_.seed(seed);
    n_insertions_ = 0;
    min_du_ = 0.0;
    scaled_sum_ = 0.0;
    if (potential == WidomPotential::lj_cut) {
        const double sig6 = sigma * sigma * sigma * sigma * sigma * sigma;
        const double rc_sq = cutoff * cutoff;
        const double r2inv = 1.0 / rc_sq;
        const double r6inv = r2inv * r2inv * r2inv * sig6;
        v_shift_ = 4.0 * epsilon * (r6inv * r6inv - r6inv);
    } else {
        v_shift_ = 0.0;
    }
}

void Widom::build(const BuildContext& ctx) {
    boltz_ = ctx.runtime.units.boltzmann_constant();
    validate_params_();
    reset();
}

void Widom::launch(const LaunchContext& ctx) {
    accumulate_frame_(ctx.frame, false);
}

void Widom::validate_snapshot_(const Frame& frame) const {
    validate_params_();
    if (!frame.box.is_orthorhombic())
        throw std::invalid_argument("Widom requires an orthorhombic box");

    // Check the fractional coordinates used for binning before drawing sites.
    int axis = 0;
    for (const auto& key : {kAtom_x, kAtom_y, kAtom_z}) {
        const double length = frame.box.length(axis++);
        if (!(length > 0) || !std::isfinite(length)
            || !std::isfinite(1 / length))
            throw std::invalid_argument(
                "Widom: box edges must be finite and > 0");
        if (!frame.nlocal())
            continue;
        const double inverse = 1 / length;
        const auto column = frame.span(key);
        for (int i = 0; i < frame.nlocal(); ++i)
            if (!std::isfinite(column[i] * inverse))
                throw std::invalid_argument(
                    "Widom: coordinates must be finite");
    }
}

void Widom::sample(const Frame& frame) {
    validate_snapshot_(frame);
    accumulate_frame_(frame, true);
}

void Widom::accumulate_frame_(const Frame& frame, bool snapshot) {
    const double Lx = frame.box.length(0);
    const double Ly = frame.box.length(1);
    const double Lz = frame.box.length(2);
    if (!(Lx > 0.0 && Ly > 0.0 && Lz > 0.0))
        throw std::invalid_argument("Widom: box edges must be > 0");

    const double kT = boltz_ * temperature;
    std::uniform_real_distribution<double> U01(0.0, 1.0);

    const int n = frame.nlocal();
    const auto x = frame.span(kAtom_x);
    const auto y = frame.span(kAtom_y);
    const auto z = frame.span(kAtom_z);
    const bool hard = potential == WidomPotential::hard_sphere;
    const double reach = hard ? sigma : cutoff;
    const double rc_sq = reach * reach;
    const double sig6 = sigma * sigma * sigma * sigma * sigma * sigma;

    // The driver launch must stay allocation-free. A direct scan also wins
    // when the stencil covers the entire box or there is only one trial.
    const observe::internal::WidomGrid grid(snapshot ? n : 0, reach, Lx, Ly,
                                            Lz);
    const auto& [gx, gy, gz] = grid;
    const int nx = std::min(3, gx.cells), ny = std::min(3, gy.cells),
              nz = std::min(3, gz.cells);
    const int cells = gx.cells * gy.cells * gz.cells;
    std::vector<int> head, next;
    if (n_trials > 1 && cells > nx * ny * nz) {
        head.assign(cells, -1);
        next.resize(n);
        for (int i = n - 1; i >= 0; --i) {
            const int cell =
                grid.index(gx.bin(x[i]), gy.bin(y[i]), gz.bin(z[i]));
            next[i] = head[cell];
            head[cell] = i;
        }
    }

    auto delta_u = [&](double tx, double ty, double tz) {
        double du = 0;
        auto visit = [&](int i) {
            double dx = tx - x[i], dy = ty - y[i], dz = tz - z[i];
            frame.box.min_image(dx, dy, dz);
            const double r2 = dx * dx + dy * dy + dz * dz;
            if (hard)
                return r2 < rc_sq;
            du += lj_pair(r2, epsilon, sig6, v_shift_, rc_sq);
            return false;
        };
        constexpr double excluded = std::numeric_limits<double>::infinity();
        if (head.empty()) {
            for (int i = 0; i < n; ++i)
                if (visit(i))
                    return excluded;
            return du;
        }
        const int bx = gx.bin(tx), by = gy.bin(ty), bz = gz.bin(tz);
        for (int k = 0; k < nz; ++k)
            for (int j = 0; j < ny; ++j)
                for (int l = 0; l < nx; ++l) {
                    const int cell =
                        grid.index(gx.neighbor(bx, l), gy.neighbor(by, j),
                                   gz.neighbor(bz, k));
                    for (int i = head[cell]; i >= 0; i = next[i])
                        if (visit(i))
                            return excluded;
                }
        return du;
    };

    for (int t = 0; t < n_trials; ++t) {
        const double tx = U01(rng_) * Lx;
        const double ty = U01(rng_) * Ly;
        const double tz = U01(rng_) * Lz;
        const double du = delta_u(tx, ty, tz);
        ++n_insertions_;
        if (!std::isfinite(du))
            continue;

        // Scale by the largest weight across all frames. Every exponent
        // stays nonpositive, and the lowest-energy trial contributes one.
        if (scaled_sum_ == 0.0)
            min_du_ = du;
        if (du < min_du_) {
            scaled_sum_ = scaled_sum_ * std::exp((du - min_du_) / kT) + 1.0;
            min_du_ = du;
        } else if (du == min_du_) {
            scaled_sum_ += 1.0;
        } else {
            scaled_sum_ += std::exp((min_du_ - du) / kT);
        }
    }
}

double Widom::boltzmann_avg() const {
    if (scaled_sum_ == 0.0)
        return 0.0;
    const double mean = scaled_sum_ / static_cast<double>(n_insertions_);
    if (min_du_ == 0.0)
        return mean;
    return std::exp(std::log(mean) - min_du_ / (boltz_ * temperature));
}

double Widom::mu_ex() const {
    if (scaled_sum_ == 0.0)
        return std::numeric_limits<double>::quiet_NaN();
    const double mean = scaled_sum_ / static_cast<double>(n_insertions_);
    return min_du_ - boltz_ * temperature * std::log(mean);
}

} // namespace cpu
} // namespace ATV
