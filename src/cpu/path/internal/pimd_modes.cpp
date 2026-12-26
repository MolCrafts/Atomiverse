#include "atomiverse/cpu/path/internal/pimd_modes.h"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <random>
#include <stdexcept>

#include "atomiverse/core/frame_schema.h"

namespace ATV::cpu::path::internal {

PimdModes::PimdModes(const Frame& initial, int beads, double mass,
                     double thermal_energy, double spring, double trap,
                     std::uint64_t seed)
    : beads_(beads), width_(3ULL * initial.nlocal()) {
    if (beads < 2 || !width_ || !(mass > 0) || !(thermal_energy > 0)
        || !(spring > 0) || !(trap >= 0) || !std::isfinite(mass)
        || !std::isfinite(thermal_energy) || !std::isfinite(spring)
        || !std::isfinite(trap))
        throw std::invalid_argument("Pimd: invalid harmonic parameters");
    q.resize(width_ * beads);
    v.resize(q.size());
    basis.resize(static_cast<std::size_t>(beads) * beads);
    frequency_.resize(beads);
    position_.resize(width_);
    velocity_.resize(width_);
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> normal;
    const double root = std::sqrt(double(beads));
    const double sigma_v = std::sqrt(thermal_energy / mass);
    const auto n = initial.nlocal();
    for (int j = 0; j < beads; ++j) {
        // Rows j and P-j form a cosine/sine pair. P/2 occurs only once.
        const int k = std::min(j, beads - j);
        const double angle = std::numbers::pi * k / beads;
        for (int s = 0; s < beads; ++s) {
            double value;
            if (!j)
                value = 1 / root;
            else if (2 * k == beads)
                value = (s % 2 ? -1 : 1) / root;
            else
                value = std::sqrt(2.0 / beads)
                        * (j == k ? std::cos(2 * angle * s)
                                  : std::sin(2 * angle * s));
            basis[static_cast<std::size_t>(s) * beads + j] = value;
        }
        const double link = 2 * std::sin(angle);
        const double a = trap + spring * link * link;
        frequency_[j] = std::sqrt(a / mass);
        if (!std::isfinite(frequency_[j]))
            throw std::invalid_argument("Pimd: nonfinite frequency");
        if (j == 0) {
            std::size_t i = 0;
            for (auto key : {kAtom_x, kAtom_y, kAtom_z})
                for (int a = 0; a < n; ++a)
                    q[i++] = root * initial.span(key)[a];
            i = 0;
            for (auto key : {kAtom_vx, kAtom_vy, kAtom_vz})
                for (int a = 0; a < n; ++a)
                    v[i++] = root * initial.span(key)[a];
            for (i = 0; i < width_; ++i)
                if (!std::isfinite(q[i]) || !std::isfinite(v[i]))
                    throw std::invalid_argument(
                        "Pimd: supply finite coordinates and velocities");
        } else {
            const double sigma_q = std::sqrt(thermal_energy / a);
            for (std::size_t i = j * width_; i < (j + 1) * width_; ++i) {
                q[i] = sigma_q * normal(rng);
                v[i] = sigma_v * normal(rng);
            }
        }
    }
}

void PimdModes::advance(double time, ReplicaSet& band) {
    if (band.size() != beads_ || !std::isfinite(time)
        || !std::isfinite(time * frequency_[beads_ / 2]))
        throw std::invalid_argument("Pimd: invalid band or elapsed time");
    for (int s = 0; s < beads_; ++s)
        if (3ULL * band.frame(s).nlocal() != width_)
            throw std::invalid_argument("Pimd: inconsistent replica size");
    for (int j = 0; j < beads_; ++j) {
        const double w = frequency_[j], phase = w * time;
        const double c = std::cos(phase), sine = std::sin(phase);
        const double drift =
            std::abs(phase) < 1e-5 ? time * (1 - phase * phase / 6) : sine / w;
        const double kick = -w * sine;
        for (std::size_t i = j * width_; i < (j + 1) * width_; ++i) {
            const double old = q[i];
            q[i] = c * old + drift * v[i];
            v[i] = kick * old + c * v[i];
        }
    }
    for (int s = 0; s < beads_; ++s) {
        std::fill(position_.begin(), position_.end(), 0.);
        std::fill(velocity_.begin(), velocity_.end(), 0.);
        for (int s = 0; s < beads_; ++s)
            if (3ULL * band.frame(s).nlocal() != width_)
                throw std::invalid_argument("Pimd: inconsistent replica size");
        for (int j = 0; j < beads_; ++j) {
            const double b = basis[static_cast<std::size_t>(s) * beads_ + j];
            for (std::size_t i = 0; i < width_; ++i) {
                position_[i] += b * q[j * width_ + i];
                velocity_[i] += b * v[j * width_ + i];
            }
        }
        auto& f = band.frame(s);
        std::size_t offset = 0;
        for (auto key : {kAtom_x, kAtom_y, kAtom_z}) {
            std::copy_n(position_.data() + offset, width_ / 3,
                        f.span(key).data());
            offset += width_ / 3;
        }
        offset = 0;
        for (auto key : {kAtom_vx, kAtom_vy, kAtom_vz}) {
            std::copy_n(velocity_.data() + offset, width_ / 3,
                        f.span(key).data());
            offset += width_ / 3;
        }
    }
}
} // namespace ATV::cpu::path::internal
