#include "atomiverse/cpu/path/internal/pimd_modes.h"
#include "atomiverse/core/random.h"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <random>
#include <stdexcept>

#include "atomiverse/core/frame_schema.h"

namespace ATV::cpu::path::internal
{

PimdModes::PimdModes(const Frame& initial, int beads, double mass, double thermal_energy, double spring, double trap,
                     std::uint64_t seed)
    : beads_(beads), width_(3ULL * initial.nlocal())
{
    if (beads < 2 || !width_ || !(mass > 0) || !(thermal_energy > 0) || !(spring > 0) || !(trap >= 0) ||
        !std::isfinite(mass) || !std::isfinite(thermal_energy) || !std::isfinite(spring) || !std::isfinite(trap))
        throw std::invalid_argument("Pimd: invalid harmonic parameters");
    q_.resize(width_ * beads);
    v_.resize(q_.size());
    frequency_.resize(beads);
    std::mt19937_64 rng(seed);
    random::Normal normal;
    const double root = std::sqrt(static_cast<double>(beads));
    const double sigma_v = std::sqrt(thermal_energy / mass);
    const auto n = initial.nlocal();
    for (int j = 0; j < beads; ++j)
    {
        const double link = PimdModes::link(j, beads);
        const double a = trap + spring * link * link;
        frequency_[j] = std::sqrt(a / mass);
        if (!std::isfinite(frequency_[j]))
            throw std::invalid_argument("Pimd: nonfinite frequency");
        if (j == 0)
        {
            std::size_t i = 0;
            for (auto key : {kAtom_x, kAtom_y, kAtom_z})
            {
                for (int atom = 0; atom < n; ++atom)
                    q_[i++] = root * initial.span(key)[atom];
            }
            i = 0;
            for (auto key : {kAtom_vx, kAtom_vy, kAtom_vz})
            {
                for (int atom = 0; atom < n; ++atom)
                    v_[i++] = root * initial.span(key)[atom];
            }
            for (i = 0; i < width_; ++i)
            {
                if (!std::isfinite(q_[i]) || !std::isfinite(v_[i]))
                    throw std::invalid_argument("Pimd: supply finite coordinates and velocities");
            }
        }
        else
        {
            const double sigma_q = std::sqrt(thermal_energy / a);
            for (std::size_t i = j * width_; i < (j + 1) * width_; ++i)
            {
                q_[i] = sigma_q * normal(rng);
                v_[i] = sigma_v * normal(rng);
            }
        }
    }
}

double PimdModes::link(int mode, int beads)
{
    // Rows j and P-j form a cosine/sine pair. P/2 occurs only once.
    return 2 * std::sin(std::numbers::pi * std::min(mode, beads - mode) / beads);
}

void PimdModes::advance(double time)
{
    if (!std::isfinite(time) || !std::isfinite(time * frequency_[beads_ / 2]))
        throw std::invalid_argument("Pimd: invalid elapsed time");
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (q_.size() >= 16384)
#endif
    for (int j = 0; j < beads_; ++j)
    {
        const double w = frequency_[j];
        const double phase = w * time;
        const double c = std::cos(phase);
        const double sine = std::sin(phase);
        const double drift = std::abs(phase) < 1e-5 ? time * (1 - phase * phase / 6) : sine / w;
        const double kick = -w * sine;
        for (std::size_t i = j * width_; i < (j + 1) * width_; ++i)
        {
            const double old = q_[i];
            q_[i] = c * old + drift * v_[i];
            v_[i] = kick * old + c * v_[i];
        }
    }
}

// Only the constant column is needed during propagation. Evaluate other
// entries on demand for the bead-space impulse checks.
double PimdModes::basis(int bead, int mode) const { return basis(bead, mode, beads_); }

double PimdModes::basis(int bead, int mode, int beads_)
{
    const int k = std::min(mode, beads_ - mode);
    if (k == 0)
        return 1 / std::sqrt(static_cast<double>(beads_));
    if (k == beads_ - k)
        return (bead % 2 ? -1 : 1) / std::sqrt(static_cast<double>(beads_));
    const double angle = 2 * std::numbers::pi * k * bead / beads_;
    return std::sqrt(2.0 / beads_) * (mode == k ? std::cos(angle) : std::sin(angle));
}

} // namespace ATV::cpu::path::internal
