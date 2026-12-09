/// @file core/respa.h
/// @brief rRESPA schedule of an MD run (LAMMPS `run_style respa`): number of
///        levels, loop count per level, the level of each force kind and the
///        timestep of each level. Backend-neutral, physics-free.
///
/// Level defaults and ordering rules ported from LAMMPS src/respa.cpp
/// (Respa::Respa, Respa::init, Respa::reset_dt),
/// e8c4c278a8599165a0321ebfcb4e4046ef79ad79. Copyright (2003) Sandia
/// Corporation. GPL-2.0-only. LAMMPS's inner/middle/outer pair split and
/// hybrid sub-style levels have no counterpart here.
#pragma once

#include <array>
#include <stdexcept>
#include <string>
#include <vector>

namespace ATV {
namespace md {

/// @brief Force kinds a `run_style respa` keyword places on a level.
enum class RespaTerm : int { bond, angle, dihedral, improper, pair, kspace };

/// @brief `run_style respa N n1 ... n(N-1) [keyword level ...]`.
///
/// Levels are numbered from 1 (innermost) to N (outermost) at the
/// interface, as in the LAMMPS command; `level()` and `loop()` answer in
/// 0-based indices for the driver.
class Respa {
  public:
    /// @param loop `n1 ... n(N-1)`: level k+1 runs `loop[k]` times per step
    ///             of level k+2. N = `loop.size() + 1` levels.
    explicit Respa(std::vector<int> loop) : loop_(std::move(loop)) {
        if (loop_.empty())
            throw std::invalid_argument(
                "run_style respa needs at least two levels (one loop count)");
        for (int n : loop_)
            if (n < 1)
                throw std::invalid_argument(
                    "run_style respa loop counts must be at least 1");
        loop_.push_back(1);
        requested_.fill(-1);
    }

    /// @brief LAMMPS keyword `bond|angle|dihedral|improper|pair|kspace L`.
    /// @param level 1 (innermost) to N (outermost).
    Respa& set_level(RespaTerm term, int level) {
        if (level < 1 || level > levels())
            throw std::invalid_argument(
                "run_style respa level must lie between 1 and "
                + std::to_string(levels()));
        requested_[index(term)] = level - 1;
        return *this;
    }

    /// @return N, the number of levels.
    int levels() const { return static_cast<int>(loop_.size()); }
    /// @return Steps of `level` (0-based) per step of the next level out;
    ///         1 for the outermost level.
    int loop(int level) const { return loop_.at(level); }
    /// @return The 0-based level that computes `term`.
    int level(RespaTerm term) const { return resolved()[index(term)]; }

    /// @brief LAMMPS `Respa::init`: the levels must not decrease in the
    ///        order bond, angle, dihedral, improper, pair, kspace. Checked
    ///        once all keywords are given, so their order does not matter.
    void check() const {
        const auto r = resolved();
        for (int k = 1; k < 6; ++k)
            if (r[k] < r[k - 1])
                throw std::invalid_argument(
                    "run_style respa: levels must not decrease in the order "
                    "bond, angle, dihedral, improper, pair, kspace");
    }
    /// @return 0-based outermost level.
    int outermost() const { return levels() - 1; }

    /// @brief Timestep of one level (LAMMPS `Respa::reset_dt`,
    ///        `step_respa[level]`).
    /// @param level 0-based level.
    /// @param dt The run timestep, which is the outermost level's.
    double step(int level, double dt) const {
        for (int k = levels() - 2; k >= level; --k)
            dt /= loop_[k];
        return dt;
    }

  private:
    static int index(RespaTerm term) { return static_cast<int>(term); }

    // Respa::Respa defaults: angle follows bond, dihedral follows angle,
    // improper follows dihedral, pair goes outermost, kspace follows pair.
    std::array<int, 6> resolved() const {
        auto r = requested_;
        for (int k = 0; k < 6; ++k)
            if (r[k] < 0)
                r[k] = k == 0                        ? 0
                       : k == index(RespaTerm::pair) ? outermost()
                                                     : r[k - 1];
        return r;
    }

    std::vector<int> loop_;
    std::array<int, 6> requested_{};
};

} // namespace md
} // namespace ATV
