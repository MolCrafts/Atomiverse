/// @file tests/cuda/record/step_convention_helpers.h
/// @brief Fixture and oracles shared by the LAMMPS step-convention tests of
///        the CUDA AsyncRecorders (test_recorder.cu for `cuda::XyzRecorder`,
///        test_thermo.cu for `cuda::Thermo`, test_pressure_series.cu for
///        `cuda::md::PressureSeries`).
///
/// LAMMPS increments `update->ntimestep` at the top of every step
/// (src/verlet.cpp Verlet::run). `Output::setup` (src/output.cpp) writes
/// dumps — and always thermo — for the current timestep at the start of
/// every run; `Output::write` writes at the end of a step whose timestep is
/// a multiple of the cadence (thermo also on the run's last step); a dump
/// never writes a timestep twice (`last_dump`). So a record labelled `s` is
/// the state after `s` steps. The oracle is never the recorder: each record
/// is compared with an independent run of exactly `s` steps (CUDA for
/// positions and energies; CPU for the virial, which an unobserved CUDA run
/// does not evaluate). Sub-second, tmp files only.
#pragma once

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"
#include "atomiverse/cuda/dynamics/md.cuh"
#include "atomiverse/cuda/dynamics/velocity_verlet.cuh"
#include "atomiverse/cuda/frame/types.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/potentials/pair_lj_cut.cuh"
#include "cuda/precision_helpers.h"

namespace atv_test::record
{

using namespace ATV;

inline constexpr int kN = 10;
inline constexpr double kEps = 0.0104; // [eV]
inline constexpr double kSigma = 3.4;  // [Å]
inline constexpr double kCutoff = 6.0; // [Å]
inline constexpr double kSkin = 0.3;   // [Å]
inline constexpr double kDt = 1.0;     // [fs]
inline constexpr double kBox = 30.0;   // [Å]

/// @brief Ten argon atoms 3.5 Å apart (repulsive: energies and the virial
///        move every step) with a deterministic velocity field; no RNG.
inline cpu::Frame make_frame()
{
    cpu::Frame frame(kN);
    for (int i = 0; i < kN; ++i)
    {
        frame.span(kAtom_x)[i] = 8.0 + 3.5 * static_cast<double>(i % 5);
        const int row = i / 5;
        frame.span(kAtom_y)[i] = 10.0 + 3.5 * static_cast<double>(row);
        frame.span(kAtom_z)[i] = 15.0;
        frame.span(kAtom_vx)[i] = 0.002 * static_cast<double>(i % 3 - 1);
        frame.span(kAtom_vy)[i] = 0.001 * static_cast<double>(i % 2);
        frame.span(kAtom_vz)[i] = 0.0005 * static_cast<double>(i % 4 - 2);
        frame.span(kAtom_mass)[i] = 39.948;
        frame.span(kAtom_type)[i] = 18;
        frame.span(kAtom_atomic_number)[i] = 18;
        frame.span(kAtom_tag)[i] = static_cast<TagInt>(i) + 1;
    }
    frame.box = cpu::Box::cubic(kBox);
    return frame;
}

inline void mount_cuda_lj(cuda::md::MD& sim)
{
    sim.on(md::Phase::force).add(cuda::NeighborList{kCutoff, kSkin}, -10).add(cuda::PairLJCut{kEps, kSigma, kCutoff});
    sim.set_integrator(cuda::md::VelocityVerlet{kDt});
}

/// @brief CUDA oracle: the fixture after exactly `steps` steps of a fresh
///        driver with no recorder.
inline cpu::Frame cuda_state_after(int steps)
{
    cpu::Frame frame = make_frame();
    cuda::md::MD sim;
    mount_cuda_lj(sim);
    sim.build();
    sim.run(frame, steps);
    return frame;
}

/// @brief CPU oracle (evaluates the pair virial every step).
inline cpu::Frame cpu_state_after(cpu::Frame frame, int steps)
{
    cpu::md::MD sim;
    sim.on(md::Phase::force).add(cpu::md::NeighborList<>{kCutoff, kSkin}, -10);
    sim.on(md::Phase::force).add(cpu::PairLJCut{kEps, kSigma, kCutoff}, 0);
    sim.set_integrator(cpu::md::VelocityVerlet{kDt});
    sim.build();
    sim.run(frame, steps);
    return frame;
}

inline std::string fresh_tmp(const char* name)
{
    const auto p = std::filesystem::temp_directory_path() / name;
    std::error_code ec;
    std::filesystem::remove(p, ec);
    return p.string();
}

inline void remove_file(const std::string& path)
{
    std::error_code ec;
    std::filesystem::remove(path, ec);
}

/// @brief Data rows of a whitespace table, `#` lines skipped.
inline std::vector<std::vector<double>> read_rows(const std::string& path)
{
    std::ifstream in(path);
    if (!in)
        throw std::runtime_error("cannot open " + path);
    std::vector<std::vector<double>> rows;
    std::string line;
    while (std::getline(in, line))
    {
        if (line.empty() || line[0] == '#')
            continue;
        std::istringstream ss(line);
        std::vector<double> row;
        double v = 0;
        while (ss >> v)
            row.push_back(v);
        if (!row.empty())
            rows.push_back(std::move(row));
    }
    return rows;
}

/// @brief Positions of every XYZ frame (count line, comment, `Z x y z`).
inline std::vector<std::vector<std::array<double, 3>>> read_xyz(const std::string& path)
{
    std::ifstream in(path);
    if (!in)
        throw std::runtime_error("cannot open " + path);
    std::vector<std::vector<std::array<double, 3>>> frames;
    std::string line;
    while (std::getline(in, line))
    {
        if (line.empty())
            continue;
        const int n = std::stoi(line);
        std::getline(in, line); // comment
        std::vector<std::array<double, 3>> pos;
        for (int i = 0; i < n; ++i)
        {
            if (!std::getline(in, line))
                throw std::runtime_error("truncated XYZ frame");
            std::istringstream ss(line);
            std::string symbol;
            std::array<double, 3> r{};
            if (!(ss >> symbol >> r[0] >> r[1] >> r[2]))
                throw std::runtime_error("bad XYZ atom line: " + line);
            pos.push_back(r);
        }
        frames.push_back(std::move(pos));
    }
    return frames;
}

/// @brief Every written atom sits on a distinct oracle atom.
inline void expect_positions_are(const std::vector<std::array<double, 3>>& pos, const cpu::Frame& ref)
{
    // XYZ distance sums three coordinate errors within the 30 Å box.
    const double tol = atv_test::tolerance<cuda::pos_t>(1e-9, 3 * kBox);
    ASSERT_EQ(pos.size(), static_cast<std::size_t>(kN));
    std::vector<bool> used(kN, false);
    for (int i = 0; i < kN; ++i)
    {
        const auto& p = pos[static_cast<std::size_t>(i)];
        int best = -1;
        double best_d = 1e300;
        for (int j = 0; j < kN; ++j)
        {
            const double d = std::abs(p[0] - ref.span(kAtom_x)[j]) + std::abs(p[1] - ref.span(kAtom_y)[j]) +
                             std::abs(p[2] - ref.span(kAtom_z)[j]);
            if (d < best_d)
            {
                best_d = d;
                best = j;
            }
        }
        ASSERT_GE(best, 0);
        EXPECT_FALSE(used[static_cast<std::size_t>(best)]) << "atom " << i;
        used[static_cast<std::size_t>(best)] = true;
        EXPECT_LT(best_d, tol) << "atom " << i << " is not the oracle state";
    }
}

/// @brief Precondition of every oracle comparison: the oracle separates
///        consecutive steps far beyond every tolerance the tests use.
inline void expect_oracle_separates_consecutive_steps()
{
    const cpu::Frame a = cuda_state_after(2);
    const cpu::Frame b = cuda_state_after(3);
    double dx = 0.0;
    for (int i = 0; i < kN; ++i)
        dx = std::max(dx, std::abs(a.span(kAtom_x)[i] - b.span(kAtom_x)[i]));
    EXPECT_GT(dx, 1e-4);
    const double ka = a.meta.get(kKinetic);
    const double kb = b.meta.get(kKinetic);
    EXPECT_GT(std::abs(ka - kb), 1e-5 * std::abs(ka));
}

} // namespace atv_test::record
