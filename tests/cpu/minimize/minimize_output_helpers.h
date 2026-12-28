/// @file tests/cpu/minimize/minimize_output_helpers.h
/// @brief Fixture and oracles for the LAMMPS `minimize` output step
///        convention, shared by test_minimize.cpp, test_trajectory_writer.cpp
///        and test_opt_log.cpp.
///
/// LAMMPS (src/min.cpp, src/min_cg.cpp, src/output.cpp, e8c4c278a8):
/// `Min::setup` ends with `Output::setup`, which dumps the initial state as
/// step 0 (and always prints thermo); each iteration starts with
/// `ntimestep = ++update->ntimestep`, so the output at the end of iteration
/// i is labelled with the completed-iteration count; thermo also prints the
/// budget's last iteration (`laststep`); a stop before MAXITER forces dumps
/// and thermo of the final state in `Min::run`; `last_dump` / `last_thermo`
/// never write a step twice. The oracle is never the writer: each record is
/// compared with an independent minimization that ran exactly that many
/// iterations. Deterministic LJ (no RNG), serial, tmp files only.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include <spdlog/sinks/ostream_sink.h>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/log.h"
#include "atomiverse/core/verdict.h"
#include "atomiverse/cpu/component/criterion.h"
#include "atomiverse/cpu/driver/criteria.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/minimize/lbfgs.h"
#include "atomiverse/cpu/minimize/minimize.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"

namespace atv_test::minimize_output
{

inline constexpr int kN = 10;
inline constexpr double kEps = 0.0104; // [eV]
inline constexpr double kSigma = 3.4;  // [Å]
inline constexpr double kCutoff = 6.0; // [Å]
inline constexpr double kSkin = 0.3;   // [Å]

/// @brief Ten argon atoms on a compressed, slightly sheared 3.5 Å lattice:
///        far from the minimum, so every iteration moves the geometry.
inline ATV::cpu::Frame make_frame()
{
    using namespace ATV;
    cpu::Frame frame(kN);
    for (int i = 0; i < kN; ++i)
    {
        const int row = i / 5;
        frame.span(kAtom_x)[i] = 8.0 + 3.5 * static_cast<double>(i % 5) + 0.05 * row;
        frame.span(kAtom_y)[i] = 10.0 + 3.5 * row;
        frame.span(kAtom_z)[i] = 15.0 + 0.1 * static_cast<double>(i % 3);
        frame.span(kAtom_mass)[i] = 39.948;
        frame.span(kAtom_atomic_number)[i] = 18;
        frame.span(kAtom_tag)[i] = i + 1;
    }
    frame.box = cpu::Box::cubic(30.0);
    return frame;
}

/// @brief A guard that stops the loop after `n` iterations (LAMMPS: any
///        stop condition other than MAXITER, e.g. `etol`).
class StopAfter : public ATV::cpu::Criterion
{
  public:
    explicit StopAfter(ATV::BigInt n) : n_(n) {}
    [[nodiscard]] std::string name() const override { return "stop_after"; }
    void launch(const ATV::cpu::LaunchContext& /*ctx*/) override {}
    ATV::Verdict verdict(const ATV::cpu::LoopState& s) override
    {
        return s.iteration + 1 >= n_ ? ATV::Verdict::Stop : ATV::Verdict::Continue;
    }

  private:
    ATV::BigInt n_;
};

/// @brief LBFGS on LJ; convergence unreachable (tolerances 1e-30), so only
///        the budget or a `StopAfter` ends the loop.
inline void mount(ATV::cpu::minimizer::Minimize& opt)
{
    using namespace ATV;
    opt.set_optimizer(cpu::minimizer::LBFGS{5, 0.01, 10});
    opt.set_neighbor(cpu::md::NeighborList<>{kCutoff, kSkin});
    opt.set_evaluator(cpu::PairLJCut{kEps, kSigma, kCutoff});
    opt.add_criterion(cpu::ForceConverged{1e-30, 1e-30, 1e-30, 1e-30, 1e-30});
}

/// @brief Oracle: the fixture after exactly `iters` iterations of a fresh
///        minimization with no writer.
inline ATV::cpu::Frame state_after(int iters)
{
    using namespace ATV;
    cpu::Frame frame = make_frame();
    if (iters == 0)
        return frame;
    cpu::minimizer::Minimize opt;
    mount(opt);
    opt.build();
    EXPECT_EQ(opt.run(frame, iters), iters);
    return frame;
}

/// @brief Oracle energy after exactly `iters` iterations [eV].
inline double energy_after(int iters)
{
    using namespace ATV;
    cpu::Frame frame = make_frame();
    cpu::minimizer::Minimize opt;
    mount(opt);
    opt.build();
    opt.run(frame, iters); // iters = 0: the setup evaluation only
    return frame.meta.get(kEnergy);
}

/// @brief A path in the system temp directory with nothing at it.
inline std::string fresh_tmp(const char* name)
{
    const auto p = std::filesystem::temp_directory_path() / name;
    std::error_code ec;
    std::filesystem::remove_all(p, ec);
    return p.string();
}

struct XyzFrame
{
    long long step = -1;
    std::vector<std::array<double, 3>> pos;
};

/// @brief Frames of an extended-XYZ file with their `step=` comment meta.
inline std::vector<XyzFrame> read_xyz(const std::string& path)
{
    std::ifstream in(path);
    if (!in)
        throw std::runtime_error("cannot open " + path);
    std::vector<XyzFrame> frames;
    std::string line;
    while (std::getline(in, line))
    {
        if (line.empty())
            continue;
        const int n = std::stoi(line);
        XyzFrame f;
        std::getline(in, line);
        const auto at = line.find("step=");
        if (at == std::string::npos)
            throw std::runtime_error("no step= in " + line);
        f.step = std::stoll(line.substr(at + 5));
        for (int i = 0; i < n; ++i)
        {
            std::getline(in, line);
            std::istringstream ss(line);
            std::string sym;
            std::array<double, 3> r{};
            ss >> sym >> r[0] >> r[1] >> r[2];
            f.pos.push_back(r);
        }
        frames.push_back(std::move(f));
    }
    return frames;
}

/// @brief Every written atom sits on a distinct oracle atom.
inline void expect_positions_are(const std::vector<std::array<double, 3>>& pos, const ATV::cpu::Frame& ref)
{
    using namespace ATV;
    ASSERT_EQ(pos.size(), static_cast<std::size_t>(kN));
    std::vector<bool> used(kN, false);
    for (int i = 0; i < kN; ++i)
    {
        int best = -1;
        double best_d = 1e300;
        for (int j = 0; j < kN; ++j)
        {
            const auto& p = pos[static_cast<std::size_t>(i)];
            const double d = std::abs(p[0] - ref.span(kAtom_x)[j]) + std::abs(p[1] - ref.span(kAtom_y)[j]) +
                             std::abs(p[2] - ref.span(kAtom_z)[j]);
            if (d < best_d)
            {
                best_d = d;
                best = j;
            }
        }
        ASSERT_GE(best, 0);
        EXPECT_FALSE(used[static_cast<std::size_t>(best)]);
        used[static_cast<std::size_t>(best)] = true;
        EXPECT_LT(best_d, 1e-9) << "atom " << i << " is not the oracle state";
    }
}

inline std::vector<long long> steps_of(const std::vector<XyzFrame>& frames)
{
    std::vector<long long> s;
    s.reserve(frames.size());
    for (const auto& f : frames)
        s.push_back(f.step);
    return s;
}

/// @brief Captures the engine logger while alive (see test_thermo.cpp).
class LogCapture
{
  public:
    LogCapture() : sink_(std::make_shared<spdlog::sinks::ostream_sink_mt>(out_))
    {
        if (!ATV::log_initialized())
            ATV::log_init(ATV::LogConfig{});
        sink_->set_pattern("%v");
        ATV::logger().sinks().push_back(sink_);
    }
    LogCapture(const LogCapture&) = delete;
    LogCapture& operator=(const LogCapture&) = delete;
    ~LogCapture()
    {
        auto& sinks = ATV::logger().sinks();
        sinks.erase(std::ranges::remove(sinks, sink_).begin(), sinks.end());
    }
    std::string text()
    {
        ATV::logger().flush();
        return out_.str();
    }

  private:
    std::ostringstream out_;
    std::shared_ptr<spdlog::sinks::ostream_sink_mt> sink_;
};

/// @brief `{step, pe}` rows of `Step PotEng` thermo lines.
inline std::vector<std::pair<long long, double>> thermo_rows(const std::string& text)
{
    std::vector<std::pair<long long, double>> rows;
    std::istringstream in(text);
    std::string line;
    while (std::getline(in, line))
    {
        std::istringstream ss(line);
        long long step = 0;
        double pe = 0;
        std::string rest;
        if ((ss >> step >> pe) && !(ss >> rest))
            rows.emplace_back(step, pe);
    }
    return rows;
}

} // namespace atv_test::minimize_output
