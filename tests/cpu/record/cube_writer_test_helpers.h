/// @file tests/cpu/record/cube_writer_test_helpers.h
/// @brief H2 / RHF fixture, cube-file parsers and the LAMMPS `minimize`
///        output-step oracle shared by test_density_cube_writer.cpp and
///        test_orbital_cube_writer.cpp.
///
/// LAMMPS `minimize` output step convention: src/min.cpp Min::setup →
/// Output::setup writes the initial state (step 0); iteration i ends at
/// completed iteration i (`++update->ntimestep`) and writes when on stride;
/// a stop before MAXITER forces the final state (Min::run); `last_dump`
/// writes no step twice. The cube is overwritten each write, so the file
/// holds the last state written — checked through its atom block against an
/// independent minimization of exactly that many iterations (the oracle is
/// never the writer).
#pragma once

#include <gtest/gtest.h>
#include <unistd.h>

#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "atomiverse/core/units.h"
#include "atomiverse/core/verdict.h"
#include "atomiverse/cpu/component/criterion.h"
#include "atomiverse/cpu/driver/criteria.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/minimize/lbfgs.h"
#include "atomiverse/cpu/minimize/minimize.h"
#include "atomiverse/cpu/scf/methods.h"

namespace atv_test {
namespace record {

// Parallel test runs share the temporary directory and overwrite each step.
inline std::filesystem::path cube_path(const std::string& stem) {
    return std::filesystem::temp_directory_path()
           / (stem + "_" + std::to_string(::getpid()) + ".cube");
}

inline ATV::cpu::Frame make_h2(double bond_length) {
    using namespace ATV;
    cpu::Frame f(2);
    f.span(ATV::kAtom_x)[0] = 0.0;
    f.span(ATV::kAtom_x)[1] = bond_length;
    f.span(ATV::kAtom_y)[0] = 0.0;
    f.span(ATV::kAtom_y)[1] = 0.0;
    f.span(ATV::kAtom_z)[0] = 0.0;
    f.span(ATV::kAtom_z)[1] = 0.0;
    f.span(ATV::kAtom_mass)[0] = 1.008;
    f.span(ATV::kAtom_mass)[1] = 1.008;
    f.span(ATV::kAtom_atomic_number)[0] = 1;
    f.span(ATV::kAtom_atomic_number)[1] = 1;
    f.box = ATV::cpu::Box::cubic(100.0);
    return f;
}

struct ParsedCube {
    int n_atoms;
    double origin[3];
    int dims[3];
    double spacing[3]; // diagonal
    std::vector<double> values;
    double voxel() const { return spacing[0] * spacing[1] * spacing[2]; }
};

/// @brief Parse a Gaussian cube file that our writer produced (diagonal axes).
inline ParsedCube parse_cube(const std::string& path) {
    std::ifstream is(path);
    if (!is)
        throw std::runtime_error("parse_cube: cannot open " + path);
    std::string line;
    std::getline(is, line); // title1
    std::getline(is, line); // title2
    ParsedCube c;
    std::getline(is, line);
    {
        std::istringstream ss(line);
        ss >> c.n_atoms >> c.origin[0] >> c.origin[1] >> c.origin[2];
    }
    for (int axis = 0; axis < 3; ++axis) {
        std::getline(is, line);
        std::istringstream ss(line);
        double ax, ay, az;
        ss >> c.dims[axis] >> ax >> ay >> az;
        c.spacing[axis] = (axis == 0) ? ax : (axis == 1) ? ay : az;
    }
    for (int a = 0; a < c.n_atoms; ++a)
        std::getline(is, line);
    long total = static_cast<long>(c.dims[0]) * c.dims[1] * c.dims[2];
    c.values.reserve(total);
    double v;
    while (is >> v)
        c.values.push_back(v);
    if (static_cast<long>(c.values.size()) != total)
        throw std::runtime_error("parse_cube: incomplete value grid");
    return c;
}

/// @brief Stop after `n` iterations (any LAMMPS stop condition but MAXITER).
class StopAfter : public ATV::cpu::Criterion {
  public:
    explicit StopAfter(ATV::BigInt n) : n_(n) {}
    std::string name() const override { return "stop_after"; }
    void launch(const ATV::cpu::LaunchContext&) override {}
    ATV::Verdict verdict(const ATV::cpu::LoopState& s) override {
        return s.iteration + 1 >= n_ ? ATV::Verdict::Stop
                                     : ATV::Verdict::Continue;
    }

  private:
    ATV::BigInt n_;
};

/// @brief H2 stretched to 0.9 Å, so every LBFGS iteration moves it.
inline ATV::cpu::Frame make_stretched_h2() { return make_h2(0.9); }

inline void mount_h2(ATV::cpu::minimizer::Minimize& opt,
                     ATV::cpu::scf::RHF scf) {
    using namespace ATV;
    opt.set_optimizer(cpu::minimizer::LBFGS{5, 0.01, 10});
    opt.add_criterion(cpu::ForceConverged{1e-30, 1e-30, 1e-30, 1e-30, 1e-30});
    opt.on(minimizer::Phase::force).add(std::move(scf));
}

/// @brief Oracle geometry [Bohr] after exactly `iters` iterations.
inline std::vector<std::array<double, 3>> h2_after(int iters) {
    using namespace ATV;
    cpu::Frame frame = make_stretched_h2();
    if (iters > 0) {
        cpu::minimizer::Minimize opt;
        opt.set_units("metal");
        mount_h2(opt, cpu::scf::RHF{cpu::scf::BasisSet::STO3G});
        opt.build();
        opt.run(frame, iters);
    }
    std::vector<std::array<double, 3>> r;
    for (int i = 0; i < frame.nlocal(); ++i)
        r.push_back({frame.span(kAtom_x)[i] * units::kAngstromInBohr,
                     frame.span(kAtom_y)[i] * units::kAngstromInBohr,
                     frame.span(kAtom_z)[i] * units::kAngstromInBohr});
    return r;
}

/// @brief Precondition of the step tests: the oracle separates the
///        iterations 0..3 at the cube's 1e-6 precision.
inline void expect_oracle_separates_iterations() {
    for (int i = 0; i < 3; ++i) {
        const auto a = h2_after(i), b = h2_after(i + 1);
        EXPECT_GT(std::abs(a[1][0] - b[1][0]), 1e-4) << "iteration " << i;
    }
}

/// @brief The atom block of a cube file [Bohr].
inline std::vector<std::array<double, 3>> cube_atoms(const std::string& path) {
    std::ifstream is(path);
    std::string line;
    std::getline(is, line);
    std::getline(is, line);
    std::getline(is, line);
    int n = 0;
    std::istringstream(line) >> n;
    for (int axis = 0; axis < 3; ++axis)
        std::getline(is, line);
    std::vector<std::array<double, 3>> r;
    for (int a = 0; a < n; ++a) {
        std::getline(is, line);
        std::istringstream ss(line);
        int z = 0;
        double q = 0;
        std::array<double, 3> p{};
        ss >> z >> q >> p[0] >> p[1] >> p[2];
        r.push_back(p);
    }
    return r;
}

inline void expect_geometry(const std::vector<std::array<double, 3>>& got,
                            const std::vector<std::array<double, 3>>& want) {
    ASSERT_EQ(got.size(), want.size());
    for (std::size_t i = 0; i < got.size(); ++i)
        for (int d = 0; d < 3; ++d)
            EXPECT_NEAR(got[i][d], want[i][d], 2e-6) << "atom " << i;
}

} // namespace record
} // namespace atv_test
