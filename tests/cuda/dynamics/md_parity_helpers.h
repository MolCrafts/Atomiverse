/// @file tests/cuda/dynamics/md_parity_helpers.h
/// @brief CPU <-> CUDA parity harness of the classical MD components through
///        the public drivers: the systems (LJ lattice, ions, bonded chains,
///        TIP3P water, ethane), one `Case` per component and its CPU twin,
///        and the one-step comparison of forces, energy, kinetic energy,
///        virial, positions, velocities and cell.
///
///        Every case runs in LAMMPS `units lj`, `metal` and `real`: the
///        cases' lj-unit numbers map to each style (one style time unit =
///        sqrt(mvv2e) lj units, T = kT / boltz, P = energy/volume * nktv2p,
///        charges / sqrt(qqrd2e)), so the three runs coincide and the CUDA
///        kernels see each style's ftm2v, mvv2e, boltz, qqrd2e and nktv2p as
///        launch arguments. Each component's test file calls
///        `expect_one_step_matches_cpu("<case>")` for the cases it owns.
#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <functional>
#include <map>
#include <sstream>
#include <string>
#include <tuple>
#include <type_traits>
#include <vector>

#include <gtest/gtest.h>
#include <stdexcept>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/lj_type_coeff.h"
#include "atomiverse/core/mat3.h"
#include "atomiverse/core/sllod_flow.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/dynamics/barostat.h"
#include "atomiverse/cpu/dynamics/deform.h"
#include "atomiverse/cpu/dynamics/fix_langevin.h"
#include "atomiverse/cpu/dynamics/fix_lincs.h"
#include "atomiverse/cpu/dynamics/fix_rattle.h"
#include "atomiverse/cpu/dynamics/fix_settle.h"
#include "atomiverse/cpu/dynamics/fix_shake.h"
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/nose_hoover.h"
#include "atomiverse/cpu/dynamics/nose_hoover_nh.h"
#include "atomiverse/cpu/dynamics/nve_limit.h"
#include "atomiverse/cpu/dynamics/nvt_sllod.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/longrange/ewald.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/angle_cosine.h"
#include "atomiverse/cpu/potentials/angle_harmonic.h"
#include "atomiverse/cpu/potentials/bond_fene.h"
#include "atomiverse/cpu/potentials/bond_harmonic.h"
#include "atomiverse/cpu/potentials/dihedral_charmm.h"
#include "atomiverse/cpu/potentials/dihedral_fourier.h"
#include "atomiverse/cpu/potentials/dihedral_multi_harmonic.h"
#include "atomiverse/cpu/potentials/improper_cvff.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"
#include "atomiverse/cpu/potentials/pair_lj_cut_coul_long.h"
#include "atomiverse/cuda/dynamics/barostat.cuh"
#include "atomiverse/cuda/dynamics/deform.cuh"
#include "atomiverse/cuda/dynamics/fix_langevin.cuh"
#include "atomiverse/cuda/dynamics/fix_lincs.cuh"
#include "atomiverse/cuda/dynamics/fix_rattle.cuh"
#include "atomiverse/cuda/dynamics/fix_settle.cuh"
#include "atomiverse/cuda/dynamics/fix_shake.cuh"
#include "atomiverse/cuda/dynamics/md.cuh"
#include "atomiverse/cuda/dynamics/nose_hoover.cuh"
#include "atomiverse/cuda/dynamics/nose_hoover_nh.cuh"
#include "atomiverse/cuda/dynamics/nve_limit.cuh"
#include "atomiverse/cuda/dynamics/nvt_sllod.cuh"
#include "atomiverse/cuda/dynamics/velocity_verlet.cuh"
#include "atomiverse/cuda/longrange/ewald.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/potentials/angle_cosine.cuh"
#include "atomiverse/cuda/potentials/angle_harmonic.cuh"
#include "atomiverse/cuda/potentials/bond_fene.cuh"
#include "atomiverse/cuda/potentials/bond_harmonic.cuh"
#include "atomiverse/cuda/potentials/dihedral_multi_harmonic.cuh"
#include "atomiverse/cuda/potentials/pair_lj_cut.cuh"
#include "atomiverse/cuda/potentials/pair_lj_cut_coul_long.cuh"
#include "atomiverse/cuda/potentials/periodic_torsion.cuh"
#ifdef ATV_HAS_KSPACE
#include "atomiverse/cpu/longrange/pme.h"
#include "atomiverse/cuda/longrange/pme.cuh"
#endif
#include "cuda/dynamics/virial_demand.cuh"
#include "cuda/precision_helpers.h"

namespace atv_test::dynamics {

using namespace ATV;

/// Relative tolerances of one case (scaled by 1 + |reference|).
struct Tolerance {
    double step; ///< After one step: summation order, plus storage rounding
                 ///< in the reduced modes.
    double traj; ///< After the trajectory (order noise grows with time).
};
// A pair derivative amplifies primary-coordinate error by up to r^-12;
// the largest stencil sums over dozens of atoms and up to eight mesh stages.
inline constexpr Tolerance kExact{
    atv_test::tolerance<cuda::force_t>(1e-9, 12 * 64),
    atv_test::tolerance<cuda::force_t>(1e-7, 50 * 12 * 64)};
inline constexpr Tolerance kMesh{
    atv_test::tolerance<cuda::force_t>(1e-6, 8 * 12 * 64),
    atv_test::tolerance<cuda::force_t>(1e-5, 50 * 12 * 64)};
inline constexpr int kTrajectorySteps = 50;

// ── Systems ───────────────────────────────────────────────────────────────

/// A LAMMPS units style and the map from the cases' lj-unit numbers.
/// Energies, lengths and masses keep their numbers; one lj time unit is
/// sqrt(mvv2e) of the style's time (mvv2e * ftm2v = 1) and charges carry
/// 1/sqrt(qqrd2e), so the trajectories of every style coincide.
struct Style {
    const char* name;
    units::UnitSystem u;
    double t; ///< style time per lj time unit

    double time(double x) const { return x * t; }
    double rate(double x) const { return x / t; }
    double T(double kT) const { return kT / u.boltzmann_constant(); }
    double P(double energy_per_volume) const {
        return energy_per_volume * u.pressure.scale();
    }
    double q(double lj_charge) const {
        return lj_charge / std::sqrt(u.coulomb_constant());
    }
};

inline Style style(const char* name) {
    const auto u = units::from_style(name);
    return {name, u, std::sqrt(u.kinetic_energy.scale())};
}

inline const Style& lj_style() {
    static const Style s = style("lj");
    return s;
}

inline std::vector<Style> styles() {
    return {style("lj"), style("metal"), style("real")};
}

enum class System { lj, ions, chains, water, ethane };

inline constexpr double kLjEps = 0.0104, kLjSigma = 3.4, kLjCut = 6.5,
                        kLjSkin = 1.0;
inline constexpr double kIonAlpha = 0.34;
// Bonded neighbors (1.3-1.9 Å) are not excluded from LJ: sigma stays below
// the bond lengths, as in the per-term energy test.
inline constexpr double kChainEps = 0.004, kChainSigma = 1.1, kChainCut = 4.0;

/// 4x4x4 jittered lattice, 3.9 Å spacing, small thermal velocities with
/// zero total momentum. `ions` alternates +-0.5 e on two LJ types.
inline cpu::Frame lattice(bool ions, const Style& u = lj_style()) {
    constexpr int side = 4, n = side * side * side;
    constexpr double a = 3.9, L = side * a;
    cpu::Frame f(n);
    double p[3] = {};
    int i = 0;
    for (int x = 0; x < side; ++x)
        for (int y = 0; y < side; ++y)
            for (int z = 0; z < side; ++z, ++i) {
                const double j = 0.12 * std::sin(1.7 * i + 0.3);
                f.span(kAtom_x)[i] = (x + 0.5) * a + j;
                f.span(kAtom_y)[i] = (y + 0.5) * a - 0.7 * j;
                f.span(kAtom_z)[i] = (z + 0.5) * a + 0.4 * j;
                f.span(kAtom_vx)[i] = 2e-3 * std::sin(1.3 * i) / u.t;
                f.span(kAtom_vy)[i] = 2e-3 * std::cos(0.7 * i + 0.2) / u.t;
                f.span(kAtom_vz)[i] = 2e-3 * std::sin(2.1 * i + 0.4) / u.t;
                p[0] += f.span(kAtom_vx)[i];
                p[1] += f.span(kAtom_vy)[i];
                p[2] += f.span(kAtom_vz)[i];
                f.span(kAtom_mass)[i] = 39.948;
                f.span(kAtom_tag)[i] = i + 1;
                f.span(kAtom_type)[i] = ions ? (x + y + z) % 2 : 0;
                f.span(kAtom_charge)[i] =
                    ions ? u.q((x + y + z) % 2 ? -0.5 : 0.5) : 0.0;
            }
    for (int k = 0; k < n; ++k) {
        f.span(kAtom_vx)[k] -= p[0] / n;
        f.span(kAtom_vy)[k] -= p[1] / n;
        f.span(kAtom_vz)[k] -= p[2] / n;
    }
    f.box = cpu::Box::cubic(L);
    f.clear_tag_index();
    f.rebuild_tag_index(0, n);
    f.build_special_list();
    return f;
}

/// Eight six-bead kinked chains (two bond / angle / dihedral / improper
/// types) in a 16 Å box; chain 3 crosses the x face.
inline cpu::Frame chains(const Style& u = lj_style()) {
    constexpr int kChains = 8, kPer = 6, n = kChains * kPer;
    constexpr double L = 16.0;
    cpu::Frame f(n);
    for (int c = 0; c < kChains; ++c)
        for (int k = 0; k < kPer; ++k) {
            const int i = c * kPer + k;
            const double x =
                1.0 + 1.25 * k + (c == 3 ? 9.5 : 0.0) + 4.0 * (c % 2);
            f.span(kAtom_x)[i] = std::fmod(x, L);
            f.span(kAtom_y)[i] = 1.5 + 3.8 * (c / 2) + 0.75 * (k % 2);
            f.span(kAtom_z)[i] =
                2.0 + 7.0 * (c % 2) + 0.15 * std::sin(1.9 * k + c);
            f.span(kAtom_vx)[i] = 3e-3 * std::sin(1.1 * i) / u.t;
            f.span(kAtom_vy)[i] = 3e-3 * std::cos(0.9 * i) / u.t;
            f.span(kAtom_vz)[i] = 3e-3 * std::sin(0.5 * i + 1.0) / u.t;
            f.span(kAtom_mass)[i] = 12.011;
            // Topology refers to tags; the CUDA transfer resolves tag = row.
            f.span(kAtom_tag)[i] = i;
            f.span(kAtom_type)[i] = 0;
            f.span(kAtom_charge)[i] = 0.0;
        }
    f.box = cpu::Box::cubic(L);
    f.clear_tag_index();
    f.rebuild_tag_index(0, n);
    for (int c = 0; c < kChains; ++c) {
        const int b = c * kPer;
        for (int k = 0; k + 1 < kPer; ++k)
            f.add_bond(b + k, b + k + 1, k % 2);
        for (int k = 0; k + 2 < kPer; ++k)
            f.add_angle(b + k, b + k + 1, b + k + 2, k % 2);
        for (int k = 0; k + 3 < kPer; ++k)
            f.add_dihedral(b + k, b + k + 1, b + k + 2, b + k + 3, k % 2);
        // Out-of-plane terms around beads 1 and 3 (owner = second atom).
        f.add_improper(b + 0, b + 1, b + 2, b + 3, 0);
        f.add_improper(b + 2, b + 3, b + 4, b + 5, 1);
    }
    f.build_special_list();
    return f;
}

/// One femtosecond in the engine's eV·Å·amu time unit (10.18 fs).
inline constexpr double kFs = 1.0 / 10.180505;
/// The 2 fs step of the constrained (SHAKE / RATTLE / SETTLE) cases.
inline constexpr double kDt2fs = 2.0 * kFs;
/// Hydrogen mass [amu].
inline constexpr double kMassH = 1.008;
/// LJ-unit charge of one elementary charge: qqr2e = 1 holds e²/(4πε₀) =
/// 14.3996 eV·Å in the charge itself.
inline const double kQ = std::sqrt(14.399645);

// TIP3P geometry and charges; LJ on the oxygen only.
inline constexpr double kDOH = 0.9572, kDHH = 1.5139;
inline constexpr double kWaterCut = 6.0, kWaterAlpha = 0.3;

inline std::vector<LJTypeCoeff> water_lj() {
    return {{0, 0, 0.00660, 3.1507}, {1, 1, 0.0, 1.0}, {0, 1, 0.0, 1.0}};
}

/// Rotate `v` by Rz(c) Ry(b) Rx(a).
inline std::array<double, 3> rotate(std::array<double, 3> v, double a, double b,
                                    double c) {
    auto rx = [&](double t) {
        v = {v[0], std::cos(t) * v[1] - std::sin(t) * v[2],
             std::sin(t) * v[1] + std::cos(t) * v[2]};
    };
    auto ry = [&](double t) {
        v = {std::cos(t) * v[0] + std::sin(t) * v[2], v[1],
             -std::sin(t) * v[0] + std::cos(t) * v[2]};
    };
    auto rz = [&](double t) {
        v = {std::cos(t) * v[0] - std::sin(t) * v[1],
             std::sin(t) * v[0] + std::cos(t) * v[1], v[2]};
    };
    rx(a);
    ry(b);
    rz(c);
    return v;
}

/// 5x5x5 rigid TIP3P waters (3.1 Å O-O spacing, ~1 g/cm³), each with a
/// jittered common orientation and a rigid-body velocity (translation plus
/// rotation), so the constraints hold at the start. Tags equal rows; the
/// O-H bonds and H-O-H angle carry no potential, only the exclusions.
inline cpu::Frame water(const Style& u = lj_style()) {
    constexpr int side = 5, n_w = side * side * side, n = 3 * n_w;
    constexpr double a = 3.1, L = side * a;
    const double half = 0.5 * kDHH;
    const double h = std::sqrt(kDOH * kDOH - half * half);
    const double m_o = 15.9994, m_h = kMassH, m_t = m_o + 2 * m_h;
    // Body frame with the centre of mass at the origin.
    const double yo = 2 * m_h * h / m_t;
    const std::array<std::array<double, 3>, 3> body = {
        {{0.0, yo, 0.0}, {-half, yo - h, 0.0}, {half, yo - h, 0.0}}};
    cpu::Frame f(n);
    int w = 0;
    for (int x = 0; x < side; ++x)
        for (int y = 0; y < side; ++y)
            for (int z = 0; z < side; ++z, ++w) {
                const std::array<double, 3> com = {(x + 0.5) * a, (y + 0.5) * a,
                                                   (z + 0.5) * a};
                const double ra = 0.3 * std::sin(1.3 * w),
                             rb = 0.3 * std::cos(0.7 * w + 0.4),
                             rc = 0.3 * std::sin(2.3 * w + 1.1);
                const std::array<double, 3> vcom = {
                    0.02 * std::sin(0.9 * w), 0.02 * std::cos(1.7 * w),
                    0.02 * std::sin(0.4 * w + 0.5)};
                const std::array<double, 3> omega = {
                    0.1 * std::cos(1.1 * w), 0.1 * std::sin(0.6 * w + 0.2),
                    0.1 * std::cos(2.9 * w)};
                for (int s = 0; s < 3; ++s) {
                    const int i = 3 * w + s;
                    const auto r = rotate(body[s], ra, rb, rc);
                    f.span(kAtom_x)[i] = std::fmod(com[0] + r[0] + L, L);
                    f.span(kAtom_y)[i] = std::fmod(com[1] + r[1] + L, L);
                    f.span(kAtom_z)[i] = std::fmod(com[2] + r[2] + L, L);
                    f.span(kAtom_vx)[i] =
                        (vcom[0] + omega[1] * r[2] - omega[2] * r[1]) / u.t;
                    f.span(kAtom_vy)[i] =
                        (vcom[1] + omega[2] * r[0] - omega[0] * r[2]) / u.t;
                    f.span(kAtom_vz)[i] =
                        (vcom[2] + omega[0] * r[1] - omega[1] * r[0]) / u.t;
                    f.span(kAtom_mass)[i] = s == 0 ? m_o : m_h;
                    f.span(kAtom_tag)[i] = i;
                    f.span(kAtom_type)[i] = s == 0 ? 0 : 1;
                    f.span(kAtom_charge)[i] =
                        u.q((s == 0 ? -0.834 : 0.417) * kQ);
                }
            }
    f.box = cpu::Box::cubic(L);
    f.clear_tag_index();
    f.rebuild_tag_index(0, n);
    for (int k = 0; k < n_w; ++k) {
        f.add_bond(3 * k, 3 * k + 1, 0);
        f.add_bond(3 * k, 3 * k + 2, 0);
        f.add_angle(3 * k + 1, 3 * k, 3 * k + 2, 0);
    }
    f.build_special_list();
    return f;
}

// Ethane, OPLS-AA-like: C-C / C-H bonds (types 0 / 1), H-C-C / H-C-H
// angles (0 / 1), H-C-C-H torsions, LJ + charges with Amber exclusions.
inline constexpr double kCC = 1.529, kCH = 1.09, kHCC = 1.9321; // 110.7 deg
inline constexpr double kEthaneCut = 6.0, kEthaneAlpha = 0.3;
/// Ethanes per box edge, lattice spacing [Å], atoms per molecule and the
/// cubic box edge [Å] of `ethane()`.
inline constexpr int kEthaneSide = 3, kEthaneAtoms = 8;
inline constexpr double kEthaneLattice = 5.0;
inline constexpr double kEthaneBox = kEthaneSide * kEthaneLattice;
inline const std::vector<double> kEthBondK = {11.62, 14.74},
                                 kEthBondR0 = {kCC, kCH};
inline const std::vector<double> kEthAngleK = {1.626, 1.431},
                                 kEthTheta0 = {kHCC, 1.8814};
inline const std::vector<std::vector<TorsionTerm>> kEthTorsion = {
    {{0.0065, 3, 0.0}}};

inline std::vector<LJTypeCoeff> ethane_lj() {
    return {
        {0, 0, 0.002862, 3.5}, {1, 1, 0.001301, 2.5}, {0, 1, 0.001930, 2.958}};
}

/// 3x3x3 staggered ethanes on a 5 Å lattice, jittered orientations and
/// small velocities (not constraint-consistent: the first step projects
/// them). Tags equal rows: C1 C2 H1..H3 (on C1) H4..H6 (on C2).
inline cpu::Frame ethane(const Style& u = lj_style()) {
    constexpr int side = kEthaneSide, n_m = side * side * side,
                  per = kEthaneAtoms, n = per * n_m;
    constexpr double a = kEthaneLattice, L = kEthaneBox;
    const double tp = M_PI - kHCC; // H tilt from the -C-C axis
    std::array<std::array<double, 3>, per> body{};
    body[0] = {-0.5 * kCC, 0.0, 0.0};
    body[1] = {0.5 * kCC, 0.0, 0.0};
    for (int k = 0; k < 3; ++k) {
        const double p1 = 2.0 * M_PI * k / 3.0, p2 = p1 + M_PI / 3.0;
        body[2 + k] = {-0.5 * kCC - kCH * std::cos(tp),
                       kCH * std::sin(tp) * std::cos(p1),
                       kCH * std::sin(tp) * std::sin(p1)};
        body[5 + k] = {0.5 * kCC + kCH * std::cos(tp),
                       kCH * std::sin(tp) * std::cos(p2),
                       kCH * std::sin(tp) * std::sin(p2)};
    }
    cpu::Frame f(n);
    int m = 0;
    for (int x = 0; x < side; ++x)
        for (int y = 0; y < side; ++y)
            for (int z = 0; z < side; ++z, ++m) {
                const std::array<double, 3> c = {(x + 0.5) * a, (y + 0.5) * a,
                                                 (z + 0.5) * a};
                const double ra = 1.1 * std::sin(1.3 * m),
                             rb = 0.9 * std::cos(0.7 * m + 0.4),
                             rc = 1.3 * std::sin(2.3 * m + 1.1);
                for (int s = 0; s < per; ++s) {
                    const int i = per * m + s;
                    const auto r = rotate(body[s], ra, rb, rc);
                    f.span(kAtom_x)[i] = std::fmod(c[0] + r[0] + L, L);
                    f.span(kAtom_y)[i] = std::fmod(c[1] + r[1] + L, L);
                    f.span(kAtom_z)[i] = std::fmod(c[2] + r[2] + L, L);
                    f.span(kAtom_vx)[i] = 0.03 * std::sin(1.1 * i) / u.t;
                    f.span(kAtom_vy)[i] = 0.03 * std::cos(0.9 * i) / u.t;
                    f.span(kAtom_vz)[i] = 0.03 * std::sin(0.5 * i + 1.0) / u.t;
                    f.span(kAtom_mass)[i] = s < 2 ? 12.011 : kMassH;
                    f.span(kAtom_tag)[i] = i;
                    f.span(kAtom_type)[i] = s < 2 ? 0 : 1;
                    f.span(kAtom_charge)[i] = u.q((s < 2 ? -0.18 : 0.06) * kQ);
                }
            }
    f.box = cpu::Box::cubic(L);
    f.clear_tag_index();
    f.rebuild_tag_index(0, n);
    for (int k = 0; k < n_m; ++k) {
        const int b = per * k;
        f.add_bond(b, b + 1, 0);
        for (int h = 0; h < 3; ++h) {
            f.add_bond(b, b + 2 + h, 1);
            f.add_bond(b + 1, b + 5 + h, 1);
            f.add_angle(b + 2 + h, b, b + 1, 0);
            f.add_angle(b + 5 + h, b + 1, b, 0);
            for (int g = h + 1; g < 3; ++g) {
                f.add_angle(b + 2 + h, b, b + 2 + g, 1);
                f.add_angle(b + 5 + h, b + 1, b + 5 + g, 1);
            }
            for (int g = 0; g < 3; ++g)
                f.add_dihedral(b + 2 + h, b, b + 1, b + 5 + g, 0);
        }
    }
    f.build_special_list();
    return f;
}

/// H-C-H 1-3 distance of the built ethane.
inline double ethane_hh() {
    const double tp = M_PI - kHCC;
    return 2.0 * kCH * std::sin(tp) * std::sin(M_PI / 3.0);
}

inline cpu::Frame make_system(System s, const Style& u = lj_style()) {
    switch (s) {
    case System::lj:
        return lattice(false, u);
    case System::ions:
        return lattice(true, u);
    case System::chains:
        return chains(u);
    case System::water:
        return water(u);
    case System::ethane:
        return ethane(u);
    }
    return lattice(false, u);
}

inline std::vector<LJTypeCoeff> ion_lj() {
    return {{0, 0, 0.010, 3.2}, {1, 1, 0.006, 3.6}, {0, 1, 0.008, 3.4}};
}

// Near the built geometry (bonds 1.46-1.5 Å, angles ~2.07 rad), so 50 steps
// stay close to equilibrium.
inline const std::vector<double> kBondK = {6.0, 4.0}, kBondR0 = {1.45, 1.5};
inline const std::vector<double> kFeneK = {0.05, 0.04}, kFeneR0 = {2.4, 2.6};
inline const std::vector<double> kCosineK = {0.05, 0.03};
inline const std::vector<double> kAngleK = {1.2, 0.9}, kTheta0 = {2.0, 2.2};
inline const std::vector<std::vector<double>> kDihCpu = {
    {0.03, -0.02, 0.04, 0.01, -0.005}, {0.02, 0.01, -0.03, 0.004, 0.002}};
inline const std::vector<std::array<double, 5>> kDihCuda = {
    {0.03, -0.02, 0.04, 0.01, -0.005}, {0.02, 0.01, -0.03, 0.004, 0.002}};
// Amber-like multi-term torsions (n up to 4, nonzero phases) and cvff
// impropers (d = -1 / +1, n = 2 / 3).
inline const std::vector<std::vector<TorsionTerm>> kFourier = {
    {{0.02, 1, 0.0}, {0.015, 2, 3.14159265358979}, {0.004, 3, 0.3}},
    {{0.01, 4, 1.1}, {0.006, 2, -0.4}}};
inline const std::vector<double> kCharmmK = {0.03, 0.012};
inline const std::vector<int> kCharmmN = {3, 2};
inline const std::vector<double> kCharmmDelta = {0.0, 3.14159265358979};
inline const std::vector<double> kCvffK = {0.05, 0.02};
inline const std::vector<int> kCvffD = {-1, 1};
inline const std::vector<int> kCvffN = {2, 3};

// ── Cases ─────────────────────────────────────────────────────────────────

/// SETTLE over every water of `water()` (tags 3k, 3k+1, 3k+2).
template <typename Settle>
Settle settle_waters(const Style& u) {
    Settle settle{u.time(kDt2fs), kDOH, kDHH};
    for (int k = 0; k < 125; ++k)
        settle.add_water(3 * k, 3 * k + 1, 3 * k + 2);
    return settle;
}

/// Ethane constraint geometry that bounds the error a SHAKE / RATTLE
/// projection adds to one FP32 step (see `constraint_error`).
struct ConstraintGeometry {
    double length = 0.0;  ///< Bound length [Å]; 0: no projection error.
    int per_molecule = 0; ///< Constraints per ethane.
    int impulses = 0;     ///< Impulses per atom; 0: forces and velocities
                          ///< are not projected (RATTLE).
};

struct Case {
    std::string name;
    System system;
    /// Empty: the component has no deterministic CPU twin.
    std::function<void(cpu::md::MD&, const Style&)> cpu;
    std::function<void(cuda::md::MD&, const Style&)> gpu;
    Tolerance tol = kExact;
    ConstraintGeometry constraint{};
};

/// Additive per-step errors on top of the relative `Tolerance`.
struct ExtraError {
    double velocity = 0.0;
    double force = 0.0;
    double virial = 0.0;
};

/// @brief Error a SHAKE / RATTLE projection adds to one step in the active
///        precision mode; zero in double and mixed, where `mixed_t` is FP64.
/// @param g The case's constraint geometry.
/// @param want The CPU reference frame (gives the molecule count).
/// @param u The active units style.
/// @return The additive velocity, force and virial errors.
inline ExtraError constraint_error(const ConstraintGeometry& g,
                                   const cpu::Frame& want, const Style& u) {
    ExtraError e;
    if (g.length == 0.0)
        return e;
    // Each projected separation rounds two box-scale coordinates and stops
    // at 64 ε in r².
    const double dx =
        atv_test::tolerance<cuda::mixed_t>(0, 2 * kEthaneBox + 64 * g.length);
    // The bond force that moves a hydrogen by dx within one step.
    const double bond_force = 2 * kMassH * dx / (kDt2fs * kDt2fs);
    const int bonds = g.per_molecule * (want.nlocal() / kEthaneAtoms);
    e.virial = bonds * g.length * bond_force;
    // Every incident impulse carries the bond-force error; two half kicks
    // turn it into velocity in the active time unit.
    e.force = g.impulses * bond_force;
    e.velocity = e.force * kDt2fs / (kMassH * u.t);
    return e;
}

inline double cut_of(System s) {
    switch (s) {
    case System::chains:
        return kChainCut;
    case System::water:
        return kWaterCut;
    case System::ethane:
        return kEthaneCut;
    default:
        return kLjCut;
    }
}

inline void mount_cpu_forces(cpu::md::MD& sim, System s) {
    sim.set_neighbor(cpu::md::NeighborList<>{cut_of(s), kLjSkin, 1, 0, true});
    switch (s) {
    case System::lj:
        sim.set_evaluator(cpu::PairLJCut{kLjEps, kLjSigma, kLjCut});
        break;
    case System::ions:
        sim.set_evaluator(cpu::PairLJCutCoulLong{ion_lj(), kIonAlpha, kLjCut});
        break;
    case System::chains:
        sim.set_evaluator(cpu::PairLJCut{kChainEps, kChainSigma, kChainCut});
        break;
    case System::water:
        sim.set_evaluator(
            cpu::PairLJCutCoulLong{water_lj(), kWaterAlpha, kWaterCut});
        sim.set_evaluator(cpu::KSpaceEwald{kWaterAlpha, 1e-8});
        break;
    case System::ethane:
        sim.set_evaluator(
            cpu::PairLJCutCoulLong{ethane_lj(), kEthaneAlpha, kEthaneCut});
        sim.set_evaluator(cpu::KSpaceEwald{kEthaneAlpha, 1e-8});
        sim.set_evaluator(cpu::BondHarmonic{kEthBondK, kEthBondR0});
        sim.set_evaluator(cpu::AngleHarmonic{kEthAngleK, kEthTheta0});
        sim.set_evaluator(cpu::DihedralFourier{kEthTorsion});
        break;
    }
}

inline void mount_cuda_forces(cuda::md::MD& sim, System s) {
    sim.set_neighbor(cuda::NeighborList{cut_of(s), kLjSkin});
    sim.on(md::Phase::post_force).add(cuda_parity::VirialDemand{}, -50);
    switch (s) {
    case System::lj:
        sim.set_evaluator(cuda::PairLJCut{kLjEps, kLjSigma, kLjCut});
        break;
    case System::ions:
        sim.set_evaluator(cuda::PairLJCutCoulLong{ion_lj(), kIonAlpha, kLjCut});
        break;
    case System::chains:
        sim.set_evaluator(cuda::PairLJCut{kChainEps, kChainSigma, kChainCut});
        break;
    case System::water:
        sim.set_evaluator(
            cuda::PairLJCutCoulLong{water_lj(), kWaterAlpha, kWaterCut});
        sim.set_evaluator(cuda::KSpaceEwald{kWaterAlpha, 1e-8});
        break;
    case System::ethane:
        sim.set_evaluator(
            cuda::PairLJCutCoulLong{ethane_lj(), kEthaneAlpha, kEthaneCut});
        sim.set_evaluator(cuda::KSpaceEwald{kEthaneAlpha, 1e-8});
        sim.set_evaluator(cuda::BondHarmonic{kEthBondK, kEthBondR0});
        sim.set_evaluator(cuda::AngleHarmonic{kEthAngleK, kEthTheta0});
        sim.set_evaluator(cuda::DihedralFourier{kEthTorsion});
        break;
    }
}

inline constexpr double kDt = 2.0;
// The classical engine works in LJ units (kB = 1): thermostat targets are
// energies, on the scale of the LJ well depth (~0.4-1 eps).
inline constexpr double kT = 0.005, kTHot = 0.0075, kTRamp = 0.01;

inline std::vector<Case> cases() {
    std::vector<Case> out;
    out.push_back({"VelocityVerletLJ", System::lj,
                   [](cpu::md::MD& s, const Style& u) {
                       s.set_integrator(cpu::md::VelocityVerlet{u.time(kDt)});
                   },
                   [](cuda::md::MD& s, const Style& u) {
                       s.set_integrator(cuda::md::VelocityVerlet{u.time(kDt)});
                   }});
    out.push_back({"LJCutCoulLongEwald", System::ions,
                   [](cpu::md::MD& s, const Style& u) {
                       s.set_evaluator(cpu::KSpaceEwald{kIonAlpha, 1e-8});
                       s.set_integrator(cpu::md::VelocityVerlet{u.time(1.0)});
                   },
                   [](cuda::md::MD& s, const Style& u) {
                       s.set_evaluator(cuda::KSpaceEwald{kIonAlpha, 1e-8});
                       s.set_integrator(cuda::md::VelocityVerlet{u.time(1.0)});
                   },
                   kMesh});
#ifdef ATV_HAS_KSPACE
    out.push_back({"LJCutCoulLongPME", System::ions,
                   [](cpu::md::MD& s, const Style& u) {
                       s.set_evaluator(cpu::KSpacePME{kIonAlpha, 0.6, 5});
                       s.set_integrator(cpu::md::VelocityVerlet{u.time(1.0)});
                   },
                   [](cuda::md::MD& s, const Style& u) {
                       s.set_evaluator(cuda::KSpacePME{kIonAlpha, 0.6, 5});
                       s.set_integrator(cuda::md::VelocityVerlet{u.time(1.0)});
                   },
                   kMesh});
#endif
    out.push_back({"BondAngleDihedralHarmonic", System::chains,
                   [](cpu::md::MD& s, const Style& u) {
                       s.set_evaluator(cpu::BondHarmonic{kBondK, kBondR0});
                       s.set_evaluator(cpu::AngleHarmonic{kAngleK, kTheta0});
                       s.set_evaluator(cpu::DihedralMultiHarmonic{kDihCpu});
                       s.set_integrator(cpu::md::VelocityVerlet{u.time(0.5)});
                   },
                   [](cuda::md::MD& s, const Style& u) {
                       s.set_evaluator(cuda::BondHarmonic{kBondK, kBondR0});
                       s.set_evaluator(cuda::AngleHarmonic{kAngleK, kTheta0});
                       s.set_evaluator(cuda::DihedralMultiHarmonic{kDihCuda});
                       s.set_integrator(cuda::md::VelocityVerlet{u.time(0.5)});
                   }});
    out.push_back(
        {"DihedralFourierImproperCvff", System::chains,
         [](cpu::md::MD& s, const Style& u) {
             s.set_evaluator(cpu::BondHarmonic{kBondK, kBondR0});
             s.set_evaluator(cpu::DihedralFourier{kFourier});
             s.set_evaluator(cpu::ImproperCvff{kCvffK, kCvffD, kCvffN});
             s.set_integrator(cpu::md::VelocityVerlet{u.time(0.5)});
         },
         [](cuda::md::MD& s, const Style& u) {
             s.set_evaluator(cuda::BondHarmonic{kBondK, kBondR0});
             s.set_evaluator(cuda::DihedralFourier{kFourier});
             s.set_evaluator(cuda::ImproperCvff{kCvffK, kCvffD, kCvffN});
             s.set_integrator(cuda::md::VelocityVerlet{u.time(0.5)});
         }});
    out.push_back({"DihedralCharmm", System::chains,
                   [](cpu::md::MD& s, const Style& u) {
                       s.set_evaluator(cpu::BondHarmonic{kBondK, kBondR0});
                       s.set_evaluator(cpu::DihedralCharmm{kCharmmK, kCharmmN,
                                                           kCharmmDelta});
                       s.set_integrator(cpu::md::VelocityVerlet{u.time(0.5)});
                   },
                   [](cuda::md::MD& s, const Style& u) {
                       s.set_evaluator(cuda::BondHarmonic{kBondK, kBondR0});
                       s.set_evaluator(cuda::DihedralCharmm{kCharmmK, kCharmmN,
                                                            kCharmmDelta});
                       s.set_integrator(cuda::md::VelocityVerlet{u.time(0.5)});
                   }});
    out.push_back({"BondFeneAngleCosine", System::chains,
                   [](cpu::md::MD& s, const Style& u) {
                       s.set_evaluator(cpu::BondFene{kFeneK, kFeneR0});
                       s.set_evaluator(cpu::AngleCosine{kCosineK});
                       s.set_integrator(cpu::md::VelocityVerlet{u.time(0.5)});
                   },
                   [](cuda::md::MD& s, const Style& u) {
                       s.set_evaluator(cuda::BondFene{kFeneK, kFeneR0});
                       s.set_evaluator(cuda::AngleCosine{kCosineK});
                       s.set_integrator(cuda::md::VelocityVerlet{u.time(0.5)});
                   }});
    out.push_back({"NoseHoover", System::lj,
                   [](cpu::md::MD& s, const Style& u) {
                       s.set_integrator(cpu::md::VelocityVerlet{u.time(kDt)});
                       s.set_thermostat(cpu::md::NoseHoover{
                           u.T(kT), u.time(40.0), u.time(kDt)});
                   },
                   [](cuda::md::MD& s, const Style& u) {
                       s.set_integrator(cuda::md::VelocityVerlet{u.time(kDt)});
                       s.set_thermostat(cuda::md::NoseHoover{
                           u.T(kT), u.time(40.0), u.time(kDt)});
                   }});
    out.push_back(
        {"NoseHooverNH", System::lj,
         [](cpu::md::MD& s, const Style& u) {
             s.set_integrator(cpu::md::NoseHooverNH{
                 u.T(kT), u.time(40.0), u.P(50 * units::bar_to_ev_per_a3),
                 u.time(200.0), u.time(kDt)});
         },
         [](cuda::md::MD& s, const Style& u) {
             s.set_integrator(cuda::md::NoseHooverNH{
                 u.T(kT), u.time(40.0), u.P(50 * units::bar_to_ev_per_a3),
                 u.time(200.0), u.time(kDt)});
         }});
    // LAMMPS fix nph: no atom thermostat, barostat chain at the starting
    // temperature (t0 measured on each backend at build).
    out.push_back({"NoseHooverNHNph", System::lj,
                   [](cpu::md::MD& s, const Style& u) {
                       s.set_integrator(cpu::md::NoseHooverNH{
                           0.0, 0.0, u.P(50 * units::bar_to_ev_per_a3),
                           u.time(200.0), u.time(kDt)});
                   },
                   [](cuda::md::MD& s, const Style& u) {
                       s.set_integrator(cuda::md::NoseHooverNH{
                           0.0, 0.0, u.P(50 * units::bar_to_ev_per_a3),
                           u.time(200.0), u.time(kDt)});
                   }});
    // LAMMPS fix nvt: FixNH without the barostat (tau_P = 0); the box and
    // the barostat chain stay at rest.
    out.push_back({"NoseHooverNHNvt", System::lj,
                   [](cpu::md::MD& s, const Style& u) {
                       s.set_integrator(cpu::md::NoseHooverNH{
                           u.T(kT), u.time(40.0), 0.0, 0.0, u.time(kDt)});
                   },
                   [](cuda::md::MD& s, const Style& u) {
                       s.set_integrator(cuda::md::NoseHooverNH{
                           u.T(kT), u.time(40.0), 0.0, 0.0, u.time(kDt)});
                   }});
    // A temperature ramp over the run span (host-side target today).
    out.push_back({"NoseHooverNHRamp", System::lj,
                   [](cpu::md::MD& s, const Style& u) {
                       cpu::md::NoseHooverNH npt{u.T(kT),
                                                 u.time(40.0),
                                                 0.0,
                                                 u.time(200.0),
                                                 u.time(kDt),
                                                 0.0,
                                                 3,
                                                 3,
                                                 {true, true, true},
                                                 u.T(kTHot)};
                       npt.set_run_span(0, kTrajectorySteps);
                       s.set_integrator(std::move(npt));
                   },
                   [](cuda::md::MD& s, const Style& u) {
                       cuda::md::NoseHooverNH npt{u.T(kT),
                                                  u.time(40.0),
                                                  0.0,
                                                  u.time(200.0),
                                                  u.time(kDt),
                                                  0.0,
                                                  3,
                                                  3,
                                                  {true, true, true},
                                                  u.T(kTHot)};
                       npt.set_run_span(0, kTrajectorySteps);
                       s.set_integrator(std::move(npt));
                   }});
    out.push_back({"BerendsenBarostat", System::lj,
                   [](cpu::md::MD& s, const Style& u) {
                       s.set_integrator(cpu::md::VelocityVerlet{u.time(kDt)});
                       s.set_barostat(cpu::md::Barostat{
                           u.P(100 * units::bar_to_ev_per_a3), u.time(100.0),
                           u.time(kDt), u.P(10.0)});
                   },
                   [](cuda::md::MD& s, const Style& u) {
                       s.set_integrator(cuda::md::VelocityVerlet{u.time(kDt)});
                       s.set_barostat(cuda::md::Barostat{
                           u.P(100 * units::bar_to_ev_per_a3), u.time(100.0),
                           u.time(kDt), u.P(10.0)});
                   }});
    // xmax below the fastest atom's |v| dt: the limiter engages.
    out.push_back({"NVELimit", System::lj,
                   [](cpu::md::MD& s, const Style& u) {
                       s.set_integrator(cpu::md::NVELimit{u.time(kDt), 2e-3});
                   },
                   [](cuda::md::MD& s, const Style& u) {
                       s.set_integrator(cuda::md::NVELimit{u.time(kDt), 2e-3});
                   }});
    out.push_back({"NvtSllod", System::lj,
                   [](cpu::md::MD& s, const Style& u) {
                       s.set_integrator(
                           cpu::md::NvtSllod{u.T(kT), u.time(40.0), u.time(kDt),
                                             u.rate(2e-4), md::kFlowXY, 3});
                   },
                   [](cuda::md::MD& s, const Style& u) {
                       s.set_integrator(cuda::md::NvtSllod{
                           u.T(kT), u.time(40.0), u.time(kDt), u.rate(2e-4),
                           md::kFlowXY, 3});
                   }});
    out.push_back({"Deform", System::lj,
                   [](cpu::md::MD& s, const Style& u) {
                       s.set_integrator(cpu::md::VelocityVerlet{u.time(kDt)});
                       s.on(md::Phase::initial_integrate)
                           .add(cpu::md::Deform{cpu::md::Deform::Mode::erate,
                                                u.rate(2e-5), u.time(kDt), 1},
                                200);
                   },
                   [](cuda::md::MD& s, const Style& u) {
                       s.set_integrator(cuda::md::VelocityVerlet{u.time(kDt)});
                       s.on(md::Phase::initial_integrate)
                           .add(cuda::md::Deform{cuda::md::Deform::Mode::erate,
                                                 u.rate(2e-5), u.time(kDt), 1},
                                200);
                   }});
    // T = 0: drag only, so the CPU twin is deterministic.
    out.push_back({"LangevinDrag", System::lj,
                   [](cpu::md::MD& s, const Style& u) {
                       s.set_integrator(cpu::md::VelocityVerlet{u.time(kDt)});
                       s.set_thermostat(cpu::md::FixLangevin{
                           0.0, 0.0, u.time(80.0), u.time(kDt), 7u});
                   },
                   [](cuda::md::MD& s, const Style& u) {
                       s.set_integrator(cuda::md::VelocityVerlet{u.time(kDt)});
                       s.set_thermostat(cuda::md::FixLangevin{
                           0.0, 0.0, u.time(80.0), u.time(kDt), 7u});
                   }});
    // Noise keyed on (seed, tag, step): only graph-vs-eager is meaningful.
    out.push_back(
        {"ShakeXH",
         System::ethane,
         [](cpu::md::MD& s, const Style& u) {
             s.set_integrator(cpu::md::VelocityVerlet{u.time(kDt2fs)});
             cpu::md::FixShake c{u.time(kDt2fs),
                                 cuda::md::FixShake::default_tolerance()};
             c.constrain_bond(1, kCH);
             s.set_observer(std::move(c));
         },
         [](cuda::md::MD& s, const Style& u) {
             s.set_integrator(cuda::md::VelocityVerlet{u.time(kDt2fs)});
             cuda::md::FixShake c{u.time(kDt2fs)};
             c.constrain_bond(1, kCH);
             s.set_observer(std::move(c));
         },
         kExact,
         {kCH, 6, 3}});
    out.push_back(
        {"ShakeXHAngles",
         System::ethane,
         [](cpu::md::MD& s, const Style& u) {
             s.set_integrator(cpu::md::VelocityVerlet{u.time(kDt2fs)});
             cpu::md::FixShake c{u.time(kDt2fs),
                                 cuda::md::FixShake::default_tolerance()};
             c.constrain_bond(1, kCH);
             c.constrain_angle(1, ethane_hh());
             s.set_observer(std::move(c));
         },
         [](cuda::md::MD& s, const Style& u) {
             s.set_integrator(cuda::md::VelocityVerlet{u.time(kDt2fs)});
             cuda::md::FixShake c{u.time(kDt2fs)};
             c.constrain_bond(1, kCH);
             c.constrain_angle(1, ethane_hh());
             s.set_observer(std::move(c));
         },
         kExact,
         // H-H angle constraints couple both ends: twice the impulses.
         {ethane_hh(), 12, 6}});
    for (bool rattle : {false, true}) {
        out.push_back({rattle ? "RattleNPTRamp" : "ShakeNPTRamp",
                       System::ethane,
                       [rattle](cpu::md::MD& s, const Style& u) {
                           cpu::md::NoseHooverNH npt{u.T(kT),
                                                     u.time(40 * kDt2fs),
                                                     0.0,
                                                     u.time(200 * kDt2fs),
                                                     u.time(kDt2fs),
                                                     0,
                                                     3,
                                                     3,
                                                     {true, true, true},
                                                     u.T(kT / 2)};
                           npt.set_run_span(0, kTrajectorySteps);
                           s.set_integrator(std::move(npt));
                           if (rattle) {
                               cpu::md::FixRattle c{
                                   u.time(kDt2fs),
                                   cuda::md::FixRattle::default_tolerance()};
                               c.constrain_bond(1, kCH);
                               s.set_observer(std::move(c));
                           } else {
                               cpu::md::FixShake c{
                                   u.time(kDt2fs),
                                   cuda::md::FixShake::default_tolerance()};
                               c.constrain_bond(1, kCH);
                               s.set_observer(std::move(c));
                           }
                       },
                       [rattle](cuda::md::MD& s, const Style& u) {
                           cuda::md::NoseHooverNH npt{u.T(kT),
                                                      u.time(40 * kDt2fs),
                                                      0.0,
                                                      u.time(200 * kDt2fs),
                                                      u.time(kDt2fs),
                                                      0,
                                                      3,
                                                      3,
                                                      {true, true, true},
                                                      u.T(kT / 2)};
                           npt.set_run_span(0, kTrajectorySteps);
                           s.set_integrator(std::move(npt));
                           if (rattle) {
                               cuda::md::FixRattle c{u.time(kDt2fs)};
                               c.constrain_bond(1, kCH);
                               s.set_observer(std::move(c));
                           } else {
                               cuda::md::FixShake c{u.time(kDt2fs)};
                               c.constrain_bond(1, kCH);
                               s.set_observer(std::move(c));
                           }
                       },
                       kExact,
                       // RATTLE re-projects velocities: only the virial keeps
                       // the error.
                       {kCH, 6, rattle ? 0 : 3}});
    }
    // Constraints at a 2 fs step: rigid TIP3P through SETTLE, X-H bonds
    // (and, separately, rigid H-C-H angles) through RATTLE clusters.
    out.push_back(
        {"SettleWater", System::water,
         [](cpu::md::MD& s, const Style& u) {
             s.set_integrator(cpu::md::VelocityVerlet{u.time(kDt2fs)});
             s.set_observer(settle_waters<cpu::md::FixSettle>(u));
         },
         [](cuda::md::MD& s, const Style& u) {
             s.set_integrator(cuda::md::VelocityVerlet{u.time(kDt2fs)});
             s.set_observer(settle_waters<cuda::md::FixSettle>(u));
         },
         kMesh});
    // Ndof = 6 per water reaches the thermostat's target.
    out.push_back(
        {"SettleWaterNoseHoover", System::water,
         [](cpu::md::MD& s, const Style& u) {
             s.set_integrator(cpu::md::VelocityVerlet{u.time(kDt2fs)});
             s.set_thermostat(cpu::md::NoseHoover{
                 u.T(0.02), u.time(20 * kDt2fs), u.time(kDt2fs)});
             s.set_observer(settle_waters<cpu::md::FixSettle>(u));
         },
         [](cuda::md::MD& s, const Style& u) {
             s.set_integrator(cuda::md::VelocityVerlet{u.time(kDt2fs)});
             s.set_thermostat(cuda::md::NoseHoover{
                 u.T(0.02), u.time(20 * kDt2fs), u.time(kDt2fs)});
             s.set_observer(settle_waters<cuda::md::FixSettle>(u));
         },
         kMesh});
    out.push_back(
        {"LincsXH",
         System::ethane,
         [](cpu::md::MD& s, const Style& u) {
             s.set_integrator(cpu::md::VelocityVerlet{u.time(kDt2fs)});
             cpu::md::FixLincs lincs{u.time(kDt2fs),
                                     cuda::md::FixLincs::default_tolerance()};
             lincs.constrain_bond(1, kCH);
             s.set_observer(std::move(lincs));
         },
         [](cuda::md::MD& s, const Style& u) {
             s.set_integrator(cuda::md::VelocityVerlet{u.time(kDt2fs)});
             cuda::md::FixLincs lincs{u.time(kDt2fs),
                                      cuda::md::FixLincs::default_tolerance()};
             lincs.constrain_bond(1, kCH);
             s.set_observer(std::move(lincs));
         },
         kMesh,
         {kCH, 6, 0}});
    out.push_back(
        {"RattleXH", System::ethane,
         [](cpu::md::MD& s, const Style& u) {
             s.set_integrator(cpu::md::VelocityVerlet{u.time(kDt2fs)});
             cpu::md::FixRattle rattle{u.time(kDt2fs)};
             rattle.constrain_bond(1, kCH);
             s.set_observer(std::move(rattle));
         },
         [](cuda::md::MD& s, const Style& u) {
             s.set_integrator(cuda::md::VelocityVerlet{u.time(kDt2fs)});
             cuda::md::FixRattle rattle{u.time(kDt2fs)};
             rattle.constrain_bond(1, kCH);
             s.set_observer(std::move(rattle));
         },
         kMesh});
    out.push_back(
        {"RattleXHAngles", System::ethane,
         [](cpu::md::MD& s, const Style& u) {
             s.set_integrator(cpu::md::VelocityVerlet{u.time(kDt2fs)});
             s.set_thermostat(cpu::md::NoseHoover{
                 u.T(0.02), u.time(20 * kDt2fs), u.time(kDt2fs)});
             cpu::md::FixRattle rattle{u.time(kDt2fs)};
             rattle.constrain_bond(1, kCH);
             rattle.constrain_angle(1, ethane_hh());
             s.set_observer(std::move(rattle));
         },
         [](cuda::md::MD& s, const Style& u) {
             s.set_integrator(cuda::md::VelocityVerlet{u.time(kDt2fs)});
             s.set_thermostat(cuda::md::NoseHoover{
                 u.T(0.02), u.time(20 * kDt2fs), u.time(kDt2fs)});
             cuda::md::FixRattle rattle{u.time(kDt2fs)};
             rattle.constrain_bond(1, kCH);
             rattle.constrain_angle(1, ethane_hh());
             s.set_observer(std::move(rattle));
         },
         kMesh});
    return out;
}

// ── Runs and comparisons ──────────────────────────────────────────────────

inline cpu::Frame run_cpu(const Case& c, int steps,
                          const Style& u = lj_style()) {
    cpu::Frame f = make_system(c.system, u);
    cpu::md::MD sim;
    sim.set_units(u.name);
    mount_cpu_forces(sim, c.system);
    c.cpu(sim, u);
    sim.build();
    sim.run(f, steps);
    return f;
}

inline cpu::Frame run_cuda(const Case& c, int steps, bool eager,
                           const Style& u = lj_style()) {
    cpu::Frame f = make_system(c.system, u);
    cuda::md::MD sim;
    sim.set_units(u.name);
    mount_cuda_forces(sim, c.system);
    c.gpu(sim, u);
    if (eager) // a profiled run stays eager: every launch is bracketed
        sim.enable_profiling(ProfileLevel::components);
    sim.build();
    sim.run(f, steps);
    return f;
}

struct Row {
    std::array<double, 3> unwrapped, v, f;
};

inline std::map<std::int64_t, Row> rows(const cpu::Frame& f) {
    std::map<std::int64_t, Row> out;
    const auto& h = f.box.cell();
    for (int i = 0; i < f.nlocal(); ++i) {
        Row r;
        const double x[3] = {f.span(kAtom_x)[i], f.span(kAtom_y)[i],
                             f.span(kAtom_z)[i]};
        for (int a = 0; a < 3; ++a) {
            r.unwrapped[a] = x[a];
            for (int b = 0; b < 3; ++b)
                r.unwrapped[a] +=
                    h(a, b) * static_cast<double>(f.span(kAtom_image)(i, b));
        }
        r.v = {f.span(kAtom_vx)[i], f.span(kAtom_vy)[i], f.span(kAtom_vz)[i]};
        r.f = {f.span(kAtom_fx)[i], f.span(kAtom_fy)[i], f.span(kAtom_fz)[i]};
        out[f.span(kAtom_tag)[i]] = r;
    }
    return out;
}

inline double scale_of(const std::map<std::int64_t, Row>& rows,
                       std::array<double, 3> Row::* field) {
    double m = 0.0;
    for (const auto& [tag, r] : rows)
        for (double x : r.*field)
            m = std::max(m, std::abs(x));
    return m;
}

/// Every compared quantity within `tol * (1 + scale)`, where the scale of a
/// per-atom field is its largest reference magnitude.
inline void expect_same_state(const cpu::Frame& got, const cpu::Frame& want,
                              double tol, double velocity_error,
                              double force_error, double virial_error) {
    const auto g = rows(got), w = rows(want);
    ASSERT_EQ(g.size(), w.size());
    const double sx = 1.0 + scale_of(w, &Row::unwrapped);
    const double sv = 1.0 + scale_of(w, &Row::v);
    const double sf = 1.0 + scale_of(w, &Row::f);
    int reported = 0;
    for (const auto& [tag, wr] : w) {
        const auto it = g.find(tag);
        ASSERT_NE(it, g.end()) << "tag " << tag;
        const Row& gr = it->second;
        for (int a = 0; a < 3; ++a) {
            const bool ok =
                std::abs(gr.unwrapped[a] - wr.unwrapped[a]) <= tol * sx
                && std::abs(gr.v[a] - wr.v[a]) <= tol * sv + velocity_error
                && (std::abs(gr.f[a] - wr.f[a]) <= tol * sf + force_error);
            if (!ok && reported++ < 4) {
                ADD_FAILURE() << "tag " << tag << " axis " << a << ": x "
                              << gr.unwrapped[a] << " vs " << wr.unwrapped[a]
                              << ", v " << gr.v[a] << " vs " << wr.v[a]
                              << ", f " << gr.f[a] << " vs " << wr.f[a];
            }
        }
    }
    EXPECT_EQ(reported, 0) << "atoms out of tolerance";
    auto near = [&](double a, double b, const char* what) {
        EXPECT_NEAR(a, b, tol * (1.0 + std::abs(b))) << what;
    };
    near(got.meta.get(kEnergy), want.meta.get(kEnergy), "energy");
    near(got.meta.get(kKinetic), want.meta.get(kKinetic), "kinetic");
    const auto& sg = got.meta.get(kStress);
    const auto& sw = want.meta.get(kStress);
    double ss = 0.0;
    for (int k = 0; k < 6; ++k)
        ss = std::max(ss, std::abs(sw[k]));
    for (int k = 0; k < 6; ++k)
        EXPECT_NEAR(sg[k], sw[k], tol * (1.0 + ss) + virial_error)
            << "virial " << k;
    for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b)
            EXPECT_NEAR(got.box.cell()(a, b), want.box.cell()(a, b),
                        tol * (1.0 + std::abs(want.box.cell()(a, b))))
                << "cell(" << a << "," << b << ")";
}

/// The case of `cases()` named `name`.
inline const Case& case_named(const std::string& name) {
    static const std::vector<Case> all = cases();
    for (const Case& c : all)
        if (c.name == name)
            return c;
    throw std::invalid_argument("no case " + name);
}

/// Run `steps` of a case on a caller-built frame (CPU or CUDA driver).
template <typename Sim, typename Mount, typename Setup>
void run_on(cpu::Frame& f, System s, Mount mount, Setup setup, int steps) {
    Sim sim;
    mount(sim, s);
    setup(sim, lj_style());
    sim.build();
    sim.run(f, steps);
}

/// @brief One MD step of the case named `name` on both drivers, in every
///        units style (lj, metal, real): forces, energy, kinetic energy,
///        virial, positions, velocities and cell match the CPU run.
inline void expect_one_step_matches_cpu(const std::string& name) {
    const Case& c = case_named(name);
    ASSERT_TRUE(static_cast<bool>(c.cpu)) << name << " has no CPU twin";
    for (const Style& u : styles()) {
        SCOPED_TRACE(name + " in units " + u.name);
        const cpu::Frame want = run_cpu(c, 1, u);
        const cpu::Frame got = run_cuda(c, 1, /*eager=*/false, u);
        ASSERT_GT(std::abs(want.meta.get(kEnergy)), 1e-8) << "vacuous energy";
        const ExtraError e = constraint_error(c.constraint, want, u);
        expect_same_state(got, want, c.tol.step, e.velocity, e.force, e.virial);
    }
}

/// @brief One sweep cannot converge a CH3 cluster (three bonds through one
///        carbon) to the integration precision floor or 1e-10: the CPU twin
///        throws, the device raises the constraint fault and the run's
///        retrieve throws.
template <class CpuFix, class CudaFix>
void expect_unconverged_cluster_faults_like_cpu() {
    auto cpu_setup = [](cpu::md::MD& s, const Style&) {
        s.set_integrator(cpu::md::VelocityVerlet{kDt2fs});
        CpuFix fix{kDt2fs, CudaFix::default_tolerance(), 1};
        fix.constrain_bond(1, kCH);
        s.set_observer(std::move(fix));
    };
    auto cuda_setup = [](cuda::md::MD& s, const Style&) {
        s.set_integrator(cuda::md::VelocityVerlet{kDt2fs});
        CudaFix fix{kDt2fs, CudaFix::default_tolerance(), 1};
        fix.constrain_bond(1, kCH);
        s.set_observer(std::move(fix));
    };
    {
        cpu::Frame f = ethane();
        EXPECT_THROW(run_on<cpu::md::MD>(f, System::ethane, mount_cpu_forces,
                                         cpu_setup, 2),
                     std::runtime_error);
    }
    cpu::Frame f = ethane();
    try {
        run_on<cuda::md::MD>(f, System::ethane, mount_cuda_forces, cuda_setup,
                             2);
        ADD_FAILURE() << "the CUDA run did not fault";
    } catch (const std::runtime_error& e) {
        EXPECT_NE(std::string(e.what()).find("constraint"), std::string::npos)
            << e.what();
    }
}

} // namespace atv_test::dynamics
