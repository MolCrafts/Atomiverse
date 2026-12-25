/// @file regressions/semiempirical/dftb0/dftb0-analytic-forces.cpp
/// @brief DFTB0 closed-form nuclear forces vs offline DFTB+ 24.1 and 26.1 non-SCC.
///
/// oracle: dftb+  oracle_version: 24.1, 26.1
/// Public API only. Exit non-zero on failure. <= 60 s.
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/semiempirical/dftb0.h"
#if defined(ATV_HAS_CUDA) && !defined(ATV_GPU_HIP)
#include "atomiverse/cuda/evaluate/evaluate.cuh"
#include "atomiverse/cuda/semiempirical/dftb0.cuh"
#endif

namespace atv_reg_semiempirical_dftb0_analytic_forces {

using namespace ATV;
#if defined(ATV_HAS_CUDA) && !defined(ATV_GPU_HIP)
namespace backend = ATV::cuda;
#else
namespace backend = ATV::cpu;
#endif

namespace {

struct Atom {
    int elem;
    double x, y, z;
    double mass;
};

struct Result {
    double energy = 0;
    std::vector<std::array<double, 3>> f;
    std::vector<double> q;
    double seconds = 0;
};

cpu::Frame make_frame(const std::vector<Atom>& atoms, double box) {
    cpu::Frame f(static_cast<int>(atoms.size()));
    for (int i = 0; i < static_cast<int>(atoms.size()); ++i) {
        f.span(kAtom_atomic_number)[i] =
            atoms[static_cast<std::size_t>(i)].elem;
        f.span(kAtom_x)[i] = atoms[static_cast<std::size_t>(i)].x;
        f.span(kAtom_y)[i] = atoms[static_cast<std::size_t>(i)].y;
        f.span(kAtom_z)[i] = atoms[static_cast<std::size_t>(i)].z;
        f.span(kAtom_mass)[i] = atoms[static_cast<std::size_t>(i)].mass;
        f.span(kAtom_tag)[i] = i + 1;
        f.span(kAtom_fx)[i] = f.span(kAtom_fy)[i] = f.span(kAtom_fz)[i] = 0;
    }
    f.box = cpu::Box::cubic(box);
    f.meta.get(kEnergy) = 0;
    return f;
}

Result run(cpu::Frame f, bool forces) {
    f.meta.get(kEnergy) = 0;
    const int n = f.nlocal();
    for (int i = 0; i < n; ++i)
        f.span(kAtom_fx)[i] = f.span(kAtom_fy)[i] = f.span(kAtom_fz)[i] = 0;
    backend::semiempirical::DFTB0 dftb0;
    const auto t0 = std::chrono::steady_clock::now();
    if (forces)
        dftb0.forces(f);
    else
        dftb0.run(f);
    const auto t1 = std::chrono::steady_clock::now();
    Result r;
    r.energy = f.meta.get(kEnergy);
    r.seconds = std::chrono::duration<double>(t1 - t0).count();
    const auto q = f.span(kAtom_charge);
    r.q.assign(q.data(), q.data() + n);
    r.f.resize(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) {
        r.f[static_cast<std::size_t>(i)] = {
            static_cast<double>(f.span(kAtom_fx)[i]),
            static_cast<double>(f.span(kAtom_fy)[i]),
            static_cast<double>(f.span(kAtom_fz)[i])};
    }
    return r;
}

double energy_at(cpu::Frame f) { return run(std::move(f), false).energy; }

int fail(const char* msg) {
    std::printf("FAIL %s\n", msg);
    return 1;
}

/// Central FD of the public non-SCC energy, h = 1e-4 Å.
int check_fd(const char* tag, const std::vector<Atom>& atoms, double box,
             const Result& analytic, double tol) {
    constexpr double h = 1e-4;
    double max_d = 0;
    for (int a = 0; a < static_cast<int>(atoms.size()); ++a) {
        for (int k = 0; k < 3; ++k) {
            auto plus = atoms;
            auto minus = atoms;
            double* pp = (k == 0)   ? &plus[static_cast<std::size_t>(a)].x
                         : (k == 1) ? &plus[static_cast<std::size_t>(a)].y
                                    : &plus[static_cast<std::size_t>(a)].z;
            double* mm = (k == 0)   ? &minus[static_cast<std::size_t>(a)].x
                         : (k == 1) ? &minus[static_cast<std::size_t>(a)].y
                                    : &minus[static_cast<std::size_t>(a)].z;
            *pp += h;
            *mm -= h;
            const double fi = -(energy_at(make_frame(plus, box))
                                - energy_at(make_frame(minus, box)))
                              / (2.0 * h);
            const double d = std::fabs(analytic.f[static_cast<std::size_t>(a)]
                                                 [static_cast<std::size_t>(k)]
                                       - fi);
            if (!std::isfinite(d))
                return fail("non-finite FD residual");
            if (d > max_d)
                max_d = d;
        }
    }
    std::printf("%s FD identity max |F_analytic - F_FD| = %.3e eV/A\n", tag,
                max_d);
    if (!(max_d <= tol)) {
        std::printf("FAIL %s FD identity\n", tag);
        return 1;
    }
    return 0;
}

int check_net(const char* tag, const Result& r, double tol) {
    double net[3] = {0, 0, 0};
    for (const auto& fi : r.f)
        for (int k = 0; k < 3; ++k)
            net[k] += fi[static_cast<std::size_t>(k)];
    const double nrm =
        std::sqrt(net[0] * net[0] + net[1] * net[1] + net[2] * net[2]);
    std::printf("%s |sum F| = %.3e eV/A\n", tag, nrm);
    if (!(nrm <= tol) || !std::isfinite(nrm)) {
        std::printf("FAIL %s translational invariance\n", tag);
        return 1;
    }
    return 0;
}

int check_pin(const char* tag, const Result& r, const std::vector<Atom>& atoms,
              const std::vector<double>& charges, double e_pin,
              const std::vector<std::array<double, 3>>& f_pin, double e_tol,
              double f_tol, double box = 30.0) {
    std::printf("%s E_ATV=%.10f E_pin=%.10f |dE|=%.3e eV  (%.4f s)\n", tag,
                r.energy, e_pin, std::fabs(r.energy - e_pin), r.seconds);
    if (!std::isfinite(r.energy) || std::fabs(r.energy - e_pin) > e_tol) {
        std::printf("FAIL %s energy\n", tag);
        return 1;
    }
    auto frame = make_frame(atoms, box);
    for (int a = 0; a < frame.nlocal(); ++a) {
        frame.span(kAtom_fx)[a] = 7;
        frame.span(kAtom_fy)[a] = 8;
        frame.span(kAtom_fz)[a] = 9;
    }
    backend::semiempirical::DFTB0 method;
    method.run(frame);
    if (!(std::abs(frame.meta.get(kEnergy) - e_pin) <= e_tol))
        return fail("energy-only pin");
    auto staged = make_frame(atoms, box);
    backend::Evaluate eval;
    eval.set_units("metal");
    eval.on(evaluate::Phase::evaluate).add_ref(method);
    eval.build();
    eval.run(staged);
    if (!(std::abs(staged.meta.get(kEnergy) - e_pin) <= e_tol))
        return fail("Evaluate energy pin");
    if (charges.size() != atoms.size() || f_pin.size() != atoms.size())
        return fail("incomplete pin");
    for (std::size_t a = 0; a < f_pin.size(); ++a) {
        if (frame.span(kAtom_fx)[a] != 7 || frame.span(kAtom_fy)[a] != 8
            || frame.span(kAtom_fz)[a] != 9)
            return fail("energy-only call modified forces");
        const double q = frame.span(kAtom_charge)[a];
        std::printf("%s atom %zu run_E=%.17g run_q=%.17g E=%.17g q=%.17g\n",
                    tag, a, frame.meta.get(kEnergy), q, r.energy, r.q[a]);
        if (!(std::abs(q - charges[a]) <= 1e-7)
            || !(std::abs(r.q[a] - charges[a]) <= 1e-7)
            || !(std::abs(staged.span(kAtom_charge)[a] - charges[a]) <= 1e-7))
            return fail("charge pin");
        const double staged_force[] = {staged.span(kAtom_fx)[a],
                                       staged.span(kAtom_fy)[a],
                                       staged.span(kAtom_fz)[a]};
        for (int k = 0; k < 3; ++k) {
            const double got = r.f[a][static_cast<std::size_t>(k)];
            const double expect = f_pin[a][static_cast<std::size_t>(k)];
            std::printf("%s F[%zu][%d]=%.17g abs_error=%.5g eV/A\n", tag, a, k,
                        got, std::abs(got - expect));
            if (!(std::abs(staged_force[k] - expect) <= f_tol))
                return fail("Evaluate force pin");
            if (!std::isfinite(got) || std::fabs(got - expect) > f_tol) {
                std::printf("FAIL %s F[%zu][%d]=%.10f expected %.10f\n", tag, a,
                            k, got, expect);
                return 1;
            }
        }
        std::printf("  F[%zu]=(%.8f, %.8f, %.8f) eV/A\n", a, r.f[a][0],
                    r.f[a][1], r.f[a][2]);
    }
    return 0;
}

// DFTB+ 24.1 detailed.out, SCC = No, mio-1-1. Forces are Ha/Bohr.
constexpr double kHa = units::kHartreeInEv;
constexpr double kHaBohr = units::kHartreePerBohrInEvPerAngstrom;
// DFTB+ 24.1 constants.F90 uses Bohr__AA = 0.529177249. Express its
// archived GEN geometries in ATV's length convention so both solve at the
// same coordinates in atomic units. See REFERENCE.md; no pin is adjusted.
constexpr double kOracleLength = units::kBohrInAngstrom / 0.529177249;

std::array<double, 3> au_to_evA(double x, double y, double z) {
    return {x * kHaBohr, y * kHaBohr, z * kHaBohr};
}

} // namespace

int run() {
    constexpr double kE_tol = 1e-6;   // eV
    constexpr double kF_tol = 1e-5;   // eV/Å
    constexpr double kFd_tol = 1e-5;  // eV/Å
    constexpr double kNet_tol = 1e-8; // eV/Å

    // H2 r = 0.74 Å. Energy is the existing mio-1-1 pin; the force is the
    // same non-SCC transcript (not an equilibrium, |F| ≠ 0).
    const std::vector<Atom> h2_074 = {
        {1, 0.0, 0.0, 0.0, 1.008}, {1, 0.74 * kOracleLength, 0.0, 0.0, 1.008}};
    const auto r074 = run(make_frame(h2_074, 30.0), true);
    if (check_pin("H2/0.74", r074, h2_074, {0, 0}, -0.6749509324 * kHa,
                  {au_to_evA(-0.001976354621, 0.0, 0.0),
                   au_to_evA(0.001976354621, 0.0, 0.0)},
                  kE_tol, kF_tol))
        return 1;
    // Sibling reg_dftb0-h2 publishes this rounded eV figure. It must not move.
    if (std::fabs(r074.energy - (-18.36635052)) > 1e-6)
        return fail("H2/0.74 drifted from the published -18.36635052 eV pin");
    if (check_fd("H2/0.74", h2_074, 30.0, r074, kFd_tol))
        return 1;
    if (check_net("H2/0.74", r074, kNet_tol))
        return 1;

    auto nominal = h2_074;
    nominal[1].x = 0.74;
    if (!(std::abs(energy_at(make_frame(nominal, 30.0)) + 18.36635052) <= 1e-3))
        return fail("nominal-coordinate H2 pin");

    // Stretched H2. Homonuclear, so an SCC run would give the same number;
    // the transcript is SCC=No anyway.
    const std::vector<Atom> h2_090 = {
        {1, 0.0, 0.0, 0.0, 1.008}, {1, 0.90 * kOracleLength, 0.0, 0.0, 1.008}};
    const auto r090 = run(make_frame(h2_090, 30.0), true);
    if (check_pin("H2/0.90", r090, h2_090, {0, 0}, -0.6630166170 * kHa,
                  {au_to_evA(0.065975227977, 0.0, 0.0),
                   au_to_evA(-0.065975227977, 0.0, 0.0)},
                  kE_tol, kF_tol))
        return 1;
    if (check_fd("H2/0.90", h2_090, 30.0, r090, kFd_tol))
        return 1;
    if (check_net("H2/0.90", r090, kNet_tol))
        return 1;

    // Off-equilibrium water. Heteronuclear: Δq ≠ 0, so this is not the
    // homonuclear "SCC reduces to DFTB0" licence. SCC=No is required.
    const std::vector<Atom> h2o = {
        {8, 0.00, 0.00, 0.00, 15.999},
        {1, 1.05 * kOracleLength, 0.00, 0.00, 1.008},
        {1, -0.26 * kOracleLength, kOracleLength, 0.00, 1.008}};
    const std::vector<double> water_q = {-0.78403315, 0.39237282, 0.39166033};
    const auto rw = run(make_frame(h2o, 30.0), true);
    if (check_pin("H2O", rw, h2o, water_q, -4.0964033746 * kHa,
                  {au_to_evA(0.039206443065, 0.036588999897, 0.0),
                   au_to_evA(-0.048418613962, -0.000229747051, 0.0),
                   au_to_evA(0.009212170898, -0.036359252846, 0.0)},
                  kE_tol, kF_tol))
        return 1;
    if (check_fd("H2O", h2o, 30.0, rw, kFd_tol))
        return 1;
    if (check_net("H2O", rw, kNet_tol))
        return 1;

    // The same DFTB+ transcript prints these gross charges to eight decimals.
    // Its 5e-9 e rounding floor is below the independent 1e-7 e charge gate.
    auto frame = make_frame(h2o, 30.0);
    backend::semiempirical::DFTB0 method;
    for (int a = 0; a < 3; ++a) {
        frame.span(kAtom_fx)[a] = 7.0;
        frame.span(kAtom_fy)[a] = 8.0;
        frame.span(kAtom_fz)[a] = 9.0;
        frame.span(kAtom_charge)[a] = 12.0;
    }
    frame.meta.get(kEnergy) = 23.0;
    method.run(static_cast<const cpu::Frame&>(frame));
    if (frame.meta.get(kEnergy) != 23.0)
        return fail("const run modified Frame energy");
    for (int a = 0; a < 3; ++a)
        if (frame.span(kAtom_charge)[a] != 12.0
            || std::fabs(method.last_charges()[a] - water_q[a]) > 1e-7)
            return fail("const run charge output");
    method.run(frame);
    if (std::fabs(frame.meta.get(kEnergy) - rw.energy) > kE_tol
        || frame.meta.get(kEnergyElectronic) != frame.meta.get(kEnergy))
        return fail("run must overwrite energy and electronic contribution");
    for (int a = 0; a < 3; ++a) {
        if (frame.span(kAtom_fx)[a] != 7.0 || frame.span(kAtom_fy)[a] != 8.0
            || frame.span(kAtom_fz)[a] != 9.0)
            return fail("run changed existing forces");
        std::printf("H2O q[%d] got=%.10f want=%.8f tol=1e-7 e\n", a,
                    static_cast<double>(frame.span(kAtom_charge)[a]),
                    water_q[a]);
        if (std::fabs(frame.span(kAtom_charge)[a] - water_q[a]) > 1e-7)
            return fail("Mulliken charges differ from DFTB+");
    }
    method.forces(frame);
    for (int a = 0; a < 3; ++a)
        if (std::fabs(frame.span(kAtom_fx)[a] - rw.f[a][0]) > kF_tol
            || std::fabs(frame.span(kAtom_fy)[a] - rw.f[a][1]) > kF_tol
            || std::fabs(frame.span(kAtom_fz)[a] - rw.f[a][2]) > kF_tol)
            return fail("forces must overwrite previous forces");

    // Two independently mounted sources prove accumulation in the parent.
    backend::semiempirical::DFTB0 second;
    backend::Evaluate combined;
    combined.set_units("metal");
    combined.on(evaluate::Phase::evaluate).add_ref(method);
    combined.on(evaluate::Phase::evaluate).add_ref(second);
    combined.build();
    combined.run(frame);
    if (std::fabs(frame.meta.get(kEnergy) - 2 * rw.energy) > kE_tol)
        return fail("nested energy did not accumulate");
    for (int a = 0; a < 3; ++a)
        if (std::fabs(frame.span(kAtom_fx)[a] - 2 * rw.f[a][0]) > kF_tol
            || std::fabs(frame.span(kAtom_fy)[a] - 2 * rw.f[a][1]) > kF_tol
            || std::fabs(frame.span(kAtom_fz)[a] - 2 * rw.f[a][2]) > kF_tol
            || std::fabs(frame.span(kAtom_charge)[a] - water_q[a]) > 1e-7)
            return fail("nested force/charge publication");

    frame.span(kAtom_x)[1] = std::numeric_limits<double>::quiet_NaN();
    const double before = frame.meta.get(kEnergy);
    bool rejected = false;
    try {
        method.forces(frame);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    if (!rejected || frame.meta.get(kEnergy) != before
        || std::isfinite(method.last_energy())
        || !method.last_charges().empty())
        return fail("failed calculation published a result");
    frame.span(kAtom_x)[1] = h2o[1].x;
    method.forces(frame);
    if (std::fabs(frame.meta.get(kEnergy) - rw.energy) > kE_tol)
        return fail("retry after invalid input");

    // Rebuild on atom-count and element changes, including a failed rebuild.
    auto small = make_frame(h2_074, 30.0);
    method.forces(small);
    if (std::fabs(method.last_energy() - r074.energy) > kE_tol)
        return fail("atom-count rebuild");
    small.span(kAtom_atomic_number)[0] = 2;
    rejected = false;
    try {
        method.run(small);
    } catch (const std::runtime_error&) {
        rejected = true;
    }
    if (!rejected)
        return fail("unsupported element was accepted");
    small.span(kAtom_atomic_number)[0] = 1;
    method.forces(small);
    if (std::fabs(method.last_energy() - r074.energy) > kE_tol)
        return fail("retry after failed identity rebuild");

    // Tilted CO: ppσ/ppπ blocks and a non-zero transverse force.
    const std::vector<Atom> co = {
        {6, 0.00, 0.00, 0.00, 12.011},
        {8, 1.20 * kOracleLength, 0.15 * kOracleLength, 0.00, 15.999}};
    const std::vector<double> co_q = {0.17210262, -0.17210262};
    const auto rc = run(make_frame(co, 30.0), true);
    if (check_pin("CO", rc, co, co_q, -5.0270725023 * kHa,
                  {au_to_evA(0.183901804021, 0.022987724205, 0.0),
                   au_to_evA(-0.183901804021, -0.022987724205, 0.0)},
                  kE_tol, kF_tol))
        return 1;
    if (check_fd("CO", co, 30.0, rc, kFd_tol))
        return 1;
    if (check_net("CO", rc, kNet_tol))
        return 1;

    small = make_frame(co, 30.0);
    method.forces(small);
    if (std::fabs(method.last_energy() - rc.energy) > kE_tol)
        return fail("element rebuild with unchanged atom count");
    for (int a = 0; a < 2; ++a) {
        std::printf("CO q[%d] got=%.10f want=%.8f tol=1e-7 e\n", a,
                    static_cast<double>(small.span(kAtom_charge)[a]), co_q[a]);
        if (std::fabs(small.span(kAtom_charge)[a] - co_q[a]) > 1e-7)
            return fail("CO charge pin");
        // Rotate xy by 90 degrees and translate in all three directions.
        small.span(kAtom_x)[a] = 2.0 - co[a].y;
        small.span(kAtom_y)[a] = 3.0 + co[a].x;
        small.span(kAtom_z)[a] = 4.0;
    }
    method.forces(small);
    if (std::fabs(method.last_energy() - rc.energy) > kE_tol)
        return fail("rotated/translated CO energy");
    for (int a = 0; a < 2; ++a)
        if (std::fabs(small.span(kAtom_fx)[a] + rc.f[a][1]) > kF_tol
            || std::fabs(small.span(kAtom_fy)[a] - rc.f[a][0]) > kF_tol
            || std::fabs(small.span(kAtom_fz)[a]) > kF_tol
            || std::fabs(small.span(kAtom_charge)[a] - co_q[a]) > 1e-7)
            return fail("rotated/translated CO forces and charges");

    const auto reversed = run(make_frame({co[1], co[0]}, 30.0), true);
    if (!(std::abs(reversed.energy - rc.energy) <= kE_tol))
        return fail("reversed CO energy");
    for (int a = 0; a < 2; ++a) {
        if (!(std::abs(reversed.q[a] - co_q[1 - a]) <= 1e-7))
            return fail("reversed CO charge");
        for (int k = 0; k < 3; ++k)
            if (!(std::abs(reversed.f[a][k] - rc.f[1 - a][k]) <= kF_tol))
                return fail("reversed CO force");
    }
    const std::vector<Atom> nitrogen = {{7, 0, 0, 0, 14.007},
                                        {7, 1.1, 0, 0, 14.007}};
    const auto n2 = run(make_frame(nitrogen, 30.0), true);
    if (check_net("N2", n2, kNet_tol)
        || check_fd("N2", nitrogen, 30.0, n2, kFd_tol))
        return 1;

    // Min-image pair that crosses the box face. No DFTB+ cluster twin —
    // the gate is F = −∇E of this same min-image energy.
    const std::vector<Atom> wrapped = {{1, 0.20, 0.0, 0.0, 1.008},
                                       {1, 7.60, 0.0, 0.0, 1.008}};
    const auto rwrap = run(make_frame(wrapped, 8.0), true);
    std::printf("wrapped H2 E=%.8f eV F0x=%.8f (%.4f s)\n", rwrap.energy,
                rwrap.f[0][0], rwrap.seconds);
    if (!std::isfinite(rwrap.energy) || !(std::fabs(rwrap.f[0][0]) > 1.0))
        return fail("wrapped H2 force is flat");
    if (check_fd("wrapped-H2", wrapped, 8.0, rwrap, kFd_tol))
        return 1;
    if (check_net("wrapped-H2", rwrap, kNet_tol))
        return 1;

    // Read the archived GEN and detailed.out excerpts from the repository root.
    std::ifstream gen("tools/tb_oracle/inputs/dftbplus/dftb0-analytic-forces/"
                      "chno128/geo.gen");
    std::ifstream pin("regressions/semiempirical/dftb0/chno128.txt");
    std::string line;
    if (!std::getline(gen, line) || line != "128 C" || !std::getline(gen, line)
        || line != "C H N O")
        return fail("CHNO128 GEN header");
    constexpr int elements[] = {6, 1, 7, 8};
    std::vector<Atom> atoms;
    std::vector<double> charges(128);
    std::vector<std::array<double, 3>> forces(128);
    for (int i = 0; i < 3; ++i)
        std::getline(pin, line);
    double energy;
    if (!(pin >> line) || line != "Total" || !(pin >> line >> energy)
        || line != "energy:")
        return fail("CHNO128 total energy");
    for (int i = 0; i < 3; ++i)
        std::getline(pin, line);
    int index, type;
    double x, y, z;
    for (int i = 0; i < 128; ++i) {
        if (!(gen >> index >> type >> x >> y >> z) || index != i + 1 || type < 1
            || type > 4)
            return fail("CHNO128 coordinates");
        atoms.push_back({elements[type - 1], x * kOracleLength,
                         y * kOracleLength, z * kOracleLength, 1});
        if (!(pin >> index >> charges[i]) || index != i + 1)
            return fail("CHNO128 charge");
    }
    std::getline(pin, line);
    if (!std::getline(pin, line) || line != "Total Forces")
        return fail("CHNO128 force header");
    for (int i = 0; i < 128; ++i) {
        if (!(pin >> index >> x >> y >> z) || index != i + 1)
            return fail("CHNO128 force");
        forces[i] = au_to_evA(x, y, z);
    }
    const auto cluster = run(make_frame(atoms, 80), true);
    if (check_pin("CHNO128", cluster, atoms, charges, energy * kHa, forces,
                  kE_tol, kF_tol, 80)
        || check_net("CHNO128", cluster, kNet_tol))
        return 1;

    std::printf("PASS\n");
    return 0;
}

} // namespace atv_reg_semiempirical_dftb0_analytic_forces

int main() { return atv_reg_semiempirical_dftb0_analytic_forces::run(); }
