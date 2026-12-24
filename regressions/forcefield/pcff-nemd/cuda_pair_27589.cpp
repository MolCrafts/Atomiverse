/// @file regressions/forcefield/pcff-nemd/cuda_pair_27589.cpp
/// @brief REGRESSION: system 27589 `lj/class2/coul/long` on CUDA against the
///        same-arguments CPU style and, charges off, against x86 LAMMPS
///        `lj/class2` 9.5 with and without the tail. See REFERENCE.md.
///
/// Out-of-library consumer, one flat main(). argv: frame.mrec (from
/// export_mrec.py) initial.data lammps_dir (lj/ljtail .stdout and .force from
/// pair.in).
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/frame/molpy_exchange.h"
#include "atomiverse/cpu/longrange/ewald.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/class2/pair_lj_class2_coul_long.h"
#include "atomiverse/cuda/evaluate/evaluate.cuh"
#include "atomiverse/cuda/longrange/ewald.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/potentials/class2/pair_lj_class2_coul_long.cuh"
#include "atomiverse/molpy.hpp"

using namespace ATV;
constexpr double kCut = 9.5, kAlpha = 0.27389933, kSkin = 2.0;
constexpr std::array<double, 3> kW{0.0, 0.0, 1.0};

struct Result {
    double e;
    std::array<double, 6> w;
    std::map<long, std::array<double, 3>> f;
};

std::vector<LJTypeCoeff> pair_rows(const std::string& data) {
    std::ifstream in(data);
    std::string line;
    while (std::getline(in, line) && line.rfind("Pair Coeffs", 0) != 0) {
    }
    std::getline(in, line);
    std::vector<LJTypeCoeff> rows;
    while (std::getline(in, line) && !line.empty()) {
        std::istringstream s(line);
        int t;
        double eps, sig;
        s >> t >> eps >> sig;
        rows.push_back({t, t, eps, sig});
    }
    return rows;
}

Result collect(const cpu::Frame& f) {
    Result r{f.meta.get(kEnergyPair), {}, {}};
    for (int k = 0; k < 6; ++k)
        r.w[k] = f.meta.get(kStress)[k];
    for (int i = 0; i < f.nlocal(); ++i)
        r.f[long(f.span(kAtom_tag)[i])] = {
            f.span(kAtom_fx)[i], f.span(kAtom_fy)[i], f.span(kAtom_fz)[i]};
    return r;
}

template <bool Cuda>
Result run(cpu::Frame f, const std::vector<LJTypeCoeff>& rows, bool tail,
           bool charged) {
    if (!charged)
        for (int i = 0; i < f.nlocal(); ++i)
            f.span(kAtom_charge)[i] = 0;
    if constexpr (Cuda) {
        cuda::Evaluate eval;
        eval.set_units("real");
        eval.set_neighbor(cuda::NeighborList{kCut, kSkin});
        eval.set_evaluator(
            cuda::PairLJClass2CoulLong(rows, kAlpha, kCut, kW, kW, tail));
        eval.set_evaluator(cuda::KSpaceEwald(kAlpha, 1e-8));
        eval.build();
        eval.run(f);
    } else {
        cpu::Evaluate eval;
        eval.set_units("real");
        eval.set_neighbor(cpu::md::NeighborList<>{kCut, kSkin, 1, 0, true});
        eval.set_evaluator(
            cpu::PairLJClass2CoulLong(rows, kAlpha, kCut, kW, kW, tail));
        eval.set_evaluator(cpu::KSpaceEwald(kAlpha, 1e-8));
        eval.enable_profiling(ATV::ProfileLevel::off);
        eval.build();
        eval.run(f);
    }
    return collect(f);
}

Result lammps(const std::string& dir, const std::string& name) {
    std::ifstream log(dir + "/" + name + ".stdout");
    std::string line;
    Result r{};
    while (std::getline(log, line)) {
        std::istringstream s(line);
        long step;
        if (line.find("         0  ") != 0 || !(s >> step))
            continue;
        double vol, evdwl, etail, ecoul, elong, pe, p[6];
        s >> vol >> evdwl >> etail >> ecoul >> elong >> pe;
        for (double& x : p)
            s >> x;
        r.e = pe;
        for (int k = 0; k < 6; ++k)
            r.w[k] = p[k] * vol / 68568.415;
        break;
    }
    std::ifstream force(dir + "/" + name + ".force");
    for (int k = 0; k < 9; ++k)
        std::getline(force, line);
    long id;
    double fx, fy, fz;
    while (force >> id >> fx >> fy >> fz)
        r.f[id] = {fx, fy, fz};
    return r;
}

int failures = 0;
void compare(const std::string& label, const Result& a, const Result& ref,
             double rel) {
    double fmax = 0, ferr = 0, wmax = 0, werr = 0;
    for (const auto& [tag, v] : ref.f)
        for (int k = 0; k < 3; ++k) {
            fmax = std::max(fmax, std::abs(v[k]));
            ferr = std::max(ferr, std::abs(a.f.at(tag)[k] - v[k]));
        }
    for (int k = 0; k < 6; ++k) {
        wmax = std::max(wmax, std::abs(ref.w[k]));
        werr = std::max(werr, std::abs(a.w[k] - ref.w[k]));
    }
    const double eerr = std::abs(a.e - ref.e);
    const double eg = 1e-7 + rel * std::abs(ref.e), fg = 1e-7 + rel * fmax,
                 wg = 1e-6 + rel * wmax;
    auto row = [&](const char* q, double x, double r, double err, double g) {
        const bool ok = err <= g;
        failures += !ok;
        std::cout << "| " << label << " | " << q << " | " << x << " | " << r
                  << " | " << err << " | " << g << " | "
                  << (ok ? "pass" : "FAIL") << " |\n";
    };
    row("E pair", a.e, ref.e, eerr, eg);
    row("F max err", fmax, fmax, ferr, fg);
    row("W max err", wmax, wmax, werr, wg);
}

int main(int argc, char** argv) {
    std::cout << std::setprecision(12);
    const cpu::Frame f = cpu::from_molpy(*molrs::read_mrec_frame(argv[1]));
    const auto rows = pair_rows(argv[2]);
    std::cout
        << "atoms " << f.nlocal() << " rows " << rows.size() << "\n"
        << "| Case | Observable | Value | Reference | Abs. error | Gate | "
           "Result |\n|---|---|---:|---:|---:|---:|---|\n";
    for (bool tail : {false, true}) {
        const std::string name = tail ? "ljtail" : "lj";
        const Result ref = lammps(argv[3], name);
        compare(name + " CUDA vs LAMMPS", run<true>(f, rows, tail, false), ref,
                1e-9);
        compare(name + " CPU vs LAMMPS", run<false>(f, rows, tail, false), ref,
                1e-9);
    }
    const Result cpu = run<false>(f, rows, true, true);
    // Both totals carry an Ewald sum (parity 1e-7 as test_energy_terms).
    compare("charged+tail CUDA vs CPU", run<true>(f, rows, true, true), cpu,
            1e-7);
    std::cout << "Failures: " << failures << "\n";
    return failures ? 1 : 0;
}
