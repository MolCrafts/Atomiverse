/// @file regressions/forcefield/pcff-nemd/cuda_bonded_27589.cpp
/// @brief REGRESSION: system 27589 class2 bond, angle, dihedral and improper
///        on CUDA against the same-rows CPU styles (term energy, forces by
///        tag, virial) and against the x86 LAMMPS label single point (term
///        energies). See REFERENCE.md.
///
/// Out-of-library consumer, one flat main(). argv: frame.mrec (from
/// export_mrec.py) rows.txt (from export_class2_rows.py) full.stdout (from
/// full.in, case full).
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
#include "atomiverse/cpu/potentials/class2/angle_class2.h"
#include "atomiverse/cpu/potentials/class2/bond_class2.h"
#include "atomiverse/cpu/potentials/class2/dihedral_class2.h"
#include "atomiverse/cpu/potentials/class2/improper_class2.h"
#include "atomiverse/cuda/evaluate/evaluate.cuh"
#include "atomiverse/cuda/potentials/class2/angle_class2.cuh"
#include "atomiverse/cuda/potentials/class2/bond_class2.cuh"
#include "atomiverse/cuda/potentials/class2/dihedral_class2.cuh"
#include "atomiverse/cuda/potentials/class2/improper_class2.cuh"
#include "atomiverse/molpy.hpp"

using namespace ATV;

struct Rows {
    std::vector<BondClass2Coeff> bond;
    std::vector<AngleClass2Coeff> angle;
    std::vector<DihedralClass2Coeff> dihedral;
    std::vector<ImproperClass2Coeff> improper;
};

Rows read_rows(const std::string& path) {
    Rows r;
    std::ifstream in(path);
    std::string line;
    while (std::getline(in, line)) {
        std::istringstream s(line);
        std::string name;
        int id;
        s >> name >> id;
        std::vector<double> v;
        for (double x; s >> x;)
            v.push_back(x);
        if (name == "BondClass2")
            r.bond.push_back({id, v[0], v[1], v[2], v[3]});
        else if (name == "AngleClass2")
            r.angle.push_back({id, v[0], v[1], v[2], v[3], v[4], v[5], v[6],
                               v[7], v[8], v[9], v[10]});
        else if (name == "ImproperClass2")
            r.improper.push_back(
                {id, v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]});
        else {
            auto t = [&](int k) {
                return std::array<double, 3>{v[k], v[k + 1], v[k + 2]};
            };
            r.dihedral.push_back({id, t(0), t(3), t(6), v[9], t(10), t(13),
                                  v[16], v[17], t(18), t(21), v[24], v[25],
                                  v[26], v[27], v[28], v[29], v[30], v[31]});
        }
    }
    return r;
}

struct Result {
    double e;
    std::array<double, 6> w;
    std::map<long, std::array<double, 3>> f;
};

Result collect(const cpu::Frame& f, const MetaKey<double>& term) {
    Result r{f.meta.get(term), {}, {}};
    for (int k = 0; k < 6; ++k)
        r.w[k] = f.meta.get(kStress)[k];
    for (int i = 0; i < f.nlocal(); ++i)
        r.f[long(f.span(kAtom_tag)[i])] = {
            f.span(kAtom_fx)[i], f.span(kAtom_fy)[i], f.span(kAtom_fz)[i]};
    return r;
}

template <class Style, class Eval>
Result run(cpu::Frame f, Style style, const MetaKey<double>& term) {
    Eval eval;
    eval.set_units("real");
    eval.set_evaluator(std::move(style));
    eval.build();
    eval.run(f);
    return collect(f, term);
}

int failures = 0;
void row(const std::string& label, const char* q, double x, double r,
         double err, double g) {
    const bool ok = err <= g;
    failures += !ok;
    std::cout << "| " << label << " | " << q << " | " << x << " | " << r
              << " | " << err << " | " << g << " | " << (ok ? "pass" : "FAIL")
              << " |\n";
}

void compare(const std::string& label, const Result& a, const Result& ref,
             double lammps) {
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
    row(label + " CUDA vs CPU", "E", a.e, ref.e, std::abs(a.e - ref.e),
        1e-7 + 1e-9 * std::abs(ref.e));
    row(label + " CUDA vs CPU", "F max err", fmax, fmax, ferr,
        1e-7 + 1e-9 * fmax);
    row(label + " CUDA vs CPU", "W max err", wmax, wmax, werr,
        1e-6 + 1e-9 * wmax);
    row(label + " CUDA vs LAMMPS", "E", a.e, lammps, std::abs(a.e - lammps),
        1e-7 + 1e-9 * std::abs(lammps));
}

int main(int argc, char** argv) {
    std::cout << std::setprecision(12);
    const cpu::Frame f = cpu::from_molpy(*molrs::read_mrec_frame(argv[1]));
    const Rows rows = read_rows(argv[2]);
    std::map<std::string, double> lammps;
    {
        const char* cols[] = {"step",   "vol",    "density", "temp",
                              "press",  "ke",     "etotal",  "ebond",
                              "eangle", "edihed", "eimp"};
        std::ifstream log(argv[3]);
        std::string line;
        while (std::getline(log, line)) {
            std::istringstream s(line);
            long step;
            if (line.find("         0 ") != 0 || !(s >> step))
                continue;
            lammps["step"] = step;
            for (int k = 1; k < 11; ++k)
                s >> lammps[cols[k]];
            break;
        }
    }
    std::cout
        << "rows " << rows.bond.size() << ' ' << rows.angle.size() << ' '
        << rows.dihedral.size() << ' ' << rows.improper.size() << "\n"
        << "| Case | Observable | Value | Reference | Abs. error | Gate | "
           "Result |\n|---|---|---:|---:|---:|---:|---|\n";
    compare("bond",
            run<cuda::BondClass2, cuda::Evaluate>(
                f, cuda::BondClass2(rows.bond), kEnergyBond),
            run<cpu::BondClass2, cpu::Evaluate>(f, cpu::BondClass2(rows.bond),
                                                kEnergyBond),
            lammps["ebond"]);
    compare("angle",
            run<cuda::AngleClass2, cuda::Evaluate>(
                f, cuda::AngleClass2(rows.angle), kEnergyAngle),
            run<cpu::AngleClass2, cpu::Evaluate>(
                f, cpu::AngleClass2(rows.angle), kEnergyAngle),
            lammps["eangle"]);
    compare("dihedral",
            run<cuda::DihedralClass2, cuda::Evaluate>(
                f, cuda::DihedralClass2(rows.dihedral), kEnergyDihedral),
            run<cpu::DihedralClass2, cpu::Evaluate>(
                f, cpu::DihedralClass2(rows.dihedral), kEnergyDihedral),
            lammps["edihed"]);
    compare("improper",
            run<cuda::ImproperClass2, cuda::Evaluate>(
                f, cuda::ImproperClass2(rows.improper), kEnergyImproper),
            run<cpu::ImproperClass2, cpu::Evaluate>(
                f, cpu::ImproperClass2(rows.improper), kEnergyImproper),
            lammps["eimp"]);
    std::cout << "Failures: " << failures << "\n";
    return failures ? 1 : 0;
}
