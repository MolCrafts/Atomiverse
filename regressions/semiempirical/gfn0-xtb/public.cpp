// Standalone GFN0 public-driver comparison. See REFERENCE.md for pin format.
#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/semiempirical/gfn0.h"

using namespace ATV;

namespace {
constexpr double ev = 27.211386245988;
constexpr double bohr = 0.52917726;
struct Atom {
    double q;
    std::array<double, 3> gradient;
};

bool compare(const std::filesystem::path& dir) {
    std::ifstream xyz(dir / "mol.xyz"), pin(dir / "xtb-6.8.0.pin");
    std::string program, version, name, line;
    int n, count, charge;
    double energy;
    if (!(xyz >> n)
        || !(pin >> program >> version >> name >> count >> charge >> energy)
        || n <= 0 || n != count || name != dir.filename() || program != "xtb"
        || version != "6.8.0")
        throw std::runtime_error("Invalid geometry or pin in " + dir.string());
    std::getline(xyz, line);
    std::getline(xyz, line);
    cpu::Frame f(n);
    f.box = cpu::Box::cubic(30);
    const std::map<std::string, int> z{{"H", 1}, {"C", 6}, {"N", 7}, {"O", 8}};
    std::vector<Atom> atoms(n);
    for (int i = 0; i < n; ++i) {
        std::string symbol, expected;
        auto& a = atoms[i];
        if (!(xyz >> symbol >> f.span(kAtom_x)[i] >> f.span(kAtom_y)[i]
              >> f.span(kAtom_z)[i])
            || !(pin >> expected >> a.q >> a.gradient[0] >> a.gradient[1]
                 >> a.gradient[2])
            || symbol != expected)
            throw std::runtime_error("Invalid atom in " + name);
        f.span(kAtom_atomic_number)[i] = z.at(symbol);
        f.span(kAtom_tag)[i] = i + 1;
    }
    bool passed = true;
    const double x = f.span(kAtom_x)[0];
    for (bool forces : {false, true}) {
        bool ok = true;
        cpu::Evaluate eval;
        eval.set_units("metal");
        cpu::semiempirical::GFN0 method(charge);
        method.with_forces = forces;
        eval.on(evaluate::Phase::evaluate).add(std::move(method));
        eval.build();
        f.span(kAtom_x)[0] = x + 0.05;
        eval.run(f);
        const double displaced = f.meta.get(kEnergy);
        f.span(kAtom_x)[0] = x;
        eval.run(f);
        const double result = f.meta.get(kEnergy);
        double sum = 0, maxq = 0, maxf = 0;
        std::array<double, 3> net{};
        ok &= std::isfinite(displaced) && displaced != result
              && std::abs(result - energy * ev) <= 1e-3;
        if (name == "ch3oh_gfn0")
            ok &= std::abs(result + 7.597234498685 * ev) <= 1e-3;
        if (name == "h2o_gfn0_offeq_grad") {
            ok &= std::abs(result + 4.366816412151 * ev) <= 1e-3;
            if (forces)
                ok &= std::abs(f.span(kAtom_fx)[0] - 0.017871801258) <= 1e-4
                      && std::abs(f.span(kAtom_fy)[1] + 0.176998634239) <= 1e-4;
        }
        for (int i = 0; i < n; ++i) {
            const double q = f.span(kAtom_charge)[i];
            sum += q;
            const double dq = std::abs(q - atoms[i].q);
            ok &= dq <= 1e-7;
            maxq = std::max(maxq, dq);
            int k = 0;
            std::cout << name << " atom " << i + 1 << " q " << q << " F";
            for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz}) {
                const double value = f.span(key)[i];
                std::cout << ' ' << value;
                net[k] += value;
                const double df = std::abs(
                    value + (forces ? atoms[i].gradient[k] * ev / bohr : 0));
                ok &= df <= (forces ? 1e-4 : 0);
                maxf = std::max(maxf, df);
                ++k;
            }
            std::cout << '\n';
        }
        ok &= std::abs(sum - charge) <= 1e-10;
        for (double v : net)
            ok &= std::abs(v) <= 1e-9;
        passed &= ok;
        std::cout << "xtb " << version << ' ' << name << " forces " << forces
                  << " E " << result << " dE " << result - energy * ev
                  << " max_dq " << maxq << " max_dF " << maxf << " ok " << ok
                  << '\n';
    }
    return passed;
}
} // namespace

int main(int argc, char** argv) {
    std::cout << std::setprecision(16);
    bool ok = argc > 1;
    for (int i = 1; i < argc; ++i)
        ok &= compare(argv[i]);
    return ok ? 0 : 1;
}
