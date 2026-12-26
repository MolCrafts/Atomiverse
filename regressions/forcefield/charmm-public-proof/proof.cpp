// Public single-point client. Each line contains id style side count,
// followed by count (type x y z) tuples in tag order and style parameters.
#include <algorithm>
#include <array>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <numbers>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifdef RADIAL_CUDA
#include "atomiverse/cuda/evaluate/evaluate.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/potentials/angle_cosine.cuh"
#include "atomiverse/cuda/potentials/bond_fene.cuh"
#include "atomiverse/cuda/potentials/dihedral_multi_harmonic.cuh"
#include "atomiverse/cuda/potentials/pair_born.cuh"
#include "atomiverse/cuda/potentials/pair_lj_cut.cuh"
#include "atomiverse/cuda/potentials/periodic_torsion.cuh"

namespace backend = ATV::cuda;
using List = ATV::cuda::NeighborList;
#else
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/angle_cosine.h"
#include "atomiverse/cpu/potentials/bond_fene.h"
#include "atomiverse/cpu/potentials/dihedral_charmm.h"
#include "atomiverse/cpu/potentials/dihedral_multi_harmonic.h"
#include "atomiverse/cpu/potentials/pair_born.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"

namespace backend = ATV::cpu;
using List = ATV::cpu::md::NeighborList<>;
#endif

using namespace ATV;

namespace {

void sample(const std::string& id, std::istream& input, bool timing) {
    std::string style;
    double side;
    int n;
    input >> style >> side >> n;
    if (n < 2 || n > 5 || side <= 0)
        throw std::invalid_argument(
            "Expected a positive cubic cell with 2–5 atoms");

    const int width = timing ? 4 : 1;
    const int cells = width * width * width;
    cpu::Frame f(n * cells);
    f.box = cpu::Box::cubic(side * width);
    int types = 1;
    for (int a = 0; a < n; ++a) {
        int type;
        double x, y, z;
        input >> type >> x >> y >> z;
        if (type < 1 || type > 2)
            throw std::invalid_argument("Expected atom type 1 or 2");
        types = std::max(types, type);
        for (int c = 0; c < cells; ++c) {
            const int i = c * n + a;
            f.span(kAtom_tag)[i] = i + 1;
            f.span(kAtom_type)[i] = type;
            f.span(kAtom_mass)[i] = 1;
            f.span(kAtom_x)[i] = x + side * (c % width);
            f.span(kAtom_y)[i] = y + side * ((c / width) % width);
            f.span(kAtom_z)[i] = z + side * (c / (width * width));
        }
    }
    f.clear_tag_index();
    f.rebuild_tag_index(0, f.nlocal());
    backend::Evaluate eval;
    eval.set_units("metal");
    eval.enable_profiling(ProfileLevel::off);
    if (style == "charmm" || style == "opls") {
        if (n != 4)
            throw std::invalid_argument("Expected one torsion");
        for (int i = 1; i <= f.nlocal(); i += n)
            f.add_dihedral(i, i + 1, i + 2, i + 3, 0);
        if (style == "charmm") {
            double k, degrees, weight;
            int multiplicity;
            input >> k >> multiplicity >> degrees >> weight;
            if (weight != 0)
                throw std::invalid_argument("Expected zero CHARMM pair weight");
            eval.set_evaluator(backend::DihedralCharmm{
                {k}, {multiplicity}, {degrees * std::numbers::pi / 180}});
        } else {
            double k1, k2, k3, k4;
            input >> k1 >> k2 >> k3 >> k4;
            // Expand OPLS's half-weighted alternating Fourier terms in cos(phi).
            eval.set_evaluator(backend::DihedralMultiHarmonic{
                {{(k1 + k3) / 2 + k2, (k1 - 3 * k3) / 2, 4 * k4 - k2, 2 * k3,
                  -4 * k4}}});
        }
    } else if (style == "fene") {
        double k, r0, epsilon, sigma;
        input >> k >> r0 >> epsilon >> sigma;
        if (n != 2 || epsilon != 0 || sigma <= 0)
            throw std::invalid_argument("Expected one pure FENE bond");
        for (int i = 1; i <= f.nlocal(); i += n)
            f.add_bond(i, i + 1, 0);
        eval.set_evaluator(backend::BondFene{{k}, {r0}});
    } else if (style == "cosine") {
        double k;
        input >> k;
        if (n != 3)
            throw std::invalid_argument("Expected one angle");
        for (int i = 1; i <= f.nlocal(); i += n)
            f.add_angle(i, i + 1, i + 2, 0);
        eval.set_evaluator(backend::AngleCosine{{k}});
    } else if (style == "r4") {
        double strength, sigma, rc, w12, w13, w14;
        int bond_count;
        input >> strength >> sigma >> rc >> w12 >> w13 >> w14 >> bond_count;
        if (bond_count < 0 || bond_count >= n)
            throw std::invalid_argument("Invalid chain bond count");
        if (bond_count) {
            for (int i = 1; i <= f.nlocal(); i += n)
                for (int j = i; j < i + bond_count; ++j)
                    f.add_bond(j, j + 1, 0);
            f.build_special_list();
        }
        eval.set_neighbor(List{rc, 0.3});
        eval.set_evaluator(
            backend::PairLJCut{{{1, 1, 0, sigma}, {2, 2, 0, sigma}}, rc}
                .set_r4_attraction({{1, 1, strength, sigma, rc}})
                .set_special_bonds(w12, w13, w14));
    } else if (style == "born") {
        double rc;
        bool shift, tail;
        input >> rc >> shift >> tail;
        std::vector<backend::BornTypeCoeff> coeffs;
        for (int i = 1; i <= types; ++i)
            for (int j = i; j <= types; ++j) {
                auto& row = coeffs.emplace_back();
                row.type_i = i;
                row.type_j = j;
                input >> row.A >> row.rho >> row.sigma >> row.C >> row.D;
            }
        eval.set_neighbor(List{rc, 0.3});
        eval.set_evaluator(backend::PairBorn{std::move(coeffs), rc}
                               .set_energy_shift(shift)
                               .set_tail_correction(tail));
    } else
        throw std::invalid_argument("Unknown style " + style);
    if (!input.eof() && !(input >> std::ws).eof())
        throw std::invalid_argument("Unexpected extra parameters");

    eval.build();
    eval.run(f);
    std::cout << "{\"id\":" << std::quoted(id);
    if (timing) {
        using Clock = std::chrono::steady_clock;
        std::array<double, 9> ms;
        for (auto& t : ms) {
            const auto start = Clock::now();
            eval.run(f);
            t = std::chrono::duration<double, std::milli>(Clock::now() - start)
                    .count();
        }
        std::sort(ms.begin(), ms.end());
        std::cout << ",\"natoms\":" << f.nlocal()
                  << ",\"median_ms\":" << ms[ms.size() / 2] << "}\n";
        return;
    }

    std::vector<int> rows(n, -1);
    for (int i = 0; i < f.nlocal(); ++i)
        rows.at(f.span(kAtom_tag)[i] - 1) = i;
    std::cout << ",\"tags\":[";
    for (int i = 0; i < n; ++i) {
        if (rows[i] < 0)
            throw std::runtime_error("Missing owned tag");
        std::cout << (i ? "," : "") << f.span(kAtom_tag)[rows[i]];
    }
    std::cout << "],\"energy\":" << f.meta.get(kEnergy) << ",\"forces\":[";
    for (int i = 0; i < n; ++i) {
        const int r = rows[i];
        std::cout << (i ? "," : "") << '[' << f.span(kAtom_fx)[r] << ','
                  << f.span(kAtom_fy)[r] << ',' << f.span(kAtom_fz)[r] << ']';
    }
    std::cout << "],\"virial\":[";
    for (int i = 0; i < 6; ++i)
        std::cout << (i ? "," : "") << f.meta.get(kStress)[i];
    std::cout << "]}\n";
}
} // namespace

int main(int argc, char** argv) {
    if (argc > 2 || (argc == 2 && std::string(argv[1]) != "--time")) {
        std::cerr << "Usage: proof [--time]\n";
        return 2;
    }
    std::cout << std::setprecision(17);
    std::string line;
    while (std::getline(std::cin, line)) {
        std::istringstream input(line);
        std::string id;
        if (!(input >> id))
            continue;
        try {
            input.exceptions(std::ios::failbit | std::ios::badbit);
            sample(id, input, argc == 2);
        } catch (const std::exception& error) {
            std::cerr << id << ": " << error.what() << '\n';
            return 1;
        }
    }
}
