// Public fixed-charge E2 pins. See REFERENCE.md for cases.json and units.
#include <array>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

#ifdef GAUSSIAN_CUDA
#include "atomiverse/cuda/evaluate/evaluate.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/potentials/pair_gaussian_coul.cuh"
namespace backend = ATV::cuda;
using List = ATV::cuda::NeighborList;
#else
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/pair_gaussian_coul.h"

namespace backend = ATV::cpu;
using List = ATV::cpu::md::NeighborList<>;
#endif

using namespace ATV;

namespace {
struct Pin {
    const char* name;
    int first, second;
    double pair, diagonal;
    std::array<double, 3> force;
    std::array<double, 6> stress;
};

// Rounded once from pin_gaussian_coul.py. Site 1 has the opposite force.
constexpr Pin unequal{"unequal",
                      1,
                      2,
                      -3.70510595355314600484,
                      4.595701923328107593183,
                      {-0.7974122014568465649676, -0.5316081343045643766451,
                       -0.2658040671522821883225},
                      {-0.5980591510926349237257, -0.2658040671522821883225,
                       -0.06645101678807054708064, -0.3987061007284232824838,
                       -0.1993530503642116412419, -0.1329020335761410941613}};
constexpr Pin mixed{"mixed",
                    1,
                    0,
                    -4.099088238351303598264,
                    2.585082331872060521165,
                    {-1.126921909804934017829, -0.7512812732032893452193,
                     -0.3756406366016446726096},
                    {-0.8451914323537005133717, -0.3756406366016446726096,
                     -0.09391015915041116815241, -0.5634609549024670089144,
                     -0.2817304774512335044572, -0.1878203183008223363048}};
constexpr Pin reverse{"reverse",
                      0,
                      1,
                      -4.099088238351303598264,
                      1.148925480832026898296,
                      {-1.126921909804934017829, -0.7512812732032893452193,
                       -0.3756406366016446726096},
                      {-0.8451914323537005133717, -0.3756406366016446726096,
                       -0.09391015915041116815241, -0.5634609549024670089144,
                       -0.2817304774512335044572, -0.1878203183008223363048}};
constexpr Pin point{"point",
                    0,
                    0,
                    -5.772700700518946364743,
                    0.0,
                    {-4.948029171873382598352, -3.298686114582255065568,
                     -1.649343057291127532784},
                    {-3.711021878905036948764, -1.649343057291127532784,
                     -0.412335764322781883196, -2.474014585936691299176,
                     -1.237007292968345649588, -0.8246715286455637663919}};
constexpr Pin diffuse{
    "diffuse",
    3,
    0,
    -0.00006093097489129841751039,
    0.00003231352914840075651457,
    {-3.046548744493834738147e-15, -2.031032496329223158764e-15,
     -1.015516248164611579382e-15},
    {-2.28491155837037605361e-15, -1.015516248164611579382e-15,
     -2.538790620411528948456e-16, -1.523274372246917369073e-15,
     -7.616371861234586845367e-16, -5.077581240823057896911e-16}};
constexpr Pin cut{
    "cut", 1, 2, 0, 4.595701923328107593183, {0, 0, 0}, {0, 0, 0, 0, 0, 0}};
constexpr Pin outside{"outside",
                      1,
                      2,
                      0,
                      4.595701923328107593183,
                      {0, 0, 0},
                      {0.0, 0, 0, 0.0, 0.0, 0}};
constexpr Pin isolated{
    "isolated",        1, -1, 0, 2.585082331872060521165, {0, 0, 0},
    {0, 0, 0, 0, 0, 0}};

void check(const char* label, double actual, double expected) {
    double tol = expected == 0 ? 1e-12 : 1e-9 * std::abs(expected);
    if (!(std::abs(actual - expected) <= tol)) {
        std::fprintf(stderr, "%s: %.17g expected %.17g\n", label, actual,
                     expected);
        throw std::runtime_error("Gaussian pin mismatch");
    }
}

void run(const Pin& pin, int copies = 1, double dx = 0.75,
         bool crossing = false, bool empty = false) {
    const int size = pin.second < 0 ? 1 : 2;
    const std::vector<double> widths =
        empty ? std::vector<double>{} : std::vector<double>{-1, 0.8, 1.4, 1e-5};
    double off = 0;
    for (bool self : {false, true}) {
        cpu::Frame f(size * copies);
        f.box = cpu::Box::cubic(12);
        for (int i = 0; i < f.nlocal(); ++i) {
            const int cell = i / size;
            const bool first = i % size == 0;
            f.span(kAtom_tag)[i] = i;
            f.span(kAtom_mass)[i] = 1;
            f.span(kAtom_charge)[i] = first ? 0.75 : -0.5;
            f.span(kAtom_type)[i] = first ? pin.first : pin.second;
            f.span(kAtom_x)[i] = 1 + 4 * (cell % 3) + (first ? dx : 0);
            if (crossing)
                f.span(kAtom_x)[i] = first ? 0.25 : 11.5;
            f.span(kAtom_y)[i] =
                1 + 4 * (cell / 3 % 3) + (first && dx < 3 ? 0.5 : 0);
            f.span(kAtom_z)[i] =
                1 + 4 * (cell / 9) + (first && dx < 3 ? 0.25 : 0);
        }
        backend::Evaluate eval;
        eval.set_units("metal");
        eval.set_neighbor(List{3.0, 0.3});
        eval.set_evaluator(backend::PairGaussianCoul{3.0, widths, self});
        eval.build();
        eval.run(f);
        const double energy = f.meta.get(kEnergy);
        const double expected = copies * (pin.pair + (self ? pin.diagonal : 0));
        std::printf("{\"case\":\"%s\",\"copies\":%d,\"crossing\":%d,\"empty\":%"
                    "d,\"self\":%d,\"values\":[%.17g,%.17g",
                    pin.name, copies, crossing, empty, self, energy,
                    f.meta.get(kEnergyPair));
        check("energy", energy, expected);
        check("pair energy", f.meta.get(kEnergyPair), expected);
        if (self)
            check("self difference", energy - off, copies * pin.diagonal);
        else
            off = energy;
        std::vector<int> rows(size * copies, -1);
        for (int i = 0; i < f.nlocal(); ++i)
            rows.at(f.span(kAtom_tag)[i]) = i;
        for (int tag = 0; tag < size * copies; ++tag) {
            int i = rows[tag];
            if (i < 0)
                throw std::runtime_error("Missing tag");
            int k = 0;
            for (double value : {f.span(kAtom_fx)[i], f.span(kAtom_fy)[i],
                                 f.span(kAtom_fz)[i]}) {
                std::printf(",%.17g", value);
                check("force", value,
                      (tag % size == 0 ? 1 : -1) * pin.force[k++]);
            }
        }
        for (int k = 0; k < 6; ++k) {
            double value = f.meta.get(kStress)[k];
            std::printf(",%.17g", value);
            check("stress", value, copies * pin.stress[k]);
        }
        std::puts("]}");
    }
}
} // namespace

int main() {
    for (const auto& pin : {unequal, mixed, reverse, point, diffuse, isolated})
        run(pin);
    run(unequal, 17);
    run(unequal, 1, 0.75, true);
    run(point, 1, 0.75, false, true);
    run(cut, 1, 3.0);
    run(outside, 1, 3.125);
}
