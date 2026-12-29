#include "atomiverse/cpu/potentials/pair_mie_cut.h"
#include "atomiverse/cuda/potentials/pair_mie_cut.cuh"
#include "radial_helpers.h"

TEST(PairMieCut, LaunchMatchesCpu)
{
    using namespace ATV;
    radial::compare(cpu::PairMieCut{1, 1, 12, 6, 3}, cuda::PairMieCut{1, 1, 12, 6, 3});
    const std::map<std::pair<int, int>, std::vector<double>> coeffs{{{0, 0}, {1, 1, 13.5, 5.25}},
                                                                    {{1, 1}, {0.8, 0.95, 10.2, 6.3}}};
    radial::compare(cpu::PairMieCut{coeffs, 3, "geometric", true}, cuda::PairMieCut{coeffs, 3, "geometric", true},
                    [](cpu::Frame& f) { f.span(kAtom_type)[1] = 1; });
}
