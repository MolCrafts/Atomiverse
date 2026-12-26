#include "atomiverse/cuda/scf/internal/ts_grid.cuh"
#include <gtest/gtest.h>
namespace {
using ATV::cpu::scf::internal::NeutralAtom;
__global__ void sample(NeutralAtom::View v, NeutralAtom::Sample* output) {
    int i = threadIdx.x;
    double radii[] = {0., v.first, 1., v.last, v.last + 1.};
    output[i] = v.evaluate(radii[i]);
}
TEST(NeutralAtom, EvaluateMatchesCuspKnotsAndExterior) {
    for (int z : {1, 6, 8}) {
        NeutralAtom atom(z);
        thrust::device_vector<NeutralAtom::Sample> values(atom.samples.begin(),
                                                          atom.samples.end()),
            out(5);
        thrust::device_vector<double> tangent = atom.tangents;
        auto view = atom.view();
        view.samples = values.data().get();
        view.tangents = tangent.data().get();
        sample<<<1, 5>>>(view, out.data().get());
        int i = 0;
        for (double r : {0., atom.first, 1., atom.last, atom.last + 1.}) {
            NeutralAtom::Sample actual = out[i++];
            auto ref = atom.evaluate(r);
            EXPECT_NEAR(actual.density, ref.density, 1e-13);
            EXPECT_NEAR(actual.slope, ref.slope, 1e-12);
        }
    }
}
TEST(TsGrid, PrepareRejectsNonSpWorkspace) {
    ATV::cpu::Frame frame(1);
    frame.span(ATV::kAtom_atomic_number)[0] = 1;
    ATV::cuda::scf::internal::TsGrid grid(frame, .94, 20);
    EXPECT_THROW(grid.prepare({}, nullptr), std::invalid_argument);
}
} // namespace
