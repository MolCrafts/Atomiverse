#include "atomiverse/cuda/scf/internal/ts_grid.cuh"
#include "atomiverse/cuda/scf/tkatchenko_scheffler.cuh"
#include <gtest/gtest.h>
#include <numbers>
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
TEST(TsGrid, EvaluateIntegratesSignedVolumeWithClippedUnitWeight) {
    // One centre, two artificial s functions and P00=1 give rho=exp(-r²).
    // The stockholder fraction is exactly one, and all translations cancel.
    using thrust::device_vector;
    ATV::cpu::Frame frame(1);
    frame.span(ATV::kAtom_atomic_number)[0] = 1;
    ATV::cuda::scf::RHF hf;
    ATV::cuda::scf::TkatchenkoScheffler ts(hf, .94, 20);
    ATV::cuda::scf::internal::TsGrid grid(frame, .94, 20);
    ATV::cuda::scf::SCFWorkspace w{};
    w.n = 2;
    w.n_occ = 1;
    w.natm = 1;
    w.n_shells = 2;
    w.n_prim = 1;
    w.device_sp_shells = true;
    device_vector<double> xyz(6, 0.), alpha(2, .5), coeff(2, 1.), eri(16, 0.),
        density(4, 0.), mo(4, 0.), eig(2, 0.);
    device_vector<int> zero(2, 0), shell(2, 0), charge(1, 1);
    shell[1] = 1;
    density[0] = 1.;
    mo[0] = 1.;
    mo[3] = 1.;
    eig[1] = 1.;
    w.C = mo.data().get();
    w.eig = eig.data().get();
    w.P = density.data().get();
    w.ERI = eri.data().get();
    w.d_atom_pos = w.d_shell_center = xyz.data().get();
    w.d_atom_Z = charge.data().get();
    w.d_shell_alpha = alpha.data().get();
    w.d_shell_coeff = coeff.data().get();
    w.d_shell_atom = w.d_shell_L = w.d_ao_cart = zero.data().get();
    w.d_ao_shell = shell.data().get();
    grid.prepare(w, nullptr);
    grid.evaluate(w);
    grid.retrieve(ts);
    ASSERT_EQ(ts.atoms.size(), 1u);
    EXPECT_NEAR(ts.atoms[0].volume * NeutralAtom(1).moment,
                4 * std::numbers::pi, 1e-7);
    for (int d = 0; d < 3; d++)
        EXPECT_DOUBLE_EQ(ts.correction.forces(0, d), 0.);
}
TEST(TsGrid, PrepareRejectsNonSpWorkspace) {
    ATV::cpu::Frame frame(1);
    frame.span(ATV::kAtom_atomic_number)[0] = 1;
    ATV::cuda::scf::internal::TsGrid grid(frame, .94, 20);
    EXPECT_THROW(grid.prepare({}, nullptr), std::invalid_argument);
}
} // namespace
