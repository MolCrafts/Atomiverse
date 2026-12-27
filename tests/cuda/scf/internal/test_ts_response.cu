#include "atomiverse/cuda/scf/internal/ts_response.cuh"
#include <gtest/gtest.h>
namespace {
class TsResponse : public testing::Test {
  protected:
    thrust::device_vector<double> coefficients{std::vector<double>{1, 0, 0, 1}};
    thrust::device_vector<double> eigenvalues{std::vector<double>{-1, .5}};
    thrust::device_vector<double> integrals =
        thrust::device_vector<double>(16, .25);
    thrust::device_vector<double> potential{
        std::vector<double>{.25, .5, .5, 0}};
    ATV::cuda::scf::SCFWorkspace w{};
    ATV::cuda::scf::internal::TsResponse response;
    void SetUp() override {
        w.n = 2;
        w.n_occ = 1;
        w.C = coefficients.data().get();
        w.eig = eigenvalues.data().get();
        w.ERI = integrals.data().get();
        response.prepare(w, nullptr);
    }
};
TEST_F(TsResponse, SolveIncludesInducedFockAndOverlap) {
    // K=4J-K1-K2=.5, gap=1.5 and g=2 give z=1. The occupied
    // overlap weight is 2*(V00+G(D)00)=2*(.25-.125).
    response.solve(w, potential.data().get());
    response.check();
    EXPECT_DOUBLE_EQ(response.density[1], -.5);
    EXPECT_DOUBLE_EQ(response.density[2], -.5);
    EXPECT_DOUBLE_EQ(response.overlap[0], .25);
    EXPECT_DOUBLE_EQ(response.overlap[1], .5);
    EXPECT_DOUBLE_EQ(response.overlap[2], .5);
}
TEST_F(TsResponse, SolveRetainsMetricTermForZeroOrbitalRhs) {
    potential[1] = 0;
    potential[2] = 0;
    response.solve(w, potential.data().get());
    response.check();
    EXPECT_DOUBLE_EQ(response.density[1], 0.);
    EXPECT_DOUBLE_EQ(response.overlap[0], .5);
}
TEST_F(TsResponse, CheckRejectsSingularHessian) {
    eigenvalues[1] = -1.5;
    response.solve(w, potential.data().get());
    EXPECT_THROW(response.check(), std::runtime_error);
}
} // namespace
