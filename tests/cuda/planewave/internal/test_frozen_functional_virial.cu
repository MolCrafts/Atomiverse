/// @file tests/cuda/planewave/internal/test_frozen_functional_virial.cu
/// @brief Unit tests of the device free functions of
///        cuda/planewave/internal/frozen_functional_virial.cuh:
///        `classify_frozen_spin_domain` (which spin densities the native
///        frozen-functional path may qualify) and `certify_frozen_derivatives`
///        (which force/stress candidates may be published). No SCF.
#include "atomiverse/core/units.h"
#include "atomiverse/electronic/smearing.h"
#include "atomiverse/cuda/planewave/internal/frozen_functional_virial.cuh"
#include <algorithm>
#include <array>
#include <atomiverse/cuda/device/compat/cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <gtest/gtest.h>
#include <limits>
#include <stdexcept>
#include <vector>
namespace {
namespace d = ATV::cuda::pw::internal;
constexpr int nr = 65;
struct Input {
    std::vector<double> rho[2];
    std::vector<double> gradient[2][3];
    bool gga = true;
    Input() {
        rho[0].assign(nr, .2);
        rho[1].assign(nr, .1);
        for (int s = 0; s < 2; ++s)
            for (int a = 0; a < 3; ++a)
                gradient[s][a].assign(nr, (s ? -.7 : 1.) * (a + 1) * .01);
    }
};
struct Resources {
    cudaStream_t stream = nullptr;
    std::vector<void*> pointers;
    Resources() {
        if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking)
            != cudaSuccess)
            throw std::runtime_error("domain stream");
    }
    ~Resources() {
        if (stream)
            cudaStreamSynchronize(stream);
        for (void* p : pointers)
            cudaFree(p);
        if (stream)
            cudaStreamDestroy(stream);
    }
    template <class T>
    T* allocate(std::size_t n) {
        T* p = nullptr;
        if (cudaMalloc(&p, n * sizeof(T)) != cudaSuccess)
            throw std::runtime_error("domain cold allocation");
        try {
            pointers.push_back(p);
        } catch (...) {
            cudaFree(p);
            throw;
        }
        return p;
    }
    double* upload(const std::vector<double>& v) {
        auto* p = allocate<double>(v.size());
        if (cudaMemcpyAsync(p, v.data(), v.size() * sizeof(double),
                            cudaMemcpyHostToDevice, stream)
            != cudaSuccess)
            throw std::runtime_error("domain cold upload");
        return p;
    }
};
d::FrozenSpinDomainStatus classify(Input input, bool invalid_shape = false) {
    d::FrozenSpinDomainStatus result{{-7., -8.}, -9., 99u, 77u};
    Resources resources;
    d::FrozenSpinDomainInput view{};
    view.count = nr;
    view.gga = input.gga;
    for (int s = 0; s < 2; ++s) {
        view.rho[s] = resources.upload(input.rho[s]);
        for (int a = 0; a < 3; ++a)
            if (input.gga)
                view.gradient[s][a] = resources.upload(input.gradient[s][a]);
    }
    auto* output = resources.allocate<d::FrozenSpinDomainStatus>(1);
    if (cudaMemcpyAsync(output, &result, sizeof(result), cudaMemcpyHostToDevice,
                        resources.stream)
        != cudaSuccess)
        throw std::runtime_error("domain cold sentinel upload");
    if (invalid_shape) {
        view.count = 0;
        EXPECT_THROW(
            d::classify_frozen_spin_domain(view, output, resources.stream),
            std::invalid_argument);
    } else
        d::classify_frozen_spin_domain(view, output, resources.stream);
    if (cudaMemcpyAsync(&result, output, sizeof(result), cudaMemcpyDeviceToHost,
                        resources.stream)
            != cudaSuccess
        || cudaStreamSynchronize(resources.stream) != cudaSuccess)
        throw std::runtime_error("domain result boundary");
    return result;
}
// The sentinel written by `classify` is a positional aggregate of this layout.
static_assert(sizeof(d::FrozenSpinDomainStatus) == 32);
void checked(cudaError_t s) {
    if (s != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(s));
}
struct CertificateResources {
    cudaStream_t stream = nullptr;
    std::vector<void*> p;
    CertificateResources() {
        checked(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    }
    ~CertificateResources() {
        if (stream)
            cudaStreamSynchronize(stream);
        for (auto* q : p)
            cudaFree(q);
        if (stream)
            cudaStreamDestroy(stream);
    }
    template <class T>
    T* alloc(std::size_t n) {
        T* q = nullptr;
        checked(cudaMalloc(&q, n * sizeof(T)));
        p.push_back(q);
        return q;
    }
};
} // namespace

TEST(FrozenFunctionalVirial, FillFinalFdSharesMuAndRetainsSpinTails) {
    Resources gpu;
    d::FinalFdStatus outcome{};
    const std::vector<double> spectrum{-201., -200., -37., -1., 1., 37., 200., 201.};
    std::vector<double> occupations(8);
    auto* status = gpu.allocate<d::FinalFdStatus>(1);
    auto* weights = gpu.allocate<double>(8);
    d::fill_final_fd({gpu.upload(spectrum), 8}, 4, 2, 4, 1., {weights, 8}, status, gpu.stream);
    ASSERT_EQ(cudaMemcpyAsync(&outcome, status, sizeof(outcome), cudaMemcpyDeviceToHost, gpu.stream), cudaSuccess);
    ASSERT_EQ(cudaMemcpyAsync(occupations.data(), weights, 8 * sizeof(double), cudaMemcpyDeviceToHost, gpu.stream), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(gpu.stream), cudaSuccess);
    EXPECT_EQ(outcome.converged, 1);
    EXPECT_DOUBLE_EQ(outcome.mu_ha, 0.);
    EXPECT_NEAR(outcome.electrons, 4., 1e-10);
    EXPECT_NEAR(occupations[4], 1. / (1. + std::exp(1.)), 1e-15);
    EXPECT_NEAR(occupations[5] * std::exp(37.), 1., 1e-14);
    EXPECT_NEAR(occupations[6] * std::exp(200.), 1., 1e-14);
    EXPECT_EQ(occupations[7], 0.);
    EXPECT_NEAR(outcome.entropy,
                2 * (std::log1p(std::exp(-1.)) + occupations[4]), 1e-14);
}

TEST(FrozenFunctionalVirial, FillFinalFdRejectsInvalidSpinCapacityBeforeWrite) {
    Resources gpu;
    auto* status = gpu.allocate<d::FinalFdStatus>(1);
    const std::vector<double> spectrum{-.1, .2};
    auto* levels = gpu.upload(spectrum);
    std::vector<double> occupations(2, -1.);
    auto* weights = gpu.upload(occupations);
    EXPECT_THROW(d::fill_final_fd({levels, 2}, 1, 2, 3, .01, {weights, 2}, status, gpu.stream),
                 std::runtime_error);
    EXPECT_THROW(d::fill_final_fd({levels, 1}, 1, 2, 1, .01, {weights, 2}, status, gpu.stream),
                 std::runtime_error);
    ASSERT_EQ(cudaMemcpyAsync(occupations.data(), weights, 2 * sizeof(double), cudaMemcpyDeviceToHost, gpu.stream), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(gpu.stream), cudaSuccess);
    EXPECT_EQ(occupations, std::vector<double>(2, -1.));
}

TEST(FrozenFunctionalVirial, FillFinalFdMatchesCpuAcrossStridedSpinSpectra) {
    constexpr int bands = 301, count = 2 * bands;
    std::vector<double> levels(count), weights(count, 1.), actual(count);
    for (int index = 0; index < count; ++index)
        levels[index] = .003 * (index % bands) + (index < bands ? -.4 : -.25);
    constexpr auto kind = ATV::electronic::Smearing::fermi_dirac;
    const double mu = ATV::electronic::find_fermi_level(levels, weights, 245, .01, kind, 1, 1);
    const auto expected = ATV::electronic::fill_occupations(levels, weights, mu, .01, kind, 1, 1);
    Resources gpu;
    auto* status = gpu.allocate<d::FinalFdStatus>(1);
    auto* occupations = gpu.allocate<double>(count);
    d::fill_final_fd({gpu.upload(levels), count}, bands, 2, 245, .01,
                     {occupations, count}, status, gpu.stream);
    d::FinalFdStatus result{};
    ASSERT_EQ(cudaMemcpyAsync(&result, status, sizeof(result), cudaMemcpyDeviceToHost, gpu.stream), cudaSuccess);
    ASSERT_EQ(cudaMemcpyAsync(actual.data(), occupations, count * sizeof(double), cudaMemcpyDeviceToHost, gpu.stream), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(gpu.stream), cudaSuccess);
    ASSERT_EQ(result.converged, 1);
    EXPECT_NEAR(result.mu_ha, mu, 1e-12);
    EXPECT_NEAR(result.electrons, 245., 1e-10);
    EXPECT_NEAR(result.entropy, expected.entropy, 1e-10);
    for (int index = 0; index < count; ++index)
        EXPECT_NEAR(actual[index], expected.occ[index], 1e-11) << index;
}

TEST(FrozenFunctionalVirial, ClassifyFrozenSpinDomainAcceptsInteriorDensity) {
    Input interior;
    auto r = classify(interior);
    EXPECT_EQ(r.finite, 1u);
    EXPECT_EQ(r.violations, 0u);
    EXPECT_DOUBLE_EQ(r.minimum[0], .2);
    EXPECT_DOUBLE_EQ(r.minimum[1], .1);
    EXPECT_NEAR(r.max_abs_zeta, 1. / 3., 1e-15);
    interior.gga = false;
    r = classify(interior);
    EXPECT_EQ(r.finite, 1u);
    EXPECT_EQ(r.violations, 0u);
}

// A literal PSD orbital density |0.1*sin(2*pi*x)|^2 has legitimate nodes.
// The classifier rejects its regulated domain; this does not qualify that
// domain's point derivative or numerical strain law.
TEST(FrozenFunctionalVirial, ClassifyFrozenSpinDomainFlagsOrbitalNodes) {
    Input node;
    for (int i = 0; i < nr; ++i) {
        double x = double(i) / (nr - 1),
               s = std::sin(2 * 3.14159265358979323846 * x);
        node.rho[1][i] = .01 * s * s;
        for (int a = 0; a < 3; ++a) {
            node.gradient[0][a][i] = 0;
            node.gradient[1][a][i] =
                a == 0 ? .02 * 3.14159265358979323846
                             * std::sin(4 * 3.14159265358979323846 * x)
                       : 0;
        }
    }
    auto r = classify(node);
    EXPECT_EQ(r.finite, 1u);
    EXPECT_NE(r.violations & 1u, 0u);
    EXPECT_NE(r.violations & 4u, 0u);
}

TEST(FrozenFunctionalVirial, ClassifyFrozenSpinDomainFlagsNegativeSpinDensity) {
    Input negative;
    negative.rho[1].back() = -.01;
    auto r = classify(negative);
    EXPECT_EQ(r.finite, 1u);
    EXPECT_NE(r.violations & 1u, 0u);
    EXPECT_DOUBLE_EQ(r.minimum[1], -.01);
}

TEST(FrozenFunctionalVirial, ClassifyFrozenSpinDomainFlagsDensityBelowCutoff) {
    Input cutoff;
    cutoff.rho[0].back() = 4e-13;
    cutoff.rho[1].back() = 4e-13;
    auto r = classify(cutoff);
    EXPECT_EQ(r.finite, 1u);
    EXPECT_NE(r.violations & 2u, 0u);
}

// Both spins are above their floor, yet finite precision reaches the zeta
// endpoint. Positive density alone is insufficient for native qualification.
TEST(FrozenFunctionalVirial, ClassifyFrozenSpinDomainFlagsZetaEndpoint) {
    Input endpoint;
    endpoint.rho[0].back() = 1e6;
    endpoint.rho[1].back() = 1e-12;
    auto r = classify(endpoint);
    EXPECT_EQ(r.finite, 1u);
    EXPECT_EQ(r.violations & 1u, 0u);
    EXPECT_NE(r.violations & 4u, 0u);
}

TEST(FrozenFunctionalVirial, ClassifyFrozenSpinDomainFlagsNonfiniteInput) {
    Input invalid;
    invalid.rho[0].back() = std::numeric_limits<double>::quiet_NaN();
    auto r = classify(invalid);
    EXPECT_EQ(r.finite, 0u);
    invalid = Input{};
    invalid.gradient[1][2].back() = std::numeric_limits<double>::infinity();
    r = classify(invalid);
    EXPECT_EQ(r.finite, 0u);
}

// An empty shape throws before the kernel writes the status: the sentinel
// survives unchanged.
TEST(FrozenFunctionalVirial,
     ClassifyFrozenSpinDomainRejectsEmptyShapeWithoutWritingStatus) {
    auto r = classify(Input{}, true);
    EXPECT_DOUBLE_EQ(r.minimum[0], -7.);
    EXPECT_DOUBLE_EQ(r.minimum[1], -8.);
    EXPECT_DOUBLE_EQ(r.max_abs_zeta, -9.);
    EXPECT_EQ(r.violations, 99u);
    EXPECT_EQ(r.finite, 77u);
}

// Eight candidates: only the clean one (0) may be certified; a nonfinite
// force or virial, an antisymmetric virial, a force or virial that overflows
// on unit conversion, a changed reference density or a nonfinite energy term
// must each be refused.
TEST(FrozenFunctionalVirial,
     CertifyFrozenDerivativesAcceptsOnlyFiniteSymmetricUnchangedCandidate) {
    std::array<d::FrozenOperatorVirial, 7> terms{};
    std::array<double, 3> force{};
    cufftDoubleComplex reference{.2, 0}, current{}, orbital{};
    d::FrozenDerivativeCertificate status{};
    CertificateResources r;
    auto* t = r.alloc<d::FrozenOperatorVirial>(7);
    auto* F = r.alloc<double>(3);
    auto* ref = r.alloc<cufftDoubleComplex>(1);
    auto* cur = r.alloc<cufftDoubleComplex>(1);
    auto* orb = r.alloc<cufftDoubleComplex>(1);
    auto* out = r.alloc<d::FrozenDerivativeCertificate>(1);
    for (int test = 0; test < 8; ++test) {
        SCOPED_TRACE(test);
        terms = {};
        force = {1, 2, 3};
        current = reference;
        orbital = reference;
        if (test == 1)
            force[1] = std::numeric_limits<double>::quiet_NaN();
        if (test == 2)
            terms[6].virial_ha[0] = std::numeric_limits<double>::quiet_NaN();
        if (test == 3)
            terms[6].virial_ha[1] = 1.1e-9;
        if (test == 4)
            force[1] = 1e308;
        if (test == 5)
            terms[6].virial_ha[0] = 1e308;
        if (test == 6)
            current.x += 1e-10;
        if (test == 7)
            terms[2].energy_ha = std::numeric_limits<double>::infinity();
        checked(cudaMemcpyAsync(t, terms.data(), sizeof(terms),
                                cudaMemcpyHostToDevice, r.stream));
        checked(cudaMemcpyAsync(F, force.data(), sizeof(force),
                                cudaMemcpyHostToDevice, r.stream));
        checked(cudaMemcpyAsync(ref, &reference, sizeof(reference),
                                cudaMemcpyHostToDevice, r.stream));
        checked(cudaMemcpyAsync(cur, &current, sizeof(current),
                                cudaMemcpyHostToDevice, r.stream));
        checked(cudaMemcpyAsync(orb, &orbital, sizeof(orbital),
                                cudaMemcpyHostToDevice, r.stream));
        d::certify_frozen_derivatives(
            t, F, ref, cur, orb, 1, 1, true, true, out,
            ATV::units::kHartreePerBohrInEvPerAngstrom,
            ATV::units::kHartreeInEv, 10, r.stream);
        checked(cudaMemcpyAsync(&status, out, sizeof(status),
                                cudaMemcpyDeviceToHost, r.stream));
        checked(cudaStreamSynchronize(r.stream));
        const bool allowed = status.finite && status.reference_unchanged
                             && std::isfinite(status.density_mismatch_squared)
                             && status.max_antisymmetric_ha <= 1e-9;
        EXPECT_EQ(allowed, test == 0);
    }
}
