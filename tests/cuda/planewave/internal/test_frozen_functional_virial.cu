/// @file tests/cuda/planewave/internal/test_frozen_functional_virial.cu
/// @brief Unit tests of the device free functions of
///        cuda/planewave/internal/frozen_functional_virial.cuh:
///        `classify_frozen_spin_domain` (which spin densities the native
///        frozen-functional path may qualify) and `certify_frozen_derivatives`
///        (which force/stress candidates may be published), and of the
///        buffer handover between two `FrozenFunctionalWorkspace`. No SCF.
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/planewave/internal/pw_setup.h"
#include "atomiverse/cpu/planewave/pw_solver.h"
#include "atomiverse/cuda/planewave/internal/frozen_functional_virial.cuh"
#include <algorithm>
#include <array>
#include <atomiverse/cuda/device/compat/cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <gtest/gtest.h>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>
namespace {
namespace d = ATV::cuda::pw::internal;
constexpr int nr = 65;
struct Input {
    std::vector<double> rho[2];
    std::vector<double> gradient[2][3];
    bool gga = true;
    bool pz81 = false;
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
    view.pz81 = input.pz81;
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

TEST(FrozenFunctionalVirial, ClassifyFrozenSpinDomainAcceptsPz81Endpoint) {
    Input input;
    input.gga = false;
    input.pz81 = true;
    input.rho[1].assign(nr, 0.);
    const auto r = classify(input);
    EXPECT_EQ(r.finite, 1u);
    EXPECT_EQ(r.violations, 0u);
    EXPECT_DOUBLE_EQ(r.max_abs_zeta, 1.);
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

TEST(FrozenFunctionalWorkspace,
     ConstructorTakesOverBuffersOfFinishedWorkspace) {
    namespace host = ATV::cpu::pw::internal;
    using ATV::cpu::xc::XCType;
    const std::shared_ptr<const ATV::electronic::NormConservingPotential>
        silicon = std::make_shared<ATV::cpu::pw::GthPseudopotential>(
            molrs::Element::Si, "GTH-PBE-q4");
    ATV::cpu::Frame frame(2);
    for (int atom = 0; atom < 2; ++atom)
        frame.span(ATV::kAtom_atomic_number)[atom] = 14;
    frame.span(ATV::kAtom_x)[1] = frame.span(ATV::kAtom_y)[1] =
        frame.span(ATV::kAtom_z)[1] = 1.3575;
    ATV::Mat3 cell;
    for (int row = 0; row < 3; ++row)
        for (int column = 0; column < 3; ++column)
            cell(row, column) = row == column ? 0 : 2.715;
    frame.box.set_cell(cell);
    Resources r;
    std::unique_ptr<d::FrozenFunctionalWorkspace> workspace;
    const auto build = [&](double cutoff) {
        host::PWSetup setup;
        host::PWWorkspace ws;
        host::setup_pw_problem(frame, std::span{&silicon, 1}, cutoff, 1, setup,
                               ws);
        workspace = std::make_unique<d::FrozenFunctionalWorkspace>(
            frame, setup.ions, setup.gv0, setup.mesh, setup.n_bands,
            XCType::PBE, ATV::electronic::Smearing::none, 0., std::nullopt,
            r.stream, true, true, 1e-7, std::move(workspace));
        return workspace->scf_destination();
    };
    const auto* packet = build(6.);
    frame.span(ATV::kAtom_x)[1] = 1.5;
    EXPECT_EQ(build(6.), packet);
    // A larger sphere outgrows its tables, not the fixed-size packet.
    EXPECT_EQ(build(10.), packet);
}
