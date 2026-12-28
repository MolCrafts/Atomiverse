/// @file tests/cuda/gpw/internal/test_product_weight_pack.cu
/// @brief Unit tests of `cuda::gpw::internal::ProductWeightPackDevice`
///        (cuda/gpw/internal/product_weight_pack.cuh): `pack_weights`,
///        `scatter_acc` and `frobenius` against host twins. No SCF.

#include "atomiverse/cuda/gpw/internal/product_collocate.cuh"
#include "atomiverse/cuda/gpw/internal/product_weight_pack.cuh"

#include <atomiverse/cuda/device/compat/cuda_runtime.h>
#include <cmath>
#include <gtest/gtest.h>
#include <vector>

using ATV::cuda::gpw::internal::DevicePrimContrib;
using ATV::cuda::gpw::internal::DevicePrimRef;
using ATV::cuda::gpw::internal::DeviceProduct;
using ATV::cuda::gpw::internal::DeviceProductGeom;
using ATV::cuda::gpw::internal::ProductWeightPackDevice;

namespace {

void check_cuda(cudaError_t e, const char* what) {
    ASSERT_EQ(e, cudaSuccess) << what << ": " << cudaGetErrorString(e);
}

struct PrimitiveTables {
    DevicePrimRef* prims = nullptr;
    DevicePrimContrib* contribs = nullptr;

    PrimitiveTables(const std::vector<DevicePrimRef>& refs,
                    const std::vector<DevicePrimContrib>& coeffs) {
        const auto prim_bytes = refs.size() * sizeof(DevicePrimRef);
        const auto contrib_bytes = coeffs.size() * sizeof(DevicePrimContrib);
        check_cuda(cudaMalloc(&prims, prim_bytes), "prims");
        check_cuda(cudaMalloc(&contribs, contrib_bytes), "contribs");
        check_cuda(
            cudaMemcpy(prims, refs.data(), prim_bytes, cudaMemcpyHostToDevice),
            "H2D prims");
        check_cuda(cudaMemcpy(contribs, coeffs.data(), contrib_bytes,
                              cudaMemcpyHostToDevice),
                   "H2D contribs");
    }

    ~PrimitiveTables() {
        cudaFree(prims);
        cudaFree(contribs);
    }
};

/// Host twin of product_density_weight with column-major P (P[μ+ν·nb]).
double host_weight(const DeviceProductGeom& g,
                   const std::vector<DevicePrimRef>& prims,
                   const std::vector<DevicePrimContrib>& contribs, int nb,
                   const std::vector<double>& P) {
    const DevicePrimRef& A = prims[static_cast<std::size_t>(g.ua)];
    const DevicePrimRef& B = prims[static_cast<std::size_t>(g.ub)];
    double s = 0.0;
    for (int i = 0; i < A.cn; ++i) {
        const DevicePrimContrib& ca =
            contribs[static_cast<std::size_t>(A.cbeg + i)];
        double rs = 0.0;
        for (int j = 0; j < B.cn; ++j) {
            const DevicePrimContrib& cb =
                contribs[static_cast<std::size_t>(B.cbeg + j)];
            rs += P[static_cast<std::size_t>(ca.mu + cb.mu * nb)] * cb.coeff;
        }
        s += ca.coeff * rs;
    }
    return s * g.k;
}

/// Host twin of scatter_product_acc → column-major V.
void host_scatter(const std::vector<DeviceProductGeom>& geom,
                  const std::vector<DevicePrimRef>& prims,
                  const std::vector<DevicePrimContrib>& contribs, int nb,
                  const std::vector<double>& acc, double w_grid,
                  std::vector<double>& V) {
    V.assign(static_cast<std::size_t>(nb) * nb, 0.0);
    for (std::size_t ip = 0; ip < geom.size(); ++ip) {
        const double ig = acc[ip];
        if (ig == 0.0)
            continue;
        const DeviceProductGeom& g = geom[ip];
        const DevicePrimRef& A = prims[static_cast<std::size_t>(g.ua)];
        const DevicePrimRef& B = prims[static_cast<std::size_t>(g.ub)];
        const double sw = g.k * w_grid * ig;
        for (int i = 0; i < A.cn; ++i) {
            const DevicePrimContrib& ca =
                contribs[static_cast<std::size_t>(A.cbeg + i)];
            const double cas = ca.coeff * sw;
            for (int j = 0; j < B.cn; ++j) {
                const DevicePrimContrib& cb =
                    contribs[static_cast<std::size_t>(B.cbeg + j)];
                V[static_cast<std::size_t>(ca.mu + cb.mu * nb)] +=
                    cas * cb.coeff;
            }
        }
    }
}

double max_abs_diff(const double* a, const double* b, int n) {
    double m = 0.0;
    for (int i = 0; i < n; ++i)
        m = std::max(m, std::abs(a[i] - b[i]));
    return m;
}

} // namespace

TEST(ProductWeightPackDevice, PackWeightsMatchesHostDensityWeight) {
    // Two prims, each contributing to one AO; one product ua=0,ub=1.
    const int nb = 2;
    std::vector<DevicePrimRef> prims = {{0, 1}, {1, 1}};
    std::vector<DevicePrimContrib> contribs = {{0, 0.5}, {1, 1.5}};
    DeviceProductGeom g{};
    g.p = 1.2;
    g.pc[0] = g.ra[0] = g.rb[0] = 0.1;
    g.pc[1] = g.ra[1] = g.rb[1] = 0.2;
    g.pc[2] = g.ra[2] = g.rb[2] = 0.3;
    g.ua = 0;
    g.ub = 1;
    g.k = 0.8;
    g.cell = 1;

    // Column-major P: P00=1, P10=0.2, P01=0.3, P11=2
    std::vector<double> P = {1.0, 0.2, 0.3, 2.0};
    const double w_host = host_weight(g, prims, contribs, nb, P);

    cudaStream_t stream;
    ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);

    const PrimitiveTables tables(prims, contribs);
    ProductWeightPackDevice pack;
    pack.build(stream, nb, tables.prims, tables.contribs, /*ncells=*/2);

    DeviceProductGeom* d_geom = nullptr;
    DeviceProduct* d_prods = nullptr;
    double* d_P = nullptr;
    check_cuda(cudaMalloc(&d_geom, sizeof(DeviceProductGeom)), "geom");
    check_cuda(cudaMalloc(&d_prods, sizeof(DeviceProduct)), "prods");
    check_cuda(cudaMalloc(&d_P, 8 * sizeof(double)), "P");
    check_cuda(cudaMemcpy(d_geom, &g, sizeof(g), cudaMemcpyHostToDevice),
               "H2D geom");
    std::vector<double> stack(4, 0.0);
    stack.insert(stack.end(), P.begin(), P.end());
    check_cuda(cudaMemcpy(d_P, stack.data(), 8 * sizeof(double),
                          cudaMemcpyHostToDevice),
               "H2D P");

    pack.pack_weights(d_P, d_geom, d_prods, 1, /*eps_drop=*/1e-20);
    DeviceProduct q;
    check_cuda(
        cudaMemcpyAsync(&q, d_prods, sizeof(q), cudaMemcpyDeviceToHost, stream),
        "D2H prod");
    check_cuda(cudaStreamSynchronize(stream), "sync");

    EXPECT_NEAR(q.weight, w_host, 1e-12) << "weight device vs host";
    EXPECT_NEAR(q.p, g.p, 0.0);
    EXPECT_NEAR(q.pc[0], g.pc[0], 0.0);

    cudaFree(d_geom);
    cudaFree(d_prods);
    cudaFree(d_P);
    cudaStreamDestroy(stream);
}

TEST(ProductWeightPackDevice, ScatterAccMatchesHostScatter) {
    const int nb = 2;
    std::vector<DevicePrimRef> prims = {{0, 1}, {1, 1}};
    std::vector<DevicePrimContrib> contribs = {{0, 0.5}, {1, 1.5}};
    DeviceProductGeom g{};
    g.ua = 0;
    g.ub = 1;
    g.k = 0.8;
    g.cell = 1;
    std::vector<DeviceProductGeom> geom(513, g);
    std::vector<double> acc(geom.size(), 2.5);
    const double w_grid = 0.125;

    std::vector<double> V_host;
    host_scatter(geom, prims, contribs, nb, acc, w_grid, V_host);

    cudaStream_t stream;
    ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
    const PrimitiveTables tables(prims, contribs);
    ProductWeightPackDevice pack;
    pack.build(stream, nb, tables.prims, tables.contribs, /*ncells=*/2);

    DeviceProductGeom* d_geom = nullptr;
    double* d_acc = nullptr;
    check_cuda(cudaMalloc(&d_geom, geom.size() * sizeof(g)), "geom");
    check_cuda(cudaMalloc(&d_acc, acc.size() * sizeof(double)), "acc");
    check_cuda(cudaMemcpy(d_geom, geom.data(), geom.size() * sizeof(g),
                          cudaMemcpyHostToDevice),
               "H2D geom");
    check_cuda(cudaMemcpy(d_acc, acc.data(), acc.size() * sizeof(double),
                          cudaMemcpyHostToDevice),
               "H2D acc");

    pack.scatter_acc(d_geom, d_acc, static_cast<int>(geom.size()), w_grid);
    std::vector<double> V_dev(8);
    check_cuda(cudaMemcpyAsync(V_dev.data(), pack.d_V(),
                               V_dev.size() * sizeof(double),
                               cudaMemcpyDeviceToHost, stream),
               "D2H V");
    check_cuda(cudaStreamSynchronize(stream), "sync V");

    for (int i = 0; i < 4; ++i)
        EXPECT_EQ(V_dev[i], 0.0);
    const double d = max_abs_diff(V_host.data(), V_dev.data() + 4, 4);
    EXPECT_LE(d, 1e-12) << "max|V_dev-V_host|=" << d;

    cudaFree(d_geom);
    cudaFree(d_acc);
    cudaStreamDestroy(stream);
}

TEST(ProductWeightPackDevice, BuildKeepsBufferAndBindsNewTables) {
    const PrimitiveTables first({{0, 1}}, {{0, 1.0}});
    const PrimitiveTables second({{0, 1}}, {{0, 3.0}});
    ProductWeightPackDevice pack;
    pack.build(nullptr, 1, first.prims, first.contribs);
    const double* buffer = pack.d_V();
    pack.build(nullptr, 1, second.prims, second.contribs);
    EXPECT_EQ(pack.d_V(), buffer);

    DeviceProductGeom geom{};
    geom.k = 2.0;
    const double integral = 0.5;
    DeviceProductGeom* d_geom = nullptr;
    double* d_integral = nullptr;
    check_cuda(cudaMalloc(&d_geom, sizeof(geom)), "geom");
    check_cuda(cudaMalloc(&d_integral, sizeof(integral)), "integral");
    check_cuda(cudaMemcpy(d_geom, &geom, sizeof(geom), cudaMemcpyHostToDevice),
               "H2D geom");
    check_cuda(cudaMemcpy(d_integral, &integral, sizeof(integral),
                          cudaMemcpyHostToDevice),
               "H2D integral");
    pack.scatter_acc(d_geom, d_integral, 1, 1.0);
    double value = 0;
    check_cuda(
        cudaMemcpy(&value, pack.d_V(), sizeof(value), cudaMemcpyDeviceToHost),
        "D2H V");
    cudaFree(d_geom);
    cudaFree(d_integral);
    EXPECT_DOUBLE_EQ(value, 9.0); // k * integral * 3 * 3
}

TEST(ProductWeightPackDevice, FrobeniusMatchesHostInnerProduct) {
    // 259 block sums require an intermediate reduction with a one-entry tail.
    constexpr int nb = 257;
    constexpr int count = nb * nb;
    std::vector<double> P = {1.0, 0.2, 0.3, 2.0};
    std::vector<double> M = {0.5, 0.1, 0.1, 0.4};
    P.resize(count, 0.25);
    M.resize(count, 0.125);
    double host = 0.0;
    for (int i = 0; i < count; ++i)
        host += P[static_cast<std::size_t>(i)] * M[static_cast<std::size_t>(i)];

    cudaStream_t stream;
    ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
    ProductWeightPackDevice pack;
    pack.build(stream, nb, nullptr, nullptr);

    double *d_P = nullptr, *d_M = nullptr;
    check_cuda(cudaMalloc(&d_P, count * sizeof(double)), "P");
    check_cuda(cudaMalloc(&d_M, count * sizeof(double)), "M");
    check_cuda(cudaMemcpy(d_P, P.data(), count * sizeof(double),
                          cudaMemcpyHostToDevice),
               "H2D P");
    check_cuda(cudaMemcpy(d_M, M.data(), count * sizeof(double),
                          cudaMemcpyHostToDevice),
               "H2D M");

    double* d_out = nullptr;
    check_cuda(cudaMalloc(&d_out, sizeof(double)), "energy");
    pack.frobenius(d_P, d_M, d_out);
    double dev;
    check_cuda(cudaMemcpyAsync(&dev, d_out, sizeof(double),
                               cudaMemcpyDeviceToHost, stream),
               "D2H energy");
    check_cuda(cudaStreamSynchronize(stream), "sync energy");
    cudaFree(d_out);
    EXPECT_NEAR(dev, host, 1e-12);

    cudaFree(d_P);
    cudaFree(d_M);
    cudaStreamDestroy(stream);
}

TEST(ProductWeightPackDevice, ApplyGroupMaxMagSeparatesLiveAndFullWindows) {
    // 2(x+1) - 1.5(x+1) = 0.5x + 0.5. The screened d term still
    // contributes to the angular bound for potential integration.
    DeviceProduct products[3]{};
    products[0].la[0] = 1;
    products[0].ra[0] = -1;
    products[0].weight = 2;
    products[1].lb[0] = 1;
    products[1].rb[0] = -1;
    products[1].weight = -1.5;
    products[2].la[1] = 2;
    PrimitiveTables tables({{0, 1}}, {{0, 1}});
    ProductWeightPackDevice pack;
    pack.build(nullptr, 1, tables.prims, tables.contribs);
    DeviceProduct* device = nullptr;
    int* bounds = nullptr;
    const int range[] = {0, 3};
    check_cuda(cudaMalloc(&device, sizeof(products)), "products");
    check_cuda(cudaMalloc(&bounds, sizeof(range)), "bounds");
    check_cuda(
        cudaMemcpy(device, products, sizeof(products), cudaMemcpyHostToDevice),
        "upload products");
    check_cuda(cudaMemcpy(bounds, range, sizeof(range), cudaMemcpyHostToDevice),
               "upload bounds");
    pack.apply_group_max_mag(device, bounds, bounds + 1, 1);
    check_cuda(
        cudaMemcpy(products, device, sizeof(products), cudaMemcpyDeviceToHost),
        "read products");
    cudaFree(bounds);
    cudaFree(device);
    for (const auto& q : products) {
        EXPECT_EQ(q.L_win, 1);
        EXPECT_EQ(q.integration_L, 2);
        EXPECT_EQ(q.mag, 2);
        EXPECT_EQ(q.coefficient_max, 0.5);
    }
}
