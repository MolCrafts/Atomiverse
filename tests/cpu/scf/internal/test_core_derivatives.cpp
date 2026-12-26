// Frozen function/method units only. All oracle computation is offline.
#include "../../../../tools/pyscf_oracle/core_derivatives_fixture.h"
#include "atomiverse/cpu/scf/internal/core_derivatives.h"
#include <cmath>
#include <cstdlib>
#include <gtest/gtest.h>
#include <limits>
#include <numeric>
#include <omp.h>
using core_derivatives_fixture::Engine;
using core_derivatives_fixture::Record;
namespace {
class GaussianCoreDerivatives : public ::testing::Test {
    int previous_threads_ = omp_get_max_threads();
    void SetUp() override {
        const auto* setting = std::getenv("OMP_NUM_THREADS");
        const int requested = setting ? std::stoi(setting) : previous_threads_;
        omp_set_num_threads(requested);
        int observed = 0;
#pragma omp parallel
        {
#pragma omp single
            observed = omp_get_num_threads();
        }
        ASSERT_EQ(observed, requested);
        RecordProperty("observed_omp_threads", observed);
    }
    void TearDown() override { omp_set_num_threads(previous_threads_); }
};
const std::vector<Record>& pins() {
    static const auto rows =
        core_derivatives_fixture::read(core_derivatives_fixture::path());
    return rows;
}
const Record& pin(const std::string& name) {
    for (const auto& r : pins())
        if (r.name == name)
            return r;
    throw std::runtime_error("missing case");
}
void near(const std::vector<double>& a, const std::vector<double>& b,
          double tol) {
    ASSERT_EQ(a.size(), b.size());
    double worst = 0;
    std::size_t index = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        ASSERT_TRUE(std::isfinite(a[i])) << i;
        ASSERT_TRUE(std::isfinite(b[i])) << i;
        if (std::abs(a[i] - b[i]) > worst) {
            worst = std::abs(a[i] - b[i]);
            index = i;
        }
    }
    EXPECT_LE(worst, tol) << "at component " << index << " native=" << a[index]
                          << " oracle=" << b[index];
}
void near_response(const std::vector<double>& actual,
                   const std::vector<double>& expected) {
    ASSERT_EQ(actual.size(), expected.size());
    ASSERT_GE(actual.size(), 3u);
    for (int i = 0; i < 3; ++i) {
        ASSERT_TRUE(std::isfinite(actual[i]));
        ASSERT_TRUE(std::isfinite(expected[i]));
        EXPECT_NEAR(actual[i], expected[i], 1e-8) << "contracted energy " << i;
    }
    near(actual, expected, 3e-6);
}
void check(const Record& r) {
    SCOPED_TRACE(r.name);
    Engine e(r.shells(), r.nuclei, r.spherical);
    ASSERT_EQ(e.n_ao(), r.nao);
    ASSERT_EQ(e.output_size(), r.outputs.size());
    std::vector<double> out(e.output_size(),
                            std::numeric_limits<double>::quiet_NaN());
    const auto response = core_derivatives_fixture::flatten(
        e.evaluate(r.density.data(), out.data()));
    near_response(response, r.response);
    for (const auto& q : e.pairs()) {
        const int n = q.rows * q.cols, ncomp = 14 + 3 * r.nuclei.size();
        for (int c = 0; c < ncomp; ++c) {
            double worst = 0;
            for (int k = 0; k < n; ++k) {
                ASSERT_TRUE(std::isfinite(out[q.offset + c * n + k]));
                worst = std::max(worst,
                                 std::abs(out[q.offset + c * n + k]
                                          - r.outputs[q.offset + c * n + k]));
            }
            EXPECT_LE(worst, c < 2 ? 1e-8 : 3e-6)
                << q.bra << "," << q.ket << " component " << c;
        }
        for (int x = 0; x < 3; ++x)
            for (int k = 0; k < n; ++k) {
                EXPECT_NEAR(out[q.offset + (2 + x) * n + k]
                                + out[q.offset + (5 + x) * n + k],
                            0., 1e-10);
                double v = out[q.offset + (8 + x) * n + k]
                           + out[q.offset + (11 + x) * n + k];
                for (std::size_t c = 0; c < r.nuclei.size(); ++c)
                    v += out[q.offset + (14 + 3 * c + x) * n + k];
                EXPECT_NEAR(v, 0., 1e-10);
            }
    }
    for (int x = 0; x < 3; ++x) {
        double raw = 0;
        for (std::size_t i = x; i < e.response().combined.size(); i += 3)
            raw += e.response().combined[i];
        EXPECT_NEAR(raw, 0., 1e-10);
    }
}
// PySCF 2.15.1, pin_rhf_high_l.py, shells 4 and 10. The bra
// center derivatives have the opposite sign from ipkin and ipnuc.
TEST_F(GaussianCoreDerivatives, InspectContractedGPair) {
    const double alpha[] = {.9, .4},
                 coeff[] = {.7470751769771943, .03442592325631634};
    Engine engine({{2, alpha, coeff, {0, 0, 0}, 4, 15, 0},
                   {2, alpha, coeff, {.2, -.6, .8}, 4, 15, 15}},
                  {{1, {0, 0, 0}},
                   {1, {.2, -.6, .8}},
                   {1, {-.7, .3, .1}},
                   {1, {.1, .5, .7}}},
                  false);
    const auto block = engine.inspect(0, 1);
    constexpr int n = 15 * 15;
    ASSERT_EQ(block.size(), 26 * n);
    EXPECT_NEAR(block[0], .9907033567706655, 1e-11);
    EXPECT_NEAR(block[n], -2.0621969577545247, 1e-11);
    EXPECT_NEAR(block[2 * n], .6991875367524412, 1e-11);
    EXPECT_NEAR(block[5 * n - 1], 1.6645371774420656, 1e-11);
    EXPECT_NEAR(block[8 * n], -.7063552205882282, 1e-11);
    EXPECT_NEAR(block[11 * n - 1], -1.8202871281609483, 1e-11);
}

TEST_F(GaussianCoreDerivatives, CartesianThroughF) {
    const auto& r = pin("through_f_cart");
    check(r);
    Engine e(r.shells(), r.nuclei, false);
    int classes[4][4] = {};
    for (int a = 0; a < 4; ++a)
        for (int b = 0; b < 4; ++b) {
            auto ab = e.inspect(a, b), ba = e.inspect(b, a);
            const int nr = (a + 1) * (a + 2) / 2, nc = (b + 1) * (b + 2) / 2,
                      n = nr * nc;
            const int swap[] = {0, 1, 5, 6, 7, 2, 3, 4, 11, 12, 13, 8, 9, 10};
            for (int c = 0; c < 26; ++c)
                for (int i = 0; i < nr; ++i)
                    for (int j = 0; j < nc; ++j)
                        EXPECT_NEAR(ab[c * n + i * nc + j],
                                    ba[(c < 14 ? swap[c] : c) * n + j * nr + i],
                                    c < 2 ? 1e-8 : 3e-6);
            ++classes[a][b];
        }
    for (const auto& row : classes)
        for (int n : row)
            EXPECT_EQ(n, 1);
}
TEST_F(GaussianCoreDerivatives, SphericalThroughF) {
    check(pin("through_f_sph"));
    const auto& iodine = pin("B_Br_I_effective25");
    ASSERT_EQ(iodine.nuclei.at(2).Z, 25);
    check(iodine);
}
TEST_F(GaussianCoreDerivatives, FrozenCoreContraction) {
    for (const auto& name : {"signed", "zero", "shared", "water",
                             "water_cation", "translated_water", "permuted"})
        check(pin(name));
    const auto& r = pin("through_f_sph");
    Engine e(r.shells(), r.nuclei, true);
    const auto c = e.cart_to_spherical();
    Engine stored(r.shells(), r.nuclei, true, 64u << 20, 3, c.data());
    near(core_derivatives_fixture::flatten(e.evaluate(r.density.data())),
         core_derivatives_fixture::flatten(stored.evaluate(r.density.data())),
         1e-12);
    // Independently check the density dual: transformed fixed-P energies
    // equal Cartesian contractions of C P C^T with both angular spaces.
    const int nc = r.shells().back().ao_start + r.shells().back().n_cart,
              ns = r.nao;
    std::vector<double> pc(nc * nc, 0.);
    for (int i = 0; i < nc; ++i)
        for (int j = 0; j < nc; ++j)
            for (int a = 0; a < ns; ++a)
                for (int b = 0; b < ns; ++b)
                    pc[i * nc + j] +=
                        c[i * ns + a] * r.density[a * ns + b] * c[j * ns + b];
    Engine cart(r.shells(), r.nuclei, false);
    const auto& cr = cart.evaluate(pc.data());
    EXPECT_NEAR(cr.kinetic_energy, e.response().kinetic_energy, 1e-10);
    EXPECT_NEAR(cr.attraction_energy, e.response().attraction_energy, 1e-10);
}
TEST_F(GaussianCoreDerivatives, DistinctShellAndNuclearCenters) {
    check(pin("coincident_distinct_shells"));
    check(pin("basis_motion"));
    check(pin("operator_motion"));
    const auto& r = pin("coincident_distinct_shells");
    ASSERT_EQ(r.shell_data[0].xyz, r.shell_data[1].xyz);
    Engine e(r.shells(), r.nuclei, r.spherical);
    const auto& v = e.evaluate(r.density.data());
    EXPECT_GT(std::abs(v.kinetic_basis[0] - v.kinetic_basis[3]), 1e-5);
    for (int c = 0; c < 4; ++c)
        for (int x = 0; x < 3; ++x) {
            EXPECT_EQ(v.attraction_operator[3 * c + x], 0.);
            EXPECT_EQ(v.nuclear[3 * c + x], 0.);
        }
}
TEST_F(GaussianCoreDerivatives, ReuseAndReset) {
    const auto& r = pin("through_f_sph");
    Engine e(r.shells(), r.nuclei, r.spherical, 64u << 20, 1);
    const auto old =
        core_derivatives_fixture::flatten(e.evaluate(r.density.data()));
    std::vector<double> zero(r.density.size(), 0.), out(e.output_size(), 7.);
    const auto& z = e.evaluate(zero.data(), out.data());
    EXPECT_EQ(z.kinetic_energy, 0.);
    EXPECT_EQ(z.attraction_energy, 0.);
    for (double x : z.kinetic_basis)
        EXPECT_EQ(x, 0.);
    near(out, r.outputs, 3e-6);
    auto changed_density = r.density;
    e.evaluate(changed_density.data());
    const auto& signed_pin = pin("signed");
    std::copy(signed_pin.density.begin(), signed_pin.density.end(),
              changed_density.begin());
    near_response(
        core_derivatives_fixture::flatten(e.evaluate(changed_density.data())),
        signed_pin.response);
    near(core_derivatives_fixture::flatten(e.evaluate(r.density.data())), old,
         1e-10);
    const auto& moved = pin("operator_motion");
    e.reset_geometry(moved.shells(), moved.nuclei, moved.spherical);
    near_response(
        core_derivatives_fixture::flatten(e.evaluate(moved.density.data())),
        moved.response);
    const auto& water = pin("water");
    e.reset_geometry(water.shells(), water.nuclei, water.spherical);
    near_response(
        core_derivatives_fixture::flatten(e.evaluate(water.density.data())),
        water.response);
    auto snapshot = r;
    auto sh = snapshot.shells();
    auto nuclei = r.nuclei;
    e.reset_geometry(sh, nuclei, r.spherical);
    sh[0].center[0] += 9;
    snapshot.shell_data[0].coeff[0] += 5;
    snapshot.shell_data[0].alpha[0] *= 2;
    nuclei[0].pos[0] += 7;
    near(core_derivatives_fixture::flatten(e.evaluate(r.density.data())), old,
         1e-10);
    e.reset_geometry(r.shells(), r.nuclei, r.spherical);
    near(core_derivatives_fixture::flatten(e.evaluate(r.density.data())), old,
         1e-10);
    EXPECT_LE(e.workspace_bytes(), 64u << 20);
}
TEST_F(GaussianCoreDerivatives, RejectsInvalidInputs) {
    const auto& r = pin("through_f_sph");
    auto sh = r.shells();
    auto nn = r.nuclei;
    EXPECT_THROW(Engine(sh, nn, true, 1), std::length_error);
    EXPECT_THROW(Engine(sh, nn, true, 64u << 20, 0), std::invalid_argument);
    sh[0].l = 5;
    EXPECT_THROW(Engine(sh, nn, true), std::invalid_argument);
    sh = r.shells();
    sh[0].center[0] = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(Engine(sh, nn, true), std::invalid_argument);
    sh = r.shells();
    sh[0].alpha = nullptr;
    EXPECT_THROW(Engine(sh, nn, true), std::invalid_argument);
    sh = r.shells();
    double invalid_alpha = -1;
    sh[0].alpha = &invalid_alpha;
    sh[0].n_prim = 1;
    EXPECT_THROW(Engine(sh, nn, true), std::invalid_argument);
    sh = r.shells();
    nn[0].Z = -1;
    EXPECT_THROW(Engine(sh, nn, true), std::invalid_argument);
    nn = r.nuclei;
    nn[0].pos[0] = std::numeric_limits<double>::infinity();
    EXPECT_THROW(Engine(sh, nn, true), std::invalid_argument);
    nn = r.nuclei;
    sh[0].ao_start = 1;
    EXPECT_THROW(Engine(sh, nn, true), std::invalid_argument);
    sh = r.shells();
    nn[1] = nn[0];
    EXPECT_THROW(Engine(sh, nn, true), std::invalid_argument);
    nn = r.nuclei;
    Engine e(sh, nn, true);
    const auto before =
        core_derivatives_fixture::flatten(e.evaluate(r.density.data()));
    auto p = r.density;
    p[1] += .1;
    EXPECT_THROW(e.evaluate(p.data()), std::invalid_argument);
    p = r.density;
    p[0] = std::numeric_limits<double>::infinity();
    EXPECT_THROW(e.evaluate(p.data()), std::invalid_argument);
    EXPECT_THROW(e.evaluate(nullptr), std::invalid_argument);
    EXPECT_THROW(e.evaluate(p.data(), p.data()), std::invalid_argument);
    EXPECT_THROW(e.inspect(-1, 0), std::out_of_range);
    EXPECT_THROW(e.inspect(0, 9), std::out_of_range);
    sh[0].n_prim = 0;
    EXPECT_THROW(e.reset_geometry(sh, nn, true), std::invalid_argument);
    near(core_derivatives_fixture::flatten(e.response()), before, 0.);
    near(core_derivatives_fixture::flatten(e.evaluate(r.density.data())),
         before, 1e-10);
    auto c = e.cart_to_spherical();
    EXPECT_THROW(Engine(r.shells(), nn, false, 64u << 20, 64, c.data()),
                 std::invalid_argument);
    c[0] = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(Engine(r.shells(), nn, true, 64u << 20, 64, c.data()),
                 std::invalid_argument);
    c = e.cart_to_spherical();
    c[1] = .1;
    EXPECT_THROW(Engine(r.shells(), nn, true, 64u << 20, 64, c.data()),
                 std::invalid_argument);
}
} // namespace
