#include "atomiverse/core/dispersion/internal/ts_tables.h"
#include "atomiverse/cuda/device/compat/thrust/device_vector.h"
#include "atomiverse/cuda/scf/internal/ts_pairs.cuh"
#include <cmath>
#include <gtest/gtest.h>
#include <limits>
#include <stdexcept>
#include <vector>

namespace
{
using ATV::cuda::scf::internal::ts_pairs;
using ATV::cuda::scf::internal::TsContribution;
using ATV::dispersion::internal::TsAtom;
using ATV::dispersion::internal::TsPair;
using thrust::device_vector;
using thrust::raw_pointer_cast;

TEST(TsPairs, TsPairsMatchesCpuForFullAndPartialTiles)
{
    for (int n : {1, 15, 16, 17, 19, 31, 32, 33, 37, 79})
    {
        SCOPED_TRACE(n);
        std::vector<double> xyz(3 * n);
        std::vector<double> v(n);
        std::vector<TsAtom> atoms(n);
        std::vector<TsContribution> expected(n);
        std::vector<TsContribution> actual(n);
        double energy = 0;
        for (int i = 0; i < n; ++i)
        {
            const int z[] = {1, 6, 8};
            const auto& row = ATV::dispersion::internal::kTsFreeAtom[z[i % 3] - 1];
            atoms[i] = {row[0], row[1], row[2]};
            v[i] = 0.5 + 0.03 * (i % 21);
            xyz[3 * i] = 2.3 * (i % 5);
            xyz[3 * i + 1] = 2.6 * ((i / 5) % 4);
            const int layer = i / 20;
            xyz[3 * i + 2] = 3.2 * layer + 0.1 * (i % 7);
            for (int j = 0; j < i; ++j)
            {
                const double x = xyz[3 * i] - xyz[3 * j];
                const double y = xyz[3 * i + 1] - xyz[3 * j + 1];
                const double zdist = xyz[3 * i + 2] - xyz[3 * j + 2];
                const double r = std::hypot(x, y, zdist);
                const TsPair pair{atoms[i].combine(atoms[j]), .94, 20};
                const auto t = pair.evaluate(r, v[i], v[j], atoms[i].scaled(v[i]).radius, atoms[j].scaled(v[j]).radius);
                energy += t.energy;
                expected[i].adjoint += t.dva;
                expected[j].adjoint += t.dvb;
                for (int a : {i, j})
                {
                    const double f = (a == i ? -1 : 1) * t.dr / r;
                    expected[a].fx += f * x;
                    expected[a].fy += f * y;
                    expected[a].fz += f * zdist;
                }
            }
        }
        device_vector<double> positions(xyz);
        device_vector<double> volumes(v);
        device_vector<TsAtom> free_atoms(atoms);
        device_vector<TsAtom> scaled(n);
        device_vector<TsContribution> result(n);
        device_vector<int> invalid(1, 0);
        ts_pairs(n, raw_pointer_cast(positions.data()), raw_pointer_cast(free_atoms.data()),
                 raw_pointer_cast(volumes.data()), .94, 20, raw_pointer_cast(scaled.data()),
                 raw_pointer_cast(result.data()), raw_pointer_cast(invalid.data()), nullptr);
        ASSERT_EQ(int(invalid[0]), 0);
        thrust::copy(result.begin(), result.end(), actual.begin());
        std::vector<TsAtom> coefficients(n);
        thrust::copy(scaled.begin(), scaled.end(), coefficients.begin());
        auto check = [](double ref, double value) {
            EXPECT_NEAR(ref, value, 1e-9 * std::abs(ref) + 64 * std::numeric_limits<double>::epsilon());
        };
        double sum = 0;
        for (int i = 0; i < n; ++i)
        {
            const auto ref = atoms[i].scaled(v[i]);
            check(ref.alpha, coefficients[i].alpha);
            check(ref.c6, coefficients[i].c6);
            check(ref.radius, coefficients[i].radius);
            check(expected[i].adjoint, actual[i].adjoint);
            check(expected[i].fx, actual[i].fx);
            check(expected[i].fy, actual[i].fy);
            check(expected[i].fz, actual[i].fz);
            sum += actual[i].energy;
        }
        check(energy, sum);
    }
}

TEST(TsPairs, TsPairsRejectsOversizedLaunch)
{
    EXPECT_THROW(ts_pairs(65535 * 16 + 1, nullptr, nullptr, nullptr, .94, 20, nullptr, nullptr, nullptr, nullptr),
                 std::invalid_argument);
}

TEST(TsPairs, TsPairsFlagsInvalidGeometryOrVolume)
{
    device_vector<double> xyz(6, 0.);
    device_vector<double> v(2, 1.);
    device_vector<TsAtom> atoms(2, TsAtom{4.5, 6.5, 3.1});
    device_vector<TsAtom> scaled(2);
    device_vector<TsContribution> result(2);
    device_vector<int> invalid(1, 0);
    auto run = [&] {
        ts_pairs(2, raw_pointer_cast(xyz.data()), raw_pointer_cast(atoms.data()), raw_pointer_cast(v.data()), .94, 20,
                 raw_pointer_cast(scaled.data()), raw_pointer_cast(result.data()), raw_pointer_cast(invalid.data()),
                 nullptr);
        EXPECT_EQ(int(invalid[0]), 1);
    };
    run();
    invalid[0] = 0;
    xyz[3] = 4.;
    v[1] = 0.;
    run();
}
} // namespace
