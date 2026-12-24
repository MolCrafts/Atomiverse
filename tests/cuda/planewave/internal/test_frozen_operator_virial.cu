/// @file tests/cuda/planewave/internal/test_frozen_operator_virial.cu
/// @brief Unit tests of the frozen-operator strain kernels of
///        cuda/planewave/internal/frozen_operator_virial.cuh (kinetic,
///        Hartree, local and nonlocal energies and full nine-component
///        virials, the projected nonlocal path with packed spins, and the
///        admission of empty and invalid inputs) against the CPU
///        cpu/planewave/internal/frozen_operator_virial.h kernels and
///        independent finite differences. No SCF.
#include "../../../cpu/planewave/nc_gauge_fixture.h"
#include "atomiverse/core/mat3.h"
#include "atomiverse/cpu/planewave/internal/frozen_operator_virial.h"
#include "atomiverse/cpu/planewave/internal/poisson.h"
#include "atomiverse/cpu/planewave/internal/pw_final_state.h"
#include "atomiverse/cpu/planewave/internal/pw_forces.h"
#include "atomiverse/cpu/planewave/internal/pw_radial_derivatives.h"
#include "atomiverse/cpu/planewave/internal/pw_subspace.h"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/planewave/internal/frozen_operator_virial.cuh"
#include <algorithm>
#include <cstdio>
#include <gtest/gtest.h>
#include <stdexcept>
#include <string>
using namespace ATV;
using namespace ATV::cpu::pw::internal;
namespace {
using C = std::complex<AccReal>;
using internal_data = NcPotentialData;
using GList = GVectorList;
using Orbitals = FrozenBandView;
struct Term {
    double energy = 0;
    std::array<double, 9> W{};
};
Term host_term(const FrozenOperatorVirial& source) {
    return {source.energy_ha, source.virial_ha};
}
Term kinetic(const GList& g, Orbitals o) {
    return host_term(kinetic_frozen_virial(g, o));
}
Term hartree(const GList& g, std::span<const C> rho, double v) {
    return host_term(hartree_frozen_virial(g, rho, v));
}
Term local(const internal_data& d, const GList& g, std::span<const Vec3> r,
           std::span<const C> rho, double v) {
    return host_term(local_potential_frozen_virial(d, g, r, rho, v));
}
Term nonlocal(const internal_data& d, const GList& g, std::span<const Vec3> r,
              Orbitals o, double v) {
    return host_term(nonlocal_frozen_virial(d, g, r, o, v));
}
void require(bool yes, const char* why) {
    if (!yes)
        throw std::runtime_error(why);
}
void close(double a, double b, const char* why, double slack = 1e-8) {
    if (!std::isfinite(a) || !std::isfinite(b)
        || std::abs(a - b) > slack + 1e-7 * std::abs(b)) {
        std::printf("FAIL %s %.17g %.17g\n", why, a, b);
        throw std::runtime_error(why);
    }
}
/// Absolute slack [Ha] of a strain derivative of a radially tabulated term:
/// the analytic virial interpolates tabulated slopes, the finite difference
/// differentiates the interpolated values, and the two differ by the
/// four-point table error on dq = 0.01 Bohr^-1 (radial_table.h).
constexpr double kRadialSlopeSlackHa = 1e-7;
internal_data data(double scale) { return nc_gauge_test::potential(scale); }
GList modes() { return nc_gauge_test::modes(false); }
std::vector<C> wave(const GList& g) { return nc_gauge_test::wave(g); }
std::vector<C> density() {
    return {{.019, 0},      {.001, .002},    {.001, -.002},
            {-.002, .0007}, {-.002, -.0007}, {.0005, -.001},
            {.0005, .001},  {7e-28, 1e-28},  {7e-28, -1e-28}};
}
Mat3 identity() {
    Mat3 f;
    for (int a = 0; a < 3; ++a)
        f(a, a) = 1;
    return f;
}
GList transform(const GList& g, const Mat3& f) {
    auto out = g;
    const auto reciprocal = f.inverse().transpose();
    for (auto& q : out.g)
        q = reciprocal * q;
    out.kvec = reciprocal * g.kvec;
    for (int i = 0; i < out.count(); ++i)
        out.ekin[i] = .5 * (out.g[i] + out.kvec).norm_squared();
    return out;
}
std::vector<Vec3> transform(std::span<const Vec3> r, const Mat3& f) {
    std::vector<Vec3> out;
    for (const auto& q : r)
        out.push_back(f * q);
    return out;
}
double value_local(const internal_data& d, const GList& g,
                   std::span<const Vec3> r, std::span<const C> rho,
                   double volume) {
    const auto vg = nc_vloc_to_gspace(d, g, volume);
    double e = 0;
    for (int i = 0; i < g.count(); ++i) {
        C structure{};
        for (const auto& a : r)
            structure += std::polar(1., -g.g[i].dot(a));
        e += volume * std::real(std::conj(rho[i]) * structure) * vg[i];
    }
    return e;
}
double value_nl(const internal_data& d, const GList& g, std::span<const Vec3> r,
                Orbitals o, double volume) {
    std::vector<Vec3> atoms(r.begin(), r.end());
    std::vector<std::vector<KBProjector>> proj;
    setup_kb_projectors(proj, g, d, atoms, volume);
    double e = 0;
    for (std::size_t b = 0; b < o.occupations.size(); ++b)
        for (const auto& site : proj)
            for (const auto& p : site)
                for (int m = 0; m < 2 * p.l + 1; ++m) {
                    C overlap{};
                    for (int i = 0; i < g.count(); ++i)
                        overlap += std::conj(p.beta_G(m, i))
                                   * o.coefficients[b * g.count() + i];
                    e += o.k_weight * o.occupations[b] * p.d
                         * std::norm(overlap);
                }
    return e;
}
double value_h(const GList& g, std::span<const C> rho, double volume) {
    PWWorkspace ws;
    ws.gvec = &g;
    ws.n_g = g.count();
    ws.rho_G.resize({rho.size()});
    ws.V_H_G.resize({rho.size()});
    std::copy(rho.begin(), rho.end(), ws.rho_G.begin());
    PoissonSolver poisson;
    poisson.step(ws);
    double e = 0;
    for (int i = 0; i < g.count(); ++i)
        e += .5 * volume * std::real(std::conj(rho[i]) * ws.V_H_G[i]);
    return e;
}
double value_t(const GList& g, Orbitals o) {
    double e = 0;
    for (std::size_t b = 0; b < o.occupations.size(); ++b)
        for (int i = 0; i < g.count(); ++i)
            e += o.k_weight * o.occupations[b]
                 * std::norm(o.coefficients[b * g.count() + i]) * .5
                 * (g.g[i] + g.kvec).norm_squared();
    return e;
}
struct DeviceResources {
    cudaStream_t stream = nullptr;
    cublasHandle_t blas = nullptr;
    std::vector<void*> storage;
    /// @param flags cudaStreamCreateWithFlags flags of the owned stream.
    explicit DeviceResources(unsigned flags = cudaStreamDefault) {
        if (cudaStreamCreateWithFlags(&stream, flags) != cudaSuccess)
            throw std::runtime_error("create frozen operator stream");
        if (cublasCreate(&blas) != CUBLAS_STATUS_SUCCESS) {
            cudaStreamDestroy(stream);
            throw std::runtime_error("create frozen operator BLAS");
        }
        if (cublasSetStream(blas, stream) != CUBLAS_STATUS_SUCCESS
            || cublasSetPointerMode(blas, CUBLAS_POINTER_MODE_HOST)
                   != CUBLAS_STATUS_SUCCESS) {
            cublasDestroy(blas);
            cudaStreamDestroy(stream);
            throw std::runtime_error("configure frozen operator BLAS");
        }
    }
    ~DeviceResources() {
        cudaStreamSynchronize(stream);
        for (auto* p : storage)
            cudaFree(p);
        cublasDestroy(blas);
        cudaStreamDestroy(stream);
    }
    template <class T>
    T* allocate(std::size_t n) {
        T* p = nullptr;
        if (n && cudaMalloc(&p, n * sizeof(T)) != cudaSuccess)
            throw std::runtime_error("frozen operator allocate");
        if (p)
            storage.push_back(p);
        return p;
    }
    template <class T>
    T* upload(const std::vector<T>& source) {
        auto* p = allocate<T>(source.size());
        if (p
            && cudaMemcpyAsync(p, source.data(), source.size() * sizeof(T),
                               cudaMemcpyHostToDevice, stream)
                   != cudaSuccess)
            throw std::runtime_error("frozen operator cold upload");
        return p;
    }
};
std::array<Term, 4> run_gpu(const internal_data& d, const GList& g,
                            std::span<const Vec3> atoms, std::span<const C> rho,
                            Orbitals state, double volume, int repeats = 1) {
    using namespace ATV::cuda::pw::internal;
    d.validate();
    require(g.count() > 0
                && state.coefficients.size()
                       == state.occupations.size() * g.count(),
            "cold shape validation");
    // All cold upload sources precede the stream-owning resource object so an
    // exceptional stream drain occurs before the source vectors are destroyed.
    std::vector<double> Gx, Gy, Gz, qx, qy, qz, R, slope, local_value,
        local_slope, positions,
        occupation(state.occupations.begin(), state.occupations.end());
    std::vector<cufftDoubleComplex> coefficients, density_values, structure;
    std::vector<FrozenProjectorColumn> columns;
    const std::vector<FrozenProjectorSpecies> species{{0, 0, d.n_proj()}};
    for (const auto& r : atoms)
        for (int k = 0; k < 3; ++k)
            positions.push_back(r[k]);
    for (const auto& c : state.coefficients)
        coefficients.push_back({c.real(), c.imag()});
    for (const auto& c : rho)
        density_values.push_back({c.real(), c.imag()});
    // Same radial values the CPU reference uses (radial_table.h).
    LocalFourierTable local(d, volume, true);
    for (int i = 0; i < g.count(); ++i) {
        Gx.push_back(g.g[i][0]);
        Gy.push_back(g.g[i][1]);
        Gz.push_back(g.g[i][2]);
        const auto q = g.g[i] + g.kvec;
        qx.push_back(q[0]);
        qy.push_back(q[1]);
        qz.push_back(q[2]);
        const auto local_jet = local(g.g[i].norm());
        local_value.push_back(local_jet.value);
        local_slope.push_back(local_jet.slope);
        C s{};
        for (const auto& r : atoms)
            s += std::polar(1., -g.g[i].dot(r));
        structure.push_back({s.real(), s.imag()});
    }
    for (int p = 0; p < d.n_proj(); ++p) {
        RadialTable table([&d, p](AccReal radius) {
            return nc_projector_radial_jet(d, p, radius);
        });
        for (int i = 0; i < g.count(); ++i) {
            const auto radial = table((g.g[i] + g.kvec).norm());
            R.push_back(radial.value);
            slope.push_back(radial.slope_over_q);
        }
    }
    for (std::size_t atom = 0; atom < atoms.size(); ++atom)
        for (int l = 0; l <= d.l_max; ++l)
            for (int m = 0; m < 2 * l + 1; ++m) {
                const int start = columns.size();
                std::vector<int> radial;
                for (int p = 0; p < d.n_proj(); ++p)
                    if (d.kb[p].l == l)
                        radial.push_back(p);
                for (int p : radial)
                    columns.push_back(
                        {int(atom), l, m, p, start, int(radial.size()), 0});
            }
    std::array<ATV::cuda::pw::internal::FrozenOperatorVirial, 4> downloaded;
    DeviceResources device;
    const FrozenReciprocalView G{device.upload(Gx), device.upload(Gy),
                                 device.upload(Gz), g.count()},
        q{device.upload(qx), device.upload(qy), device.upload(qz), g.count()};
    const FrozenBandDeviceView orbital{device.upload(coefficients),
                                       device.upload(occupation),
                                       int(occupation.size()), state.k_weight};
    const FrozenLocalDeviceView lv{device.upload(local_value),
                                   device.upload(local_slope),
                                   device.upload(structure), 1};
    const auto* density = device.upload(density_values);
    auto* output =
        device.allocate<ATV::cuda::pw::internal::FrozenOperatorVirial>(4);
    if (cudaMemsetAsync(
            output, 0,
            4 * sizeof(ATV::cuda::pw::internal::FrozenOperatorVirial),
            device.stream)
        != cudaSuccess)
        throw std::runtime_error("zero frozen operator terms");
    FrozenNonlocalDeviceGeometry nl{q,
                                    device.upload(R),
                                    device.upload(slope),
                                    device.upload(d.d_ij),
                                    device.upload(positions),
                                    device.upload(columns),
                                    device.upload(species),
                                    1,
                                    int(columns.size()),
                                    4 * M_PI / std::sqrt(volume)};
    const std::size_t bc = columns.size() * occupation.size();
    FrozenNonlocalDeviceScratch scratch{
        device.allocate<cufftDoubleComplex>(columns.size() * g.count()),
        device.allocate<cufftDoubleComplex>(bc),
        device.allocate<cufftDoubleComplex>(bc),
        device.allocate<cufftDoubleComplex>(bc)};
    for (int repeat = 0; repeat < repeats; ++repeat) {
        ATV::cuda::pw::internal::kinetic_frozen_virial(q, orbital, output,
                                                       device.stream);
        ATV::cuda::pw::internal::hartree_frozen_virial(
            G, density, volume, output + 1, device.stream);
        ATV::cuda::pw::internal::local_potential_frozen_virial(
            G, density, volume, lv, output + 2, device.stream);
        ATV::cuda::pw::internal::nonlocal_frozen_virial(
            nl, orbital, scratch, device.blas, output + 3, device.stream);
    }
    if (cudaMemcpyAsync(downloaded.data(), output, sizeof(downloaded),
                        cudaMemcpyDeviceToHost, device.stream)
            != cudaSuccess
        || cudaStreamSynchronize(device.stream) != cudaSuccess)
        throw std::runtime_error("download frozen operator component boundary");
    std::array<Term, 4> result;
    for (int t = 0; t < 4; ++t) {
        result[t].energy = downloaded[t].energy_ha;
        for (int ab = 0; ab < 9; ++ab)
            result[t].W[ab] = downloaded[t].virial_ha[ab];
    }
    return result;
}

/// Certificate of one frozen operator kernel (`term`: 0 kinetic, 1 Hartree,
/// 2 local, 3 nonlocal) in one configuration: device vs CPU energy and full
/// tensor, signed k weight, caller-owned accumulation, independent energy,
/// symmetric tensor, all-nine affine strain FD, rotation covariance and the
/// kernel's negative control. All four kernels are launched; only `term` is
/// checked.
void run(int term, bool unequal, bool shifted_k, double amplitude = 1) {
    auto d = data(amplitude);
    if (unequal) {
        d.kb[1].radial_points = 578;
        d.kb[3].radial_points = 733;
        d.kb[5].radial_points = 888;
    }
    auto g = modes();
    if (shifted_k)
        g.kvec = {.11, -.07, .03};
    auto c = wave(g);
    auto rho = density();
    const std::vector<Vec3> r = {{.2, .4, .7}, {1.1, -.3, .5}};
    const double volume = 125;
    const std::array<double, 3> occ = {2., -.17, .43};
    Orbitals o{c, occ, .73};
    const auto terms = run_gpu(d, g, r, rho, o, volume);
    const std::array<Term, 4> cpu = {kinetic(g, o), hartree(g, rho, volume),
                                     local(d, g, r, rho, volume),
                                     nonlocal(d, g, r, o, volume)};
    for (int t : {term}) {
        close(terms[t].energy, cpu[t].energy, "device vs CPU raw-fullD energy");
        for (int ab = 0; ab < 9; ++ab)
            close(terms[t].W[ab], cpu[t].W[ab], "device vs CPU full9 tensor");
    }
    const auto negative_k =
        run_gpu(d, g, r, rho, Orbitals{c, occ, -.23}, volume);
    for (int t : {0, 3}) {
        if (t != term)
            continue;
        close(negative_k[t].energy, terms[t].energy * (-.23 / .73),
              "signed k weight energy");
        for (int ab = 0; ab < 9; ++ab)
            close(negative_k[t].W[ab], terms[t].W[ab] * (-.23 / .73),
                  "signed k weight W");
    }
    if (!unequal && !shifted_k && amplitude == 1) {
        const auto repeated = run_gpu(d, g, r, rho, o, volume, 2);
        for (int t : {term}) {
            close(repeated[t].energy, 2 * terms[t].energy,
                  "caller-owned accumulation energy");
            for (int ab = 0; ab < 9; ++ab)
                close(repeated[t].W[ab], 2 * terms[t].W[ab],
                      "caller-owned accumulation W9");
        }
    }
    const char* names[] = {"kinetic", "hartree", "local", "nonlocal"};
    const std::array<double, 4> values = {
        value_t(g, o), value_h(g, rho, volume),
        value_local(d, g, r, rho, volume), value_nl(d, g, r, o, volume)};
    for (int t : {term}) {
        close(terms[t].energy, values[t], "independent operator energy");
        double antisym = 0;
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b)
                antisym = std::max(antisym, std::abs(terms[t].W[3 * a + b]
                                                     - terms[t].W[3 * b + a]));
        close(antisym, 0, "unprojected antisymmetric tensor");
        std::printf("TERM %s unequal=%d k=%d E_Ha=%.12g W9=", names[t], unequal,
                    shifted_k, terms[t].energy);
        for (double w : terms[t].W)
            std::printf(" %.12g", w);
        std::printf("\n");
    }
    for (double h : {3e-4, 1e-4, 3e-5, 1e-5, 3e-6}) {
        std::array<double, 4> errors{};
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) {
                std::array<std::array<double, 4>, 2> e{};
                for (int sign = 0; sign < 2; ++sign) {
                    auto f = identity();
                    f(a, b) += sign == 0 ? h : -h;
                    auto gs = transform(g, f);
                    auto rs = transform(r, f);
                    auto rh = rho;
                    for (auto& v : rh)
                        v /= f.det();
                    const double vs = volume * f.det();
                    e[sign] = {value_t(gs, o), value_h(gs, rh, vs),
                               value_local(d, gs, rs, rh, vs),
                               value_nl(d, gs, rs, o, vs)};
                    for (int ig = 0; ig < g.count(); ++ig)
                        for (std::size_t site = 0; site < r.size(); ++site)
                            close((gs.g[ig] + gs.kvec).dot(rs[site]),
                                  (g.g[ig] + g.kvec).dot(r[site]),
                                  "affine atom phase cancellation");
                }
                for (int t : {term}) {
                    const double fd = -(e[0][t] - e[1][t]) / (2 * h);
                    errors[t] = std::max(errors[t],
                                         std::abs(fd - terms[t].W[3 * a + b]));
                    if (h <= 1e-5)
                        close(fd, terms[t].W[3 * a + b],
                              "all-nine frozen operator strain derivative",
                              t >= 2 ? kRadialSlopeSlackHa : 1e-8);
                }
            }
        std::printf(
            "SWEEP unequal=%d k=%d h=%.4g max_dW_Ha=%.6g %.6g %.6g %.6g\n",
            unequal, shifted_k, h, errors[0], errors[1], errors[2], errors[3]);
    }
    // Rigid Cartesian rotation must leave energies invariant and rotate the full tensor.
    auto rot = identity();
    const double angle = .31;
    rot(0, 0) = rot(1, 1) = std::cos(angle);
    rot(0, 1) = -std::sin(angle);
    rot(1, 0) = std::sin(angle);
    auto gr = transform(g, rot);
    auto rr = transform(r, rot);
    const auto rotated = run_gpu(d, gr, rr, rho, o, volume);
    for (int t : {term}) {
        close(rotated[t].energy, terms[t].energy, "rotated energy");
        Mat3 tensor;
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b)
                tensor(a, b) = terms[t].W[3 * a + b];
        const auto want = rot * tensor * rot.transpose();
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b)
                close(rotated[t].W[3 * a + b], want(a, b),
                      "rotated unprojected tensor");
    }
    if (term == 3) {
        auto dropped = d;
        for (int i = 0; i < 6; ++i)
            for (int j = 0; j < 6; ++j)
                if (i != j)
                    dropped.d_ij[6 * i + j] = 0;
        require(std::abs(nonlocal(dropped, g, r, o, volume).energy
                         - terms[3].energy)
                    > 1e-5,
                "nonlocal off-diagonal D negative control must be nontrivial");
    }
    if (term == 0) {
        auto clipped = occ;
        for (auto& f : clipped)
            f = std::max(f, 0.);
        require(std::abs(kinetic(g, Orbitals{c, clipped, .73}).energy
                         - terms[0].energy)
                    > 1e-4,
                "signed occupation negative control must be nontrivial");
    }
    std::printf("PASS CUDA_PW_OPERATOR_COMPONENTS term=%d unequal=%d k=%d\n",
                term, unequal, shifted_k);
}

/// `run(term, ...)` over the six configurations: Γ and shifted k, equal and
/// unequal radial prefixes, and the small-D (1e9) and tiny-radial (1e-35)
/// projector gauges.
void run_all_configurations(int term) {
    run(term, false, false);
    run(term, true, false);
    run(term, false, true);
    run(term, true, true);
    run(term, true, true, 1e9);
    run(term, false, false, 1e-35);
}

// Packed two-spin nonlocal path (project → derivatives) and its
// independent per-spin references.
namespace packed {
struct PackedOutput {
    std::array<Term, 4> terms;
    std::vector<double> force;
};
PackedOutput run_gpu(const internal_data& d, const GList& g,
                     std::span<const Vec3> atoms, std::span<const C> rho,
                     Orbitals state, double volume, int repeats = 1,
                     bool with_virial = true) {
    using namespace ATV::cuda::pw::internal;
    d.validate();
    require(g.count() > 0
                && state.coefficients.size()
                       == state.occupations.size() * g.count(),
            "cold shape validation");
    // All cold upload sources precede the stream-owning resource object so an
    // exceptional stream drain occurs before the source vectors are destroyed.
    std::vector<double> Gx, Gy, Gz, qx, qy, qz, R, slope, local_value,
        local_slope, positions,
        occupation(state.occupations.begin(), state.occupations.end());
    std::vector<cufftDoubleComplex> coefficients, density_values, structure;
    std::vector<FrozenProjectorColumn> columns;
    const std::vector<FrozenProjectorSpecies> species{{0, 0, d.n_proj()}};
    for (const auto& r : atoms)
        for (int k = 0; k < 3; ++k)
            positions.push_back(r[k]);
    for (const auto& c : state.coefficients)
        coefficients.push_back({c.real(), c.imag()});
    for (const auto& c : rho)
        density_values.push_back({c.real(), c.imag()});
    // Same radial values the CPU reference uses (radial_table.h).
    LocalFourierTable local(d, volume, true);
    for (int i = 0; i < g.count(); ++i) {
        Gx.push_back(g.g[i][0]);
        Gy.push_back(g.g[i][1]);
        Gz.push_back(g.g[i][2]);
        const auto q = g.g[i] + g.kvec;
        qx.push_back(q[0]);
        qy.push_back(q[1]);
        qz.push_back(q[2]);
        const auto local_jet = local(g.g[i].norm());
        local_value.push_back(local_jet.value);
        local_slope.push_back(local_jet.slope);
        C s{};
        for (const auto& r : atoms)
            s += std::polar(1., -g.g[i].dot(r));
        structure.push_back({s.real(), s.imag()});
    }
    for (int p = 0; p < d.n_proj(); ++p) {
        RadialTable table([&d, p](AccReal radius) {
            return nc_projector_radial_jet(d, p, radius);
        });
        for (int i = 0; i < g.count(); ++i) {
            const auto radial = table((g.g[i] + g.kvec).norm());
            R.push_back(radial.value);
            slope.push_back(radial.slope_over_q);
        }
    }
    for (std::size_t atom = 0; atom < atoms.size(); ++atom)
        for (int l = 0; l <= d.l_max; ++l)
            for (int m = 0; m < 2 * l + 1; ++m) {
                const int start = columns.size();
                std::vector<int> radial;
                for (int p = 0; p < d.n_proj(); ++p)
                    if (d.kb[p].l == l)
                        radial.push_back(p);
                for (int p : radial)
                    columns.push_back(
                        {int(atom), l, m, p, start, int(radial.size()), 0});
            }
    std::array<ATV::cuda::pw::internal::FrozenOperatorVirial, 4> downloaded;
    std::vector<double> downloaded_force(3 * atoms.size());
    std::vector<cufftDoubleComplex> overlaps(columns.size());
    DeviceResources device(cudaStreamNonBlocking);
    const FrozenReciprocalView G{device.upload(Gx), device.upload(Gy),
                                 device.upload(Gz), g.count()},
        q{device.upload(qx), device.upload(qy), device.upload(qz), g.count()};
    const FrozenBandDeviceView orbital{device.upload(coefficients),
                                       device.upload(occupation),
                                       int(occupation.size()), state.k_weight};
    const FrozenLocalDeviceView lv{device.upload(local_value),
                                   device.upload(local_slope),
                                   device.upload(structure), 1};
    const auto* density = device.upload(density_values);
    auto* output =
        device.allocate<ATV::cuda::pw::internal::FrozenOperatorVirial>(4);
    if (cudaMemsetAsync(
            output, 0,
            4 * sizeof(ATV::cuda::pw::internal::FrozenOperatorVirial),
            device.stream)
        != cudaSuccess)
        throw std::runtime_error("zero frozen operator terms");
    FrozenNonlocalDeviceGeometry nl{q,
                                    device.upload(R),
                                    device.upload(slope),
                                    device.upload(d.d_ij),
                                    device.upload(positions),
                                    device.upload(columns),
                                    device.upload(species),
                                    1,
                                    int(columns.size()),
                                    4 * M_PI / std::sqrt(volume)};
    const std::size_t bc = columns.size() * occupation.size();
    FrozenNonlocalDeviceScratch scratch{
        device.allocate<cufftDoubleComplex>(columns.size() * g.count()),
        device.allocate<cufftDoubleComplex>(bc),
        device.allocate<cufftDoubleComplex>(bc),
        device.allocate<cufftDoubleComplex>(3 * bc)};
    auto* force = device.allocate<double>(3 * atoms.size());
    if (!with_virial)
        nl.slope_over_q = nullptr;
    if (cudaMemsetAsync(force, 0, 3 * atoms.size() * sizeof(double),
                        device.stream)
        != cudaSuccess)
        throw std::runtime_error("zero force");
    for (int repeat = 0; repeat < repeats; ++repeat) {
        ATV::cuda::pw::internal::kinetic_frozen_virial(q, orbital, output,
                                                       device.stream);
        ATV::cuda::pw::internal::hartree_frozen_virial(
            G, density, volume, output + 1, device.stream);
        ATV::cuda::pw::internal::local_potential_frozen_virial(
            G, density, volume, lv, output + 2, device.stream);
        ATV::cuda::pw::internal::project_frozen_nonlocal(
            nl, orbital, scratch, device.blas, device.stream);
        ATV::cuda::pw::internal::add_projected_nonlocal_derivatives(
            nl, orbital, scratch, device.blas,
            with_virial ? output + 3 : nullptr, force, device.stream);
    }
    if (cudaMemcpyAsync(overlaps.data(), scratch.c,
                        overlaps.size() * sizeof(cufftDoubleComplex),
                        cudaMemcpyDeviceToHost, device.stream)
        != cudaSuccess)
        throw std::runtime_error("download first-band overlaps");
    if (cudaMemcpyAsync(downloaded_force.data(), force,
                        downloaded_force.size() * sizeof(double),
                        cudaMemcpyDeviceToHost, device.stream)
        != cudaSuccess)
        throw std::runtime_error("download force");
    if (cudaMemcpyAsync(downloaded.data(), output, sizeof(downloaded),
                        cudaMemcpyDeviceToHost, device.stream)
            != cudaSuccess
        || cudaStreamSynchronize(device.stream) != cudaSuccess)
        throw std::runtime_error("download frozen operator component boundary");
    std::array<Term, 4> result;
    for (int t = 0; t < 4; ++t) {
        result[t].energy = downloaded[t].energy_ha;
        for (int ab = 0; ab < 9; ++ab)
            result[t].W[ab] = downloaded[t].virial_ha[ab];
    }
    for (std::size_t index = 0; index < columns.size(); ++index) {
        const auto column = columns[index];
        if (column.l != 3 || column.atom != 0)
            continue;
        C expected{};
        for (int mode = 0; mode < g.count(); ++mode) {
            const auto momentum = g.g[mode] + g.kvec;
            const auto jet =
                nc_projector_cartesian_jet(d, column.projector, momentum);
            expected += C{0, -1} * std::polar(1., momentum.dot(atoms[0]))
                        * (4 * M_PI / std::sqrt(volume)) * jet.value[column.m]
                        * state.coefficients[mode];
        }
        close(overlaps[index].x, expected.real(), "f overlap real");
        close(overlaps[index].y, expected.imag(), "f overlap imaginary");
    }
    return {result, downloaded_force};
}

void orthonormal(std::vector<C>& c, int ng) {
    for (int b = 0; b < 3; ++b) {
        for (int j = 0; j < b; ++j) {
            C dot{};
            for (int i = 0; i < ng; ++i)
                dot += std::conj(c[j * ng + i]) * c[b * ng + i];
            for (int i = 0; i < ng; ++i)
                c[b * ng + i] -= dot * c[j * ng + i];
        }
        double norm = 0;
        for (int i = 0; i < ng; ++i)
            norm += std::norm(c[b * ng + i]);
        require(norm > 1e-8, "independent orbital rows");
        for (int i = 0; i < ng; ++i)
            c[b * ng + i] /= std::sqrt(norm);
    }
}
void packing_case(bool shifted, double amplitude, int kind,
                  bool small = false) {
    auto d = nc_gauge_test::potential(amplitude, true, 3);
    auto g = nc_gauge_test::modes(shifted);
    if (small) {
        g.g.resize(4);
        g.h.resize(4);
        g.k.resize(4);
        g.l.resize(4);
        g.ekin.resize(4);
    }
    int ng = g.count();
    auto alpha = wave(g);
    orthonormal(alpha, ng);
    auto beta = alpha;
    for (int b = 0; b < 3; ++b)
        for (int i = 0; i < ng; ++i)
            beta[b * ng + i] = std::polar(1., .13 * (i + 1) * (b + 2))
                               * (.63 * alpha[((b + 1) % 3) * ng + i]
                                  + C{0, .37} * alpha[((b + 2) % 3) * ng + i]);
    orthonormal(beta, ng);
    std::vector<double> fa = {1, 1, 1}, fb = {1, 1, 0};
    double scale = 1;
    if (kind == 1) {
        fa = {1.1, -.3, 5e-15};
        fb = {.7, -1e-16, 0};
    }
    if (kind == 2) {
        fa = {0, 0, 5e-15};
        fb = {0, -1e-16, 0};
        scale = 1e15;
    }
    if (kind == 3) {
        beta = alpha;
        fa = {1, 1, 0};
        fb = fa;
    }
    if (kind == 4) {
        fa = {1., .8, 5e-15};
        fb = {.9, .3, 1e-16};
    }
    std::vector<C> packed = alpha;
    packed.insert(packed.end(), beta.begin(), beta.end());
    std::vector<double> f = fa;
    f.insert(f.end(), fb.begin(), fb.end());
    double crossgram = 0;
    for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b) {
            C x{};
            for (int i = 0; i < ng; ++i)
                x += std::conj(alpha[a * ng + i]) * beta[b * ng + i];
            crossgram = std::max(crossgram, std::abs(x));
        }
    require(crossgram > 1e-3, "cross-spin Gram intentionally nonzero");
    std::vector<Vec3> atoms = {{.2, .4, .7}, {1.1, -.3, .5}};
    std::vector<C> rho(ng);
    double volume = 125, weight = .37;
    Orbitals oa{alpha, fa, weight}, ob{beta, fb, weight}, op{packed, f, weight};
    auto a = run_gpu(d, g, atoms, rho, oa, volume),
         b = run_gpu(d, g, atoms, rho, ob, volume),
         both = run_gpu(d, g, atoms, rho, op, volume);
    double error = 0;
    for (int t : {0, 3}) {
        close(scale * both.terms[t].energy,
              scale * (a.terms[t].energy + b.terms[t].energy), "packed E sum");
        for (int ab = 0; ab < 9; ++ab) {
            double delta = std::abs(
                scale
                * (both.terms[t].W[ab] - a.terms[t].W[ab] - b.terms[t].W[ab]));
            error = std::max(error, delta);
            close(scale * both.terms[t].W[ab],
                  scale * (a.terms[t].W[ab] + b.terms[t].W[ab]),
                  "packed W9 sum");
        }
    }
    for (std::size_t i = 0; i < both.force.size(); ++i) {
        error = std::max(
            error, std::abs(scale * (both.force[i] - a.force[i] - b.force[i])));
        close(scale * both.force[i], scale * (a.force[i] + b.force[i]),
              "packed full NL forces sum");
    }
    auto ct = kinetic(g, op), cn = nonlocal(d, g, atoms, op, volume);
    close(scale * both.terms[0].energy, scale * ct.energy, "raw CPU T");
    close(scale * both.terms[3].energy, scale * cn.energy, "raw fullD CPU NL");
    for (int ab = 0; ab < 9; ++ab) {
        close(scale * both.terms[0].W[ab], scale * ct.W[ab], "CPU T W9");
        close(scale * both.terms[3].W[ab], scale * cn.W[ab], "CPU NL W9");
    }
    double fd_error = 0, force_error = 0;
    for (double h : {1e-5, 3e-6}) {
        for (int ab = 0; ab < 9; ++ab) {
            double et[2], en[2];
            for (int sign = 0; sign < 2; ++sign) {
                auto F = identity();
                F(ab / 3, ab % 3) += (sign == 0 ? h : -h);
                auto gf = transform(g, F);
                auto rf = transform(atoms, F);
                et[sign] = value_t(gf, op);
                en[sign] = value_nl(d, gf, rf, op, volume * F.det());
            }
            double dt = -(et[0] - et[1]) / (2 * h),
                   dn = -(en[0] - en[1]) / (2 * h);
            close(scale * both.terms[0].W[ab], scale * dt,
                  "T production value all9FD");
            close(scale * both.terms[3].W[ab], scale * dn,
                  "NL production value all9FD", kRadialSlopeSlackHa);
            fd_error =
                std::max({fd_error, scale * std::abs(dt - both.terms[0].W[ab]),
                          scale * std::abs(dn - both.terms[3].W[ab])});
        }
        for (int atom = 0; atom < 2; ++atom)
            for (int axis = 0; axis < 3; ++axis) {
                double e[2];
                for (int sign = 0; sign < 2; ++sign) {
                    auto r = atoms;
                    r[atom][axis] += (sign == 0 ? h : -h);
                    e[sign] = value_nl(d, g, r, op, volume);
                }
                double fd = -(e[0] - e[1]) / (2 * h);
                close(scale * both.force[3 * atom + axis], scale * fd,
                      "NL production fullF FD");
                force_error = std::max(
                    force_error,
                    scale * std::abs(fd - both.force[3 * atom + axis]));
            }
    }
    double wrong_last =
        scale * std::abs(both.terms[0].energy - b.terms[0].energy);
    require(wrong_last > 1e-6, "beta-only counterfactual distinguishable");
    std::vector<C> coherent = alpha;
    for (std::size_t i = 0; i < coherent.size(); ++i)
        coherent[i] += beta[i];
    double wrong_coherent =
        scale
        * std::abs(value_t(g, {coherent, fa, weight}) - both.terms[0].energy);
    require(wrong_coherent > 1e-6,
            "coherent spin sum counterfactual distinguishable");
    if (kind == 3) {
        std::vector<double> doubled = fa;
        for (auto& x : doubled)
            x *= 2;
        auto rks = run_gpu(d, g, atoms, rho, {alpha, doubled, weight}, volume);
        for (int t : {0, 3}) {
            close(rks.terms[t].energy, both.terms[t].energy,
                  "collapsed RKS energy");
            for (int ab = 0; ab < 9; ++ab)
                close(rks.terms[t].W[ab], both.terms[t].W[ab],
                      "collapsed RKS W9");
        }
        for (std::size_t i = 0; i < both.force.size(); ++i)
            close(rks.force[i], both.force[i], "collapsed RKS F");
    }
    std::printf("PASS PACKED_SPIN_OPERATORS shifted=%d gauge=%.17g kind=%d "
                "ng=%d live_bands=3 packed_bands=6 crossGram=%.17g "
                "sum_error_scaled=%.17g all9FD_scaled=%.17g "
                "fullF_FD_scaled=%.17g beta_only_error_scaled=%.17g "
                "coherent_error_scaled=%.17g comparison_scale=%.17g SCF=0\n",
                shifted, amplitude, kind, ng, crossgram, error, fd_error,
                force_error, wrong_last, wrong_coherent, scale);
}
} // namespace packed
} // namespace

TEST(FrozenOperatorVirial, AddProjectedNonlocalDerivativesMatchCpuBandForces) {
    const auto potential = nc_gauge_test::potential(1., true);
    const std::vector<Vec3> atoms{{.2, .4, .7}, {1.1, -.3, .5}};
    constexpr double volume = 125;
    for (bool shifted : {false, true}) {
        const auto grid = nc_gauge_test::modes(shifted);
        const auto coefficients = wave(grid);
        FinalBandBlock bands;
        bands.k_weight = .37;
        bands.occupations = {1.91, .86, .23};
        bands.coefficients.resize({bands.occupations.size(), grid.g.size()});
        ASSERT_EQ(coefficients.size(), bands.coefficients.size());
        std::copy(coefficients.begin(), coefficients.end(),
                  bands.coefficients.begin());
        KBProjectors projectors;
        setup_kb_projectors(projectors, grid, potential, atoms, volume);
        std::vector<Vec3> expected(atoms.size());
        accumulate_nl_forces_k(grid, projectors, bands, expected);
        const std::vector<C> rho(grid.g.size());
        const auto actual = packed::run_gpu(
            potential, grid, atoms, rho,
            {coefficients, bands.occupations, bands.k_weight}, volume);
        const auto repeated = packed::run_gpu(
            potential, grid, atoms, rho,
            {coefficients, bands.occupations, bands.k_weight}, volume, 2);
        for (std::size_t atom = 0; atom < atoms.size(); ++atom) {
            ASSERT_GT(expected[atom].norm(), 1e-8);
            for (int axis = 0; axis < 3; ++axis) {
                EXPECT_NEAR(actual.force[3 * atom + axis], expected[atom][axis],
                            1e-8 + 1e-7 * std::abs(expected[atom][axis]));
                EXPECT_NEAR(repeated.force[3 * atom + axis],
                            2 * expected[atom][axis],
                            2e-8 + 2e-7 * std::abs(expected[atom][axis]));
            }
        }
    }
}

TEST(FrozenOperatorVirial, KineticFrozenVirialMatchesCpuAndStrainDerivatives) {
    run_all_configurations(0);
}
TEST(FrozenOperatorVirial, HartreeFrozenVirialMatchesCpuAndStrainDerivatives) {
    run_all_configurations(1);
}
TEST(FrozenOperatorVirial,
     LocalPotentialFrozenVirialMatchesCpuAndStrainDerivatives) {
    run_all_configurations(2);
}
TEST(FrozenOperatorVirial, NonlocalFrozenVirialMatchesCpuAndStrainDerivatives) {
    run_all_configurations(3);
}

TEST(FrozenOperatorVirial,
     AddProjectedNonlocalDerivativesMatchSignedOccupations) {
    // Signed off-diagonal D within each angular channel (coupled KB).
    const auto potential = nc_gauge_test::potential(1., true);
    const auto sphere = nc_gauge_test::modes(true);
    const std::vector<Vec3> atoms{{.2, .4, .7}, {1.1, -.3, .5}};
    const auto coefficients = wave(sphere);
    // A zero middle band and a negative tail exclude sqrt(f) factorizations.
    const std::array<double, 3> occupations{1.3, 0., -.08};
    const Orbitals state{coefficients, occupations, .375};
    const auto expected = nonlocal(potential, sphere, atoms, state, 125.);
    const auto actual =
        packed::run_gpu(potential, sphere, atoms, density(), state, 125.);
    close(actual.terms[3].energy, expected.energy, "signed-occupation energy");
    for (int ab = 0; ab < 9; ++ab)
        close(actual.terms[3].W[ab], expected.W[ab],
              "signed-occupation virial");
    // Force-only calls omit radial slopes and accumulate across launches.
    const auto twice = packed::run_gpu(potential, sphere, atoms, density(),
                                       state, 125., 2, false);
    for (int i = 0; i < 6; ++i) {
        auto moved = atoms;
        constexpr double step = 1e-5;
        moved[i / 3][i % 3] += step;
        const double plus =
            nonlocal(potential, sphere, moved, state, 125.).energy;
        moved[i / 3][i % 3] -= 2 * step;
        const double minus =
            nonlocal(potential, sphere, moved, state, 125.).energy;
        const double force = (minus - plus) / (2 * step);
        close(actual.force[i], force, "signed-occupation force");
        close(twice.force[i], 2 * force, "accumulated slope-free force");
    }
}

TEST(FrozenOperatorVirial,
     AddProjectedNonlocalDerivativesIncludeLastBandBeyondGridLimit) {
    // Signed off-diagonal D within each angular channel (coupled KB).
    const auto potential = nc_gauge_test::potential(1., true);
    const auto g = nc_gauge_test::modes(true);
    const std::vector<Vec3> atoms{{.2, .4, .7}};
    const auto psi = wave(g);
    const std::array<double, 3> f{0., 0., .71};
    const Orbitals reference{psi, f, .125};

    // Leave only the final band occupied. Its nine modes and eighteen
    // projector overlaps both lie beyond the first 4096 blocks.
    const std::size_t bands = 4096 * 256 / g.count() + 2;
    std::vector<C> coefficients(bands * g.count());
    std::copy(psi.begin(), psi.end(), coefficients.end() - psi.size());
    std::vector<double> occupations(bands);
    occupations.back() = f.back();
    const auto actual =
        packed::run_gpu(potential, g, atoms, density(),
                        {coefficients, occupations, .125}, 125.);
    double largest = 0.;
    for (int axis = 0; axis < 3; ++axis) {
        auto moved = atoms;
        constexpr double step = 1e-5;
        moved[0][axis] += step;
        const double plus =
            nonlocal(potential, g, moved, reference, 125.).energy;
        moved[0][axis] -= 2 * step;
        const double minus =
            nonlocal(potential, g, moved, reference, 125.).energy;
        const double expected = (minus - plus) / (2 * step);
        largest = std::max(largest, std::abs(expected));
        close(actual.force[axis], expected, "last occupied band");
    }
    EXPECT_GT(largest, 1e-6);
}

// Packed α/β orbitals through project_frozen_nonlocal →
// add_projected_nonlocal_derivatives (one
// shared scratch contract) equal the sum of independent per-spin launches,
// the CPU raw full-D reference and finite differences; beta-only and
// coherent-sum counterfactuals are distinguishable.
TEST(FrozenOperatorVirial,
     ProjectFrozenNonlocalPackedSpinsMatchIndependentSpinSum) {
    using packed::packing_case;
    for (bool shifted : {false, true}) {
        for (double gauge : {1., std::ldexp(1., 30), std::ldexp(1., -30)})
            for (int kind : {0, 1})
                packing_case(shifted, gauge, kind);
        packing_case(shifted, 1., 2);
        packing_case(shifted, 1., 3);
    }
    packing_case(false, 1., 0, true);
    packing_case(false, 1., 4);
}

TEST(FrozenOperatorVirial,
     KineticFrozenVirialAcceptsEmptyInputWithoutDeviceWork) {
    namespace dev = ATV::cuda::pw::internal;
    EXPECT_NO_THROW(dev::kinetic_frozen_virial({}, {}, nullptr, nullptr));
}

TEST(FrozenOperatorVirial, KineticFrozenVirialRejectsNegativeShape) {
    namespace dev = ATV::cuda::pw::internal;
    dev::FrozenReciprocalView invalid{};
    invalid.count = -1;
    EXPECT_THROW(dev::kinetic_frozen_virial(invalid, {}, nullptr, nullptr),
                 std::invalid_argument);
    dev::FrozenBandDeviceView bands{};
    bands.bands = -1;
    EXPECT_THROW(dev::kinetic_frozen_virial({}, bands, nullptr, nullptr),
                 std::invalid_argument);
}

TEST(FrozenOperatorVirial,
     HartreeFrozenVirialAcceptsEmptyInputWithoutDeviceWork) {
    namespace dev = ATV::cuda::pw::internal;
    EXPECT_NO_THROW(
        dev::hartree_frozen_virial({}, nullptr, 1, nullptr, nullptr));
}

TEST(FrozenOperatorVirial, HartreeFrozenVirialRejectsZeroVolume) {
    namespace dev = ATV::cuda::pw::internal;
    EXPECT_THROW(dev::hartree_frozen_virial({}, nullptr, 0, nullptr, nullptr),
                 std::invalid_argument);
}

TEST(FrozenOperatorVirial,
     LocalPotentialFrozenVirialAcceptsEmptyInputWithoutDeviceWork) {
    namespace dev = ATV::cuda::pw::internal;
    EXPECT_NO_THROW(dev::local_potential_frozen_virial({}, nullptr, 1, {},
                                                       nullptr, nullptr));
}

TEST(FrozenOperatorVirial,
     NonlocalFrozenVirialAcceptsEmptyInputWithoutDeviceWork) {
    namespace dev = ATV::cuda::pw::internal;
    EXPECT_NO_THROW(
        dev::nonlocal_frozen_virial({}, {}, {}, nullptr, nullptr, nullptr));
}

// A borrowed cuBLAS handle bound to another stream, or in device pointer
// mode, is refused before any launch: the output sentinel and the handle's
// stream and pointer mode are left as the caller set them.
TEST(FrozenOperatorVirial,
     NonlocalFrozenVirialRejectsBlasMismatchPreservingOutputAndHandle) {
    namespace dev = ATV::cuda::pw::internal;
    // Host sources outlive the resources' exception-path stream drain.
    std::vector<double> scalar{1}, position{0, 0, 0};
    std::vector<cufftDoubleComplex> coefficient{{1, 0}};
    std::vector<dev::FrozenProjectorColumn> columns{{0, 0, 0, 0, 0, 1, 0}};
    std::vector<dev::FrozenProjectorSpecies> species{{0, 0, 1}};
    std::vector<dev::FrozenOperatorVirial> sentinel(1);
    sentinel[0].energy_ha = 11;
    for (int i = 0; i < 9; ++i)
        sentinel[0].virial_ha[i] = 12 + i;
    dev::FrozenOperatorVirial result{};
    DeviceResources device;
    DeviceResources other;
    auto* one = device.upload(scalar);
    dev::FrozenReciprocalView q{one, one, one, 1};
    dev::FrozenBandDeviceView state{device.upload(coefficient), one, 1, 1};
    dev::FrozenNonlocalDeviceGeometry geometry{q,
                                               one,
                                               one,
                                               one,
                                               device.upload(position),
                                               device.upload(columns),
                                               device.upload(species),
                                               1,
                                               1,
                                               1};
    dev::FrozenNonlocalDeviceScratch scratch{
        device.allocate<cufftDoubleComplex>(1),
        device.allocate<cufftDoubleComplex>(1),
        device.allocate<cufftDoubleComplex>(1),
        device.allocate<cufftDoubleComplex>(1)};
    auto* output = device.upload(sentinel);
    EXPECT_THROW(dev::nonlocal_frozen_virial(geometry, state, scratch,
                                             device.blas, output, other.stream),
                 std::invalid_argument);
    cudaStream_t stream = nullptr;
    ASSERT_EQ(cublasGetStream(device.blas, &stream), CUBLAS_STATUS_SUCCESS);
    EXPECT_EQ(stream, device.stream);
    ASSERT_EQ(cublasSetPointerMode(device.blas, CUBLAS_POINTER_MODE_DEVICE),
              CUBLAS_STATUS_SUCCESS);
    EXPECT_THROW(dev::nonlocal_frozen_virial(geometry, state, scratch,
                                             device.blas, output,
                                             device.stream),
                 std::invalid_argument);
    cublasPointerMode_t mode;
    ASSERT_EQ(cublasGetPointerMode(device.blas, &mode), CUBLAS_STATUS_SUCCESS);
    EXPECT_EQ(mode, CUBLAS_POINTER_MODE_DEVICE);
    ASSERT_EQ(cudaMemcpyAsync(&result, output, sizeof(result),
                              cudaMemcpyDeviceToHost, device.stream),
              cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(device.stream), cudaSuccess);
    EXPECT_EQ(result.energy_ha, sentinel[0].energy_ha);
    for (int i = 0; i < 9; ++i)
        EXPECT_EQ(result.virial_ha[i], sentinel[0].virial_ha[i]);
}

TEST(FrozenOperatorVirial, CoreChargeFrozenVirialAccumulatesCpuStrainTerm) {
    namespace dev = ATV::cuda::pw::internal;
    // W_ab += Ω Σ_G Re[V*(G) s(G)] G_a G_b, the CPU CoreCorrection term.
    const std::vector<std::array<double, 3>> g{
        {0, 0, 0}, {1, -2, 3}, {-.5, .25, 2}};
    const std::vector<cufftDoubleComplex> potential{
        {12, 0}, {3, -1}, {-.4, .7}};
    const std::vector<cufftDoubleComplex> slope{{0, 0}, {1, 2}, {.3, -.6}};
    constexpr double omega = 2;
    std::vector<double> axes[3];
    for (const auto& mode : g)
        for (int a = 0; a < 3; ++a)
            axes[a].push_back(mode[a]);
    double* d_axes[3];
    cufftDoubleComplex *d_potential, *d_slope;
    dev::FrozenOperatorVirial* d_out;
    for (int a = 0; a < 3; ++a) {
        ASSERT_EQ(cudaMalloc(&d_axes[a], g.size() * sizeof(double)),
                  cudaSuccess);
        ATV_CUDA_CHECK(cudaMemcpy(d_axes[a], axes[a].data(),
                                  g.size() * sizeof(double),
                                  cudaMemcpyHostToDevice));
    }
    ASSERT_EQ(cudaMalloc(&d_potential, g.size() * sizeof(cufftDoubleComplex)),
              cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_slope, g.size() * sizeof(cufftDoubleComplex)),
              cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_out, sizeof(dev::FrozenOperatorVirial)),
              cudaSuccess);
    ATV_CUDA_CHECK(cudaMemcpy(d_potential, potential.data(),
                              g.size() * sizeof(cufftDoubleComplex),
                              cudaMemcpyHostToDevice));
    ATV_CUDA_CHECK(cudaMemcpy(d_slope, slope.data(),
                              g.size() * sizeof(cufftDoubleComplex),
                              cudaMemcpyHostToDevice));
    dev::FrozenOperatorVirial initial{.5, {1, 2, 3, 4, 5, 6, 7, 8, 9}};
    ATV_CUDA_CHECK(
        cudaMemcpy(d_out, &initial, sizeof initial, cudaMemcpyHostToDevice));
    const dev::FrozenReciprocalView view{d_axes[0], d_axes[1], d_axes[2],
                                         static_cast<int>(g.size())};
    dev::core_charge_frozen_virial(view, d_potential, d_slope, omega, d_out,
                                   nullptr);
    dev::FrozenOperatorVirial result{};
    ASSERT_EQ(cudaMemcpy(&result, d_out, sizeof result, cudaMemcpyDeviceToHost),
              cudaSuccess);
    EXPECT_EQ(result.energy_ha, .5);
    for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b) {
            double expected = initial.virial_ha[3 * a + b];
            for (std::size_t m = 0; m < g.size(); ++m)
                expected += omega
                            * (potential[m].x * slope[m].x
                               + potential[m].y * slope[m].y)
                            * g[m][a] * g[m][b];
            EXPECT_NEAR(result.virial_ha[3 * a + b], expected, 1e-13);
        }
    EXPECT_THROW(dev::core_charge_frozen_virial(view, nullptr, d_slope, omega,
                                                d_out, nullptr),
                 std::exception);
    for (auto* axis : d_axes)
        cudaFree(axis);
    cudaFree(d_potential);
    cudaFree(d_slope);
    cudaFree(d_out);
}
