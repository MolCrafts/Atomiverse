/// Standalone public UHF-TDA replay. Pass o2, water or (CPU) h32. See REFERENCE.md.
#ifdef ATV_HAS_CUDA
#include "atomiverse/cuda/frame/types.cuh"
#include "atomiverse/cuda/scf/tdhf.cuh"
#include <cmath>
#include <numeric>
#include <span>
#endif
#include <iomanip>
#include <iostream>
#include <string_view>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/scf/methods.h"

int main(int argc, char** argv) {
    using namespace ATV;
    using namespace cpu::scf;
    const bool chain = argc == 2 && std::string_view(argv[1]) == "h32";
    if (argc != 2)
        return 2;
#ifdef ATV_HAS_CUDA
    // The device comparison below uses the archived small-molecule groups.
    if (chain)
        return 2;
#endif
    const bool oxygen = std::string_view(argv[1]) == "o2";
    if (!chain && !oxygen && std::string_view(argv[1]) != "water")
        return 2;
    const int atoms = chain ? 32 : oxygen ? 2 : 3;
    cpu::Frame f(atoms);
    constexpr double y[] = {0., 0.7572, -0.7572};
    constexpr double z[] = {0.1173, -0.4692, -0.4692};
    // Match upload_position's coordinate precision on the CPU twin.
    // Only single mode rounds these inputs. SCF still runs in FP64.
#ifdef ATV_HAS_CUDA
    using Coordinate = ATV::cuda::mixed_t;
#else
    using Coordinate = double;
#endif
    for (int i = 0; i < atoms; ++i) {
        if (chain) {
            f.span(kAtom_atomic_number)[i] = 1;
            f.span(kAtom_mass)[i] = 1.008;
            f.span(kAtom_x)[i] = 3. * (i / 2);
            f.span(kAtom_y)[i] = 0.;
            f.span(kAtom_z)[i] = i % 2 * (i < 2 ? 1.10 : 0.74);
            continue;
        }
        f.span(kAtom_atomic_number)[i] = oxygen || i == 0 ? 8 : 1;
        f.span(kAtom_mass)[i] = oxygen || i == 0 ? 15.999 : 1.008;
        f.span(kAtom_x)[i] = 0.;
        f.span(kAtom_y)[i] = static_cast<Coordinate>(oxygen ? 0. : y[i]);
        f.span(kAtom_z)[i] =
            static_cast<Coordinate>(oxygen ? 1.2075 * i : z[i]);
    }
    f.box = cpu::Box::cubic(chain ? 70. : 20.);
#ifdef ATV_HAS_CUDA
    auto device_frame = f;
#endif
    const double tol = chain ? 1e-13 : 1e-12;
    UHF mf(BasisSet::STO3G,
           chain    ? 16
           : oxygen ? 9
                    : 5,
           chain    ? 15
           : oxygen ? 7
                    : 4,
           oxygen ? 0 : 1, tol, 200);
    mf.init_guess = InitGuess::MINAO;
    // Transition strengths are first order in orbital error. Resolve the
    // reference to the tolerance documented in REFERENCE.md.
    mf.conv_tol_grad = tol;
    mf.run(f);
    TDA<UHF> td(mf);
    const auto result = td.run(chain ? 511 : oxygen ? 30 : 22);
    if (!result.tda || result.alda)
        return 1;
#ifdef ATV_HAS_CUDA
    using Device = ATV::cuda::scf::UHF;
    Device gpu(BasisSet::STO3G, oxygen ? 9 : 5, oxygen ? 7 : 4, oxygen ? 0 : 1,
               1e-12, 200, 0., false);
    gpu.run(device_frame);
    ATV::cuda::scf::TDA<Device> response(gpu);
    const int roots = oxygen ? 30 : 22;
    const auto lowest = response.run(1);
    const auto device = response.run(roots);
    if (!gpu.last_scf_on_device() || !device.tda || device.alda
        || !(std::abs(mf.energy() - gpu.energy())
             < 1e-9 * std::abs(mf.energy())))
        return 1;
    // A partial request must preserve the lowest root and both spin
    // workspaces for a subsequent full-spectrum solve.
    if (lowest.energy_ev.size() != 1
        || !(std::abs(lowest.energy_ev.front() - result.energy_ev.front())
             < 1e-9 * result.energy_ev.front()))
        return 1;
    // Group traces alone cannot detect duplicated roots in a degenerate
    // subspace. Check X X^T in each backend's own orbital basis.
    for (int spin = 0; spin < 2; ++spin) {
        const auto& x = td.amplitudes()[spin];
        if (x.shape() != response.amplitudes()[spin].shape()
            || x.shape()[0] != static_cast<std::size_t>(roots))
            return 1;
    }
    for (const auto* blocks : {&td.amplitudes(), &response.amplitudes()}) {
        for (int i = 0; i < roots; ++i)
            for (int j = 0; j <= i; ++j) {
                double overlap = 0.;
                for (const auto& block : *blocks) {
                    const auto stride = block.size() / roots;
                    const auto* row = block.data() + i * stride;
                    overlap += std::inner_product(
                        row, row + stride, block.data() + j * stride, 0.);
                }
                if (!(std::abs(overlap - (i == j)) < 1e-9)) {
                    std::cerr << argv[1] << " roots " << i << " and " << j
                              << " amplitude overlap " << overlap << '\n';
                    return 1;
                }
            }
    }
    // PySCF multiplet sizes in energy order. A negative size marks a
    // dipole-forbidden group. Neither backend chooses its own zero gate.
    constexpr int o2[] = {-2, -1, -2, 1, 2,  -2, 1, 2,  -2, -1, 1,
                          -2, -1, 1,  1, -2, 2,  1, -1, 1,  -1};
    constexpr int water[] = {1, -1, 1, 1, 1, 1, 1, -1, 1, 1, 1,
                             1, 1,  1, 1, 1, 1, 1, 1,  1, 1, 1};
    const std::span<const int> groups =
        oxygen ? std::span<const int>(o2) : std::span<const int>(water);
    int start = 0;
    for (int size : groups) {
        const int end = start + std::abs(size);
        if (end > roots)
            return 1;
        double strength = 0.;
        double df = 0., gram[3][3]{}, trace[2]{};
        for (int j = start; j < end; ++j) {
            if (!(std::abs(result.energy_ev[j] - device.energy_ev[j])
                  < 1e-9 * result.energy_ev[j]))
                return 1;
            strength += result.oscillator_strength[j];
            df += result.oscillator_strength[j] - device.oscillator_strength[j];
            for (int a = 0; a < 3; ++a)
                for (int b = 0; b < 3; ++b)
                    gram[a][b] += result.transition_dipole_au(j, a)
                                      * result.transition_dipole_au(j, b)
                                  - device.transition_dipole_au(j, a)
                                        * device.transition_dipole_au(j, b);
            for (int spin = 0; spin < 2; ++spin) {
                const auto& x = td.amplitudes()[spin];
                const auto& y = response.amplitudes()[spin];
                for (std::size_t k = j * x.size() / roots;
                     k < (j + 1) * x.size() / roots; ++k)
                    trace[spin] +=
                        x.data()[k] * x.data()[k] - y.data()[k] * y.data()[k];
            }
        }
        double norm = 0.;
        for (auto& row : gram)
            for (double value : row)
                norm += value * value;
        if (size < 0 && !(strength < 1e-9 && strength - df < 1e-9))
            return 1;
        if (!(std::abs(df) < 1e-9 * (size < 0 ? 1. : strength)
              && std::sqrt(norm) < 1e-9 && std::abs(trace[0]) < 1e-9
              && std::abs(trace[1]) < 1e-9)) {
            std::cerr << std::setprecision(17) << argv[1] << " roots [" << start
                      << ", " << end << ") strength error " << std::abs(df)
                      << " (limit " << 1e-9 * (size < 0 ? 1. : strength)
                      << "), dipole Gram error " << std::sqrt(norm)
                      << ", spin trace errors " << std::abs(trace[0]) << ' '
                      << std::abs(trace[1]) << '\n';
            return 1;
        }
        start = end;
    }
    if (start != roots)
        return 1;
#endif
    std::cout << std::setprecision(17);
    auto print = [](const auto& values) {
        for (double x : values)
            std::cout << x << ' ';
        std::cout << '\n';
    };
#ifdef ATV_HAS_CUDA
    std::cout << gpu.energy() << '\n';
    print(device.energy_ev);
    print(device.oscillator_strength);
    print(device.transition_dipole_au);
    for (const auto& x : response.amplitudes())
        print(x);
#endif
    std::cout << mf.energy() << '\n';
    using Spin = SlaterDeterminant::Spin;
    for (auto spin : {Spin::alpha, Spin::beta}) {
        print(mf.determinant().occupations(spin));
        print(mf.determinant().coefficients(spin));
    }
    print(result.energy_ev);
    print(result.oscillator_strength);
    print(result.transition_dipole_au);
    for (const auto& x : td.amplitudes())
        print(x);
}
