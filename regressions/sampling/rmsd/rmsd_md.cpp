// Feed the asymmetric input from the RMSD deck. See REFERENCE.md.
#include <stdexcept>

#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "replay.h"

#ifdef __CUDACC__
#include "atomiverse/cuda/bias/harmonic_bias.cuh"
#include "atomiverse/cuda/dynamics/md.cuh"
#include "atomiverse/cuda/dynamics/velocity_verlet.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
namespace backend = ATV::cuda;
#else
namespace backend = ATV::cpu;
#endif

using namespace ATV;

int main() {
    std::cout << std::setprecision(17);
    std::string name;
    double k, center;
    int nr, n;
    std::cin.exceptions(std::ios::failbit | std::ios::badbit);
    std::cin >> name >> k >> center >> nr >> n;
    cpu::Frame reference(nr), input(n);
    replay::read(reference, input);
    for (bool split : {true, false}) {
        cpu::Frame current(input);
        backend::bias::HarmonicBias bias(
            std::make_unique<cpu::bias::RmsdCV>(reference), k, center);
        backend::md::MD md;
        md.set_units("metal");
#ifdef __CUDACC__
        md.set_neighbor(ATV::cuda::NeighborList{3., .3});
#else
        md.set_neighbor(
            cpu::md::NeighborList<>{3., .3, 1, 0, false}.set_atom_sort(1, 1.));
#endif
        md.set_evaluator_ref(bias);
        md.set_integrator(backend::md::VelocityVerlet{.001});
        md.set_thermo(1, {"pe", "press"});
        md.build();
        auto advance = [&](int steps, const std::string& label) {
            if (md.run(current, steps) != steps)
                throw std::runtime_error("incomplete RMSD trajectory");
            replay::write(label, bias.last_cv(), current);
        };
        if (split) {
            advance(0, name);
            advance(1, "step1");
            advance(3, "step4");
        } else {
            advance(4, "uninterrupted");
        }
#ifndef __CUDACC__
        // CUDA sorts neighbor indices while CPU permutes the Frame itself.
        if (std::equal(input.span(kAtom_tag).data(),
                       input.span(kAtom_tag).data() + n,
                       current.span(kAtom_tag).data()))
            throw std::runtime_error("expected a spatial permutation");
#endif
        if (split) {
            // Removing a selected tag between runs must fail input preflight.
            for (int i = 0; i < n; ++i)
                if (current.span(kAtom_tag)[i] == reference.span(kAtom_tag)[0])
                    current.span(kAtom_tag)[i] = 999;
            try {
                md.run(current, 1);
#ifdef __CUDACC__
            } catch (const std::invalid_argument& e) {
                if (std::string(e.what()).find("input changes")
                    == std::string::npos)
                    throw;
#else
            } catch (const std::runtime_error& e) {
                if (std::string(e.what()).find("identity/topology")
                    == std::string::npos)
                    throw;
#endif
                continue;
            }
            throw std::runtime_error("MD accepted a changed selection");
        }
    }
}
