// Feed the asymmetric input from the RMSD deck. See REFERENCE.md.
#include <stdexcept>

#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "replay.h"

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
        cpu::bias::HarmonicBias bias(
            std::make_unique<cpu::bias::RmsdCV>(reference), k, center);
        cpu::md::MD md;
        md.set_units("metal");
        md.set_neighbor(
            cpu::md::NeighborList<>{3., .3, 1, 0, false}.set_atom_sort(1, 1.));
        md.set_evaluator_ref(bias);
        md.set_integrator(cpu::md::VelocityVerlet{.001});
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
        if (std::equal(input.span(kAtom_tag).data(),
                       input.span(kAtom_tag).data() + n,
                       current.span(kAtom_tag).data()))
            throw std::runtime_error("expected a spatial permutation");
        if (split) {
            // Removing a selected tag between runs must fail input preflight.
            for (int i = 0; i < n; ++i)
                if (current.span(kAtom_tag)[i] == reference.span(kAtom_tag)[0])
                    current.span(kAtom_tag)[i] = 999;
            try {
                md.run(current, 1);
            } catch (const std::runtime_error& e) {
                if (std::string(e.what()).find("identity/topology")
                    == std::string::npos)
                    throw;
                continue;
            }
            throw std::runtime_error("MD accepted a changed selection");
        }
    }
}
