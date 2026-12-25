#pragma once
#include "atomiverse/cpu/scf/internal/basis_workspace.h"
#include "atomiverse/cpu/scf/xdm.h"

namespace ATV::cpu::scf::internal {
void validate_xdm(BasisSet basis, double a1, double a2,
                  std::span<const XDM::Reference> references);

// Validated host setup shared by the two molecular quadratures. References
// borrow the method's immutable neutral data for the duration of run().
struct XDMInput {
    struct RadialNode {
        int center;
        double r, weight;
    };
    AtomList mol;
    ShellList shells;
    std::vector<const XDM::Reference*> refs;
    std::vector<double> scale, sep, occupied, max_c;
    std::vector<RadialNode> nodes;
    int no;
    XDMInput(const Frame& frame, const SlaterDeterminant& det, BasisSet basis,
             std::span<const XDM::Reference> references);
};
} // namespace ATV::cpu::scf::internal
