#pragma once
#include "atomiverse/cpu/scf/internal/basis_workspace.h"
#include "atomiverse/cpu/scf/xdm.h"

namespace ATV::cpu::scf::internal {
void validate_xdm(BasisSet basis, double a1, double a2,
                  std::span<const XDM::Reference> references);

// Validated host setup shared by the two molecular quadratures. References
// borrow the method's immutable neutral data for the duration of calc_energy().
struct XDMInput {
    AtomList mol;
    ShellList shells;
    std::vector<const XDM::Reference*> refs;
    std::vector<int> columns;
    int no;
    XDMInput(const Frame& frame, const SlaterDeterminant& det, BasisSet basis,
             std::span<const XDM::Reference> references);
};
struct XDMQuadrature {
    struct RadialNode {
        int center;
        double r, weight;
    };
    std::vector<double> scale, sep, occupied, max_c;
    std::vector<RadialNode> nodes;
    XDMQuadrature(const XDMInput& input, const SlaterDeterminant& det);
};
} // namespace ATV::cpu::scf::internal
