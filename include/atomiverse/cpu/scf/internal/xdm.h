#pragma once
#include "atomiverse/cpu/scf/internal/basis_workspace.h"
#include "atomiverse/cpu/scf/xdm.h"
#include <functional>

namespace ATV::cpu::scf::internal
{
void validate_references(std::span<const XDM::Reference> references);
std::vector<const XDM::Reference*> xdm_references(std::span<const native::Atom> centers,
                                                  std::span<const XDM::Reference> references);
void validate_xdm(BasisSet basis, double a1, double a2, std::span<const XDM::Reference> references);

// Validated host setup shared by the two molecular quadratures. References
// borrow the method's immutable neutral data for the duration of calc_energy().
struct XDMInput
{
    AtomList mol;
    ShellList shells;
    std::vector<const XDM::Reference*> refs;
    std::vector<int> columns;
    int no;
    XDMInput(const Frame& frame, const SlaterDeterminant& det, BasisSet basis,
             std::span<const XDM::Reference> references);
};
struct XDMQuadrature
{
    struct RadialNode
    {
        int center;
        double r, weight;
    };
    std::vector<double> scale, sep, occupied, max_c;
    std::vector<RadialNode> nodes;
    explicit XDMQuadrature(std::span<const native::Atom> centers);
    // Return the occupied coefficients in panel order, borrowing either
    // occupied or the thread-local scratch if the panel omits zero columns.
    using Panel =
        std::function<std::span<const double>(std::span<const std::array<double, 3>>, double*, std::vector<double>&)>;
    // One tile of values, spatial gradients and Laplacians per basis function.
    [[nodiscard]] std::vector<XDM::Atom> integrate(std::span<const native::Atom> centers,
                                                   std::span<const XDM::Reference* const> refs, int no,
                                                   const Panel& panel) const;
    XDMQuadrature(const XDMInput& input, const SlaterDeterminant& det);
};
} // namespace ATV::cpu::scf::internal
