#include "atomiverse/cuda/scf/internal/rt_moments.h"
#include "atomiverse/cpu/scf/internal/integrals.h"
#include "atomiverse/cpu/scf/internal/one_electron.h"
#include <xtensor-blas/xlinalg.hpp>
namespace ATV::cuda::scf::internal {
RTMoments::RTMoments(const cpu::Frame& frame, cpu::scf::BasisSet basis,
                     int charge) {
    using namespace cpu::scf;
    const AtomList atoms(frame, charge);
    if (atoms.n_electrons <= 0 || atoms.n_electrons % 2)
        throw std::invalid_argument("RTTDHF requires a closed shell");
    const ShellList shells(atoms, basis);
    for (const auto& atom : atoms.atoms)
        for (int a = 0; a < 3; ++a)
            nuclear[a] += atom.Z * atom.pos[a];
    const double origin[3] = {};
    const MultipoleIntegrals moments(shells.shells.data(), shells.n_basis,
                                     origin);
    xt::xtensor<double, 2> transform;
    const bool spherical =
        angular_convention(basis) == basis_data::AngularConvention::Spherical;
    if (spherical)
        (void)cpu::scf::internal::IntegralWorkspace::overlap(shells,
                                                             &transform);
    for (int a = 0; a < 3; ++a) {
        auto r = moments.dipole(a);
        if (spherical) {
            const auto temp = xt::linalg::dot(r, transform);
            r = xt::linalg::dot(xt::transpose(transform), temp);
        }
        position.insert(position.end(), r.begin(), r.end());
    }
}
} // namespace ATV::cuda::scf::internal
