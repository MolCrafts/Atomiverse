/// @file Restricted Gamma-point GAPW self consistency.
#include "atomiverse/cpu/gpw/gapw_rks.h"
#include "atomiverse/cpu/gpw/internal/gapw_ks.h"
#include "atomiverse/cpu/gpw/internal/scf_paths.h"
#include "atomiverse/cpu/linalg/eigensolve.h"
#include "atomiverse/cpu/linalg/internal/diis_mixer.h"
#include "atomiverse/cpu/units/frame.h"
#include <cmath>
#include <limits>
#include <numeric>
#include <xtensor/core/xnoalias.hpp>

namespace ATV::cpu::gpw
{
GapwRks::GapwRks(double cutoff_ry, double tol, int max_iter) : cutoff_ry_(cutoff_ry), tol_(tol), max_iter_(max_iter)
{
    if (!std::isfinite(cutoff_ry) || cutoff_ry <= 0 || !std::isfinite(tol) || tol <= 0 || max_iter < 1)
    {
        throw std::invalid_argument("GapwRks requires positive finite cutoff, tolerance and iteration limit");
    }
}

void GapwRks::build(const Frame& frame)
{
    species_.clear();
    if (frame.nlocal() < 1 || frame.nghost() || !frame.has("atoms", "atomic_number") ||
        frame.box.periodic() != std::array{true, true, true})
    {
        throw std::invalid_argument("GapwRks needs local atoms with atomic_number and a periodic orthorhombic cell");
    }
    for (double length : internal::cell_from_box(frame.box))
    {
        if (!(length > 0 && std::isfinite(length)))
        {
            throw std::invalid_argument("GapwRks requires positive cell lengths");
        }
    }
    const auto z = frame.span(kAtom_atomic_number);
    int electrons = 0;
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        if (z[i] != 1 && z[i] != 6 && z[i] != 8)
        {
            throw std::invalid_argument("GapwRks requires H, C or O");
        }
        electrons += z[i];
    }
    if (electrons % 2)
    {
        throw std::invalid_argument("GapwRks requires an even neutral electron count");
    }
    species_.assign(z.data(), z.data() + frame.nlocal());
}

GapwResult GapwRks::calc_energy(Frame& frame) const
{
    if (units::needs_conversion(frame, "electronic"))
    {
        return units::evaluate_in(frame, "electronic", [&](Frame& native) { return calc_energy(native); });
    }
    if (species_.empty() || std::cmp_not_equal(species_.size(), frame.nlocal()) ||
        !frame.has("atoms", "atomic_number") ||
        !std::equal(species_.begin(), species_.end(), frame.span(kAtom_atomic_number).data()))
    {
        throw std::invalid_argument("GapwRks: build(frame) with the current atomic numbers first");
    }
    internal::GapwKs problem(frame, cutoff_ry_);
    using linalg::RealMatrix;
    const auto& s = problem.overlap_matrix();
    const int nb = static_cast<int>(s.shape(0));
    const int occ = problem.electrons() / 2;
    const linalg::CanonicalOrth orth(s, 1e-8);
    if (orth.n_dropped)
    {
        throw std::invalid_argument("GapwRks: rank deficient orbital basis");
    }
    const auto& transform = orth.X;
    linalg::internal::DIISMixer mixer(8, ATV::gpw::internal::multigrid_diis_shift);
    mixer.prepare(nb, nb);
    mixer.prepare_history(nb, nb, 1);
    RealMatrix fock;
    RealMatrix mixed = RealMatrix::from_shape(s.shape());
    RealMatrix product = RealMatrix::from_shape(s.shape());
    RealMatrix error = RealMatrix::from_shape(s.shape());
    // LAPACK DSYEVD with eigenvectors, documented minimum workspace.
    const auto work_size = 1 + 6 * s.shape(0) + 2 * s.size();
    if (work_size > std::numeric_limits<int>::max())
        throw std::invalid_argument("GapwRks: basis exceeds the diagonalization workspace limit");
    const int lw = static_cast<int>(work_size);
    const int liw = 3 + 5 * nb;
    std::vector<double> work(lw);
    std::vector<double> levels(nb);
    std::vector<int> iwork(liw);
    // The next KS build overwrites the eigenvectors in mixed.
    const auto diagonalize = [&] {
        int info = 0;
        dsyevd_("V", "L", &nb, mixed.data(), &nb, levels.data(), work.data(), &lw, iwork.data(), &liw, &info);
        if (info != 0)
            throw std::runtime_error("GapwRks: orbital diagonalization failed");
    };
    const auto density = [&](const RealMatrix& orbitals, RealMatrix& out) {
        linalg::internal::gemm('N', 'T', nb, nb, occ, 2., orbitals.data(), nb, orbitals.data(), nb, 0., out.data(), nb);
    };
    const auto ao_density = [&](RealMatrix& out) {
        linalg::internal::cdiis_product('N', 'N', nb, occ, nb, transform.data(), nb, mixed.data(), nb, product.data(),
                                        nb);
        density(product, out);
    };
    // Keep the occupied projector in the working metric. Forming
    // X^T S P F X from AO products loses precision when small overlap
    // eigenvalues amplify cancellation in S P. Here X^T S X = I, so
    // the same residual is the commutator of Q and X^T F X.
    const auto transform_fock = [&] {
        mixed = mixer.working_fock(fock, transform, std::move(mixed));
        for (int i = 0; i < nb; ++i)
        {
            for (int j = 0; j < i; ++j)
            {
                const double v = 0.5 * (mixed(i, j) + mixed(j, i));
                mixed(i, j) = mixed(j, i) = v;
            }
        }
    };
    RealMatrix p = xt::zeros<double>({nb, nb});
    // Starting from the potential of the bare nuclei includes their
    // compensation field, which is absent from the screened core matrix.
    problem.evaluate(p, fock);
    transform_fock();
    diagonalize();
    RealMatrix q = RealMatrix::from_shape(s.shape());
    RealMatrix next = RealMatrix::from_shape(s.shape());
    RealMatrix next_q = RealMatrix::from_shape(s.shape());
    density(mixed, q);
    ao_density(p);
    GapwResult result;
    double change = std::numeric_limits<double>::infinity();
    int averaged = 0;
    const auto update_density = [&] {
        ao_density(next);
        density(mixed, next_q);
        change = 0;
        for (std::size_t i = 0; i < p.size(); ++i)
        {
            change = std::max(change, std::abs(p.data()[i] - next.data()[i]));
        }
        // Under-relax large displacements. In a nearly dependent
        // basis suppress cancellation noise in the AO backtransform
        // once the change is below the roundoff amplified by S^-1.
        const double floor = std::numeric_limits<double>::epsilon() / orth.s_min;
        // Average successive orbital densities in the noise
        // regime. A resolved displacement restarts the average.
        averaged = change < floor ? averaged + 1 : 0;
        const double fraction = change > 0.05 ? 0.5 : 1. / (1. + averaged);
        if (fraction < 1.)
        {
            xt::noalias(next) = p + fraction * (next - p);
            xt::noalias(next_q) = q + fraction * (next_q - q);
            change = xt::amax(xt::abs(next - p))();
        }
        std::swap(p, next);
        std::swap(q, next_q);
    };
    const internal::ScfSteps steps = [&](double& energy, double& residual, const double&) {
        const auto build_ks = [&] {
            energy = problem.evaluate(p, fock);
            transform_fock();
            linalg::internal::cdiis_product('N', 'N', nb, nb, nb, q.data(), nb, mixed.data(), nb, product.data(), nb);
            xt::noalias(error) = xt::transpose(product) - product;
            residual = std::max(change, xt::amax(xt::abs(error))());
        };
        return std::tuple{build_ks, [&] { mixer.step_in_place(mixed, error); }, diagonalize, update_density};
    };
    GpwDft driver({}, cutoff_ry_, xc::XCType::PBE);
    driver.set_convergence(tol_, tol_);
    driver.set_max_iter(max_iter_);
    driver.drive_path_diis_(steps, result, false);
    if (!result.converged)
    {
        throw std::runtime_error("GapwRks: SCF failed to converge");
    }
    diagonalize();
    // Check the idempotent state from the unextrapolated Hamiltonian.
    ao_density(p);
    const double energy = problem.evaluate(p, fock);
    if (!std::isfinite(energy) || std::abs(energy - result.energy_ha) >= tol_)
        throw std::runtime_error("GapwRks: final density changed the energy beyond tolerance");
    result.energy_ha = energy;
    result.occupied_ha.assign(levels.begin(), levels.begin() + occ);
    result.trace_ps = std::inner_product(p.begin(), p.end(), s.begin(), 0.);
    result.electrons_grid = problem.population();
    frame.meta.get(kEnergy) = result.energy_ha * units::kHartreeInEv;
    return result;
}
} // namespace ATV::cpu::gpw
