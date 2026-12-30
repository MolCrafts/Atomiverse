/// @file Restricted Gamma-point GAPW self consistency.
#include "atomiverse/cpu/gpw/gapw_rks.h"
#include "atomiverse/core/internal/environment.h"
#include "atomiverse/core/log.h"
#include "atomiverse/cpu/driver/driver.h"
#include "atomiverse/cpu/gpw/internal/gapw_ks.h"
#include "atomiverse/cpu/gpw/stages/density_stage.h"
#include "atomiverse/cpu/gpw/stages/diagonalize_stage.h"
#include "atomiverse/cpu/gpw/stages/gpw_converged.h"
#include "atomiverse/cpu/gpw/stages/ks_build_stage.h"
#include "atomiverse/cpu/gpw/stages/mix_stage.h"
#include "atomiverse/cpu/linalg/density.h"
#include "atomiverse/cpu/linalg/eigensolve.h"
#include "atomiverse/cpu/linalg/internal/diis_mixer.h"
#include "atomiverse/cpu/units/frame.h"
#include <cmath>
#include <limits>
#include <numeric>

namespace ATV::cpu::gpw
{
namespace
{
using ATV::gpw::Phase;
using linalg::RealMatrix;

class RestrictedLoop final : public cpu::Driver<Phase>
{
    void validate_components() const override {}

  public:
    GapwResult solve(internal::GapwKs& problem, double tol, int limit)
    {
        const auto& s = problem.overlap_matrix;
        const int nb = static_cast<int>(s.shape(0));
        const int occ = problem.electrons / 2;
        const linalg::CanonicalOrth orth(s, 1e-8);
        if (orth.n_dropped)
        {
            throw std::invalid_argument("GapwRks: rank deficient orbital basis");
        }
        const auto& transform = orth.X;
        linalg::internal::DIISMixer mixer(8, ATV::gpw::internal::multigrid_diis_shift);
        mixer.prepare(nb, nb);
        RealMatrix fock;
        RealMatrix mixed;
        RealMatrix error;
        RealMatrix rotation;
        // Keep the occupied projector in the working metric. Forming
        // X^T S P F X from AO products loses precision when small overlap
        // eigenvalues amplify cancellation in S P. Here X^T S X = I, so
        // the same residual is the commutator of Q and X^T F X.
        const auto transform_fock = [&] {
            auto projected = mixer.working_fock(fock, transform);
            for (int i = 0; i < nb; ++i)
            {
                for (int j = 0; j < i; ++j)
                {
                    const double v = 0.5 * (projected(i, j) + projected(j, i));
                    projected(i, j) = projected(j, i) = v;
                }
            }
            return projected;
        };
        RealMatrix p = xt::zeros<double>({nb, nb});
        // Starting from the potential of the bare nuclei includes their
        // compensation field, which is absent from the screened core matrix.
        problem.evaluate(p, fock);
        rotation = std::get<1>(xt::linalg::eigh(transform_fock()));
        auto q = linalg::build_density_matrix(rotation, occ, nb, 2.);
        p = linalg::build_density_matrix(xt::linalg::dot(transform, rotation), occ, nb, 2.);
        GapwResult result;
        double previous = 0;
        double residual = 0;
        double change = std::numeric_limits<double>::infinity();
        bool skip = false;
        int averaged = 0;
        const bool trace = ATV::detail::environment("ATV_GPW_TRACE") != nullptr;
        if (trace)
            ATV_INFO_CAT("gpw", "GAPW minimum overlap eigenvalue {:.4e}", orth.s_min);
        GpwConverged stop(previous, result.energy_ha, residual, tol, tol, false);
        on(Phase::ks_build).add(KsBuildStage([&] {
            previous = result.energy_ha;
            result.energy_ha = problem.evaluate(p, fock);
            mixed = transform_fock();
            const auto product = xt::linalg::dot(q, mixed);
            error = xt::transpose(product) - product;
            residual = 0;
            for (double v : error)
            {
                residual = std::max(residual, std::abs(v));
            }
            residual = std::max(residual, change);
            if (trace)
            {
                ATV_INFO_CAT("gpw", "GAPW step {} E={:.13f} N={:.12f} dP={:.3e} residual={:.3e}", result.iterations + 1,
                             result.energy_ha, problem.population, change, residual);
            }
            skip = stop.accepts();
        }));
        on(Phase::mix).add(MixStage([&] { mixed = mixer.step(mixed, error); }, skip));
        on(Phase::diagonalize).add(DiagonalizeStage([&] { rotation = std::get<1>(xt::linalg::eigh(mixed)); }, skip));
        on(Phase::density)
            .add(DensityStage(
                [&] {
                    auto next = linalg::build_density_matrix(xt::linalg::dot(transform, rotation), occ, nb, 2.);
                    auto next_q = linalg::build_density_matrix(rotation, occ, nb, 2.);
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
                        next = p + fraction * (next - p);
                        next_q = q + fraction * (next_q - q);
                        change = xt::amax(xt::abs(next - p))();
                    }
                    p = std::move(next);
                    q = std::move(next_q);
                },
                skip));
        add_criterion_ref(stop);
        set_serial_on_replica();
        Frame loop;
        setup_pass(loop);
        try
        {
            for (int i = 0; i < limit; ++i)
            {
                mutable_outer_status().reset();
                step_once(i);
                result.iterations = i + 1;
                if (poll_criteria_(i) != Verdict::Continue)
                {
                    break;
                }
            }
            result.converged = converged();
            teardown_pass();
        }
        catch (...)
        {
            this->backend_->unwind_failed_run();
            throw;
        }
        if (!result.converged)
        {
            throw std::runtime_error("GapwRks: SCF failed to converge");
        }
        const auto [levels, vectors] = xt::linalg::eigh(mixed);
        // Check the idempotent state from the unextrapolated Hamiltonian.
        p = linalg::build_density_matrix(xt::linalg::dot(transform, vectors), occ, nb, 2.);
        const double energy = problem.evaluate(p, fock);
        if (!std::isfinite(energy) || std::abs(energy - result.energy_ha) >= tol)
            throw std::runtime_error("GapwRks: final density changed the energy beyond tolerance");
        result.energy_ha = energy;
        result.occupied_ha.assign(levels.begin(), levels.begin() + occ);
        result.trace_ps = std::inner_product(p.begin(), p.end(), s.begin(), 0.);
        result.electrons_grid = problem.population;
        return result;
    }
};
} // namespace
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
    auto result = RestrictedLoop{}.solve(problem, tol_, max_iter_);
    frame.meta.get(kEnergy) = result.energy_ha * units::kHartreeInEv;
    return result;
}
} // namespace ATV::cpu::gpw
