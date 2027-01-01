/// @file src/cpu/semiempirical/dftb2_gbsa.cpp
/// @brief Still et al., JACS 112 (1990), 6127-6129. Reaction field in eV and Å.
#include "dftb2_gbsa.h"
#include "dftb2_workspace.h"

#include "atomiverse/cpu/neighbor/frame_pairs.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/scf/lebedev_data.h"
#include "atomiverse/potentials/internal/gb_obc2.h"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <stdexcept>

namespace ATV::cpu::semiempirical
{
void DFTB2::set_solvation(std::optional<GBSA> solvent)
{
    if (solvent)
    {
        if (range_separation_)
            throw std::invalid_argument("LC-DFTB requires vacuum without GBSA");
        if (solvent->solvent)
            throw std::invalid_argument("DFTB2: supply explicit GBSA dielectric, radii and surface tension");
        if (boundary_ != DftbBoundary::cluster || has_hubbard_u())
            throw std::invalid_argument("DFTB2: GBSA needs boundary=cluster without u_eff");
        if (!std::isfinite(solvent->dielectric) || solvent->dielectric < 1.)
            throw std::invalid_argument("GBSA: provide a finite dielectric >= 1");
        if (!std::isfinite(solvent->surface_tension) || solvent->surface_tension < 0. ||
            !std::isfinite(solvent->probe_radius) || solvent->probe_radius < 0.)
            throw std::invalid_argument("GBSA: surface tension and probe radius must be finite and nonnegative");
        if (!std::isfinite(solvent->smoothing) || solvent->smoothing < 0.)
            throw std::invalid_argument("GBSA: supply a finite nonnegative smoothing width");
        if (solvent->radii.empty())
            throw std::invalid_argument("GBSA: supply radii by atomic number");
        for (const auto& [z, r] : solvent->radii)
        {
            if (solvent->smoothing >= r + solvent->probe_radius)
                throw std::invalid_argument("GBSA: smoothing must be smaller than each probe-inflated radius");
            if (z <= 0 || !std::isfinite(r) || r <= 0.)
                throw std::invalid_argument("GBSA: supply positive atomic numbers and finite positive radii in Å");
        }
    }
    workspace_->solvent = std::move(solvent);
    workspace_->spin_species.clear();
    reset_predictor();
    invalidate_results();
}

const std::optional<GBSA>& DFTB2::solvation() const { return workspace_->solvent; }

double DFTB2::last_e_gb() const { return in_frame_units_(workspace_->e_gb); }

double DFTB2::last_e_surface() const { return in_frame_units_(workspace_->e_surface); }

void DFTB2::Workspace::add_solvation(const Frame& frame, bool want_forces, bool want_stress)
{
    if (!solvent)
        return;
    e_gb = reaction.energy(owner->last_dq_);
    e_surface = reaction.surface();
    owner->set_energy_ev_(owner->energy_ev_() + e_gb + e_surface);
    if (want_forces || want_stress)
    {
        reaction.add_gradient(frame, owner->last_dq_, want_forces ? &force : nullptr,
                              want_stress ? &owner->last_stress_ : nullptr);
    }
}

namespace internal::dftb2
{
namespace
{
// Descreen the sphere of radius a by the neighbour of radius b. In
// molecular GBSA the cap integral continues down to a even when b encloses
// a. Its lower limit is fixed, with no separate full-shell contribution.
template <bool derivative>
double descreen(double a, double b, double r)
{
    if (a >= b - r)
        return potentials::internal::obc_screen<derivative>(a, b, r);

    const double upper = r + b;
    const double excess = (upper - a) / a;
    const double logarithm = std::log1p(excess);
    if constexpr (derivative)
    {
        // -dI/dr. The cap vanishes at the moving upper limit.
        const double moment = excess * (2 + excess) / (upper * upper);
        return ((r * r + b * b) * moment - 2 * logarithm) / (8 * r * r);
    }
    return (2 * (excess - logarithm) + (b - r) / upper * excess * excess) / (8 * r);
}
} // namespace

void ReactionField::reserve(std::size_t n)
{
    matrix_.resize(n * n);
    partners_.resize(n * (n - 1));
    seen_.resize(n);
    radius_.resize(n);
    born_.resize(n);
    chain_.resize(n);
    partial_.resize(n);
    forces_.resize(n);
    positions_.resize(n);
    cavity_.reserve(n);
    nearby_.reserve(n);
    derivatives_.reserve(n);
}

void ReactionField::prepare(const Frame& frame, const GBSA& solvent, const LaunchContext* mounted)
{
    const auto species = frame.span(kAtom_atomic_number);
    const int n = frame.nlocal();
    for (int i = 0; i < n; ++i)
    {
        const auto row = solvent.radii.find(species[i]);
        if (row == solvent.radii.end())
            throw std::invalid_argument("GBSA: missing radius for atomic number " + std::to_string(species[i]));
        radius_[i] = row->second;
    }
    if (mounted)
    {
        assemble(frame, *mounted, solvent);
        return;
    }

    // OpenPositions has already unwrapped the solute. A standalone calculation
    // registers its own list without periodic copies, even in a small box.
    Frame molecule(n);
    molecule.box = Box{};
    double diagonal2 = 0.;
    for (const auto key : {kAtom_x, kAtom_y, kAtom_z})
    {
        const auto* values = frame.span(key).data();
        std::copy_n(values, n, molecule.span(key).data());
        const auto bounds = std::minmax_element(values, values + n);
        const double length = *bounds.second - *bounds.first;
        diagonal2 += length * length;
    }
    NeighborList<> list(std::sqrt(diagonal2) * 1.001 + .01, .01);
    FramePairs snapshot(molecule, list);
    assemble(frame, snapshot.context(), solvent);
}

double ReactionField::energy(const std::vector<double>& dq) const
{
    double sum = 0.;
    for (int i = 0; i < static_cast<int>(radius_.size()); ++i)
        sum += dq[i] * potential(dq, i);
    return .5 * sum;
}

void ReactionField::assemble(const Frame& frame, const LaunchContext& ctx, const GBSA& solvent)
{
    const auto& md = ctx.runtime.md;
    const auto* list = md.full_pair_list;
    const int n = frame.nlocal();
    if (!list || list->inum != n)
        throw std::runtime_error("GBSA requires a full NeighborList covering the entire molecule");

    // Multiple periodic images of one atom represent just one molecular partner.
    // Displacements below always use the owned, unwrapped coordinates.
    std::ranges::fill(seen_, -1);
    std::size_t count = 0;
    for (int i = 0; i < n; ++i)
    {
        seen_[i] = i;
        for (int k = 0; k < list->numneigh[i]; ++k)
        {
            const int row = list->neighbors[list->firstneigh[i] + k];
            if (row >= n && (!md.image_owner || row >= md.image_owner_rows))
                throw std::runtime_error("GBSA requires all atoms on one rank");
            const int j = row < n ? row : md.image_owner[row];
            if (j < 0 || j >= n)
                throw std::runtime_error("GBSA: invalid neighbor owner");
            if (seen_[j] != i)
            {
                seen_[j] = i;
                partners_[count++] = j;
            }
        }
        if (count != static_cast<std::size_t>(i + 1) * (n - 1))
            throw std::runtime_error("GBSA: increase the full NeighborList cutoff to cover the entire molecule");
    }

    const auto x = frame.span(kAtom_x);
    const auto y = frame.span(kAtom_y);
    const auto z = frame.span(kAtom_z);
    for (int i = 0; i < n; ++i)
        positions_[i] = Vec3{x[i], y[i], z[i]};

    surface_ = 0.;
    std::ranges::fill(forces_, Vec3::zeros());
    for (int i = 0; i < n; ++i)
    {
        double sum = 0.;
        nearby_.clear();
        cavity_.start(radius_[i] + solvent.probe_radius);
        for (int j : partners(i))
        {
            const auto delta = positions_[j] - positions_[i];
            const double d = delta.norm();
            if (!(d > 0.))
                throw std::invalid_argument("GBSA requires distinct atomic positions");
            sum += descreen<false>(radius_[i], radius_[j], d);
            if (solvent.smoothing == 0.)
            {
                cavity_.cover(j, delta, d, radius_[j] + solvent.probe_radius);
            }
            else if (d < radius_[i] + radius_[j] + 2 * solvent.probe_radius + solvent.smoothing)
            {
                nearby_.push_back(j);
            }
        }
        if (solvent.surface_tension != 0.)
        {
            surface_ += solvent.smoothing == 0. ? cavity_.accumulate(i, solvent.surface_tension, forces_)
                                                : smooth_surface(i, solvent);
        }
        const auto born = potentials::internal::obc_radius(radius_[i], radius_[i], sum);
        born_[i] = born.radius;
        chain_[i] = born.chain;
    }

    factor_ = units::kHartreeInEv * units::kBohrInAngstrom * (1. / solvent.dielectric - 1.);
    for (int i = 0; i < n; ++i)
    {
        auto* row = matrix_.data() + static_cast<std::size_t>(i) * n;
        row[i] = factor_ / born_[i];
        for (int j : partners(i))
        {
            const double r2 = (positions_[j] - positions_[i]).norm_squared();
            row[j] = potentials::internal::obc_pair(r2, born_[i] * born_[j], factor_, 0.).energy;
        }
    }
}

// Im, Lee and Brooks (2003): integrate the product of smooth exposure
// functions. The second radial moment of the cubic switch is R² + w²/5.
double ReactionField::smooth_surface(int i, const GBSA& solvent)
{
    const double r = radius_[i] + solvent.probe_radius;
    const double w = solvent.smoothing;
    const double scale = 4 * std::numbers::pi * solvent.surface_tension * (r * r + w * w / 5);
    double energy = 0.;
    for (const auto& point : scf::lebedev::grid_302)
    {
        const auto offset = Vec3{point.x, point.y, point.z} * r;
        derivatives_.clear();
        double weight = scale * point.w;
        for (int j : nearby_)
        {
            const auto delta = positions_[i] - positions_[j] + offset;
            const double d = delta.norm();
            const double t = (d - radius_[j] - solvent.probe_radius) / w;
            if (t <= -1.)
            {
                weight = 0.;
                break;
            }
            if (t < 1.)
            {
                weight *= .25 * (1 + t) * (1 + t) * (2 - t);
                const double log_derivative = 3 * (1 - t) / ((1 + t) * (2 - t) * w);
                derivatives_.emplace_back(j, delta * (log_derivative / d));
            }
        }
        energy += weight;
        for (const auto& [j, derivative] : derivatives_)
        {
            const auto gradient = derivative * weight;
            forces_[i] = forces_[i] - gradient;
            forces_[j] = forces_[j] + gradient;
        }
    }
    return energy;
}

void ReactionField::add_gradient(const Frame& frame, const std::vector<double>& dq, Forces* force,
                                 std::array<double, 6>* stress)
{
    const int n = frame.nlocal();
    // At self-consistency only the explicit geometry derivatives remain here.
    // dS couples to the reaction potential in the electronic gradient.
    for (int i = 0; i < n; ++i)
    {
        const double q = dq[i] / born_[i];
        partial_[i] = -.5 * factor_ * q * q;
        for (int j : partners(i))
        {
            const auto delta = positions_[i] - positions_[j];
            const auto pair =
                potentials::internal::obc_pair(delta.norm_squared(), born_[i] * born_[j], factor_ * dq[i] * dq[j], 0.);
            forces_[i] = forces_[i] + delta * pair.force;
            partial_[i] += pair.d_product * born_[j];
        }
    }

    // descreen<true> is the negative radial derivative of the descreening integral.
    for (int i = 0; i < n; ++i)
    {
        for (int j : partners(i))
        {
            const auto delta = positions_[i] - positions_[j];
            const double d = delta.norm();
            const double slope = descreen<true>(radius_[i], radius_[j], d);
            const auto f = delta * (partial_[i] * chain_[i] * slope / d);
            forces_[i] = forces_[i] + f;
            forces_[j] = forces_[j] - f;
        }
    }
    for (int i = 0; i < n; ++i)
    {
        const auto& f = forces_[i];
        if (force)
        {
            for (int k = 0; k < 3; ++k)
                (*force)[k][i] += f[k];
        }
        if (stress)
        {
            const auto r = (positions_[i] - positions_[0]) / frame.box.volume();
            for (int k = 0; k < 3; ++k)
                (*stress)[k] += f[k] * r[k];
            (*stress)[3] += f[0] * r[1] + f[1] * r[0];
            (*stress)[4] += f[0] * r[2] + f[2] * r[0];
            (*stress)[5] += f[1] * r[2] + f[2] * r[1];
        }
    }
}
} // namespace internal::dftb2
} // namespace ATV::cpu::semiempirical
