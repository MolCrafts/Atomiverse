#include "atomiverse/cpu/minimize/internal_coordinates.h"
#include "../../core/minimize/internal_coordinates.h"
#include "../../core/minimize/wilson_fragments.h"
#include "atomiverse/core/iteration_status.h"
#include "atomiverse/cpu/component/zero.h"
#include "atomiverse/cpu/minimize/global_reduce.h"
#include "atomiverse/cpu/minimize/internal/fixed_atoms.h"
#include "atomiverse/cpu/minimize/internal/optimizer_step.h"
#include <algorithm>
#include <limits>
#include <unordered_map>
#include <utility>

namespace ATV::cpu::minimizer
{
namespace
{
using namespace ATV::minimizer::internal;
using ATV::minimizer::Phase;

struct Molecule
{
    std::vector<int> atoms;
    std::vector<Primitive> rows;
    WilsonMatrix matrix;
    Vector origin, x, g, dx, correction, q, q0, dq, r;

    void prepare(const int* mask)
    {
        std::vector<int> fixed;
        fixed.reserve(atoms.size());
        for (int i : atoms)
            fixed.push_back(mask != nullptr && mask[i] != 0 ? 1 : 0);
        matrix.prepare(std::move(rows), fixed);
        for (auto* v : {&origin, &x, &g, &dx, &correction})
            v->resize(3 * atoms.size());
        for (auto* v : {&q, &q0, &dq, &r})
            v->resize(matrix.rows().size());
    }

    bool direction(const Box& box, const Vector& position, const Vector& gradient)
    {
        for (size_t i = 0; i < atoms.size(); ++i)
        {
            std::copy_n(position.data() + size_t{3} * atoms[i], 3, origin.data() + 3 * i);
            std::copy_n(gradient.data() + size_t{3} * atoms[i], 3, g.data() + 3 * i);
        }
        auto image = [&](double& a, double& b, double& c) { box.min_image(a, b, c); };
        if (!matrix.update(origin, image, q0) || !matrix.solve(true, g, r) || !matrix.solve(false, r, dx))
            return false;
        // B dx is the attainable part. Retain Cartesian motion in ker B.
        matrix.apply(false, dx, dq);
        matrix.apply(true, r, correction);
        for (size_t i = 0; i < dx.size(); ++i)
            dx[i] += g[i] - correction[i];
        return true;
    }

    bool transform(const Box& box, double step, double cap, Vector& delta)
    {
        auto image = [&](double& a, double& b, double& c) { box.min_image(a, b, c); };
        for (size_t i = 0; i < x.size(); ++i)
            x[i] = origin[i] - step * dx[i];
        double previous = INFINITY;
        for (int k = 0; k < 24; ++k)
        {
            if (!matrix.update(x, image, q))
                return false;
            for (size_t i = 0; i < q.size(); ++i)
                r[i] = matrix.rows()[i].residual(q0[i] - step * dq[i] - q[i]);
            double error = norm(r);
            if (error > 1e-12)
            {
                if (!matrix.solve(false, r, correction))
                    return false;
                double length = norm(correction);
                // At an inconsistent target the normal residual can remain
                // finite. Stop when there is no attainable correction.
                if (length > 1e-12)
                {
                    if (error > previous)
                        return false;
                    previous = error;
                    double factor = std::min(1., cap / length);
                    for (size_t i = 0; i < x.size(); ++i)
                        x[i] += factor * correction[i];
                    continue;
                }
            }
            for (size_t i = 0; i < atoms.size(); ++i)
            {
                double* d = delta.data() + size_t{3} * atoms[i];
                for (int j = 0; j < 3; ++j)
                    d[j] = x[3 * i + j] - origin[3 * i + j];
                if (std::hypot(d[0], d[1], d[2]) > cap)
                    return false;
            }
            return true;
        }
        return false;
    }
};
} // namespace

struct InternalCoordinates::State
{
    std::vector<Molecule> blocks;
    std::vector<ImageInt> images;
    std::vector<TagInt> tags;
    Vector position, gradient, delta;
    internal::FixedReactions reactions;
    std::optional<int> mobile;
    double energy = 0, step = 0;
    bool measured = false;

    void measure(const LaunchContext& ctx, const internal::TrialRows& rows);
    void aim(const LaunchContext& ctx, const internal::TrialRows& rows, double inverse, double cap);
    bool displace(const Box& box, double length, double cap);
    void search(const LaunchContext& ctx, const internal::TrialRows& rows, double cap);
};

InternalCoordinates::InternalCoordinates(double inverse_curvature, double max_step)
    : inverse_(inverse_curvature), cap_(max_step)
{
    ATV::minimizer::internal::validate_wilson_step(inverse_curvature, max_step);
}
InternalCoordinates::~InternalCoordinates() = default;
InternalCoordinates::InternalCoordinates(InternalCoordinates&&) noexcept = default;

std::vector<DefaultBinding> InternalCoordinates::default_bindings() const
{
    return {make_binding(Phase::search_direction, 0), make_binding(Phase::line_search, 0),
            make_binding(Phase::convergence_check, 0)};
}

BigInt InternalCoordinates::inner_iterations() const
{
    BigInt total = 0;
    if (state_)
    {
        for (const auto& block : state_->blocks)
            total += block.matrix.iterations();
    }
    return total;
}

void InternalCoordinates::build(const BuildContext& ctx)
{
    if (ctx.runtime.mpi_size > 1 || multi_rank_dd(ctx.runtime))
        throw std::invalid_argument("InternalCoordinates requires a single rank without migration");
    auto& f = ctx.frame;
    int n = f.nlocal();
    state_ = std::make_unique<State>();
    auto& s = *state_;
    s.mobile = internal::mobile_count(f, false);
    const int* mask = s.mobile ? f.span(internal::kAtomFixed).data() : nullptr;
    const size_t dim = size_t{3} * n;
    s.images.resize(dim);
    s.position.resize(dim);
    s.gradient.resize(dim);
    s.delta.resize(dim);
    if (mask)
        s.reactions.force.resize(dim);
    if (!f.has_bonded())
        return;
    auto tags = std::as_const(f).span(kAtom_tag);
    s.tags.assign(tags.data(), tags.data() + n);
    std::unordered_map<TagInt, int> index;
    for (int i = 0; i < n; ++i)
    {
        if (!index.emplace(tags[i], i).second)
            throw std::invalid_argument("Supply unique local atom tags");
    }
    // Partition once by connectivity. Unconnected atoms use the Cartesian
    // complement directly. Only acceptance couples different fragments.
    std::vector<int> local(n);
    std::vector<int> block(n, -1);
    std::vector<Primitive> rows;
    auto add = [&](int count, auto numbers, auto partners) {
        for (int i = 0; i < n; ++i)
        {
            if (numbers[i] < 0 || numbers[i] > partners.cols() / (count - 1))
                throw std::invalid_argument("Invalid bonded topology count");
            for (int j = 0; j < numbers[i]; ++j)
            {
                Primitive row{count, {i}};
                for (int k = 1; k < count; ++k)
                {
                    auto it = index.find(partners(i, (count - 1) * j + k - 1));
                    if (it == index.end())
                        throw std::invalid_argument("Supply all bonded tags locally");
                    row.atom[k] = it->second;
                }
                if (count > 2)
                    std::swap(row.atom[0], row.atom[1]);
                rows.push_back(row);
            }
        }
    };
    add(2, f.span(kAtom_num_bond), f.span(kAtom_bond_atom));
    add(3, f.span(kAtom_num_angle), f.span(kAtom_angle_atom));
    add(4, f.span(kAtom_num_dihedral), f.span(kAtom_dihedral_atom));
    const auto roots = fragment_roots(n, rows);
    for (auto& row : rows)
    {
        int& id = block[roots[row.atom[0]]];
        if (id < 0)
        {
            id = static_cast<int>(s.blocks.size());
            s.blocks.emplace_back();
        }
    }
    for (int i = 0; i < n; ++i)
    {
        int id = block[roots[i]];
        if (id < 0)
            continue;
        auto& a = s.blocks[id].atoms;
        local[i] = static_cast<int>(a.size());
        a.push_back(i);
    }
    for (auto& row : rows)
    {
        int id = block[roots[row.atom[0]]];
        for (int j = 0; j < row.count; ++j)
            row.atom[j] = local[row.atom[j]];
        s.blocks[id].rows.push_back(row);
    }
    for (auto& b : s.blocks)
        b.prepare(mask);
}

void InternalCoordinates::launch(const LaunchContext& ctx)
{
    auto& s = *state_;
    auto& f = ctx.frame;
    const int n = f.nlocal();
    if (s.position.size() != size_t{3} * n ||
        (!s.tags.empty() && !std::equal(s.tags.begin(), s.tags.end(), std::as_const(f).span(kAtom_tag).data())))
        throw std::runtime_error("InternalCoordinates cannot migrate or reorder atoms");
    const int* mask = s.mobile ? f.span(internal::kAtomFixed).data() : nullptr;
    const internal::TrialRows rows{n,
                                   mask,
                                   f.span(kAtom_x),
                                   f.span(kAtom_y),
                                   f.span(kAtom_z),
                                   f.span(kAtom_fx),
                                   f.span(kAtom_fy),
                                   f.span(kAtom_fz)};
    require_finite_forces(ctx, rows.fx, rows.fy, rows.fz);
    if (ctx.at(Phase::convergence_check))
    {
        s.measure(ctx, rows);
    }
    else if (ctx.at(Phase::search_direction))
    {
        s.aim(ctx, rows, inverse_, cap_);
    }
    else if (s.step != 0)
    {
        s.search(ctx, rows, cap_);
    }
}

void InternalCoordinates::State::measure(const LaunchContext& ctx, const internal::TrialRows& rows)
{
    const auto& f = ctx.frame;
    const int n = rows.n;
    double sum = 0;
    double max = 0;
    double ds = 0;
    double dm = 0;
    force_norms_local(rows.fx, rows.fy, rows.fz, n, sum, max, rows.fixed);
    // Express the origin in the same image as the accepted position.
    const auto image = f.span(kAtom_image);
    const auto& cell = f.box.cell();
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < 3; ++j)
        {
            int k = 3 * i + j;
            if (image[k] == images[k])
                continue;
            double shift = static_cast<double>(image[k]) - images[k];
            for (int d = 0; d < 3; ++d)
                position[3 * i + d] -= cell(d, j) * shift;
            images[k] = image[k];
        }
    }
    displacement_norms_local(rows.x, rows.y, rows.z, position.data(), n, ds, dm, rows.fixed);
    double dim = 3. * std::max(1, mobile.value_or(n));
    if (auto* m = ctx.runtime.loop.metrics)
    {
        m->energy = f.meta.get(kEnergy);
        m->energy_change = measured ? std::abs(m->energy - energy) : 1e30;
        m->max_force = std::sqrt(max);
        m->rms_force = std::sqrt(sum / dim);
        m->max_displacement = dm;
        m->rms_displacement = std::sqrt(ds / dim);
        m->has_displacement = true;
    }
    measured = true;
}

void InternalCoordinates::State::aim(const LaunchContext& ctx, const internal::TrialRows& rows, double inverse,
                                     double cap)
{
    const auto& f = ctx.frame;
    rows.capture(position.data(), gradient.data(), reactions, f);
    reactions.stress = f.meta.get(kStress);
    std::copy_n(f.span(kAtom_image).data(), images.size(), images.data());
    energy = f.meta.get(kEnergy);
    step = 0;
    double peak = 0;
    for (size_t i = 0; i < gradient.size(); i += 3)
        peak = std::max(peak, std::hypot(gradient[i], gradient[i + 1], gradient[i + 2]));
    if (peak == 0)
        return;
    int failed = 0;
    const int count = static_cast<int>(blocks.size());
#pragma omp parallel for schedule(dynamic, 32) reduction(max : peak, failed) if (count > 128)
    for (int i = 0; i < count; ++i)
    {
        auto& b = blocks[i];
        if (!b.direction(f.box, position, gradient))
        {
            failed = 1;
            continue;
        }
        peak = std::max(peak, max_abs_local(b.dq.data(), static_cast<int>(b.dq.size())));
        for (size_t j = 0; j < b.dx.size(); j += 3)
            peak = std::max(peak, std::hypot(b.dx[j], b.dx[j + 1], b.dx[j + 2]));
    }
    if (failed)
        throw std::runtime_error("Singular internal geometry or unresolved Wilson gradient");
    step = std::min(inverse, cap / peak);
}

// False when a molecule has no geometry with these internal coordinates.
bool InternalCoordinates::State::displace(const Box& box, double length, double cap)
{
    for (size_t i = 0; i < delta.size(); ++i)
        delta[i] = -length * gradient[i];
    int failed = 0;
    const int count = static_cast<int>(blocks.size());
#pragma omp parallel for schedule(dynamic, 32) reduction(max : failed) if (count > 128)
    for (int i = 0; i < count; ++i)
    {
        if (!blocks[i].transform(box, length, cap, delta))
            failed = 1;
    }
    return failed == 0;
}

void InternalCoordinates::State::search(const LaunchContext& ctx, const internal::TrialRows& rows, double cap)
{
    auto& f = ctx.frame;
    auto& opt = ctx.runtime.opt;
    auto* image = f.span(kAtom_image).data();
    const auto& now = f.meta.get(kEnergy);
    double saved[std::size(kEnergyAccumulators)];
    for (size_t i = 0; i < std::size(saved); ++i)
        saved[i] = f.meta.get(*kEnergyAccumulators[i]);
    auto restore = [&] {
        rows.restore(position.data(), gradient.data(), reactions, f);
        f.meta.get(kStress) = reactions.stress;
        std::ranges::copy(images, image);
        for (size_t i = 0; i < std::size(saved); ++i)
            f.meta.get(*kEnergyAccumulators[i]) = saved[i];
    };
    // Cancellation in periodic energies can obscure a sub-ulp
    // decrease. Require descent at both ends in this regime.
    auto lowered = [&](double slope) {
        const double noise = 8 * std::numeric_limits<double>::epsilon() * std::max(1., std::abs(energy));
        if (now - energy <= 1e-4 * slope)
            return true;
        if (-slope > noise || std::abs(now - energy) > noise)
            return false;
        double end = 0;
        for (size_t i = 0; i < delta.size(); i += 3)
        {
            const size_t atom = i / 3;
            end -= delta[i] * rows.fx[atom] + delta[i + 1] * rows.fy[atom] + delta[i + 2] * rows.fz[atom];
        }
        return end <= 0;
    };
    const internal::TrialScope scope(ctx.runtime);
    double length = step;
    for (int trial = 0; trial < 24; ++trial, length *= 0.5)
    {
        if (!displace(f.box, length, cap))
            continue;
        double slope = std::inner_product(gradient.begin(), gradient.end(), delta.begin(), 0.);
        if (slope == 0 && norm(delta) == 0)
        {
            // No representable motion. Let the Cartesian criterion judge.
            restore();
            return;
        }
        if (!(slope < 0))
            continue;
        std::ranges::copy(images, image);
        rows.move(position.data(), delta.data(), 1.);
        if (!opt.reeval_forces)
            return;
        try
        {
            opt.reeval_forces(true);
            require_finite_forces(ctx, rows.fx, rows.fy, rows.fz);
            if (std::isfinite(now) && lowered(slope))
            {
                opt.forces_current = opt.trial_forces_reusable;
                return;
            }
        }
        catch (...)
        {
            restore();
            throw;
        }
    }
    restore();
    if (auto* status = ctx.runtime.loop.status)
    {
        status->stop_requested = true;
        status->reason = "internal_line_search_failed";
    }
}
} // namespace ATV::cpu::minimizer
