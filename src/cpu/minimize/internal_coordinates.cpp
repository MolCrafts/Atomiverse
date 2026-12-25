#include "atomiverse/cpu/minimize/internal_coordinates.h"
#include "../../core/minimize/internal_coordinates.h"
#include "atomiverse/core/iteration_status.h"
#include "atomiverse/cpu/component/zero.h"
#include "atomiverse/cpu/minimize/global_reduce.h"
#include "atomiverse/cpu/minimize/internal/fixed_atoms.h"
#include <limits>
#include <numeric>
#include <unordered_map>

namespace ATV::cpu::minimizer {
namespace {
using namespace ATV::minimizer::internal;
using ATV::minimizer::Phase;

struct Molecule {
    std::vector<int> atoms;
    WilsonMatrix matrix;
    Vector origin, x, g, dx, correction, q, q0, dq, r;

    void prepare(const int* mask) {
        std::vector<int> fixed;
        for (int i : atoms)
            fixed.push_back(mask && mask[i]);
        matrix.prepare(fixed);
        for (auto* v : {&origin, &x, &g, &dx, &correction})
            v->resize(3 * atoms.size());
        for (auto* v : {&q, &q0, &dq, &r})
            v->resize(matrix.rows.size());
    }

    bool direction(const Box& box, const Vector& position,
                   const Vector& gradient) {
        for (size_t i = 0; i < atoms.size(); ++i) {
            std::copy_n(position.data() + 3 * atoms[i], 3,
                        origin.data() + 3 * i);
            std::copy_n(gradient.data() + 3 * atoms[i], 3, g.data() + 3 * i);
        }
        auto image = [&](double& a, double& b, double& c) {
            box.min_image(a, b, c);
        };
        if (!matrix.update(origin, image, q0) || !matrix.solve(true, g, r)
            || !matrix.solve(false, r, dx))
            return false;
        // B dx is the attainable part. Retain Cartesian motion in ker B.
        matrix.apply(false, dx, dq);
        matrix.apply(true, r, correction);
        for (size_t i = 0; i < dx.size(); ++i)
            dx[i] += g[i] - correction[i];
        return true;
    }

    bool transform(const Box& box, double step, double cap, Vector& delta) {
        auto image = [&](double& a, double& b, double& c) {
            box.min_image(a, b, c);
        };
        for (size_t i = 0; i < x.size(); ++i)
            x[i] = origin[i] - step * dx[i];
        double previous = INFINITY;
        for (int k = 0; k < 24; ++k) {
            if (!matrix.update(x, image, q))
                return false;
            for (size_t i = 0; i < q.size(); ++i)
                r[i] = matrix.rows[i].residual(q0[i] - step * dq[i] - q[i]);
            double error = norm(r);
            if (error > 1e-12) {
                if (!matrix.solve(false, r, correction))
                    return false;
                double length = norm(correction);
                // At an inconsistent target the normal residual can remain
                // finite. Stop when there is no attainable correction.
                if (length > 1e-12) {
                    if (error > previous)
                        return false;
                    previous = error;
                    double factor = std::min(1., cap / length);
                    for (size_t i = 0; i < x.size(); ++i)
                        x[i] += factor * correction[i];
                    continue;
                }
            }
            for (size_t i = 0; i < atoms.size(); ++i) {
                double* d = delta.data() + 3 * atoms[i];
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

struct InternalCoordinates::State {
    std::vector<Molecule> blocks;
    std::vector<ImageInt> images;
    std::vector<TagInt> tags;
    Vector position, gradient, delta;
    internal::FixedReactions reactions;
    std::optional<int> mobile;
    double energy = 0, step = 0;
    bool measured = false;
};

InternalCoordinates::InternalCoordinates(double inverse, double cap)
    : inverse_(inverse), cap_(cap) {
    if (!(inverse > 0 && cap > 0 && std::isfinite(inverse)
          && std::isfinite(cap)))
        throw std::invalid_argument(
            "Use finite positive inverse curvature and step bound");
}
InternalCoordinates::~InternalCoordinates() = default;
InternalCoordinates::InternalCoordinates(InternalCoordinates&&) noexcept =
    default;

std::vector<DefaultBinding> InternalCoordinates::default_bindings() const {
    return {make_binding(Phase::search_direction, 0),
            make_binding(Phase::line_search, 0),
            make_binding(Phase::convergence_check, 0)};
}

BigInt InternalCoordinates::inner_iterations() const {
    BigInt total = 0;
    if (state_)
        for (const auto& block : state_->blocks)
            total += block.matrix.iterations;
    return total;
}

void InternalCoordinates::build(const BuildContext& ctx) {
    if (ctx.runtime.mpi_size > 1 || multi_rank_dd(ctx.runtime))
        throw std::invalid_argument(
            "InternalCoordinates requires a single rank without migration");
    auto& f = ctx.frame;
    int n = f.nlocal();
    state_ = std::make_unique<State>();
    auto& s = *state_;
    s.mobile = internal::mobile_count(f, false);
    const int* mask = s.mobile ? f.span(internal::kAtomFixed).data() : nullptr;
    s.images.resize(3 * n);
    s.position.resize(3 * n);
    s.gradient.resize(3 * n);
    s.delta.resize(3 * n);
    if (mask)
        s.reactions.force.resize(3 * n);
    if (!f.has_bonded())
        return;
    auto tags = f.span(kAtom_tag);
    s.tags.assign(tags.data(), tags.data() + n);
    std::unordered_map<TagInt, int> index;
    for (int i = 0; i < n; ++i)
        if (!index.emplace(tags[i], i).second)
            throw std::invalid_argument("Supply unique local atom tags");
    // Partition once by connectivity. Unconnected atoms use the Cartesian
    // complement directly. Only acceptance couples different fragments.
    std::vector<int> parent(n), local(n), block(n, -1);
    std::iota(parent.begin(), parent.end(), 0);
    auto root = [&](int i) {
        while (parent[i] != i) {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        return i;
    };
    std::vector<Primitive> rows;
    auto add = [&](int count, auto numbers, auto partners) {
        for (int i = 0; i < n; ++i) {
            if (numbers[i] < 0 || numbers[i] > partners.cols() / (count - 1))
                throw std::invalid_argument("Invalid bonded topology count");
            for (int j = 0; j < numbers[i]; ++j) {
                Primitive row{count, {i}};
                for (int k = 1; k < count; ++k) {
                    auto it = index.find(partners(i, (count - 1) * j + k - 1));
                    if (it == index.end())
                        throw std::invalid_argument(
                            "Supply all bonded tags locally");
                    row.atom[k] = it->second;
                    parent[root(it->second)] = root(i);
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
    for (auto& row : rows) {
        int& id = block[root(row.atom[0])];
        if (id < 0) {
            id = s.blocks.size();
            s.blocks.emplace_back();
        }
    }
    for (int i = 0; i < n; ++i) {
        int id = block[root(i)];
        if (id < 0)
            continue;
        auto& a = s.blocks[id].atoms;
        local[i] = a.size();
        a.push_back(i);
    }
    for (auto& row : rows) {
        int id = block[root(row.atom[0])];
        for (int j = 0; j < row.count; ++j)
            row.atom[j] = local[row.atom[j]];
        s.blocks[id].matrix.rows.push_back(row);
    }
    for (auto& b : s.blocks)
        b.prepare(mask);
}

void InternalCoordinates::launch(const LaunchContext& ctx) {
    auto& s = *state_;
    auto& f = ctx.frame;
    const int n = f.nlocal();
    if (s.position.size() != size_t(3 * n)
        || (!s.tags.empty()
            && !std::equal(s.tags.begin(), s.tags.end(),
                           f.span(kAtom_tag).data())))
        throw std::runtime_error(
            "InternalCoordinates cannot migrate or reorder atoms");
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
    auto& energy = f.meta.get(kEnergy);
    if (ctx.at(Phase::convergence_check)) {
        double sum, max, ds, dm;
        force_norms_local(rows.fx, rows.fy, rows.fz, n, sum, max, mask);
        // Express the origin in the same image as the accepted position.
        auto image = f.span(kAtom_image);
        auto& cell = f.box.cell();
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < 3; ++j) {
                int k = 3 * i + j;
                if (image[k] == s.images[k])
                    continue;
                double shift = double(image[k]) - s.images[k];
                for (int d = 0; d < 3; ++d)
                    s.position[3 * i + d] -= cell(d, j) * shift;
                s.images[k] = image[k];
            }
        displacement_norms_local(rows.x, rows.y, rows.z, s.position.data(), n,
                                 ds, dm, mask);
        double dim = 3. * std::max(1, s.mobile.value_or(n));
        if (auto* m = ctx.runtime.loop.metrics) {
            m->energy = energy;
            m->energy_change = s.measured ? std::abs(energy - s.energy) : 1e30;
            m->max_force = std::sqrt(max);
            m->rms_force = std::sqrt(sum / dim);
            m->max_displacement = dm;
            m->rms_displacement = std::sqrt(ds / dim);
            m->has_displacement = true;
        }
        s.measured = true;
        return;
    }
    if (ctx.at(Phase::search_direction)) {
        rows.capture(s.position.data(), s.gradient.data(), s.reactions, f);
        s.reactions.stress = f.meta.get(kStress);
        std::copy_n(f.span(kAtom_image).data(), 3 * n, s.images.data());
        s.energy = energy;
        s.step = 0;
        double peak = 0;
        for (int i = 0; i < 3 * n; i += 3)
            peak = std::max(peak, std::hypot(s.gradient[i], s.gradient[i + 1],
                                             s.gradient[i + 2]));
        if (peak == 0)
            return;
        int failed = 0;
#pragma omp parallel for schedule(dynamic, 32)                                 \
    reduction(max : peak, failed) if (s.blocks.size() > 128)
        for (int i = 0; i < int(s.blocks.size()); ++i) {
            auto& b = s.blocks[i];
            if (!b.direction(f.box, s.position, s.gradient)) {
                failed = 1;
                continue;
            }
            peak = std::max(peak, max_abs_local(b.dq.data(), b.dq.size()));
            for (size_t j = 0; j < b.dx.size(); j += 3)
                peak = std::max(peak,
                                std::hypot(b.dx[j], b.dx[j + 1], b.dx[j + 2]));
        }
        if (failed)
            throw std::runtime_error(
                "Singular internal geometry or unresolved Wilson gradient");
        s.step = std::min(inverse_, cap_ / peak);
        return;
    }
    if (s.step == 0)
        return;
    auto& opt = ctx.runtime.opt;
    auto& exec = ctx.runtime.exec;
    auto* images = f.span(kAtom_image).data();
    double saved[std::size(kEnergyAccumulators)];
    for (size_t i = 0; i < std::size(saved); ++i)
        saved[i] = f.meta.get(*kEnergyAccumulators[i]);
    auto restore = [&] {
        rows.restore(s.position.data(), s.gradient.data(), s.reactions, f);
        f.meta.get(kStress) = s.reactions.stress;
        std::copy(s.images.begin(), s.images.end(), images);
        for (size_t i = 0; i < std::size(saved); ++i)
            f.meta.get(*kEnergyAccumulators[i]) = saved[i];
    };
    struct Trial {
        Context& ctx;
        bool migration, evaluation;
        ~Trial() {
            ctx.opt.line_search_trial = migration;
            ctx.exec.trial_evaluation = evaluation;
        }
    } guard{ctx.runtime, opt.line_search_trial, exec.trial_evaluation};
    opt.line_search_trial = exec.trial_evaluation = true;
    double step = s.step;
    for (int trial = 0; trial < 24; ++trial, step *= 0.5) {
        for (size_t i = 0; i < s.delta.size(); ++i)
            s.delta[i] = -step * s.gradient[i];
        int failed = 0;
#pragma omp parallel for schedule(dynamic, 32)                                 \
    reduction(max : failed) if (s.blocks.size() > 128)
        for (int i = 0; i < int(s.blocks.size()); ++i)
            if (!s.blocks[i].transform(f.box, step, cap_, s.delta))
                failed = 1;
        if (failed)
            continue;
        double slope = std::inner_product(s.gradient.begin(), s.gradient.end(),
                                          s.delta.begin(), 0.);
        if (slope == 0 && norm(s.delta) == 0) {
            // No representable motion. Let the Cartesian criterion judge.
            restore();
            return;
        }
        if (!(slope < 0))
            continue;
        std::copy(s.images.begin(), s.images.end(), images);
        rows.move(s.position.data(), s.delta.data(), 1.);
        if (!opt.reeval_forces)
            return;
        try {
            opt.reeval_forces(true);
            require_finite_forces(ctx, rows.fx, rows.fy, rows.fz);
            // Cancellation in periodic energies can obscure a sub-ulp
            // decrease. Require descent at both ends in this regime.
            const double noise = 8 * std::numeric_limits<double>::epsilon()
                                 * std::max(1., std::abs(s.energy));
            bool accepted = energy - s.energy <= 1e-4 * slope;
            if (-slope <= noise && std::abs(energy - s.energy) <= noise) {
                double end = 0;
                for (int i = 0; i < n; ++i)
                    end -= s.delta[3 * i] * rows.fx[i]
                           + s.delta[3 * i + 1] * rows.fy[i]
                           + s.delta[3 * i + 2] * rows.fz[i];
                accepted = end <= 0 || accepted;
            }
            if (std::isfinite(energy) && accepted) {
                opt.forces_current = opt.trial_forces_reusable;
                return;
            }
        } catch (...) {
            restore();
            throw;
        }
    }
    restore();
    if (auto* status = ctx.runtime.loop.status) {
        status->stop_requested = true;
        status->reason = "internal_line_search_failed";
    }
}
} // namespace ATV::cpu::minimizer
