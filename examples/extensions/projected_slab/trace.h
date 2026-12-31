/// @file examples/extensions/projected_slab/trace.h
/// @brief Sample the two sides of a wave transmission experiment on the same clock.
#pragma once

#include <array>
#include <cmath>
#include <cstdio>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/observer.h"
#include "atomiverse/cpu/multiscale/continuum_tie.h"
#include "atomiverse/cpu/multiscale/elastic_solid.h"
#include "atomiverse/cpu/multiscale/internal/modal_projection.h"
#include "atomiverse/cpu/multiscale/internal/projected_slab.h"

namespace wave
{
using namespace ATV;
using cpu::multiscale::internal::ModalProjection;
using cpu::multiscale::internal::ProjectedSlab;

constexpr double dt = .08;
constexpr int half_width = 8; // overlap from x = -8 through x = 8
constexpr std::array position{kAtom_x, kAtom_y, kAtom_z};
constexpr std::array velocity{kAtom_vx, kAtom_vy, kAtom_vz};
constexpr std::array force{kAtom_fx, kAtom_fy, kAtom_fz};

struct Grid
{
    int left, right, ny, nz, steps;

    int plane() const { return ny * nz; }
    int face() const { return plane() / 4; }
    int ties() const { return (2 * half_width + 1) * plane(); }
    int nodes() const { return ((right + half_width) / 2 + 1) * face(); }

    // Global lattice x starts at left. Box coordinates start four sites inside the open face.
    Vec3 reference(int tag) const { return {4. + tag / plane(), .5 + tag / nz % ny, .5 + tag % nz}; }
};

// The observer owns only measurement buffers. It never advances a mesh or modifies the Frame.
class Trace final : public cpu::Observer
{
  public:
    Trace(Grid grid, const ProjectedSlab* solid, std::span<const double> alpha, std::FILE* output)
        : grid_(grid), solid_(solid), output_(output), cut_u_(2 * grid.plane()), cut_v_(cut_u_.size()),
          receiver_(grid.face()), atom_u_(solid ? grid.ties() : 0), atom_v_(atom_u_.size()), atom_a_(atom_u_.size()),
          node_u_(solid ? grid.nodes() : 0), node_v_(node_u_.size()), residual_(solid ? 9 * grid.face() : 0)
    {
        if (solid)
            test_.emplace(alpha, grid.ny, grid.nz);
    }

    std::string name() const override { return "wave_trace"; }
    std::vector<DefaultBinding> default_bindings() const override { return {make_binding(md::Phase::end_of_step, 10)}; }
    bool requires_full_frame() const override { return true; }
    bool requires_tag_index() const override { return true; }
    void setup_output(const cpu::LaunchContext& ctx) override { sample(ctx.frame, ctx.step); }
    void launch(const cpu::LaunchContext& ctx) override { sample(ctx.frame, ctx.step + 1); }
    int samples() const { return samples_; }

  private:
    using Field = std::vector<Vec3>;
    Grid grid_;
    const ProjectedSlab* solid_;
    std::FILE* output_;
    Field cut_u_, cut_v_, receiver_, atom_u_, atom_v_, atom_a_, node_u_, node_v_, residual_;
    std::optional<ModalProjection> test_;
    int samples_ = 0;
    Vec3 initial_momentum_{};

    double gap(const Field& atoms, std::span<const Vec3> nodes)
    {
        test_->residual(atoms, nodes.first(residual_.size()), residual_);
        double square = 0;
        for (const auto& r : residual_)
            square += r.norm_squared();
        return std::sqrt(square);
    }

    void sample(const cpu::Frame& frame, BigInt step)
    {
        if (step != samples_ || step > grid_.steps)
            throw std::runtime_error("Missing or duplicate sample");
        std::array<double, 18> row{};
        row[0] = static_cast<double>(step);
        row[1] = dt;
        row[3] = frame.meta.get(kEnergyBond);
        Vec3 momentum{}, resultant{};
        long double mass = 0;
        const auto m = frame.span(kAtom_mass);
        const auto& index = frame.meta.get(cpu::kTagIndex);
        const int first = frame.nlocal() - grid_.ties();
        const int cut = (-16 - grid_.left) * grid_.plane();
        // Atom tags are physical site numbers. Row order may change during an MD run.
        for (int d = 0; d < 3; ++d)
        {
            const auto x = frame.span(position[d]), v = frame.span(velocity[d]);
            const auto f = frame.span(force[d]);
            for (int tag = 0; tag < frame.nlocal(); ++tag)
            {
                const int i = index.at(tag);
                if (d == 0)
                    mass += m[i];
                momentum[d] += m[i] * v[i];
                resultant[d] += f[i];
                row[4] += .5 * m[i] * v[i] * v[i];
                if (solid_ && tag >= first)
                {
                    atom_u_[tag - first][d] = x[i] - grid_.reference(tag)[d];
                    atom_v_[tag - first][d] = v[i];
                    atom_a_[tag - first][d] = f[i] / m[i];
                }
            }
            for (int j = 0; j < 2 * grid_.plane(); ++j)
            {
                const int i = index.at(cut + j);
                cut_u_[j][d] = x[i] - grid_.reference(cut + j)[d];
                cut_v_[j][d] = v[i];
            }
            if (!solid_)
                for (int j = 0; j < grid_.face(); ++j)
                {
                    const int y = 2 * (j / (grid_.nz / 2)), z = 2 * (j % (grid_.nz / 2));
                    receiver_[j][d] = v[index.at((16 - grid_.left) * grid_.plane() + y * grid_.nz + z)];
                }
        }

        if (solid_)
        {
            row[5] = solid_->last_energy();
            const auto masses = solid_->masses();
            const auto acceleration = solid_->accelerations();
            const auto reactions = solid_->atom_reactions();
            Vec3 balance{};
            for (std::size_t i = 0; i < reactions.size(); ++i)
            {
                row[7] += reactions[i].dot(atom_v_[i]);
                balance = balance + reactions[i];
            }
            for (int d = 0; d < 3; ++d)
            {
                const auto u = frame.span(cpu::fem::Elasticity::kUnknowns[d].value);
                const auto v = frame.span(cpu::kNodeVelocity[d]);
                const auto reaction = frame.span(cpu::kNodeTieForce[d]);
                for (std::size_t i = 0; i < masses.size(); ++i)
                {
                    node_u_[i][d] = u[i];
                    node_v_[i][d] = v[i];
                    row[8] += reaction[i] * v[i];
                    balance[d] += reaction[i];
                }
            }
            for (std::size_t i = 0; i < masses.size(); ++i)
            {
                mass += masses[i];
                momentum = momentum + node_v_[i] * masses[i];
                resultant = resultant + acceleration[i] * masses[i];
                row[6] += .5 * masses[i] * node_v_[i].norm_squared();
            }
            row[9] = gap(atom_u_, node_u_);
            row[10] = gap(atom_v_, node_v_);
            row[11] = gap(atom_a_, acceleration);
            row[12] = balance.norm();
            row[13] = static_cast<double>(solid_->force_evaluations());
            for (int j = 0; j < grid_.face(); ++j)
                receiver_[j] = node_v_[(16 + half_width) / 2 * grid_.face() + j];
        }
        row[2] = resultant.norm();
        row[14] = static_cast<double>(mass);
        if (!step)
            initial_momentum_ = momentum;
        for (int d = 0; d < 3; ++d)
            row[15 + d] = momentum[d] - initial_momentum_[d];

        const auto write = [this](double value) {
            if (!std::isfinite(value))
                throw std::runtime_error("Nonfinite wave sample");
            std::fprintf(output_, "%.17g ", value);
        };
        for (double value : row)
            write(value);
        for (const auto* field : {&cut_u_, &cut_v_, &receiver_})
            for (const auto& v : *field)
                for (int d = 0; d < 3; ++d)
                    write(v[d]);
        if (std::fputc('\n', output_) == EOF || std::ferror(output_))
            throw std::runtime_error("Cannot write wave trace");
        ++samples_;
    }
};
} // namespace wave
