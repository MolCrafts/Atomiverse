/// @file surface_3d.cpp
/// @brief Advance a bonded cluster in contact with a solid that another program
///        solves: `SolidMotion` moves the nodes, `cpu::ContinuumTie` returns
///        the forces on them.
#include "atomiverse/core/log.h"
#include "atomiverse/cpu/component/recorder.h"
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
#include "atomiverse/cpu/finite_element/weak_form.h"
#include "atomiverse/cpu/multiscale/continuum_tie.h"
#include "atomiverse/cpu/potentials/bond_harmonic.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <initializer_list>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace ATV;
namespace fem = cpu::fem;

namespace
{
void require(bool ok)
{
    if (!ok)
        throw std::invalid_argument("invalid 3D coupling record or state");
}

// Never read a missing field from the next record. The partner waits for
// a response after each frame, so that would deadlock a short request.
class Record
{
  public:
    Record()
    {
        std::string line;
        require(std::getline(std::cin, line) && !std::cin.eof());
        input_.str(std::move(line));
    }

    template <class T>
    T read()
    {
        T value;
        require(!(input_ >> value).fail());
        require(input_.eof() || std::isspace(input_.peek()));
        return value;
    }

    double scalar()
    {
        const auto v = read<double>();
        require(std::isfinite(v));
        return v;
    }

    void finish()
    {
        input_ >> std::ws;
        require(input_.eof());
    }

  private:
    std::istringstream input_;
};

void send(double value)
{
    require(std::isfinite(value));
    std::cout << ' ' << value;
}

constexpr double kCentre = 32; // of the box, the origin of the protocol

/// Moves the nodes to where the solid solver puts them, before the ties are
/// evaluated.
class SolidMotion : public cpu::Bias
{
  public:
    [[nodiscard]] std::string name() const override { return "solid_motion"; }

    void launch(const cpu::LaunchContext& ctx) override
    {
        Record record;
        require(record.read<BigInt>() == sample_++);
        // The nodes rest at the centre, so a displacement is a position.
        for (int n = 0; n < ctx.frame.block("nodes").rows(); ++n)
        {
            for (const auto& unknown : fem::Elasticity::kUnknowns)
                ctx.frame.span(unknown.value)[n] = record.scalar();
        }
        record.finish();
    }

  private:
    BigInt sample_ = 0;
};

/// Answers with the forces on the nodes, at the start and after every step.
class SolidReply : public cpu::Recorder
{
  public:
    explicit SolidReply(const cpu::ContinuumTie& tie) : tie_(tie) {}
    [[nodiscard]] std::string name() const override { return "solid_reply"; }

    void setup_output(const cpu::LaunchContext& ctx) override { write(ctx.frame, ctx.step); }
    void launch(const cpu::LaunchContext& ctx) override { write(ctx.frame, cpu::loop_output_step(ctx)); }

  private:
    void write(const cpu::Frame& frame, BigInt step)
    {
        std::cout << step;
        send(tie_.last_energy());
        for (int n = 0; n < frame.block("nodes").rows(); ++n)
        {
            for (const auto& force : cpu::kNodeTieForce)
                send(frame.span(force)[n]);
        }
        for (TagInt tag = 0; tag < frame.nlocal(); ++tag)
        {
            const int row = frame.meta.get(cpu::kTagIndex).at(tag);
            for (auto key : {kAtom_x, kAtom_y, kAtom_z})
            {
                const double x = frame.span(key)[row] - kCentre;
                require(std::abs(x) < 15.);
                send(x);
            }
            for (auto key : {kAtom_vx, kAtom_vy, kAtom_vz})
                send(frame.span(key)[row]);
        }
        std::cout << '\n' << std::flush;
    }

    const cpu::ContinuumTie& tie_;
};

void insert(cpu::Block& block, std::initializer_list<const char*> keys, ColDType dtype, int cols = 1)
{
    for (const char* key : keys)
        block.insert(key, {.dtype = dtype, .cols = cols});
}

/// One tie per site; rows with fewer nodes are filled with weight zero.
void read_ties(cpu::Frame& frame, LocalInt sites, LocalInt nodes)
{
    const LocalInt count = frame.nlocal();
    std::vector<std::vector<std::pair<LocalInt, double>>> rows(sites);
    std::vector<TagInt> tags(sites);
    std::vector<bool> used(count);
    LocalInt width = 0;
    for (LocalInt i = 0; i < sites; ++i)
    {
        Record record;
        const auto tag = record.read<TagInt>();
        const auto size = record.read<LocalInt>();
        require(tag >= 0 && tag < count && !used[tag] && size > 0 && size <= nodes);
        used[tag] = true;
        tags[i] = tag;
        for (LocalInt j = 0; j < size; ++j)
        {
            const auto node = record.read<LocalInt>();
            rows[i].emplace_back(node, record.scalar());
        }
        record.finish();
        width = std::max(width, size);
    }
    frame.blocks.emplace("ties", cpu::Block(sites));
    auto& ties = frame.block("ties");
    insert(ties, {"atom"}, ColDType::Tag);
    insert(ties, {"nodes"}, ColDType::Int, width);
    insert(ties, {"weights"}, ColDType::Acc, width);
    for (LocalInt i = 0; i < sites; ++i)
    {
        frame.span(cpu::kTieAtom)[i] = tags[i];
        int j = 0;
        for (const auto& [node, weight] : rows[i])
        {
            frame.span(cpu::kTieNodes)(i, j) = node;
            frame.span(cpu::kTieWeights)(i, j) = weight;
            ++j;
        }
    }
}

void run()
{
    Record header;
    require(header.read<std::string>() == "ATV-SOLID" && header.read<int>() == 1 &&
            header.read<std::string>() == "lj" && header.read<int>() == 3);
    header.finish();
    Record setup;
    const auto count = setup.read<LocalInt>();
    const auto nodes = setup.read<LocalInt>();
    const auto sites = setup.read<LocalInt>();
    const auto bonds = setup.read<LocalInt>();
    const auto steps = setup.read<BigInt>();
    const double dt = setup.scalar();
    const double stiffness = setup.scalar();
    setup.finish();
    require(count >= 2 && count <= 1000000 && nodes > 0 && nodes <= 1000000 && sites > 0 && sites <= count &&
            bonds > 0 && bonds <= 4000000 && steps > 0 && dt > 0 && dt < 1 && stiffness > 0);

    cpu::Frame frame(count);
    frame.box = cpu::Box::cubic(2 * kCentre);
    frame.clear_tag_index();
    frame.rebuild_tag_index(0, count);
    for (LocalInt i = 0; i < count; ++i)
    {
        Record record;
        for (auto key : {kAtom_x, kAtom_y, kAtom_z})
        {
            const double x = record.scalar();
            require(std::abs(x) < 15.);
            frame.span(key)[i] = x + kCentre;
        }
        for (auto key : {kAtom_vx, kAtom_vy, kAtom_vz})
            frame.span(key)[i] = record.scalar();
        frame.span(kAtom_mass)[i] = record.scalar();
        record.finish();
        require(frame.span(kAtom_mass)[i] > 0);
        frame.span(kAtom_type)[i] = 0;
    }
    for (LocalInt i = 0; i < bonds; ++i)
    {
        Record record;
        const auto a = record.read<TagInt>();
        const auto b = record.read<TagInt>();
        require(a >= 0 && a < count && b >= 0 && b < count && a != b);
        record.finish();
        const auto i_a = static_cast<std::size_t>(a);
        const auto i_b = static_cast<std::size_t>(b);
        const auto apart = [&](auto key) { return frame.span(key)[i_a] != frame.span(key)[i_b]; };
        require(apart(kAtom_x) || apart(kAtom_y) || apart(kAtom_z));
        frame.add_bond(a, b, 0);
    }
    read_ties(frame, sites, nodes);
    frame.blocks.emplace("nodes", cpu::Block(nodes));
    insert(frame.block("nodes"), {"x", "y", "z", "ux", "uy", "uz", "fx", "fy", "fz"}, ColDType::Acc);
    for (const auto& axis : fem::kNodePosition)
    {
        for (LocalInt n = 0; n < nodes; ++n)
            frame.span(axis)[n] = kCentre;
    }

    cpu::ContinuumTie tie{stiffness};
    SolidMotion motion;
    SolidReply reply{tie};
    cpu::md::MD sim;
    sim.set_units("lj");
    sim.set_evaluator(cpu::BondHarmonic{{.5}, {1.}});
    sim.set_integrator(cpu::md::VelocityVerlet{dt});
    sim.on(md::Phase::force).add_ref(motion, /*order=*/-1);
    sim.on(md::Phase::force).add_ref(tie);
    sim.on(md::Phase::end_of_step).add_ref(reply);
    sim.enable_profiling(ProfileLevel::off);
    sim.build();
    std::cout << std::setprecision(17) << "ATV-SOLID-READY 1 lj 3\n" << std::flush;
    sim.run(frame, steps);
}
} // namespace

int main()
{
    log_init(LogConfig{.level = spdlog::level::warn});
    try
    {
        run();
    }
    catch (const std::exception& e)
    {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
