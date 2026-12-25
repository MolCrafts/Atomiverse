// Standalone harmonic band observation through PathDriver::run.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <string_view>

#include "atomiverse/cpu/path/path_driver.h"
#include "atomiverse/cpu/potentials/bond_harmonic.h"

namespace {
using namespace ATV;
using path::Phase;

constexpr std::array positions{kAtom_x, kAtom_y, kAtom_z};
constexpr std::array forces{kAtom_fx, kAtom_fy, kAtom_fz};
constexpr std::array velocities{kAtom_vx, kAtom_vy, kAtom_vz};
constexpr std::array direction{1., 2., 2.};

void place(cpu::Frame& f, double q) {
    for (int a = 0; a < 3; ++a)
        f.span(positions[a])[1] = q * direction[a];
}

void print_state(const char* label, int image, const cpu::Frame& f) {
    std::printf("{\"case\":\"%s\",\"image\":%d,\"energy\":%.17g,\"virial\":[",
                label, image, f.meta.get(kEnergy));
    for (int a = 0; a < 6; ++a)
        std::printf("%s%.17g", a ? "," : "", f.meta.get(kStress)[a]);
    std::printf("],\"xyz\":[");
    for (int i = 0; i < 2; ++i)
        for (int a = 0; a < 3; ++a)
            std::printf("%s%.17g", i || a ? "," : "", f.span(positions[a])[i]);
    std::printf("]");
}

// Record the evaluated geometry before any move. Only the driver decides
// whether the whole band has converged.
class HarmonicStep final : public cpu::Optimizer {
  public:
    HarmonicStep(const char* label, int budget)
        : label_(label), budget_(budget) {}
    std::string name() const override { return "harmonic_step"; }
    void launch(const cpu::LaunchContext& ctx) override {
        auto& band = *ctx.runtime.path.replicas;
        const std::string_view mode(label_);
        const bool relax =
            mode == "relax" || mode == "budget" || mode == "backslide";
        int satisfied = 0;
        for (int i = 0; i < band.size(); ++i) {
            auto& f = band.frame(i);
            if (ctx.step == 0
                && (f.box.volume() != 32768 || f.meta.get(kStep) != -1))
                throw std::runtime_error("image lost initial box or metadata");
            for (auto key : velocities)
                for (int atom = 0; atom < 2; ++atom)
                    f.span(key)[atom] = i + 1;
            f.meta.get(kStep) = i;
            print_state(label_, i, f);
            std::printf(",\"step\":%lld,\"parameter\":%.17g,\"force\":[",
                        static_cast<long long>(ctx.step), band.parameter(i));
            double peak = 0;
            for (int atom = 0; atom < 2; ++atom)
                for (int a = 0; a < 3; ++a) {
                    const double v = f.span(forces[a])[atom];
                    peak = std::max(peak, std::abs(v));
                    std::printf("%s%.17g", atom || a ? "," : "", v);
                }
            const bool done =
                relax && (i == 0 || i == band.size() - 1 || peak <= 0.125);
            band.set_converged(i, done);
            satisfied += done;
            std::printf("],\"flag\":%s}\n", done ? "true" : "false");
            if (ctx.step + 1 == budget_) {
                // No force pass remains. Distinguish image-only data from the caller.
                f.span(kAtom_bond_type)(0, 0) = 1;
                f.box = cpu::Box::cubic(16);
                continue;
            }
            if (ctx.step == 0 && i == 2
                && (mode == "interior" || mode == "identity"
                    || mode == "backslide"))
                place(f, 2);
            else if (relax && !done)
                place(f, 0.5 * (1 + f.span(kAtom_x)[1]));
        }
        if (band.converged_fraction() != double(satisfied) / band.size())
            throw std::runtime_error("incorrect collective fraction");
    }

  private:
    const char* label_;
    int budget_;
};

void observe(const char* label, int budget, cpu::Frame initial,
             const cpu::ReplicaExpansion& expansion) {
    cpu::PathDriver driver;
    driver.set_threads(1);
    driver.enable_profiling(ProfileLevel::off);
    driver.on(Phase::force)
        .add(cpu::ZeroStress{}, -998)
        .add(cpu::BondHarmonic{{0.5}, {3.0}}, 0);
    driver.on(Phase::search_direction).add(HarmonicStep{label, budget}, 0);
    driver.build();
    const int iterations = driver.run(initial, expansion, budget);
    print_state(label, static_cast<int>(initial.meta.get(kStep)), initial);
    std::printf(",\"iterations\":%d}\n", iterations);
    for (int i = 0; i < 2; ++i)
        for (int a = 0; a < 3; ++a)
            if (initial.span(forces[a])[i] != 7
                || initial.span(velocities[a])[i] != 9)
                throw std::runtime_error(
                    "collapse overwrote force or velocity");
    if (initial.box.volume() != 32768 || initial.span(kAtom_num_bond)[0] != 1
        || initial.span(kAtom_bond_atom)(0, 0) != 1
        || initial.span(kAtom_bond_type)(0, 0) != 0)
        throw std::runtime_error("collapse changed cell or bond");
}
} // namespace

int main() {
    cpu::Frame initial(2);
    initial.box = cpu::Box::cubic(32);
    initial.meta.get(kStep) = -1;
    for (int i = 0; i < 2; ++i) {
        initial.span(kAtom_tag)[i] = i;
        initial.span(kAtom_type)[i] = 0;
        initial.span(kAtom_mass)[i] = 1;
        for (int a = 0; a < 3; ++a) {
            initial.span(positions[a])[i] = 0;
            initial.span(forces[a])[i] = 7;
            initial.span(velocities[a])[i] = 9;
        }
    }
    initial.clear_tag_index();
    initial.rebuild_tag_index(0, initial.nlocal());
    initial.add_bond(0, 1, 0);
    place(initial, 0.5);
    cpu::Frame product(2);
    product.box = cpu::Box::cubic(64);
    for (auto key : positions)
        product.span(key)[0] = 0;
    place(product, 1.5);
    cpu::LinearInterpolation linear{product, 5};
    observe("tie", 1, initial, linear);
    observe("interior", 2, initial, linear);
    auto identical = initial;
    place(identical, 1.25);
    observe("identity", 2, identical,
            cpu::IdentityReplication{{300, 350, 425, 550, 700}});
    observe("relax", 6, initial, linear);
    observe("budget", 2, initial, linear);
    observe("backslide", 8, initial, linear);
}
