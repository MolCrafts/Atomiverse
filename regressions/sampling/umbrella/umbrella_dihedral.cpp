// Public replay of the OpenMM tuple deck. See REFERENCE.md for the
// numeric stream order. Repeat on the same driver with reversed Frame rows.
#include <iomanip>
#include <iostream>
#include <memory>

#include "atomiverse/cpu/bias/angle_cv.h"
#include "atomiverse/cpu/bias/dihedral_cv.h"
#include "atomiverse/cpu/bias/distance_cv.h"
#include "atomiverse/cpu/bias/harmonic_bias.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#ifdef __CUDACC__
#include "atomiverse/cuda/bias/harmonic_bias.cuh"
#include "atomiverse/cuda/evaluate/evaluate.cuh"
namespace backend = ATV::cuda;
#else
namespace backend = ATV::cpu;
#endif

using namespace ATV;

int main() {
    std::cout << std::setprecision(17);
    int count;
    double spring, center;
    while (std::cin >> count >> spring >> center) {
        TagInt tags[5];
        for (auto& tag : tags)
            std::cin >> tag;
        Mat3 cell;
        for (int col = 0; col < 3; ++col)
            for (int row = 0; row < 3; ++row)
                std::cin >> cell(row, col);
        double positions[5][3];
        for (auto& r : positions)
            for (auto& v : r)
                if (!(std::cin >> v))
                    return 1;
        std::unique_ptr<cpu::bias::CollectiveVariable> cv;
        if (count == 2)
            cv = std::make_unique<cpu::bias::DistanceCV>(tags[0], tags[1]);
        else if (count == 3)
            cv =
                std::make_unique<cpu::bias::AngleCV>(tags[0], tags[1], tags[2]);
        else if (count == 4)
            cv = std::make_unique<cpu::bias::DihedralCV>(tags[0], tags[1],
                                                         tags[2], tags[3]);
        else
            return 1;
        backend::bias::HarmonicBias bias(std::move(cv), spring, center);
        backend::Evaluate driver;
        driver.on(evaluate::Phase::evaluate).add_ref(bias);
        driver.build();
        cpu::Frame frame(5);
        frame.box.set_cell(cell);
        for (bool reverse : {false, true}) {
            frame.clear_tag_index();
            for (int row = 0; row < 5; ++row) {
                const int i = reverse ? 4 - row : row;
                frame.span(kAtom_tag)[row] = tags[i];
                frame.span(kAtom_type)[row] = 0;
                frame.span(kAtom_mass)[row] = 1;
                frame.span(kAtom_x)[row] = positions[i][0];
                frame.span(kAtom_y)[row] = positions[i][1];
                frame.span(kAtom_z)[row] = positions[i][2];
            }
            frame.rebuild_tag_index(0, 5);
            driver.run(frame);
            std::cout << bias.last_cv() << ' ' << bias.last_bias_energy() << ' '
                      << frame.meta.get(kEnergy);
            for (auto tag : tags) {
                int row = 0;
                while (row < 5 && frame.span(kAtom_tag)[row] != tag)
                    ++row;
                if (row == 5)
                    return 1;
                std::cout << ' ' << frame.span(kAtom_fx)[row] << ' '
                          << frame.span(kAtom_fy)[row] << ' '
                          << frame.span(kAtom_fz)[row];
            }
            for (int i = 0; i < 6; ++i)
                std::cout << ' ' << frame.meta.get(kStress)[i];
            std::cout << '\n';
        }
    }
}
