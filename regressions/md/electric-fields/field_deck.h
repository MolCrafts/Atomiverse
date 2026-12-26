#pragma once
#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <string_view>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"

namespace {
using namespace ATV;
void prepare_ions(cpu::Frame& f, std::string_view name) {
    f.box = cpu::Box::orthorhombic(16, 18, 20);
    if (name == "tilt") {
        auto h = f.box.cell();
        h(0, 1) = 1.;
        h(0, 2) = -.875;
        h(1, 2) = .5;
        f.box.set_cell(h);
    }
    constexpr int images[][3] = {{2, -2, 1}, {-1, 1, -2}, {0, 0, 0}};
    constexpr double x[] = {15.99, .01, 8}, y[] = {4, 12, 9}, z[] = {5, 15, 10};
    constexpr double vx[] = {20, -20, 0}, vy[] = {1, 2, 0}, vz[] = {-2, 1, 0};
    constexpr double charge[] = {1, -.5, 0};
    for (int i = 0; i < 3; ++i) {
        f.span(kAtom_tag)[i] = i + 1;
        f.span(kAtom_type)[i] = 1;
        f.span(kAtom_mass)[i] = 40;
        f.span(kAtom_charge)[i] = charge[i];
        f.span(kAtom_x)[i] = x[i];
        f.span(kAtom_y)[i] = y[i];
        f.span(kAtom_z)[i] = z[i];
        f.span(kAtom_vx)[i] = vx[i];
        f.span(kAtom_vy)[i] = vy[i];
        f.span(kAtom_vz)[i] = vz[i];
        for (int k = 0; k < 3; ++k)
            f.span(kAtom_image)(i, k) = images[i][k];
    }
}

void write_state(const cpu::Frame& f, std::string_view name, int step,
                 std::string_view observation, bool velocities = false) {
    std::cout << R"({"case":")" << name << '/' << step << R"(","field":)"
              << f.meta.get(kEnergy) << R"(,"observation":")" << observation
              << '"' << R"(,"pe":)" << f.meta.get(kEnergy);
    const auto* tags = f.span(kAtom_tag).data();
    for (auto key : {"force", "position", "image", "velocity"}) {
        if (!velocities && std::string_view(key) == "velocity")
            continue;
        std::cout << ",\"" << key << "\":[";
        for (TagInt tag = 1; tag <= 3; ++tag) {
            const std::size_t row =
                std::find(tags, tags + f.nlocal(), tag) - tags;
            if (row == f.nlocal())
                throw std::runtime_error("Missing atom");
            if (tag > 1)
                std::cout << ',';
            if (std::string_view(key) == "force")
                std::cout << f.span(kAtom_fx)[row] << ','
                          << f.span(kAtom_fy)[row] << ','
                          << f.span(kAtom_fz)[row];
            else if (std::string_view(key) == "position")
                std::cout << f.span(kAtom_x)[row] << ',' << f.span(kAtom_y)[row]
                          << ',' << f.span(kAtom_z)[row];
            else if (std::string_view(key) == "velocity")
                std::cout << f.span(kAtom_vx)[row] << ','
                          << f.span(kAtom_vy)[row] << ','
                          << f.span(kAtom_vz)[row];
            else {
                auto image = f.span(kAtom_image);
                std::cout << int(image(row, 0)) << ',' << int(image(row, 1))
                          << ',' << int(image(row, 2));
            }
        }
        std::cout << ']';
    }
    std::cout << R"(,"virial":[)";
    for (int k = 0; k < 6; ++k)
        std::cout << (k ? "," : "") << f.meta.get(kStress)[k];
    std::cout << "]}\n";
}

} // namespace
