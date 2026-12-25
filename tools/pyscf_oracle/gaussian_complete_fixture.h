// Private offline-fixture reader shared by CUDA primitive units and the timing
// harness. Format/provenance: pin_gaussian_grid_complete.py and adjacent JSON.
#pragma once
#include "atomiverse/cpu/scf/grid.h"
#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <vector>
namespace gaussian_complete_fixture {
struct Fixture {
    int n = 0;
    std::vector<ATV::cpu::scf::native::Atom> atoms;
    ATV::cpu::scf::MolecularGrid grid;
    std::vector<double> dm, reference;
    explicit Fixture(const char* name) {
        const auto path = std::filesystem::path(__FILE__).parent_path() / "pins"
                          / (std::string("gaussian_complete_") + name + ".bin");
        std::ifstream file(path, std::ios::binary);
        auto read = [&](void* p, std::size_t bytes) {
            if (!file.read(static_cast<char*>(p), bytes))
                throw std::runtime_error("Invalid complete Gaussian fixture: "
                                         + path.string());
        };
        std::array<char, 8> magic{};
        read(magic.data(), 8);
        std::uint32_t na, nb, ng;
        read(&na, 4);
        read(&nb, 4);
        read(&ng, 4);
        if (std::string(magic.data(), 8) != "ATVXCG02" || na == 0 || na > 10
            || nb == 0 || nb > 512 || ng == 0 || ng > 200000)
            throw std::runtime_error(
                "Invalid complete Gaussian fixture header");
        n = int(nb);
        for (unsigned a = 0; a < na; ++a) {
            std::uint32_t z;
            std::array<double, 3> xyz;
            read(&z, 4);
            read(xyz.data(), 24);
            atoms.push_back({int(z), {xyz[0], xyz[1], xyz[2]}});
        }
        for (unsigned g = 0; g < ng; ++g) {
            std::array<double, 6> row;
            read(row.data(), 48);
            grid.points.push_back(
                {row[0], row[1], row[2], row[3], int(row[4]), row[5]});
        }
        dm.resize(2 * std::size_t(n) * n);
        reference.resize(13 * std::size_t(ng) + 2);
        read(dm.data(), dm.size() * 8);
        read(reference.data(), reference.size() * 8);
        if (file.peek() != std::char_traits<char>::eof())
            throw std::runtime_error("Trailing complete Gaussian fixture data");
    }
};
} // namespace gaussian_complete_fixture
