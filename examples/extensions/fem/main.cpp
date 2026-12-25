/// @file main.cpp
/// @brief Command line of the finite-element example.

#include <cstdio>
#include <stdexcept>
#include <string>

#include "cantilever.h"
#include "checks.h"

int main(int argc, char** argv) {
    try {
        const std::string mode = argc > 1 ? argv[1] : "cantilever";
        if (mode == "cantilever")
            return fem_example::cantilever::run();
        if (mode == "checks")
            return fem_example::checks::run();
        throw std::invalid_argument("usage: fem-extension [cantilever|checks]");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
