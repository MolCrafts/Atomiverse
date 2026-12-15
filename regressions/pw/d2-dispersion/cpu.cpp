#include "case.h"

int main(int argc, char** argv) {
    return d2_dispersion_main(argc, argv, d2_dispersion<cpu::pw::PW>);
}
