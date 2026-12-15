#include "case.h"

int main(int argc, char** argv) {
    return periodic_dispersion_main(argc, argv,
                                    periodic_dispersion<cpu::pw::PW>);
}
