#include "case.h"

int main(int argc, char** argv) {
    return nlcc_main(argc, argv, nlcc<cpu::pw::PW>);
}
