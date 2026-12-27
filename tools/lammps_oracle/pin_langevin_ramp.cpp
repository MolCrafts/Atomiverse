// Read the live scalar, independent of the Langevin random stream.
#include <cstdio>
#include <fix.h>
#include <lammps.h>
#include <library.h>
#include <modify.h>
#include <stdexcept>
#include <string>

int main(int argc, char** argv) {
    if (argc != 2)
        return 2;
    char screen[] = "-screen", log[] = "-log", none[] = "none";
    char* args[] = {argv[0], screen, none, log, none};
    auto* lmp =
        static_cast<LAMMPS_NS::LAMMPS*>(lammps_open_no_mpi(5, args, nullptr));
    int version = lammps_version(lmp);
    if (version != 20250722 || lammps_extract_setting(lmp, "world_size") != 1)
        throw std::runtime_error("Expected single-rank LAMMPS 20250722");
    for (bool respa : {false, true}) {
        for (int start : {1, 2, 3}) {
            int stop = start == 2 ? 0 : 3;
            auto reset = [&] {
                lammps_file(lmp, argv[1]);
                lammps_command(lmp, respa ? "run_style respa 2 4"
                                          : "run_style verlet");
                lammps_command(lmp, "fix integrate all nve");
                lammps_command(lmp,
                               ("fix drag all langevin " + std::to_string(start)
                                + " " + std::to_string(stop) + " 1 1327")
                                   .c_str());
            };
            auto run = [&](int steps, bool continued) {
                lammps_command(lmp, ("run " + std::to_string(steps)
                                     + " start 0 stop 8 post no")
                                        .c_str());
                auto* fix = lmp->modify->get_fix_by_id("drag");
                int dim = -1;
                auto* target =
                    fix ? static_cast<double*>(fix->extract("t_target", dim))
                        : nullptr;
                if (!target || dim != 0 || lammps_has_error(lmp))
                    throw std::runtime_error(
                        "Missing scalar fix drag t_target");
                std::printf(
                    R"({"version":%d,"style":"%s","start":%d,"stop":%d,"span":[0,8],"continued":%s,"steps":%d,"step":%.0f,"phase":"%s","target":%.17g})"
                    "\n",
                    version, respa ? "respa" : "verlet", start, stop,
                    continued ? "true" : "false", steps,
                    lammps_get_thermo(lmp, "step"),
                    steps ? "production" : "setup", *target);
            };
            for (int steps = 0; steps <= 8; ++steps) {
                reset();
                run(steps, false);
            }
            reset();
            for (int steps : {0, 3, 0, 4, 0, 1, 0})
                run(steps, true);
        }
    }
    lammps_close(lmp);
    lammps_mpi_finalize();
}
