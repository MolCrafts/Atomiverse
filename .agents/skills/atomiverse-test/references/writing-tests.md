# Writing Atomiverse unit tests

## File and registration

- Mirror `include/atomiverse/<path>/<stem>.h` or `src/<path>/<stem>.cpp` in
  `tests/<path>/test_<stem>.cpp`. CUDA uses `.cu`. MPI mirrors `cpu/<path>/`
  under `tests/mpi/<path>/`. CLI tests mirror `app/atomiverse/` under `tests/app/`.
- Extend the file for that source. Avoid topic and module files. Share sibling
  checks as templates in a neighbouring `<topic>_helpers.h`, one short test per class.
- Name the suite after the class, or use the CamelCase file stem for free
  functions. Start each test name with the function or `Constructor` and state
  the direction of the check. For example, `PressureConverged.ConstructorRejectsNonfiniteParameters`
  lives in `tests/cpu/driver/test_criteria.cpp`.
- Register a new file once in sorted order in `tests/unit_tests.cmake`. For
  example, the existing entry for that file is `atv_unit_test(cpu/driver/test_criteria.cpp)`.
  Use `REQUIRES` for product domains, `RANKS` for MPI world sizes, `SERIAL` for
  tests that must run alone and `OWN_EXE` only for a distinct link line.
  The portable and XC oracle subtrees have their own CMake registration.

## Hardware and input data

- Register only cases the build supports. Gate OpenMP and ID width at compile
  time. Never add a runtime skip, opt-in test switch or conditional success.
- End multi-GPU names with `OnTwoGpus`, `OnFourGpus` or `OnEightGpus`. Configure
  `ATV_TEST_GPUS` for all hosts that will run the build and assert the count.
- For MPI, use `OnOneRank` or e.g. `OnTwoOrFourRanks` when a test only applies to
  some of its file's `RANKS`. Assert the size with `atv_test::world_size_is`.
- Use in-tree inputs. Pin an analytic value, cited literature result, external
  result with program, version or SHA, input and output line, or a CPU twin
  with identical Hamiltonian and settings. Keep large tables in
  `tests/data/reference/*.npy` and read them through `tests/support/reference.h`.
- Never install or run another engine from repository scripts. Prior Atomiverse
  output, a NumPy rewrite, an unmatched CPU twin and an Atomiverse-only finite
  difference are insufficient as independent oracles.
