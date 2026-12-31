# K5 lateral MPC for offline Windows replay

The PC reads verified, archived trajectories. This binary has no vehicle interface. The three exported functions create a private solver, evaluate one explicitly seeded horizon and free the solver.

## Sources

* The problem generator is [lat_mpc.py at d40b3daf](https://github.com/go1sk1/carrot-wip-yolo26s/blob/d40b3dafeca8b44c71b86b8eaf11d22822027c95/openpilot/selfdrive/controls/lib/lateral_mpc_lib/lat_mpc.py), SHA-256 `a07d5cf595218cdea65983d573e0336d60d3ae1964f21b5c0943fd93e2e62ad1`.
* Run the generator from its directory with the corresponding openpilot model constants, CasADi 3.6.7 and comma-deps-acados 0.2.2.post103 on Linux x86-64. Set ACADOS_SOURCE_DIR to acados/install, ACADOS_PYTHON_INTERFACE_PATH to acados/acados_template and TERA_PATH to acados/install/bin/t_renderer in that distribution. The solver uses SQP-RTI and partial condensing HPIPM with one QP iteration. The Windows build uses only the selected solver.
* The generated inputs here are `acados_solver_lat.[ch]`, the cost and constraint files, `lat_model.h`, `lat_expl_ode_fun.c` and `lat_expl_vde_forw.c`. Trailing whitespace was removed. CasADi runtime/template terms are included in the generated files. Acados, HPIPM and BLASFEO notices are in the three LICENSE files.
* The K5 binding and Windows performance counter adapter are hand-written. The wrapper takes measured weights at creation and resets all 33 state and 32 input vectors before each solve. Changes to the output of one candidate cannot seed another.

## Reproduce the distributed DLL

On Ubuntu 24.04 with the x86-64 Win32-thread GCC and G++ MinGW cross compilers, CMake, Ninja, curl and GNU binutils, run from this directory with an unused absolute work path. A private build takes place there. Source archives are checked by SHA-256 before unpacking. For an offline build, set SOURCE_CACHE to a directory containing acados.tar.gz, hpipm.tar.gz and blasfeo.tar.gz matching the locked hashes in the script.

~~~sh
bash rebuild.sh /absolute/new/build-directory
~~~

The reference toolchain uses gcc/g++-mingw-w64-x86-64-win32 13.2.0-6ubuntu1+26.1, mingw-w64-x86-64-dev 11.0.1-3build1, binutils-mingw-w64-x86-64 2.41.90.20240122-1ubuntu1+11.4, CMake 3.28.3 and Ninja 1.11.1. The script checks the new DLL against the version in this directory. It never overwrites it. Other compilers may emit different machine code.

Only KERNEL32.dll and msvcrt.dll are imported. The Python wrapper verifies SHA-256 `ce8025484d879bf07d402e078d8f1f7c4c75ad53d32a15a4cd63a19b9e9cfcc5` before loading by absolute path. The Windows package builder checks it again. Run `python -B -m unittest test_k5_mpc` from the parent directory for the Linux reference trajectory, alternated warm starts, validation of input dimensions, selector timing and scoring tests.
