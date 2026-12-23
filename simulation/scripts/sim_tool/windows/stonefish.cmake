# Settings for building the Stonefish library of this repository on Windows with MSYS2 UCRT64, used with "cmake -C".
# See README.md. The target Stonefish_test is the complete library; it reads its shaders from simulation/stonefish,
# so nothing has to be installed.
set(CMAKE_BUILD_TYPE Release CACHE STRING "")
set(BUILD_TESTS ON CACHE BOOL "")
set(CMAKE_CXX_FLAGS "-include \"${CMAKE_CURRENT_LIST_DIR}/stonefish_win_compat.h\" -DSDL_MAIN_HANDLED" CACHE STRING "")
set(CMAKE_CXX_STANDARD_LIBRARIES "-ldl" CACHE STRING "")
