cmake_minimum_required(VERSION 3.16)
project(IceAccelerationCFD LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ---------------------------------------------------------------
# deal.II integration
# ---------------------------------------------------------------
find_package(deal.II REQUIRED HINTS ${DEAL_II_DIR} $ENV{DEAL_II_DIR})

if (DEFINED DEAL_II_WITH_MPI)
    message(STATUS "deal.II MPI support: ${DEAL_II_WITH_MPI}")
endif()
if (DEFINED DEAL_II_WITH_PETSC)
    message(STATUS "deal.II PETSc support: ${DEAL_II_WITH_PETSC}")
endif()
if (DEFINED DEAL_II_WITH_P4EST)
    message(STATUS "deal.II p4est support: ${DEAL_II_WITH_P4EST}")
endif()

deal_ii_initialize_cached_variables()

# ---------------------------------------------------------------
# Library: collect all CFD / Mesh sources into a static library
# ---------------------------------------------------------------
add_library(cfd_core STATIC
    src/Mesh.cpp
    src/CFD.cpp
    src/CFD_OpenFOAM.cpp
    src/CFD_LifeX.cpp
    src/CFD_LifeX_Sacado.cpp
)

target_include_directories(cfd_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    /u/sw/toolchains/gcc-glibc/11.2.0/pkgs/dealii/9.5.1/include
)
deal_ii_setup_target(cfd_core)

# ---------------------------------------------------------------
# Example executable (demonstrates the pipeline)
# ---------------------------------------------------------------
add_executable(example_cfd src/main.cpp)
target_link_libraries(example_cfd PRIVATE cfd_core)

# ---------------------------------------------------------------
# Custom target to run the executable with MPI
# ---------------------------------------------------------------
add_custom_target(run
    COMMAND mpirun -np 4 ${CMAKE_BINARY_DIR}/example_cfd
    DEPENDS example_cfd
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    COMMENT "Running example_cfd in parallel with 4 MPI processes..."
)

add_custom_target(run_serial
    COMMAND ${CMAKE_BINARY_DIR}/example_cfd
    DEPENDS example_cfd
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    COMMENT "Running example_cfd in serial mode..."
)

add_executable(test_sacado test_sacado.cpp)
target_link_libraries(test_sacado PRIVATE cfd_core)
