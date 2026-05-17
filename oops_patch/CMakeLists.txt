# (C) Copyright 2023 Meteorologisk Institutt
#

################################################################################
# OOPS_PATCH
################################################################################

cmake_minimum_required( VERSION 3.23 )
project( oops_patch VERSION 0.0.1 LANGUAGES CXX Fortran )

option(OPENMP "Build oops with OpenMP support" ON)

## Ecbuild integration
find_package( ecbuild 3.3.2 REQUIRED )
include( ecbuild_system NO_POLICY_SCOPE )
ecbuild_declare_project()
list( APPEND CMAKE_MODULE_PATH ${CMAKE_CURRENT_SOURCE_DIR}/cmake )
set( CMAKE_DIRECTORY_LABELS ${PROJECT_NAME} )

## Configuration options
option( ENABLE_MKL "Use MKL for LAPACK implementation (if available)" ON )

include( GNUInstallDirs )

## Dependencies
if( ENABLE_QUENCH )
    find_package( jedicmake REQUIRED )
endif()

if( ENABLE_MKL )
    find_package( MKL )
else()
    set( MKL_FOUND FALSE )
endif()

if( MKL_FOUND )
    set( LAPACK_LIBRARIES ${MKL_LIBRARIES} )
else()
    find_package( LAPACK REQUIRED )
endif()

find_package( Eigen3 REQUIRED NO_MODULE HINTS
    $ENV{Eigen3_ROOT} $ENV{EIGEN3_ROOT} $ENV{Eigen_ROOT} $ENV{EIGEN_ROOT}
    $ENV{Eigen3_PATH} $ENV{EIGEN3_PATH} $ENV{Eigen_PATH} $ENV{EIGEN_PATH})

if(OPENMP)
  find_package( OpenMP REQUIRED COMPONENTS CXX Fortran )
endif()

find_package( MPI REQUIRED COMPONENTS C CXX Fortran )

find_package( NetCDF REQUIRED COMPONENTS C Fortran )

# The ecbuild FindNetCDF.cmake used in this build finds NetCDF and defines
# NETCDF_CONFIG_EXECUTABLE, NetCDF_C_LIBRARY, NetCDF_Fortran_LIBRARY, etc.,
# but it does not define a Boolean variable named NETCDF4_PARALLEL.
#
# Therefore, do not test:
#
#   if( NOT NETCDF4_PARALLEL )
#
# because an undefined variable is evaluated as false by CMake, which causes a
# false fatal error even when a parallel NetCDF installation has been found.
#
# Instead, query the nc-config executable corresponding to the NetCDF
# installation that CMake has just found.
if( DEFINED NETCDF_CONFIG_EXECUTABLE AND EXISTS "${NETCDF_CONFIG_EXECUTABLE}" )

  execute_process(
    COMMAND "${NETCDF_CONFIG_EXECUTABLE}" --has-parallel4
    RESULT_VARIABLE _netcdf_has_parallel4_result
    OUTPUT_VARIABLE _netcdf_has_parallel4
    ERROR_VARIABLE  _netcdf_has_parallel4_error
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_STRIP_TRAILING_WHITESPACE
  )

  message( STATUS "NetCDF nc-config: ${NETCDF_CONFIG_EXECUTABLE}" )
  message( STATUS "NetCDF nc-config --has-parallel4: ${_netcdf_has_parallel4}" )

  if( NOT _netcdf_has_parallel4_result EQUAL 0 )
    message( FATAL_ERROR
      "Could not determine NetCDF parallel support using "
      "${NETCDF_CONFIG_EXECUTABLE} --has-parallel4. "
      "Command returned ${_netcdf_has_parallel4_result}. "
      "Error output: ${_netcdf_has_parallel4_error}" )
  endif()

  if( NOT _netcdf_has_parallel4 STREQUAL "yes" )
    message( FATAL_ERROR
      "Missing PARALLEL feature for NetCDF. "
      "${NETCDF_CONFIG_EXECUTABLE} --has-parallel4 returned "
      "'${_netcdf_has_parallel4}' instead of 'yes'." )
  endif()

else()

  message( FATAL_ERROR
    "Could not find nc-config to verify NetCDF parallel support. "
    "NETCDF_CONFIG_EXECUTABLE='${NETCDF_CONFIG_EXECUTABLE}'." )

endif()

find_package( Boost 1.64.0 REQUIRED )
include_directories(${Boost_INCLUDE_DIRS})

find_package( eckit 1.17.1 REQUIRED COMPONENTS MPI )
find_package( fckit 0.9.5 REQUIRED )

if(OpenMP_FOUND)
    find_package( atlas 0.33.0 REQUIRED COMPONENTS OMP OMP_Fortran )
else()
    find_package( atlas 0.33.0 REQUIRED )
endif()

if( atlas_VERSION VERSION_GREATER_EQUAL "0.39.0" )
  find_package( hic REQUIRED )
endif()

# OOPS
find_package( oops REQUIRED )

## Sources
add_subdirectory( src )
add_subdirectory( tools )

## Global tests
ecbuild_add_test( TARGET ${PROJECT_NAME}_coding_norms
                  TYPE SCRIPT
                  COMMAND ${PROJECT_NAME}_cpplint.py
                  ARGS --quiet --recursive ${CMAKE_CURRENT_SOURCE_DIR}/src
                  WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin )

## Package Config
ecbuild_install_project( NAME ${PROJECT_NAME} )

#Export Targets
set(EXPORTED_TARGET_NAMESPACE "") #TODO: set to "oops::" once all packages are ready for namespaced targets
set(INSTALL_TARGETS_PATH lib/cmake/${PROJECT_NAME})
get_filename_component(TARGETS_FILE "${PROJECT_TARGETS_FILE}" NAME)
# export(EXPORT ${PROJECT_NAME}-targets NAMESPACE "${EXPORTED_TARGET_NAMESPACE}" FILE ${PROJECT_TARGETS_FILE}) #Build-tree
#install(EXPORT ${PROJECT_NAME}-targets NAMESPACE "${EXPORTED_TARGET_NAMESPACE}" DESTINATION ${INSTALL_TARGETS_PATH}) #Install-tree

#Export package config for build and install trees
set( BINDIR_BUILD_EXPORT ${CMAKE_BINARY_DIR}/bin ) #Exported binary (tools) directory locations for build-tree
file( MAKE_DIRECTORY ${BINDIR_BUILD_EXPORT} )
set( BINDIR_INSTALL_EXPORT ${CMAKE_INSTALL_FULL_BINDIR} ) #Exported binary (tools) directory locations for install-tree
ecbuild_generate_project_config(${PROJECT_NAME}-config.cmake.in PATH_VARS BINDIR_BUILD_EXPORT BINDIR_INSTALL_EXPORT )

ecbuild_print_summary()
