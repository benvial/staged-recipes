#!/usr/bin/env bash
set -euo pipefail

# The GitHub tarball has no .git: the version comes from version.txt, which the
# configure step and the build-time version step both read.
echo "v${PKG_VERSION}-0" > "${SRC_DIR}/version.txt"

# ngsolve installs its headers flat into netgen's include directory. Record the
# checksums of the netgen headers so a name clash is caught after the install.
if [[ "$(uname -s)" == "Linux" ]]; then
  (cd "${PREFIX}/include/netgen" && find . -type f -exec sha256sum {} + | sort -k2) \
    > "${SRC_DIR}/netgen-headers.sha256"
fi

if [[ "${NGS_MPI:-nompi}" != "nompi" ]]; then
  _VARIANT_ARGS=(-D USE_MUMPS=ON -D USE_HYPRE=ON)
  if [[ "${CONDA_BUILD_CROSS_COMPILATION:-}" == "1" && "${NGS_MPI}" == "openmpi" ]]; then
    export OPAL_PREFIX="${PREFIX}"
  fi
else
  _VARIANT_ARGS=(-D USE_MUMPS=OFF -D USE_HYPRE=OFF)
fi

if [[ "${NGS_CUDA:-OFF}" == "ON" ]]; then
  _VARIANT_ARGS+=(-D USE_CUDA=ON)
else
  _VARIANT_ARGS+=(-D USE_CUDA=OFF)
fi

_VARIANT_ARGS+=(-D BUILD_STUB_FILES="${NGS_STUBS:-OFF}")

if [[ "$(uname -s)" == "Linux" ]]; then
  # The glibc 2.17 sysroot's <sys/types.h> pulls in <sys/sysmacros.h>, whose minor()
  # macro breaks ngsolve's DenseMatrix::minor. Newer glibc no longer includes it.
  export CXXFLAGS="${CXXFLAGS:-} -D_SYS_SYSMACROS_H"
fi

if [[ "$(uname -s)" == "Darwin" ]]; then
  export CXXFLAGS="${CXXFLAGS:-} -D_LIBCPP_DISABLE_AVAILABILITY"
  # acceleratesparseinverse.cpp includes <vecLib/cblas.h>, which lives in a framework nested
  # in Accelerate; the SDK's top-level framework directory does not reach it
  export CXXFLAGS="${CXXFLAGS} -iframework ${CONDA_BUILD_SYSROOT}/System/Library/Frameworks/Accelerate.framework/Frameworks"
  _RPATH_ARGS=(
    -D CMAKE_INSTALL_RPATH="${PREFIX}/lib"
    -D CMAKE_INSTALL_RPATH_USE_LINK_PATH=ON
    -D CMAKE_BUILD_WITH_INSTALL_RPATH=ON
    -D CMAKE_MACOSX_RPATH=ON
  )
else
  _RPATH_ARGS=(
    -D CMAKE_INSTALL_RPATH="${PREFIX}/lib"
    -D CMAKE_INSTALL_RPATH_USE_LINK_PATH=ON
  )
fi

# Cross builds cannot run the target Python: point CMake at its files.
if [[ "${CONDA_BUILD_CROSS_COMPILATION:-}" == "1" ]]; then
  _CROSS_ARGS=(
    -D Python3_EXECUTABLE="${BUILD_PREFIX}/bin/python"
    -D Python3_INCLUDE_DIR="$(${BUILD_PREFIX}/bin/python -c 'import sysconfig; print(sysconfig.get_paths()["include"])' | sed "s|${BUILD_PREFIX}|${PREFIX}|")"
  )
  # kernel_generator writes the dense matrix kernels during the build, so it must run on
  # the build machine: build it there (baseline flags, like the target's) and put it on
  # PATH, where the custom command looks for it (CMake does not substitute a
  # cross-compiled target).
  _CXX_BUILD="${CXX_FOR_BUILD:-}"
  if [[ -z "${_CXX_BUILD}" || ! -x "$(command -v "${_CXX_BUILD}")" ]]; then
    if [[ "$(uname -s)" == "Darwin" ]]; then _CXX_BUILD=/usr/bin/clang++; else _CXX_BUILD=g++; fi
  fi
  env -u CXXFLAGS -u CPPFLAGS -u LDFLAGS "${_CXX_BUILD}" -std=c++20 -O2 \
    -o "${BUILD_PREFIX}/bin/kernel_generator" "${SRC_DIR}/basiclinalg/generate_mat_kernels.cpp"
else
  _CROSS_ARGS=(-D Python3_EXECUTABLE="${PYTHON}")
fi

mkdir build && cd build

cmake -G Ninja ${CMAKE_ARGS} \
  -D CMAKE_BUILD_TYPE=Release \
  -D CMAKE_INSTALL_PREFIX="${PREFIX}" \
  -D CMAKE_PREFIX_PATH="${PREFIX}" \
  -D Python3_ROOT_DIR="${PREFIX}" \
  -D USE_SUPERBUILD=OFF \
  -D BUILD_FOR_CONDA=ON \
  -D USE_LAPACK=ON \
  -D USE_UMFPACK=ON \
  -D USE_MKL=OFF \
  -D USE_PARDISO=OFF \
  -D USE_VTUNE=OFF \
  -D USE_CCACHE=OFF \
  -D ENABLE_UNIT_TESTS=OFF \
  -D USE_METAL=OFF \
  -D FAST_COMPILE=OFF \
  -D INSTALL_DEPENDENCIES=OFF \
  -D MAX_SYS_DIM=3 \
  "${_VARIANT_ARGS[@]}" \
  "${_RPATH_ARGS[@]}" \
  "${_CROSS_ARGS[@]}" \
  ..

cmake --build . --parallel "${CPU_COUNT}"
cmake --install .

if [[ -f "${SRC_DIR}/netgen-headers.sha256" ]]; then
  (cd "${PREFIX}/include/netgen" && sha256sum --check --quiet "${SRC_DIR}/netgen-headers.sha256") \
    || { echo "ngsolve overwrote a netgen header" >&2; exit 1; }
fi
