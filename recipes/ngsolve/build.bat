:: version.txt stamps the build-time version header (the GitHub tarball has no .git);
:: the leading redirect keeps cmd from reading "0>" as a handle redirect.
> "%SRC_DIR%\version.txt" echo v%PKG_VERSION%-0
if errorlevel 1 exit 1

mkdir build
cd build

cmake -G "Ninja" ^
      -D CMAKE_BUILD_TYPE=Release ^
      -D CMAKE_INSTALL_PREFIX:FILEPATH="%PREFIX%" ^
      -D CMAKE_PREFIX_PATH:FILEPATH="%PREFIX%" ^
      -D Python3_ROOT_DIR:FILEPATH="%PREFIX%" ^
      -D Python3_EXECUTABLE:FILEPATH="%PYTHON%" ^
      -D USE_SUPERBUILD=OFF ^
      -D BUILD_FOR_CONDA=ON ^
      -D USE_LAPACK=ON ^
      -D USE_UMFPACK=ON ^
      -D USE_MKL=OFF ^
      -D USE_PARDISO=OFF ^
      -D USE_VTUNE=OFF ^
      -D USE_CCACHE=OFF ^
      -D ENABLE_UNIT_TESTS=OFF ^
      -D USE_METAL=OFF ^
      -D FAST_COMPILE=OFF ^
      -D INSTALL_DEPENDENCIES=OFF ^
      -D MAX_SYS_DIM=3 ^
      -D USE_MUMPS=OFF ^
      -D USE_HYPRE=OFF ^
      -D USE_CUDA=OFF ^
      -D BUILD_STUB_FILES=OFF ^
      ..
if errorlevel 1 exit 1

cmake --build . --parallel %CPU_COUNT%
if errorlevel 1 exit 1
cmake --install .
if errorlevel 1 exit 1
