# CMake integration

## Installed package

```cmake
cmake_minimum_required(VERSION 3.12)
project(my_pelorus_app)

find_package(pelorus REQUIRED)

add_executable(my_app main.c)
target_link_libraries(my_app pelorus::pelorus)
```

## pkg-config

```cmake
cmake_minimum_required(VERSION 3.12)
project(my_pelorus_app)

find_package(PkgConfig REQUIRED)
pkg_check_modules(PELORUS REQUIRED pelorus)

add_executable(my_app main.c)
target_include_directories(my_app PRIVATE ${PELORUS_INCLUDE_DIRS})
target_link_libraries(my_app ${PELORUS_LIBRARIES})
```

## Source subdirectory

If you haven't installed the library, you can include it as a subdirectory:

```cmake
cmake_minimum_required(VERSION 3.12)
project(my_pelorus_app)

add_subdirectory(path/to/pelorus/pelorus_c)

add_executable(my_app main.c)
target_link_libraries(my_app pelorus)
```

## Building the examples

From `pelorus_c`:

```bash
cmake -S . -B build -DPELORUS_BUILD_EXAMPLES=ON
cmake --build build
./build/examples/sync_blocking
./build/examples/async_callback
```

## C++ Usage

For C++ projects, include `pelorus.hpp` instead:

```cpp
#include <pelorus.hpp>

int main() {
    pelorus::Pelorus pelorus;
    return 0;
}
```
