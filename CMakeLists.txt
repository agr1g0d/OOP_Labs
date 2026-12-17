cmake_minimum_required(VERSION 3.16)

project(OOPLabs LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

file(GLOB LAB_DIRECTORIES CONFIGURE_DEPENDS
    RELATIVE "${CMAKE_CURRENT_SOURCE_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}/Lab*"
)

set(ALL_LAB_SOURCES)
set(ALL_LAB_HEADERS)
set(ALL_HEADER_DIRECTORIES)
foreach(LAB_DIRECTORY IN LISTS LAB_DIRECTORIES)
    set(LAB_SOURCE_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/${LAB_DIRECTORY}/src")
    set(LAB_HEADER_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/${LAB_DIRECTORY}/headers")

    if(IS_DIRECTORY "${LAB_SOURCE_DIRECTORY}")
        file(GLOB LAB_SOURCES CONFIGURE_DEPENDS
            "${LAB_SOURCE_DIRECTORY}/*.cpp"
        )
        if(NOT LAB_DIRECTORY STREQUAL "Lab5")
            list(APPEND ALL_LAB_SOURCES ${LAB_SOURCES})
        endif()
    endif()

    if(IS_DIRECTORY "${LAB_HEADER_DIRECTORY}")
        file(GLOB LAB_HEADERS CONFIGURE_DEPENDS
            "${LAB_HEADER_DIRECTORY}/*.h"
            "${LAB_HEADER_DIRECTORY}/*.hpp"
        )
        list(APPEND ALL_LAB_HEADERS ${LAB_HEADERS})
        list(APPEND ALL_HEADER_DIRECTORIES
            "${LAB_HEADER_DIRECTORY}"
        )
    endif()
endforeach()

if(ALL_LAB_SOURCES)
    add_executable(OOPLabs ${ALL_LAB_SOURCES} ${ALL_LAB_HEADERS})
    target_include_directories(OOPLabs PRIVATE
        ${ALL_HEADER_DIRECTORIES}
    )
endif()

find_package(Threads REQUIRED)

add_library(lab5_core STATIC
    Lab5/src/lab5_utils.cpp
    Lab5/src/lab5_data.cpp
    Lab5/src/lab5_config.cpp
    Lab5/src/lab5_metrics.cpp
    Lab5/src/lab5_model.cpp
    Lab5/src/lab5_preprocessing.cpp
    Lab5/src/lab5_search.cpp
    Lab5/src/lab5_evaluation.cpp
    Lab5/src/lab5_cli.cpp
    Lab1/src/matrix.cpp
    Lab2/src/model.cpp
    Lab3/src/slice.cpp
    Lab3/src/tree.cpp
    Lab4/src/forest.cpp
)
target_include_directories(lab5_core PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/Lab5/headers"
    "${CMAKE_CURRENT_SOURCE_DIR}/Lab1/headers"
    "${CMAKE_CURRENT_SOURCE_DIR}/Lab2/headers"
    "${CMAKE_CURRENT_SOURCE_DIR}/Lab3/headers"
    "${CMAKE_CURRENT_SOURCE_DIR}/Lab4/headers"
)
target_link_libraries(lab5_core PUBLIC Threads::Threads)

foreach(APP IN ITEMS prepare_data tune_model evaluate_model)
    add_executable(${APP} "Lab5/src/${APP}.cpp")
    target_link_libraries(${APP} PRIVATE lab5_core)
endforeach()

enable_testing()

add_executable(dataset_tests
    tests/dataset_tests.cpp
    Lab1/src/dataset.cpp
    Lab1/src/matrix.cpp
    Lab3/src/slice.cpp
)
target_include_directories(dataset_tests PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/Lab1/headers"
    "${CMAKE_CURRENT_SOURCE_DIR}/Lab2/headers"
    "${CMAKE_CURRENT_SOURCE_DIR}/Lab3/headers"
    "${CMAKE_CURRENT_SOURCE_DIR}/Lab4/headers"
)

add_test(
    NAME dataset_tests
    COMMAND dataset_tests "${CMAKE_CURRENT_SOURCE_DIR}/data/Autism-Adult-Data.csv"
)

add_executable(decision_stump_tests
    tests/decision_stump_tests.cpp
    Lab1/src/dataset.cpp
    Lab1/src/matrix.cpp
    Lab2/src/model.cpp
    Lab3/src/slice.cpp
)
target_include_directories(decision_stump_tests PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/Lab1/headers"
    "${CMAKE_CURRENT_SOURCE_DIR}/Lab2/headers"
    "${CMAKE_CURRENT_SOURCE_DIR}/Lab3/headers"
    "${CMAKE_CURRENT_SOURCE_DIR}/Lab4/headers"
)
target_compile_definitions(decision_stump_tests PRIVATE
    DATASET_PATH="${CMAKE_CURRENT_SOURCE_DIR}/data/Autism-Adult-Data.csv"
)

add_test(
    NAME decision_stump_tests
    COMMAND decision_stump_tests
)

add_executable(cart_tree_tests
    tests/cart_tree_tests.cpp
    Lab1/src/matrix.cpp
    Lab2/src/model.cpp
    Lab3/src/slice.cpp
    Lab3/src/tree.cpp
)
target_include_directories(cart_tree_tests PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/Lab1/headers"
    "${CMAKE_CURRENT_SOURCE_DIR}/Lab2/headers"
    "${CMAKE_CURRENT_SOURCE_DIR}/Lab3/headers"
    "${CMAKE_CURRENT_SOURCE_DIR}/Lab4/headers"
)

add_test(
    NAME cart_tree_tests
    COMMAND cart_tree_tests
)

add_executable(forest_tests
    tests/forest_tests.cpp
    Lab1/src/matrix.cpp
    Lab2/src/model.cpp
    Lab3/src/slice.cpp
    Lab3/src/tree.cpp
    Lab4/src/forest.cpp
)
target_include_directories(forest_tests PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/Lab1/headers"
    "${CMAKE_CURRENT_SOURCE_DIR}/Lab2/headers"
    "${CMAKE_CURRENT_SOURCE_DIR}/Lab3/headers"
    "${CMAKE_CURRENT_SOURCE_DIR}/Lab4/headers"
)

add_test(
    NAME forest_tests
    COMMAND forest_tests
)

add_executable(lab5_tests Lab5/tests/lab5_tests.cpp)
target_link_libraries(lab5_tests PRIVATE lab5_core)
add_test(NAME lab5_tests COMMAND lab5_tests)
