cmake_minimum_required(VERSION 3.20)
project(audio_decider CXX C)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# ONNX Runtime: brew (/opt/homebrew) or the release tarball, passed with
# -DCMAKE_PREFIX_PATH=<dir>. Brew puts headers under include/onnxruntime, the tarball under include.
find_path(ORT_INCLUDE onnxruntime_cxx_api.h PATH_SUFFIXES onnxruntime REQUIRED)
find_library(ORT_LIB onnxruntime REQUIRED)
get_filename_component(ORT_LIB_DIR ${ORT_LIB} DIRECTORY)

# The model and the spectrogram, shared with live/.
add_library(audio_decider_core STATIC src/model.cpp src/spectrogram.cpp)
target_include_directories(audio_decider_core PUBLIC src ${ORT_INCLUDE})
target_link_libraries(audio_decider_core PUBLIC ${ORT_LIB})

add_executable(audio_decider src/main.cpp src/miniaudio.c)
target_include_directories(audio_decider PRIVATE third_party)
target_link_libraries(audio_decider PRIVATE audio_decider_core)
set_target_properties(audio_decider PROPERTIES BUILD_RPATH ${ORT_LIB_DIR})
