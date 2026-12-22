cmake_minimum_required(VERSION 3.20)
project(audio_decider_live CXX C)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# The model and spectrogram from cpp/ (needs ONNX Runtime; see cpp/CMakeLists.txt).
add_subdirectory(../cpp cpp_build EXCLUDE_FROM_ALL)

find_package(Threads REQUIRED)
add_executable(live main.cpp)
target_link_libraries(live PRIVATE audio_decider_core Threads::Threads ${CMAKE_DL_LIBS})
target_compile_definitions(live PRIVATE
  AUDIO_DECIDER_MODELS="${CMAKE_CURRENT_SOURCE_DIR}/../cpp/models"
  AUDIO_DECIDER_DICT="${CMAKE_CURRENT_SOURCE_DIR}/../../audio-decider-data/raw/cmudict/cmudict.dict")
get_filename_component(ORT_LIB_DIR ${ORT_LIB} DIRECTORY)  # ORT_LIB is cached by cpp/
set_target_properties(live PROPERTIES BUILD_RPATH ${ORT_LIB_DIR})
if(APPLE)
  # miniaudio uses Core Audio; linking the frameworks avoids runtime loading.
  target_compile_definitions(live PRIVATE MA_NO_RUNTIME_LINKING)
  target_link_libraries(live PRIVATE "-framework CoreFoundation" "-framework CoreAudio" "-framework AudioToolbox")
endif()
