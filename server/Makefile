# Boost (Beast, Asio, JSON) is header-only here. Default: brew's boost.
BOOST_INCLUDE ?= /opt/homebrew/include
# ONNX Runtime: brew's (default) or the release tarball (ORT_DIR=../cpp/third_party/onnxruntime-osx-arm64-1.32.0).
ORT_DIR ?= /opt/homebrew
CXXFLAGS ?= -std=c++20 -O2 -Wall -Wextra
CXXFLAGS += -isystem $(BOOST_INCLUDE)
# The model and spectrogram from cpp/src, built in. Default models: the Conformer (step3c); --models picks another.
CORE = ../cpp/src/model.cpp ../cpp/src/spectrogram.cpp
CORE_FLAGS = -I../cpp/src -isystem $(ORT_DIR)/include -isystem $(ORT_DIR)/include/onnxruntime \
  -DAUDIO_DECIDER_MODELS='"$(abspath ../../audio-decider-data/step3c/models)"' \
  -DAUDIO_DECIDER_DICT='"$(abspath ../../audio-decider-data/raw/cmudict/cmudict.dict)"' \
  -DAUDIO_DECIDER_WEB='"$(abspath ../web)"'
ORT_LIBS = -L$(ORT_DIR)/lib -lonnxruntime -Wl,-rpath,$(ORT_DIR)/lib

all: build/server build/load_client

build/server: server.cpp scorer.h onnx_scorer.h json_impl.cpp $(CORE) ../cpp/src/model.h ../cpp/src/spectrogram.h | build
	$(CXX) $(CXXFLAGS) $(CORE_FLAGS) -o $@ server.cpp json_impl.cpp $(CORE) $(ORT_LIBS)

build/load_client: load_client.cpp json_impl.cpp | build
	$(CXX) $(CXXFLAGS) -o $@ load_client.cpp json_impl.cpp

build:
	mkdir -p build

clean:
	rm -rf build

.PHONY: all clean
