CXX ?= g++
CXXFLAGS ?= -std=c++17 -O3 -Wall -Wextra -Wno-unused-parameter -pthread
INCLUDES := -Isrc -Ithird_party
LDFLAGS := -pthread

ifdef ORT_ROOT
  CXXFLAGS += -DSALMON_ENABLE_ORT
  INCLUDES += -I$(ORT_ROOT)/include
  LDFLAGS += -L$(ORT_ROOT)/lib -lonnxruntime -Wl,-rpath,$(ORT_ROOT)/lib
endif

ifdef TRT_ROOT
  CUDA_ROOT ?= /usr/local/cuda
  CXXFLAGS += -DSALMON_ENABLE_TRT
  INCLUDES += -I$(TRT_ROOT)/include -I$(CUDA_ROOT)/include
  LDFLAGS += -L$(TRT_ROOT)/lib -L$(CUDA_ROOT)/lib64 -lnvinfer -lcudart -Wl,-rpath,$(TRT_ROOT)/lib
endif

all: salmon-uci test_cpp_parity

salmon-uci: src/main.cpp src/encoding.hpp src/backend.hpp src/puct.hpp third_party/chess.hpp
	$(CXX) $(CXXFLAGS) $(INCLUDES) src/main.cpp -o salmon-uci $(LDFLAGS)

test_cpp_parity: tests/test_cpp_parity.cpp src/encoding.hpp src/backend.hpp src/puct.hpp third_party/chess.hpp
	$(CXX) $(CXXFLAGS) $(INCLUDES) tests/test_cpp_parity.cpp -o test_cpp_parity $(LDFLAGS)

clean:
	rm -f salmon-uci test_cpp_parity

.PHONY: all clean
