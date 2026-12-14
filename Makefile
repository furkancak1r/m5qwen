# m5qwen: Apple M5 için Qwen4-35B-A3B'ye özel çıkarım motoru.
# Yalnız resmi Apple araç zinciri: clang, Metal.

CXX := clang++
CXXFLAGS := -std=c++20 -O2 -Wall -Wextra -Isrc -MMD -MP
LDFLAGS := -framework Foundation -framework Metal -framework QuartzCore
OBJ := build
SRC_CPP := src/gguf.cpp src/main.cpp src/model.cpp src/ops.cpp src/quant.cpp src/qwen4.cpp
SRC_MM := src/monitor.mm src/metal_ops.mm src/tokenizer.mm src/gpu.mm src/gpu_ops.mm src/gpu_graph.mm
OBJS := $(patsubst src/%.cpp,$(OBJ)/%.o,$(SRC_CPP)) $(patsubst src/%.mm,$(OBJ)/%.o,$(SRC_MM))

all: $(OBJ)/m5qwen

$(OBJ)/m5qwen: $(OBJS)
	$(CXX) $(OBJS) -o $@ $(LDFLAGS)

$(OBJ)/%.o: src/%.cpp | $(OBJ)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(OBJ)/%.o: src/%.mm | $(OBJ)
	$(CXX) $(CXXFLAGS) -fobjc-arc -c $< -o $@

$(OBJ):
	mkdir -p $(OBJ)

# Birim testleri.
TEST_BIN := $(OBJ)/test_quant
$(TEST_BIN): tests/test_quant.cpp src/quant.cpp src/quant.hpp | $(OBJ)
	$(CXX) $(CXXFLAGS) tests/test_quant.cpp src/quant.cpp -o $@

test: $(TEST_BIN)
	./$(TEST_BIN)

# Metal çekirdek testi (metallib önce derlenir).
TEST_METAL := $(OBJ)/test_metal
$(TEST_METAL): tests/test_metal.cpp src/quant.cpp src/metal_ops.mm src/quant.hpp src/metal_ops.hpp | $(OBJ)
	$(CXX) $(CXXFLAGS) tests/test_metal.cpp src/quant.cpp src/metal_ops.mm -o $@ $(LDFLAGS)

# Python gguf referansına karşı tüm formatların doğrulanması.
TEST_REF := $(OBJ)/test_quants_ref
$(TEST_REF): tests/test_quants_ref.cpp src/quant.cpp src/quant.hpp | $(OBJ)
	$(CXX) $(CXXFLAGS) tests/test_quants_ref.cpp src/quant.cpp -o $@

test-ref: $(TEST_REF)
	./$(TEST_REF) $(OBJ)/ref_quants.bin

test-metal: $(METAL_LIB) $(TEST_METAL)
	./$(TEST_METAL) $(METAL_LIB)

# M5 Neural Accelerator (TensorOps) testi.
TEST_TENSOR := $(OBJ)/test_tensor
$(TEST_TENSOR): tests/test_tensor.cpp src/tensor_ops.mm src/tensor_ops.hpp | $(OBJ)
	$(CXX) $(CXXFLAGS) tests/test_tensor.cpp src/tensor_ops.mm -o $@ $(LDFLAGS)

test-tensor: $(METAL_LIB) $(TEST_TENSOR)
	./$(TEST_TENSOR) $(METAL_LIB)

# Metal çekirdekleri (kernels/*.metal -> build/*.metallib).
METAL_SRC := $(wildcard kernels/*.metal)
METAL_LIB := $(OBJ)/m5qwen.metallib

metal: $(METAL_LIB)

METAL_AIRS := $(patsubst kernels/%.metal,$(OBJ)/%.air,$(METAL_SRC))
$(METAL_LIB): $(METAL_AIRS)
	xcrun -sdk macosx metallib $(METAL_AIRS) -o $@

# ggml_blocks.h çekirdek kaynaklarına #include edilir; başlık değişince .air
# yeniden derlenmeli (yoksa A/B ölçümleri bayat metallib ile yapılır).
$(OBJ)/%.air: kernels/%.metal kernels/ggml_blocks.h | $(OBJ)
	xcrun -sdk macosx metal -std=metal4.0 -O3 -c $< -o $@

clean:
	rm -rf $(OBJ)

# Derleyicinin ürettiği başlık bağımlılıkları (-MMD): başlık değişince
# ilgili nesneler yeniden derlenir.
-include $(OBJS:.o=.d)

.PHONY: all metal clean
