# Makefile pour SYCL
SYCL_CXX = icpx
SYCL_FLAGS = -fsycl -O3

TARGET = benchmark_sycl

all: $(TARGET)

$(TARGET): main_sycl.cpp
	$(SYCL_CXX) $(SYCL_FLAGS) main_sycl.cpp -o $(TARGET)

clean:
	rm -f $(TARGET)