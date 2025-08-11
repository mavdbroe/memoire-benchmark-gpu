# --- Makefile Avancé Corrigé ---

# Compilateurs et options générales
NVCC = nvcc
CXX = g++
CXXFLAGS = -O3 -Wall -fopenmp -I/usr/local/cuda/include
NVCCFLAGS = -O3 -arch=sm_75 --std=c++17
LDFLAGS = -Xcompiler "-fopenmp" -lcudart

# --- Cibles pour la version FLOAT ---
TARGET_FLOAT = benchmark_float
CU_SOURCES_FLOAT = kernel_float.cu
CXX_SOURCES_FLOAT = main_float.cpp
CU_OBJS_FLOAT = $(CU_SOURCES_FLOAT:.cu=.o)
CXX_OBJS_FLOAT = $(CXX_SOURCES_FLOAT:.cpp=.o)
OBJS_FLOAT = $(CU_OBJS_FLOAT) $(CXX_OBJS_FLOAT)

# --- Cibles pour la version DOUBLE ---
TARGET_DOUBLE = benchmark_double
CU_SOURCES_DOUBLE = kernel_double.cu
CXX_SOURCES_DOUBLE = main_double.cpp
CU_OBJS_DOUBLE = $(CU_SOURCES_DOUBLE:.cu=.o)
CXX_OBJS_DOUBLE = $(CXX_SOURCES_DOUBLE:.cpp=.o)   # <--- CORRIGÉ ICI
OBJS_DOUBLE = $(CU_OBJS_DOUBLE) $(CXX_OBJS_DOUBLE)

# Règle principale : "make all" compile tout
all: $(TARGET_FLOAT) $(TARGET_DOUBLE)

# Règle de liaison pour la version FLOAT
$(TARGET_FLOAT): $(OBJS_FLOAT)
	$(NVCC) $(OBJS_FLOAT) -o $(TARGET_FLOAT) $(LDFLAGS)

# Règle de liaison pour la version DOUBLE
$(TARGET_DOUBLE): $(OBJS_DOUBLE)
	$(NVCC) $(OBJS_DOUBLE) -o $(TARGET_DOUBLE) $(LDFLAGS)

# Règles de compilation génériques
%.o: %.cu
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

%.o: %.cpp
	$(CXX) $(CXXFLAGS) -c $< -o $@

# Règle pour nettoyer le projet
clean:
	rm -f $(TARGET_FLOAT) $(TARGET_DOUBLE) *.o