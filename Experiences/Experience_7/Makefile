# --- Makefile pour l'Expérience d'Optimisation ---

# Compilateurs et options générales
NVCC = nvcc
CXX = g++
CXXFLAGS = -O3 -Wall -fopenmp -I/usr/local/cuda/include
NVCCFLAGS = -O3 -arch=sm_75 --std=c++17
LDFLAGS = -Xcompiler "-fopenmp" -lcudart

# Nom de l'exécutable à créer
TARGET = benchmark_optimization

# Fichiers sources
CU_SOURCES = kernel.cu
CXX_SOURCES = main.cpp

# Fichiers objets
OBJS = $(CU_SOURCES:.cu=.o) $(CXX_SOURCES:.cpp=.o)

# Règle principale
all: $(TARGET)

# Règle de liaison (création de l'exécutable final)
$(TARGET): $(OBJS)
	$(NVCC) $(OBJS) -o $(TARGET) $(LDFLAGS)

# Règles de compilation génériques
%.o: %.cu
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

%.o: %.cpp
	$(CXX) $(CXXFLAGS) -c $< -o $@

# Règle pour nettoyer le projet
clean:
	rm -f $(TARGET) *.o