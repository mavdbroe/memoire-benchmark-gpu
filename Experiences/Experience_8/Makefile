# --- Makefile pour le Benchmark du Mémoire ---

# Compilateurs
NVCC = nvcc
CXX = g++

# Nom de l'exécutable à créer
TARGET = benchmark

# Fichiers sources
CU_SOURCES = kernel.cu
CXX_SOURCES = main.cpp

# Conversion des sources en fichiers objets (.o)
CU_OBJS = $(CU_SOURCES:.cu=.o)
CXX_OBJS = $(CXX_SOURCES:.cpp=.o)
OBJS = $(CU_OBJS) $(CXX_OBJS)

# Options de compilation
# -O3 : Optimisation maximale
# -Wall : Affiche tous les avertissements
CXXFLAGS = -O3 -Wall -fopenmp -I/usr/local/cuda/include
# -arch=sm_75 : Spécifie l'architecture de votre GPU (Turing pour une RTX 2060)
# --std=c++17 : Utilise le standard C++17
NVCCFLAGS = -O3 -arch=sm_75 --std=c++17

# Règle par défaut (ce qui est fait quand on tape "make")
all: $(TARGET)

# Règle pour l'édition des liens (création de l'exécutable final)
$(TARGET): $(OBJS)
	$(NVCC) $(OBJS) -o $(TARGET) -Xcompiler "-fopenmp" -lcudart

# Règle pour compiler les fichiers CUDA (.cu -> .o)
%.o: %.cu
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

# Règle pour compiler les fichiers C++ (.cpp -> .o)
%.o: %.cpp
	$(CXX) $(CXXFLAGS) -c $< -o $@

# Règle pour nettoyer le projet (supprimer les fichiers générés)
clean:
	rm -f $(TARGET) $(OBJS)