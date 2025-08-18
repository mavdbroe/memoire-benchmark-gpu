# Makefile Robuste pour AdaptiveCpp (hipSYCL)

# On spécifie le chemin complet vers le compilateur que nous avons compilé
# pour être sûr d'utiliser la bonne version.
SYCL_CXX = /opt/adaptive-cpp/bin/syclcc

# On met les options de configuration directement ici
SYCL_FLAGS = -O3 --hipsycl-targets=cuda:sm_75

TARGET = benchmark_sycl

all: $(TARGET)

$(TARGET): main_sycl.cpp
	$(SYCL_CXX) $(SYCL_FLAGS) main_sycl.cpp -o $(TARGET)

clean:
	rm -f $(TARGET)