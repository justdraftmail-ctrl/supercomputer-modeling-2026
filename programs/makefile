ARCH = sm_60
HOST_COMP = mpicc

NVCC = nvcc
NVCCFLAGS = -arch=$(ARCH) -ccbin=$(HOST_COMP) -O2

TARGET = mpi_gpu_timed
SOURCE = mpi_gpu_timed.cu

all:
	$(NVCC) $(NVCCFLAGS) $(SOURCE) -o $(TARGET)

clean:
	rm -f $(TARGET)