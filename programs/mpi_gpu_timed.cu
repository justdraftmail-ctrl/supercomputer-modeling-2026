#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <mpi.h>
#include <cuda_runtime.h>
#include <time.h>

#define PI 3.14159265358979323846
typedef size_t idx_t;

static double wall_now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static double t_comm = 0.0, t_comm_sendrecv = 0.0, t_comm_reduce = 0.0;
static double t_copy_h2d = 0.0, t_copy_d2h = 0.0;
static double t_error = 0.0;

int Nx = 64, Ny = 64, Nz = 64, K = 200;
double Lx = 1.0, Ly = 1.0, Lz = 1.0, T = 1.0;
double hx, hy, hz, tau;

static int rank, size;
static int px, py, pz, cx, cy, cz;
static int i0g, i1g, j0g, j1g, k0g, k1g;
static int lnx, lny, lnz, ex, ey, ez;

static double *u_prev, *u_cur, *u_next; // массивы для хоста
static MPI_Datatype plane_t[3];

static void *d_base = NULL;
static double *d_prev = NULL, *d_cur = NULL, *d_next = NULL; // массивы для видеокарты
static unsigned long long *d_error = NULL;

#define CUDA_CHECK(call) do { \
    cudaError_t err__ = (call); \
    if (err__ != cudaSuccess) { \
        fprintf(stderr, "Rank %d: CUDA error at %s:%d: %s\n", \
                rank, __FILE__, __LINE__, cudaGetErrorString(err__)); \
        MPI_Abort(MPI_COMM_WORLD, 2); \
    } \
} while (0)

// аналитическое решение
__device__ double exact_device(double x, double y, double z, double t,
                               double at, double lx, double ly, double lz)
{
    const double pi = 3.14159265358979323846;
    return sin(2.0 * pi / lx * x + 3.0 * pi) *
           sin(2.0 * pi / ly * y + 2.0 * pi) *
           sin(pi / lz * z) * cos(at * t + pi);
}

// инициализация prev включая гало
__global__ void init_prev_kernel(double *prev, int nx, int ny, int nz,
                                 int ex_, int ey_, int ez_,
                                 int i0, int j0, int k0,
                                 double hx_, double hy_, double hz_,
                                 double at, double lx, double ly, double lz)
{
    size_t q = (size_t)blockIdx.x * blockDim.x + threadIdx.x; // индекс потока
    if (q >= (size_t)ex_ * ey_ * ez_) return; // проверка выхода за границы

    // линейный индекс (q = li + lj * ex + lk * ex * ey) -> 3D (локальные)
    int lk = q / (ex_ * ey_);
    int rem = q % (ex_ * ey_);
    int lj = rem / ex_;
    int li = rem % ex_;

    // глобальные координаты (-1 тк гало)
    int gk = k0 + lk - 1;
    int gj = j0 + lj - 1;
    int gi = i0 + li - 1;

    if (gk <= 0 || gk >= nz - 1) {
        prev[q] = 0.0; // 1Р по z
    } else {
        int gix = gi; // П по x
        if (gix < 0) gix += nx;
        if (gix >= nx) gix -= nx;
        int gjy = gj; // П по y
        if (gjy < 0) gjy += ny;
        if (gjy >= ny) gjy -= ny;
        prev[q] = exact_device(gix * hx_, gjy * hy_, gk * hz_, 0.0, at, lx, ly, lz);
    }
}

// инициализация cur
__global__ void init_cur_kernel(const double *prev, double *cur,
                                int ex_, int ey_, int ez_,
                                int k0, int global_nz,
                                double hx_, double hy_, double hz_, double tau_)
{
    size_t q = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= (size_t)ex_ * ey_ * ez_) return;

    int lk = (int)(q / ((size_t)ex_ * ey_));
    int rem = (int)(q % ((size_t)ex_ * ey_));
    int lj = rem / ex_;
    int li = rem % ex_;

    // гало
    if (li == 0 || li == ex_ - 1 ||
        lj == 0 || lj == ey_ - 1 ||
        lk == 0 || lk == ez_ - 1) {
        cur[q] = 0.0;
        return;
    }

    int gk = k0 + lk - 1;
    if (gk <= 0 || gk >= global_nz - 1) {
        cur[q] = 0.0; // 1Р по z
        return;
    }

    double v = prev[q];
    double lap =
        (prev[q + 1] - 2.0 * v + prev[q - 1]) / (hx_ * hx_) +
        (prev[q + ex_] - 2.0 * v + prev[q - ex_]) / (hy_ * hy_) +
        (prev[q + (size_t)ex_ * ey_] - 2.0 * v +
         prev[q - (size_t)ex_ * ey_]) / (hz_ * hz_);

    cur[q] = v + 0.5 * tau_ * tau_ * lap;
}

// вызывается на каждом временном шаге
__global__ void wave_step_kernel(const double *prev, const double *cur,
                                 double *next, int nx, int ny, int nz,
                                 int ex_, int ey_, int global_k0,
                                 int global_nz, int px_, int py_,
                                 double hx_, double hy_,
                                 double hz_, double tau_)
{
    size_t q = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t count = (size_t)nx * ny * nz; // внутренняя сетка (без гало)
    if (q >= count) return;

    int li = (int)(q % nx);
    int lj = (int)((q / nx) % ny);
    int lk = (int)(q / ((size_t)nx * ny));
    int gk = global_k0 + lk;

    size_t c = (size_t)(li + 1) + (size_t)(lj + 1) * ex_ +
               (size_t)(lk + 1) * ex_ * ey_; // координата учитывая гало

    if (gk == 0 || gk == global_nz - 1) {
        next[c] = 0.0; // 1Р по z
        return;
    }

    double v = cur[c];

    double xm, xp, ym, yp;
    if (px_ == 1) {
        xm = (li == 0)      ? cur[c + nx - 1] : cur[c - 1];
        xp = (li == nx - 1) ? cur[c - nx + 1] : cur[c + 1];
    } else { // гало будет заполнен после mpi-обмена
        xm = cur[c - 1];
        xp = cur[c + 1];
    }
    if (py_ == 1) {
        ym = (lj == 0)      ? cur[c + (size_t)(ny - 1) * ex_] : cur[c - ex_];
        yp = (lj == ny - 1) ? cur[c - (size_t)(ny - 1) * ex_] : cur[c + ex_];
    } else {
        ym = cur[c - ex_];
        yp = cur[c + ex_];
    }
    double zm = cur[c - (size_t)ex_ * ey_];
    double zp = cur[c + (size_t)ex_ * ey_];

    double lap =
        (xp - 2.0 * v + xm) / (hx_ * hx_) +
        (yp - 2.0 * v + ym) / (hy_ * hy_) +
        (zp - 2.0 * v + zm) / (hz_ * hz_);

    next[c] = 2.0 * v - prev[c] + tau_ * tau_ * lap;
}

// вычисление максимальной ошибки
__global__ void error_kernel(const double *u, unsigned long long *max_bits,
                             int nx, int ny, int nz, int ex_, int ey_,
                             int i0, int j0, int k0, int global_nz,
                             double hx_, double hy_, double hz_,
                             double t, double at,
                             double lx, double ly, double lz)
{
    size_t q = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t count = (size_t)nx * ny * nz;
    if (q >= count) return;

    int li = (int)(q % nx);
    int lj = (int)((q / nx) % ny);
    int lk = (int)(q / ((size_t)nx * ny));
    int gi = i0 + li, gj = j0 + lj, gk = k0 + lk;

    if (gk == 0 || gk == global_nz - 1) return;

    size_t c = (size_t)(li + 1) + (size_t)(lj + 1) * ex_ +
               (size_t)(lk + 1) * ex_ * ey_;
    double ref = exact_device(gi * hx_, gj * hy_, gk * hz_, t,
                              at, lx, ly, lz);
    double e = fabs(u[c] - ref);

    atomicMax(max_bits, (unsigned long long)__double_as_longlong(e)); // защита от гонки
}

// координаты в изначальном кубе -> координаты в локальном блоке (с учетом гало)
static inline idx_t lidx(int i, int j, int k)
{
    return (idx_t)(i - i0g + 1) +
           (idx_t)(j - j0g + 1) * ex +
           (idx_t)(k - k0g + 1) * (idx_t)ex * ey;
}

// rank соседних процессов с учетом граничных условий (x, y - П, z - 1Р)
static void neighbors(int dir, int *left, int *right)
{
    if (dir == 0) {
        *left  = (cx == 0) ? rank + (px - 1) : rank - 1;
        *right = (cx == px - 1) ? rank - (px - 1) : rank + 1;
    } else if (dir == 1) {
        *left  = (cy == 0) ? rank + (py - 1) * px : rank - px;
        *right = (cy == py - 1) ? rank - (py - 1) * px : rank + px;
    } else {
        *left  = (cz == 0) ? MPI_PROC_NULL : rank - px * py;
        *right = (cz == pz - 1) ? MPI_PROC_NULL : rank + px * py;
    }
}

// обмен для одной оси dir
static void exchange_face(double *u, int dir)
{
    int left, right;
    neighbors(dir, &left, &right);

    int si = (dir == 0) ? i1g - 1 : i0g - 1;
    int sj = (dir == 1) ? j1g - 1 : j0g - 1;
    int sk = (dir == 2) ? k1g - 1 : k0g - 1;

    // Отправка правой (верхней) грани, прием левой (нижней) гало
    double tc = wall_now();
    MPI_Sendrecv(&u[lidx(si, sj, sk)], 1, plane_t[dir], right,
                 100 + dir,
                 &u[lidx(i0g - 1, j0g - 1, k0g - 1)], 1,
                 plane_t[dir], left, 100 + dir,
                 MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    t_comm_sendrecv += wall_now() - tc;

    si = (dir == 0) ? i0g : i0g - 1;
    sj = (dir == 1) ? j0g : j0g - 1;
    sk = (dir == 2) ? k0g : k0g - 1;

    int ri = (dir == 0) ? i1g : i0g - 1;
    int rj = (dir == 1) ? j1g : j0g - 1;
    int rk = (dir == 2) ? k1g : k0g - 1;

    // Отправка левой (нижней) грани, прием правой (верхней) гало
    tc = wall_now();
    MPI_Sendrecv(&u[lidx(si, sj, sk)], 1, plane_t[dir], left,
                 200 + dir, &u[lidx(ri, rj, rk)], 1,
                 plane_t[dir], right, 200 + dir,
                 MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    t_comm_sendrecv += wall_now() - tc;
}

// cpu <-> gpu (одна грань)
static void copy_face(int dir, int coord, int to_device)
{
    double *hptr; // cpu
    double *dptr; // gpu
    cudaMemcpyKind kind = to_device ? cudaMemcpyHostToDevice
                                    : cudaMemcpyDeviceToHost; // в каком направлении копировать
    void *dst;
    const void *src;

    double tc = wall_now();
    if (dir == 0) {
        for (int kk = 0; kk < ez; ++kk) {
            hptr = &u_cur[lidx(coord, j0g - 1, k0g - 1 + kk)];
            dptr = &d_cur[lidx(coord, j0g - 1, k0g - 1 + kk)];
            dst = to_device ? (void *)dptr : (void *)hptr;
            src = to_device ? (const void *)hptr : (const void *)dptr;
            CUDA_CHECK(cudaMemcpy2D(dst, (size_t)ex * sizeof(double),
                                    src, (size_t)ex * sizeof(double),
                                    sizeof(double), (size_t)ey, kind));
        }
    } else if (dir == 1) {
        hptr = &u_cur[lidx(i0g - 1, coord, k0g - 1)];
        dptr = &d_cur[lidx(i0g - 1, coord, k0g - 1)];
        dst = to_device ? (void *)dptr : (void *)hptr;
        src = to_device ? (const void *)hptr : (const void *)dptr;
        CUDA_CHECK(cudaMemcpy2D(dst, (size_t)ex * ey * sizeof(double),
                                src, (size_t)ex * ey * sizeof(double),
                                (size_t)ex * sizeof(double), (size_t)ez,
                                kind));
    } else {
        hptr = &u_cur[lidx(i0g - 1, j0g - 1, coord)];
        dptr = &d_cur[lidx(i0g - 1, j0g - 1, coord)];
        dst = to_device ? (void *)dptr : (void *)hptr;
        src = to_device ? (const void *)hptr : (const void *)dptr;
        CUDA_CHECK(cudaMemcpy(dst, src,
                             (size_t)ex * ey * sizeof(double), kind));
    }
    if (to_device) t_copy_h2d += wall_now() - tc;
    else           t_copy_d2h += wall_now() - tc;
}

// gpu -> cpu (внутренние) (то, что отправляем MPI)
static void copy_boundary_faces(void)
{
    if (px > 1) {
        copy_face(0, i0g, 0);
        copy_face(0, i1g - 1, 0);
    }
    if (py > 1) {
        copy_face(1, j0g, 0);
        copy_face(1, j1g - 1, 0);
    }
    if (pz > 1) {
        copy_face(2, k0g, 0);
        copy_face(2, k1g - 1, 0);
    }
}

// заполняет гало u_cur значениями от соседних MPI-рангов и копирует их в device
static void exchange_current_halos(void)
{
    if (size == 1) return;

    if (px > 1) {
        exchange_face(u_cur, 0);
        copy_face(0, i0g - 1, 1);
        copy_face(0, i1g, 1);
    }
    if (py > 1) {
        exchange_face(u_cur, 1);
        copy_face(1, j0g - 1, 1);
        copy_face(1, j1g, 1);
    }
    if (pz > 1) {
        exchange_face(u_cur, 2);
        copy_face(2, k0g - 1, 1);
        copy_face(2, k1g, 1);
    }
}

// шаг
static void step_local(void)
{
    exchange_current_halos();

    size_t count = (size_t)lnx * lny * lnz;
    int threads = 256;
    int blocks = (int)((count + threads - 1) / threads); // число блоков, чтоб покрыть все внутренние точки

    CUDA_CHECK(cudaMemset(d_next, 0, (size_t)ex * ey * ez * sizeof(double))); // иниц. 0

    wave_step_kernel<<<blocks, threads>>>(
        d_prev, d_cur, d_next, lnx, lny, lnz, ex, ey,
        k0g, Nz, px, py, hx, hy, hz, tau);
    CUDA_CHECK(cudaGetLastError());

    double *td = d_prev;
    d_prev = d_cur;
    d_cur = d_next;
    d_next = td;

    double *th = u_prev;
    u_prev = u_cur;
    u_cur = u_next;
    u_next = th;

    copy_boundary_faces();
}

// вычисление погрешности
static double compute_error_local(double at, double t)
{
    size_t count = (size_t)lnx * lny * lnz;
    int threads = 256;
    int blocks = (int)((count + threads - 1) / threads);

    CUDA_CHECK(cudaMemset(d_error, 0, sizeof(unsigned long long)));
    error_kernel<<<blocks, threads>>>(
        d_cur, d_error, lnx, lny, lnz, ex, ey,
        i0g, j0g, k0g, Nz, hx, hy, hz, t, at, Lx, Ly, Lz);
    CUDA_CHECK(cudaGetLastError());

    unsigned long long bits = 0;
    CUDA_CHECK(cudaMemcpy(&bits, d_error, sizeof(bits),
                          cudaMemcpyDeviceToHost));
    double e_local;
    memcpy(&e_local, &bits, sizeof(e_local));
    return e_local;
}

int main(int argc, char **argv)
{
    double t_program_start = wall_now();
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (argc >= 2) Nx = Ny = Nz = atoi(argv[1]);
    if (argc >= 3) Lx = Ly = Lz = atof(argv[2]);
    if (argc >= 4) T = atof(argv[3]);
    if (argc >= 5) K = atoi(argv[4]);

    if (Nx < 3 || K < 2 || Lx <= 0.0 || T <= 0.0) {
        if (rank == 0) fprintf(stderr, "Usage: %s N L T K\n", argv[0]);
        MPI_Finalize();
        return 1;
    }

    hx = Lx / Nx;
    hy = Ly / Ny;
    hz = Lz / (Nz - 1);
    tau = T / K;

    double at = PI * sqrt(4.0 / (Lx * Lx) +
                          4.0 / (Ly * Ly) + 1.0 / (Lz * Lz));
    double cfl = 1.0 / sqrt(1.0 / (hx * hx) +
                            1.0 / (hy * hy) +
                            1.0 / (hz * hz)); // условие Куранта–Фридрихса–Леви
    if (tau > cfl) {
        if (rank == 0)
            fprintf(stderr, "Unstable: tau=%.4e > %.4e; take K >= %d\n",
                    tau, cfl, (int)ceil(T / cfl));
        MPI_Finalize();
        return 1;
    }

    int dims[3] = {0, 0, 0};
    MPI_Dims_create(size, 3, dims);
    px = dims[0]; py = dims[1]; pz = dims[2];
    cx = rank % px;
    cy = (rank / px) % py;
    cz = rank / (px * py);

    i0g = (Nx * cx) / px;       i1g = (Nx * (cx + 1)) / px;
    j0g = (Ny * cy) / py;       j1g = (Ny * (cy + 1)) / py;
    k0g = (Nz * cz) / pz;       k1g = (Nz * (cz + 1)) / pz;

    lnx = i1g - i0g; lny = j1g - j0g; lnz = k1g - k0g;
    ex = lnx + 2; ey = lny + 2; ez = lnz + 2;

    if (lnx <= 0 || lny <= 0 || lnz <= 0) {
        if (rank == 0) fprintf(stderr, "Process grid is larger than problem grid.\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    idx_t total = (idx_t)ex * ey * ez;
    size_t bytes = total * sizeof(double);

    // коммуникатор с рангами на одном хосте
    MPI_Comm local_comm;
    int local_rank = 0;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank,
                        MPI_INFO_NULL, &local_comm);
    MPI_Comm_rank(local_comm, &local_rank);

    // выбор гпу
    int num_devices = 0;
    CUDA_CHECK(cudaGetDeviceCount(&num_devices)); // число гпу
    if (num_devices <= 0) {
        fprintf(stderr, "Rank %d: no CUDA devices visible\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 2);
    }
    CUDA_CHECK(cudaSetDevice(local_rank % num_devices)); // гпу для этого ранга
    MPI_Comm_free(&local_comm);

    CUDA_CHECK(cudaFree(0)); // инициализация

    // выделение памяти cpu
    CUDA_CHECK(cudaHostAlloc((void **)&u_prev, bytes, cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc((void **)&u_cur,  bytes, cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc((void **)&u_next, bytes, cudaHostAllocDefault));
    memset(u_prev, 0, bytes); // обнуление
    memset(u_cur,  0, bytes);
    memset(u_next, 0, bytes);

    size_t alloc_bytes = 3 * bytes + 256;
    CUDA_CHECK(cudaMalloc(&d_base, alloc_bytes)); // выделение памяти gpu одним блоком
    d_prev  = (double *)d_base;
    d_cur   = (double *)((char *)d_base + bytes);
    d_next  = (double *)((char *)d_base + 2 * bytes);
    d_error = (unsigned long long *)((char *)d_base + 3 * bytes);

    MPI_Type_vector(ey * ez, 1, ex, MPI_DOUBLE, &plane_t[0]);
    MPI_Type_vector(ez, ex, ex * ey, MPI_DOUBLE, &plane_t[1]);
    MPI_Type_contiguous(ex * ey, MPI_DOUBLE, &plane_t[2]);
    for (int d = 0; d < 3; ++d) MPI_Type_commit(&plane_t[d]);

    double t_init_start = wall_now();

    size_t count_prev = (size_t)ex * ey * ez;
    int threads = 256;
    int blocks_prev = (int)((count_prev + threads - 1) / threads);
    init_prev_kernel<<<blocks_prev, threads>>>(
        d_prev, Nx, Ny, Nz, ex, ey, ez,
        i0g, j0g, k0g, hx, hy, hz, at, Lx, Ly, Lz);

    size_t count_cur = (size_t)ex * ey * ez;
    int blocks_cur = (int)((count_cur + threads - 1) / threads);
    init_cur_kernel<<<blocks_cur, threads>>>(
        d_prev, d_cur, ex, ey, ez,
        k0g, Nz, hx, hy, hz, tau);

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize()); // ждем завершения gpu

    if (size > 1) {
        copy_boundary_faces();
    }
    double t_init_local = wall_now() - t_init_start;

    double t_loop_start = wall_now();
    for (int n = 1; n < K; ++n) {
        step_local();
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    double t_loop_local = wall_now() - t_loop_start;

    double te = wall_now();
    double e_local = compute_error_local(at, T); // нет синхронизации, т.к. она в compute_error_local
    t_error = wall_now() - te;

    double tc = wall_now();
    double err_final = 0.0;
    MPI_Reduce(&e_local, &err_final, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    t_comm_reduce += wall_now() - tc;

    t_comm = t_comm_sendrecv + t_comm_reduce;

    double t_finalize_start = wall_now();
    for (int d = 0; d < 3; ++d) MPI_Type_free(&plane_t[d]);
    CUDA_CHECK(cudaFree(d_base));
    CUDA_CHECK(cudaFreeHost(u_prev));
    CUDA_CHECK(cudaFreeHost(u_cur));
    CUDA_CHECK(cudaFreeHost(u_next));
    double t_finalize_local = wall_now() - t_finalize_start;

    double t_send[9] = {
        t_init_local, t_loop_local, t_error,
        t_comm, t_comm_sendrecv, t_comm_reduce,
        t_copy_h2d, t_copy_d2h,
        t_finalize_local
    };
    double t_recv[9] = {0};
    MPI_Reduce(t_send, t_recv, 9, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    MPI_Finalize();

    double t_total = wall_now() - t_program_start;

    if (rank == 0) {
        double hmin = fmin(fmin(hx, hy), hz);
        printf("P=%d dims=(%d,%d,%d) GPU-rank-local=%d "
               "N=%d L=%.4f T=%.4f K=%d tau=%.4e h=%.4e max_err=%.6e\n",
               size, px, py, pz, local_rank, Nx, Lx, T, K, tau,
               hmin, err_final);
        printf("t_total=%.6f t_init=%.6f t_loop=%.6f t_error=%.6f t_comm=%.6f t_comm_sendrecv=%.6f t_comm_reduce=%.6f t_copy_h2d=%.6f t_copy_d2h=%.6f t_finalize=%.6f\n",
               t_total, t_recv[0], t_recv[1], t_recv[2],
               t_recv[3], t_recv[4], t_recv[5],
               t_recv[6], t_recv[7], t_recv[8]);
    }
    return 0;
}