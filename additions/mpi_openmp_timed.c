#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <mpi.h>
#include <time.h>
#include <omp.h>

#define PI 3.14159265358979323846
typedef size_t idx_t;

static double wall_now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static double t_comm = 0.0, t_comm_sendrecv = 0.0, t_comm_reduce = 0.0;

int Nx = 64, Ny = 64, Nz = 64, K = 200, num_threads_arg = 1;
double Lx = 1.0, Ly = 1.0, Lz = 1.0, T = 1.0;
double hx, hy, hz, tau;

static int rank, size;
static int px, py, pz;
static int cx, cy, cz;
static int i0g, i1g, j0g, j1g, k0g, k1g;
static int lnx, lny, lnz;
static int ex, ey, ez;

static double *u_prev, *u_cur, *u_next;
static MPI_Datatype plane_t[3];

static inline idx_t lidx(int i, int j, int k) {
    return (idx_t)(i - i0g + 1)
         + (idx_t)(j - j0g + 1) * ex
         + (idx_t)(k - k0g + 1) * (idx_t)ex * ey;
}

static double u_exact(double x, double y, double z, double t, double at) {
    return sin(2.0 * PI / Lx * x + 3.0 * PI) *
           sin(2.0 * PI / Ly * y + 2.0 * PI) *
           sin(PI / Lz * z) *
           cos(at * t + PI);
}

static inline double laplacian(const double *u, int i, int j, int k) {
    idx_t c  = lidx(i, j, k);
    double v = u[c];
    return (u[lidx(i+1, j, k)] - 2.0 * v + u[lidx(i-1, j, k)]) / (hx * hx)
         + (u[lidx(i, j+1, k)] - 2.0 * v + u[lidx(i, j-1, k)]) / (hy * hy)
         + (u[lidx(i, j, k+1)] - 2.0 * v + u[lidx(i, j, k-1)]) / (hz * hz);
}

static void neighbors(int dir, int *left, int *right) {
    if (dir == 0) {
        *left  = (cx == 0)      ? rank + (px - 1) : rank - 1;
        *right = (cx == px - 1) ? rank - (px - 1) : rank + 1;
    } else if (dir == 1) {
        *left  = (cy == 0)      ? rank + (py - 1) * px : rank - px;
        *right = (cy == py - 1) ? rank - (py - 1) * px : rank + px;
    } else {
        *left  = (cz == 0)      ? MPI_PROC_NULL : rank - px * py;
        *right = (cz == pz - 1) ? MPI_PROC_NULL : rank + px * py;
    }
}

static void exchange_face(double *u, int dir) {
    int left, right;
    neighbors(dir, &left, &right);
    {
        int si = (dir == 0) ? i1g - 1 : i0g - 1;
        int sj = (dir == 1) ? j1g - 1 : j0g - 1;
        int sk = (dir == 2) ? k1g - 1 : k0g - 1;

        int ri = i0g - 1; int rj = j0g - 1; int rk = k0g - 1;

        double tc = wall_now();
        MPI_Sendrecv(&u[lidx(si, sj, sk)], 1, plane_t[dir], right, 100 + dir,
                     &u[lidx(ri, rj, rk)], 1, plane_t[dir], left,  100 + dir,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        t_comm_sendrecv += wall_now() - tc;
    }
    {
        int si = (dir == 0) ? i0g : i0g - 1;
        int sj = (dir == 1) ? j0g : j0g - 1;
        int sk = (dir == 2) ? k0g : k0g - 1;

        int ri = (dir == 0) ? i1g : i0g - 1;
        int rj = (dir == 1) ? j1g : j0g - 1;
        int rk = (dir == 2) ? k1g : k0g - 1;

        double tc = wall_now();
        MPI_Sendrecv(&u[lidx(si, sj, sk)], 1, plane_t[dir], left,  200 + dir,
                     &u[lidx(ri, rj, rk)], 1, plane_t[dir], right, 200 + dir,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        t_comm_sendrecv += wall_now() - tc;
    }
}

static void init(double at) {
    #pragma omp for collapse(3) schedule(static)
    for (int k = k0g - 1; k <= k1g; ++k) {
        for (int j = j0g - 1; j <= j1g; ++j) {
            for (int i = i0g - 1; i <= i1g; ++i) {
                int gi = i; if (gi < 0) gi += Nx; if (gi >= Nx) gi -= Nx;
                int gj = j; if (gj < 0) gj += Ny; if (gj >= Ny) gj -= Ny;
                if (k <= 0 || k >= Nz - 1) {
                    u_prev[lidx(i, j, k)] = 0.0;
                } else {
                    u_prev[lidx(i, j, k)] = u_exact(gi * hx, gj * hy, k * hz, 0.0, at);
                }
            }
        }
    }

    #pragma omp for collapse(3) schedule(static)
    for (int k = k0g; k < k1g; ++k) {
        for (int j = j0g; j < j1g; ++j) {
            for (int i = i0g; i < i1g; ++i) {
                if (k == 0 || k == Nz - 1) continue;
                u_cur[lidx(i, j, k)] = u_prev[lidx(i, j, k)]
                                     + 0.5 * tau * tau * laplacian(u_prev, i, j, k);
            }
        }
    }
}

static void step_local(void) {
    #pragma omp master
    {
        exchange_face(u_cur, 0);
        exchange_face(u_cur, 1);
        exchange_face(u_cur, 2);
    }
    #pragma omp barrier

    #pragma omp for collapse(3) schedule(static)
    for (int k = k0g; k < k1g; ++k) {
        for (int j = j0g; j < j1g; ++j) {
            for (int i = i0g; i < i1g; ++i) {
                if (k == 0 || k == Nz - 1) {
                    u_next[lidx(i, j, k)] = 0.0;
                    continue;
                }
                idx_t c = lidx(i, j, k);
                u_next[c] = 2.0 * u_cur[c] - u_prev[c]
                          + tau * tau * laplacian(u_cur, i, j, k);
            }
        }
    }
    #pragma omp single
    {
        double *tmp = u_prev; u_prev = u_cur; u_cur = u_next; u_next = tmp;
    }
}

int main(int argc, char **argv) {
    double t_program_start = wall_now();
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (argc >= 2) Nx = Ny = Nz = atoi(argv[1]);
    if (argc >= 3) Lx = Ly = Lz = atof(argv[2]);
    if (argc >= 4) T = atof(argv[3]);
    if (argc >= 5) K = atoi(argv[4]);
    if (argc >= 6) {
        int t = atoi(argv[5]);
        num_threads_arg = (t > 1) ? t : 1;
    }
    if (argc > 6 && rank == 0) fprintf(stderr, "Warning: extra arguments ignored\n");

    if (Nx < 3 || K < 2 || Lx <= 0 || T <= 0) {
        if (rank == 0) fprintf(stderr, "Usage: %s N L T K [threads]\n", argv[0]);
        MPI_Finalize(); return 1;
    }

    hx = Lx / Nx; hy = Ly / Ny; hz = Lz / (Nz - 1); tau = T / K;
    double at = PI * sqrt(4.0 / (Lx * Lx) + 4.0 / (Ly * Ly) + 1.0 / (Lz * Lz));

    double cfl = 1.0 / sqrt(1.0 / (hx * hx) + 1.0 / (hy * hy) + 1.0 / (hz * hz));
    if (tau > cfl) {
        if (rank == 0) fprintf(stderr, "Unstable: tau=%.4e > %.4e; take K >= %d\n",
                               tau, cfl, (int)ceil(T / cfl));
        MPI_Finalize(); return 1;
    }

    int dims[3] = {0, 0, 0};
    MPI_Dims_create(size, 3, dims);
    px = dims[0]; py = dims[1]; pz = dims[2];
    cx = rank % px; cy = (rank / px) % py; cz = rank / (px * py);

    i0g = (Nx * cx) / px;  i1g = (Nx * (cx + 1)) / px;
    j0g = (Ny * cy) / py;  j1g = (Ny * (cy + 1)) / py;
    k0g = (Nz * cz) / pz;  k1g = (Nz * (cz + 1)) / pz;

    lnx = i1g - i0g; lny = j1g - j0g; lnz = k1g - k0g;
    ex = lnx + 2; ey = lny + 2; ez = lnz + 2;

    idx_t total = (idx_t)ex * ey * ez;
    u_prev = calloc(total, sizeof(double));
    u_cur  = calloc(total, sizeof(double));
    u_next = calloc(total, sizeof(double));

    if (!u_prev || !u_cur || !u_next) {
        if (rank == 0) perror("calloc");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    MPI_Type_vector(ey * ez, 1, ex, MPI_DOUBLE, &plane_t[0]);
    MPI_Type_vector(ez, ex, ex * ey, MPI_DOUBLE, &plane_t[1]);
    MPI_Type_contiguous(ex * ey, MPI_DOUBLE, &plane_t[2]);
    for (int d = 0; d < 3; ++d) MPI_Type_commit(&plane_t[d]);

    omp_set_num_threads(num_threads_arg);

    double t_init = 0.0, t_loop = 0.0, t_error = 0.0;
    double e_local = 0.0;
    double err_global = 0.0;
    int num_threads = 0;

    #pragma omp parallel reduction(max:t_init, t_loop, t_error, e_local)
    {
        #pragma omp single
        num_threads = omp_get_num_threads();

        double t_init_start = wall_now();
        init(at);
        t_init = wall_now() - t_init_start;

        double t_loop_start = wall_now();
        for (int n = 1; n < K; ++n) {
            step_local();
        }
        t_loop = wall_now() - t_loop_start;

        double ts = wall_now();
        #pragma omp for collapse(3) schedule(static)
        for (int k = k0g; k < k1g; ++k)
            for (int j = j0g; j < j1g; ++j)
                for (int i = i0g; i < i1g; ++i) {
                    if (k == 0 || k == Nz - 1) continue;
                    double e = fabs(u_cur[lidx(i, j, k)] - u_exact(i*hx, j*hy, k*hz, T, at));
                    if (e > e_local) e_local = e;
                }
        t_error = wall_now() - ts;
    }

    double tc = wall_now();
    MPI_Reduce(&e_local, &err_global, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    t_comm_reduce += wall_now() - tc;

    t_comm = t_comm_sendrecv + t_comm_reduce;

    double t_finalize_start = wall_now();
    for (int d = 0; d < 3; ++d) MPI_Type_free(&plane_t[d]);
    free(u_prev); free(u_cur); free(u_next);
    double t_finalize = wall_now() - t_finalize_start;

    double t_send[7] = {
        t_init, t_loop, t_error,
        t_comm, t_comm_sendrecv, t_comm_reduce,
        t_finalize
    };
    double t_recv[7] = {0};
    MPI_Reduce(t_send, t_recv, 7, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    MPI_Finalize();

    double t_total = wall_now() - t_program_start;

    if (rank == 0) {
        double hmin = fmin(fmin(hx, hy), hz);
        printf("P=%d dims=(%d,%d,%d) threads=%d N=%d L=%.4f T=%.4f K=%d tau=%.4e h=%.4e max_err=%.6e\n",
               size, px, py, pz, num_threads, Nx, Lx, T, K, tau, hmin, err_global);
        printf("t_total=%.6f t_init=%.6f t_loop=%.6f t_error=%.6f t_comm=%.6f t_comm_sendrecv=%.6f t_comm_reduce=%.6f t_copy_h2d=0.000000 t_copy_d2h=0.000000 t_finalize=%.6f\n",
               t_total, t_recv[0], t_recv[1], t_recv[2],
               t_recv[3], t_recv[4], t_recv[5], t_recv[6]);
    }
    return 0;
}