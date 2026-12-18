#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <mpi.h>
#include <omp.h>

#define PI 3.14159265358979323846
typedef size_t idx_t;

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
static double *err_history;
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

        MPI_Sendrecv(&u[lidx(si, sj, sk)], 1, plane_t[dir], right, 100 + dir,
                     &u[lidx(ri, rj, rk)], 1, plane_t[dir], left,  100 + dir,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    }
    {
        int si = (dir == 0) ? i0g : i0g - 1;
        int sj = (dir == 1) ? j0g : j0g - 1;
        int sk = (dir == 2) ? k0g : k0g - 1;

        int ri = (dir == 0) ? i1g : i0g - 1;
        int rj = (dir == 1) ? j1g : j0g - 1;
        int rk = (dir == 2) ? k1g : k0g - 1;

        MPI_Sendrecv(&u[lidx(si, sj, sk)], 1, plane_t[dir], left,  200 + dir,
                     &u[lidx(ri, rj, rk)], 1, plane_t[dir], right, 200 + dir,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);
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
    err_history = calloc(K + 1, sizeof(double));

    if (!u_prev || !u_cur || !u_next || !err_history) {
        if (rank == 0) perror("calloc");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();

    MPI_Type_vector(ey * ez, 1, ex, MPI_DOUBLE, &plane_t[0]);
    MPI_Type_vector(ez, ex, ex * ey, MPI_DOUBLE, &plane_t[1]);
    MPI_Type_contiguous(ex * ey, MPI_DOUBLE, &plane_t[2]);
    for (int d = 0; d < 3; ++d) MPI_Type_commit(&plane_t[d]);

    omp_set_num_threads(num_threads_arg);
    double err_global = 0.0;
    double e_local = 0.0;
    int num_threads = 0;

    #pragma omp parallel
    {
        #pragma omp single
        num_threads = omp_get_num_threads();

        init(at);

        for (int n = 1; n < K; ++n) {
            step_local();

            #pragma omp for collapse(3) reduction(max:e_local) schedule(static)
            for (int k = k0g; k < k1g; ++k) {
                for (int j = j0g; j < j1g; ++j) {
                    for (int i = i0g; i < i1g; ++i) {
                        if (k == 0 || k == Nz - 1) continue;
                        double e = fabs(u_cur[lidx(i, j, k)]
                                      - u_exact(i * hx, j * hy, k * hz, (n + 1) * tau, at));
                        if (e > e_local) e_local = e;
                    }
                }
            }

            #pragma omp master
            {
                MPI_Reduce(&e_local, &err_global, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
                err_history[n + 1] = err_global;
            }
            #pragma omp barrier
        }
    }

    for (int d = 0; d < 3; ++d) MPI_Type_free(&plane_t[d]);

    double t1 = MPI_Wtime();
    double w_local = t1 - t0, w_max;
    MPI_Reduce(&w_local, &w_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        double hmin = fmin(fmin(hx, hy), hz);
        printf("P=%d dims=(%d,%d,%d) threads=%d N=%d L=%.4f T=%.4f K=%d tau=%.4e h=%.4e wall=%.4f s\n",
               size, px, py, pz, num_threads, Nx, Lx, T, K, tau, hmin, w_max);
        printf("# final_err=%.6e\n", err_history[K]);
    }

    free(u_prev); free(u_cur); free(u_next); free(err_history);
    MPI_Finalize();
    return 0;
}
