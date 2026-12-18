#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <omp.h>

#define PI 3.14159265358979323846
typedef size_t idx_t;

int Nx = 64, Ny = 64, Nz = 64, K = 200, num_threads_arg = 1;
double Lx = 1.0, Ly = 1.0, Lz = 1.0, T = 1.0;
double hx, hy, hz, tau;

double *u_prev, *u_cur, *u_next;
double t_init = 0.0, t_loop = 0.0, t_error = 0.0, t_finalize = 0.0;

static inline idx_t idx(idx_t i, idx_t j, idx_t k) {
    return i + j * (idx_t)Nx + k * (idx_t)Nx * (idx_t)Ny;
}

static double u_exact(double x, double y, double z, double t, double at_val) {
    return sin(2.0*PI/Lx*x + 3.0*PI) * sin(2.0*PI/Ly*y + 2.0*PI) *
           sin(PI/Lz*z) * cos(at_val*t + PI);
}

static inline double laplacian(const double *u, idx_t i, idx_t j, idx_t k) {
    idx_t ip = (i + 1 == (idx_t)Nx) ? 0 : i + 1;
    idx_t im = (i == 0) ? (idx_t)Nx - 1 : i - 1;
    idx_t jp = (j + 1 == (idx_t)Ny) ? 0 : j + 1;
    idx_t jm = (j == 0) ? (idx_t)Ny - 1 : j - 1;

    idx_t c = idx(i, j, k);
    double v = u[c];
    return (u[idx(ip,j,k)] - 2.0*v + u[idx(im,j,k)]) / (hx*hx)
         + (u[idx(i,jp,k)] - 2.0*v + u[idx(i,jm,k)]) / (hy*hy)
         + (u[idx(i,j,k+1)] - 2.0*v + u[idx(i,j,k-1)]) / (hz*hz);
}

static void init(double at_val) {
    #pragma omp for collapse(3) schedule(static)
    for (int k = 0; k < Nz; k++)
        for (int j = 0; j < Ny; j++)
            for (int i = 0; i < Nx; i++) {
                idx_t c = idx(i,j,k);
                if (k == 0 || k == Nz - 1)
                    u_prev[c] = 0.0;
                else
                    u_prev[c] = u_exact(i*hx, j*hy, k*hz, 0.0, at_val);
            }

    #pragma omp for collapse(3) schedule(static)
    for (int k = 1; k < Nz - 1; k++)
        for (int j = 0; j < Ny; j++)
            for (int i = 0; i < Nx; i++) {
                idx_t c = idx(i,j,k);
                u_cur[c] = u_prev[c] + 0.5*tau*tau*laplacian(u_prev, i, j, k);
            }
}

static void step() {
    #pragma omp for collapse(3) schedule(static)
    for (int k = 1; k < Nz - 1; k++)
        for (int j = 0; j < Ny; j++)
            for (int i = 0; i < Nx; i++) {
                idx_t c = idx(i,j,k);
                u_next[c] = 2.0*u_cur[c] - u_prev[c]
                            + tau*tau*laplacian(u_cur, i, j, k);
            }

    #pragma omp single
    {
        double *tmp = u_prev;
        u_prev = u_cur;
        u_cur  = u_next;
        u_next = tmp;
    }
}

int main(int argc, char **argv) {
    double t_program_start = omp_get_wtime();
    if (argc >= 2) Nx = Ny = Nz = atoi(argv[1]);
    if (argc >= 3) Lx = Ly = Lz = atof(argv[2]);
    if (argc >= 4) T = atof(argv[3]);
    if (argc >= 5) K = atoi(argv[4]);
    if (argc >= 6) {
        int t = atoi(argv[5]);
        num_threads_arg = (t > 1) ? t : 1;
    }
    if (argc > 6) fprintf(stderr, "Warning: extra arguments ignored\n");

    if (Nx < 3 || Ny < 3 || Nz < 3 || K < 2 ||
        Lx <= 0 || Ly <= 0 || Lz <= 0 || T <= 0) {
        fprintf(stderr,
                "Usage: %s N L T K [threads]\n"
                "  N>=3, K>=2, L,T>0\n"
                "  Default threads = 1\n",
                argv[0]);
        return 1;
    }

    hx = Lx/Nx; hy = Ly/Ny; hz = Lz/(Nz-1); tau = T/K;

    double at_val = PI * sqrt(4.0/(Lx*Lx) + 4.0/(Ly*Ly) + 1.0/(Lz*Lz));

    double cfl = 1.0 / sqrt(1.0/(hx*hx) + 1.0/(hy*hy) + 1.0/(hz*hz));
    if (tau > cfl) {
        fprintf(stderr, "Unstable: tau=%.4e > %.4e; take K >= %d\n",
                tau, cfl, (int)ceil(T/cfl));
        return 1;
    }

    idx_t size = (idx_t)Nx * Ny * Nz;
    u_prev = calloc(size, sizeof(double));
    u_cur  = calloc(size, sizeof(double));
    u_next = calloc(size, sizeof(double));

    if (!u_prev || !u_cur || !u_next) {
        perror("calloc");
        free(u_prev); free(u_cur); free(u_next);
        return 1;
    }

    omp_set_num_threads(num_threads_arg);

    double err = 0.0;
    int num_threads = 0;

    #pragma omp parallel reduction(max:t_init, t_loop, t_error)
    {
        #pragma omp single
        num_threads = omp_get_num_threads();

        double t_init_start = omp_get_wtime();
        init(at_val);
        t_init = omp_get_wtime() - t_init_start;

        double t_loop_start = omp_get_wtime();
        for (int n = 1; n < K; n++) {
            step();
        }
        t_loop = omp_get_wtime() - t_loop_start;

        double ts = omp_get_wtime();
        #pragma omp for collapse(3) reduction(max:err) schedule(static)
        for (int k = 1; k < Nz - 1; k++)
            for (int j = 0; j < Ny; j++)
                for (int i = 0; i < Nx; i++) {
                    double e = fabs(u_cur[idx(i,j,k)]
                                 - u_exact(i*hx, j*hy, k*hz, T, at_val));
                    err = fmax(err, e);
                }
        t_error = omp_get_wtime() - ts;
    }

    double hmin = fmin(fmin(hx, hy), hz);
    printf("threads=%d N=%d L=%.4f T=%.4f K=%d tau=%.4e h=%.4e max_err=%.6e\n",
           num_threads, Nx, Lx, T, K, tau, hmin, err);

    double t_finalize_start = omp_get_wtime();
    free(u_prev); free(u_cur); free(u_next);
    t_finalize = omp_get_wtime() - t_finalize_start;

    double t_total = omp_get_wtime() - t_program_start;

    printf("t_total=%.6f t_init=%.6f t_loop=%.6f t_error=%.6f t_comm=0.000000 t_comm_sendrecv=0.000000 t_comm_reduce=0.000000 t_copy_h2d=0.000000 t_copy_d2h=0.000000 t_finalize=%.6f\n",
           t_total, t_init, t_loop, t_error, t_finalize);
    return 0;
}