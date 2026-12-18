#define _POSIX_C_SOURCE 200809L  
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include <string.h>

#define PI 3.14159265358979323846
typedef size_t idx_t;

int Nx = 64, Ny = 64, Nz = 64, K = 200;
double Lx = 1.0, Ly = 1.0, Lz = 1.0, T = 1.0;
double hx, hy, hz, tau;

double *u_prev, *u_cur, *u_next;

static inline idx_t idx(idx_t i, idx_t j, idx_t k) { // индекс в памяти (матрица -> одномерный массив)
    return i + j * (idx_t)Nx + k * (idx_t)Nx * (idx_t)Ny;
}

static double now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

// аналитическое решение
static double u_exact(double x, double y, double z, double t, double at_val) {
    return sin(2.0*PI/Lx*x + 3.0*PI) * sin(2.0*PI/Ly*y + 2.0*PI) *
           sin(PI/Lz*z) * cos(at_val*t + PI);
}

// 7-точечный разностный аналог лапласиана. Для x, y - периодические условия; k от 1 до Nz - 2 
static inline double laplacian(const double *u, idx_t i, idx_t j, idx_t k) {
    idx_t ip = (i + 1 == (idx_t)Nx) ? 0 : i + 1; idx_t im = (i == 0) ? (idx_t)Nx - 1 : i - 1;
    idx_t jp = (j + 1 == (idx_t)Ny) ? 0 : j + 1; idx_t jm = (j == 0) ? (idx_t)Ny - 1 : j - 1;
    idx_t c = idx(i, j, k);
    double v = u[c];
    return (u[idx(ip,j,k)] - 2.0*v + u[idx(im,j,k)]) / (hx*hx)
         + (u[idx(i,jp,k)] - 2.0*v + u[idx(i,jm,k)]) / (hy*hy)
         + (u[idx(i,j,k+1)] - 2.0*v + u[idx(i,j,k-1)]) / (hz*hz);
}

static void init(double at_val) {
    idx_t size = (idx_t)Nx * Ny * Nz;
    double *phi = malloc(size * sizeof(double));
    if (!phi) { fprintf(stderr, "malloc(phi) failed\n"); exit(1); }

    for (int k = 0; k < Nz; k++)
        for (int j = 0; j < Ny; j++)
            for (int i = 0; i < Nx; i++)
                phi[idx(i,j,k)] = u_exact(i*hx, j*hy, k*hz, 0.0, at_val);

    memcpy(u_prev, phi, size * sizeof(double));  // u(t=0) = phi
    
    for (int k = 1; k < Nz - 1; k++)
        for (int j = 0; j < Ny; j++)
            for (int i = 0; i < Nx; i++) {
                idx_t c = idx(i,j,k);
                u_cur[c] = phi[c] + 0.5*tau*tau*laplacian(phi, i, j, k); // u1
            }
    
    free(phi);
}

static void step() {
    for (int k = 1; k < Nz - 1; k++) // k=0 и k=Nz-1 - граница (1P, u=0), не обновляются
        for (int j = 0; j < Ny; j++)
            for (int i = 0; i < Nx; i++) {
                idx_t c = idx(i,j,k);
                u_next[c] = 2.0*u_cur[c] - u_prev[c] + tau*tau*laplacian(u_cur, i, j, k);
            }
    double *tmp = u_prev; u_prev = u_cur; u_cur = u_next; u_next = tmp;
}

// точность разностной схемы
static double verify(double at_val) {
    double e_max = 0.0;
    for (int k = 1; k < Nz - 1; k++) // границы по z не проверяются (1Р)
        for (int j = 0; j < Ny; j++)
            for (int i = 0; i < Nx; i++) {
                double e = fabs(u_cur[idx(i,j,k)] - u_exact(i*hx, j*hy, k*hz, T, at_val));
                e_max = fmax(e_max, e);
            }
    return e_max;
}

int main(int argc, char **argv) {
    if (argc >= 2) Nx = Ny = Nz = atoi(argv[1]);
    if (argc >= 3) Lx = Ly = Lz = atof(argv[2]);
    if (argc >= 4) T = atof(argv[3]);
    if (argc >= 5) K = atoi(argv[4]);
    if (argc > 5) fprintf(stderr, "Warning: extra arguments ignored\n");

    if (Nx < 3 || Ny < 3 || Nz < 3 || K < 2 || Lx <= 0 || Ly <= 0 || Lz <= 0 || T <= 0) {
        fprintf(stderr, "Usage: %s N L T K  (N>=3, K>=2, L,T>0)\n", argv[0]);
        return 1;
    }
    
    /* Сетка: x,y — периодические (N узлов на период L, шаг L/N);
              z — 1P (N узлов на [0,L] включая границы, шаг L/(N-1)). */
    hx = Lx/Nx; hy = Ly/Ny; hz = Lz/(Nz-1); tau = T/K;
    
    double at_val = PI * sqrt(4.0/(Lx*Lx) + 4.0/(Ly*Ly) + 1.0/(Lz*Lz));
    
    double cfl = 1.0 / sqrt(1.0/(hx*hx) + 1.0/(hy*hy) + 1.0/(hz*hz));  // условие Куранта–Фридрихса–Леви
    if (tau > cfl) {
        fprintf(stderr, "Unstable: tau=%.4e > %.4e; take K >= %d\n",
                tau, cfl, (int)ceil(T/cfl));
        return 1;
    }
    
    // calloc обеспечивает 1Р для z: u(x,y,0,t) = 0, u(x,y,Lz,t) = 0
    idx_t size = (idx_t)Nx * Ny * Nz;
    u_prev = calloc(size, sizeof(double));
    u_cur  = calloc(size, sizeof(double));
    u_next = calloc(size, sizeof(double));
    if (!u_prev || !u_cur || !u_next) {
        perror("calloc");
        free(u_prev); free(u_cur); free(u_next);
        return 1;
    }

    double t0 = now();
    init(at_val);
    for (int n = 1; n < K; n++) step();
    double err = verify(at_val);
    double wall = now() - t0;
    
    double hmin = fmin(fmin(hx, hy), hz);
    printf("N=%d L=%.4f T=%.4f K=%d tau=%.4e h=%.4e wall=%.4f s max_err=%.6e\n",
           Nx, Lx, T, K, tau, hmin, wall, err);

    free(u_prev); free(u_cur); free(u_next);
    return 0;
}