#!/bin/bash
#SBATCH --job-name=omp_final
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --threads-per-core=1
#SBATCH --output=result_final_%j.txt
#SBATCH --time=00:15:00

L=3.14159265358979323846
T=0.0001
K=20

mpicc -fopenmp openmp.c -o openmp -lm || { echo "Build failed"; exit 1; }

echo "Расчет для L = $L, K = $K"

for N in 128 256 512; do
    TIME_1=0
    
    for P in 1 2 4 8; do
        RES=$(OMP_NUM_THREADS=$P srun -N 1 --ntasks=1 -c $P --threads-per-core=1 ./openmp $N $L $T $K $P)

        if [ -z "$RES" ]; then
            echo "N=$N | P=$P | ОШИБКА"
            continue
        fi

        WALL=$(echo $RES | awk '{for(i=1;i<=NF;i++) if($i ~ /^wall=/) print $i}' | cut -d'=' -f2)
        ERR=$(echo $RES | awk '{for(i=1;i<=NF;i++) if($i ~ /^max_err=/) print $i}' | cut -d'=' -f2)
        
        if [ "$P" -eq 1 ]; then
            TIME_1=$WALL
        fi
        
        if [ "$P" -ne 1 ] && [ "$TIME_1" != "0" ]; then
            S=$(awk "BEGIN {printf \"%.2f\", $TIME_1 / $WALL}")
            echo "N=$N | P=$P | Time=$WALL | Err=$ERR | S=$S"
        else
            echo "N=$N | P=$P | Time=$WALL | Err=$ERR"
        fi
    done
    echo "-------------------------------------------------"
done