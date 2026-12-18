#!/bin/bash
#SBATCH --job-name=hybrid_mpi_omp
#SBATCH -N 1
#SBATCH --ntasks=8              
#SBATCH --cpus-per-task=4       
#SBATCH --threads-per-core=1
#SBATCH --output=res_Lpi_%j.txt
#SBATCH --time=00:05:00

L=3.14159265358979323846
T=0.0001
K=20
EXE="./hybrid" 
OMP=4   

mpicc -O3 -fopenmp hybrid.c -o hybrid -lm

echo "Запуск гибридных тестов MPI + OpenMP (усреднение по 3 запускам) L = pi"
echo "L = $L, T = $T, K = $K, OMP = $OMP"
echo ""

printf "| Np | OMP | N^3 | T(s) | S | Err |\n"
printf "| :---: | :---: | :---: | :---: | :---: | :---: |\n"

for N in 128 256 512; do
    TIME_1_AVG=0
    
    for NP in 1 2 4 8; do
        
        SUM_WALL=0
        SUM_ERR=0
        VALID_RUNS=0
        
        for RUN in 1 2 3; do
            RES=$(OMP_NUM_THREADS=$OMP srun -n $NP -c $OMP --threads-per-core=1 $EXE $N $L $T $K $OMP 2>/dev/null)
            
            if [ -n "$RES" ]; then
                WALL=$(echo "$RES" | grep -o "wall=[0-9.]*" | cut -d'=' -f2)
                ERR=$(echo "$RES" | grep -o "final_err=[0-9.e+-]*" | cut -d'=' -f2)
                
                if [ -n "$WALL" ] && [ -n "$ERR" ]; then
                    SUM_WALL=$(awk "BEGIN {print $SUM_WALL + $WALL}")
                    SUM_ERR=$(awk "BEGIN {print $SUM_ERR + $ERR}")
                    VALID_RUNS=$((VALID_RUNS + 1))
                fi
            fi
        done
        
        if [ "$VALID_RUNS" -eq 0 ]; then
            printf "| %d | %d | %d^3 | ERROR | - | - |\n" "$NP" "$OMP" "$N"
            continue
        fi
        
        AVG_WALL=$(awk "BEGIN {printf \"%.4f\", $SUM_WALL / $VALID_RUNS}")
        AVG_ERR=$(awk "BEGIN {printf \"%.6e\", $SUM_ERR / $VALID_RUNS}")
        
        if [ "$NP" -eq 1 ]; then
            TIME_1_AVG=$AVG_WALL
            S="1.00"
        elif [ "$TIME_1_AVG" != "0" ]; then
            S=$(awk "BEGIN {printf \"%.2f\", $TIME_1_AVG / $AVG_WALL}")
        else
            S="N/A"
        fi
        
        printf "| %d | %d | %d^3 | %s | %s | %s |\n" "$NP" "$OMP" "$N" "$AVG_WALL" "$S" "$AVG_ERR"
    done
done

echo ""
echo "Все тесты завершены"