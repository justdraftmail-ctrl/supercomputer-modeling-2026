#!/bin/bash
#SBATCH --job-name=mpi_Lpi
#SBATCH -N 1
#SBATCH --ntasks=32              
#SBATCH --threads-per-core=1
#SBATCH --output=result_mpi_Lpi_%j.txt
#SBATCH --time=00:07:00

T=0.0001
K=20
L_VAL=3.14159265358979323846

mpicc -O3 -o mpi mpi.c -lm

echo "=================================================="
echo "Запуск MPI тестов"
echo "L = Pi, T = $T, K = $K"
echo "=================================================="

for N in 128 256 512; do
    echo ""
    echo "##################################################"
    echo "### РАСЧЕТ ДЛЯ N = $N (L = Pi)"
    echo "##################################################"
    
    TIME_1=0
    
    for P in 1 4 8 16 32; do
        echo ""
        echo ">>> ЗАПУСК: N=$N, P=$P"
        
        RES=$(srun -n $P ./mpi_prog $N $L_VAL $T $K)
        
        if [ -z "$RES" ]; then
            echo ">>> ОШИБКА ЗАПУСКА"
            continue
        fi
        
        echo "--- ПОЛНЫЙ ВЫВОД ---"
        echo "$RES"
        echo "--- КОНЕЦ ВЫВОДА ---"
        
        WALL=$(echo "$RES" | grep -o "wall=[0-9.]*" | cut -d'=' -f2)
        ERR=$(echo "$RES" | grep -o "final_err=[0-9.e+-]*" | cut -d'=' -f2)
        
        if [ "$P" -eq 1 ]; then
            TIME_1=$WALL
            echo ">>> ТАБЛИЦА: N=$N | P=$P | Time=$WALL | Err=$ERR | S=1.00"
        elif [ "$TIME_1" != "0" ]; then
            S=$(awk "BEGIN {printf \"%.2f\", $TIME_1 / $WALL}")
            echo ">>> ТАБЛИЦА: N=$N | P=$P | Time=$WALL | Err=$ERR | S=$S"
        else
            echo ">>> ТАБЛИЦА: N=$N | P=$P | Time=$WALL | Err=$ERR | S=N/A (нет T1)"
        fi
    done
done

echo ""
echo "Все тесты завершены"