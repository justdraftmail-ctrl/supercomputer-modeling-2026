#!/bin/bash
#BSUB -J "seq_wave"
#BSUB -o "seq_%J.out"
#BSUB -e "seq_%J.err"
#BSUB -W 00:30
#BSUB -n 1
#BSUB -R "affinity[core(1)]"

gcc -O3 -std=c99 -o seq seq.c -lm || { echo "Build failed"; exit 1; }

L_PI="3.14159265358979323846"

printf "\n=== Sequential (CPU) ===\n"
printf "%-6s %-8s %-14s %-12s\n" "N" "L" "wall(s)" "max_err"
printf "%s\n" "---------------------------------------------"

for N in 128 256 512; do
    for L in $L_PI; do
        TMP=$(mktemp)
        ./seq ${N} ${L} 0.0001 20 > "$TMP" 2>&1

        WALL=$(grep -m1 'wall=' "$TMP" | grep -oE 'wall=[0-9.eE+-]+' | cut -d= -f2)
        ERR=$(grep -m1 'max_err=' "$TMP" | grep -oE 'max_err=[0-9.eE+-]+' | cut -d= -f2)

        [ -z "$WALL" ] && WALL="N/A"
        [ -z "$ERR" ]  && ERR="N/A"

        printf "%-6s %-8s %-14s %-12s\n" "${N}" "${L}" "${WALL}" "${ERR}"

        rm -f "$TMP"
    done
done

echo ""
echo "All sequential runs finished."