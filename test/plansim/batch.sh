#!/bin/bash
# 사용: ./batch.sh TAG  → results_TAG.txt
cd "$(dirname "$0")"
OUT=results_$1.txt; : > $OUT
for job in "none 0" "boxes2 0" "boxes2 1" "boxes2 2" "boxes2 3" "boxes3 0" "boxes3 1" "boxes3 2" "boxes3 3" "person 0" "person 1" "chair 0" "chair 1"; do
  python3 plansim.py $job --tmax 90 2>/dev/null | grep 랩 >> $OUT
done
echo done >> $OUT
