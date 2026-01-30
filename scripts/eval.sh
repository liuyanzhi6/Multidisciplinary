set -o errexit

discipline="math"

for d in "OlympiadBench" "u_math" "Rbench" "MathOdyssey" "Advanced_Math" "HARDMath" "RealMath"
do
python step1_run_math_extraction.py \
  --discipline $discipline \
  --dataset_name $d
done