set -o errexit

discipline="math"

for max_choices_per_level in 4 3 2
do
for model in deepseek/deepseek-chat-v3.1 qwen/qwen3-235b-a22b-2507
do
for d in "OlympiadBench" "u_math" "Rbench" "MathOdyssey" "Advanced_Math" "HARDMath" "RealMath"
do
python step1_run_math_extraction.py \
  --discipline $discipline \
  --data-name $d \
  --openai-model $model \
  --max_choices_per_level $max_choices_per_level
done
done
done