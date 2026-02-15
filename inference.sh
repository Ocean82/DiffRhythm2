SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
cd "$SCRIPT_DIR"

export PYTHONPATH=$PYTHONPATH:$PWD
espeak-ng --version

OUTPUT_DIR="${SCRIPT_DIR}/results/test"
echo "Output will be saved to: $OUTPUT_DIR"

python inference.py \
    --repo-id Ocean82/DiffRhythm2 \
    --output-dir "$OUTPUT_DIR" \
    --input-jsonl "${SCRIPT_DIR}/example/test.jsonl" \
    --cfg-strength 2.0 \
