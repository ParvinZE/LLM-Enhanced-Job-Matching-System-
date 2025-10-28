#!/bin/bash
# Quick Start Script for LLM-Based Extraction and Evaluation
# =============================================================

set -e  # Exit on error

echo "=========================================="
echo "LLM-BASED SKILL EXTRACTION & EVALUATION"
echo "=========================================="
echo ""

# Configuration
SAMPLES=${1:-50}  # Default 50 samples, override with first argument
MODEL=${2:-llama3.2:3b}  # Default model

echo "Configuration:"
echo "  Samples: $SAMPLES"
echo "  Model: $MODEL"
echo ""

# Check if Ollama is installed
echo "Checking dependencies..."
if ! command -v ollama &> /dev/null; then
    echo "⚠️  Ollama not found. Please install it first:"
    echo "   curl -fsSL https://ollama.com/install.sh | sh"
    exit 1
fi
echo "✓ Ollama installed"

# Check if model is available
echo "Checking for model: $MODEL..."
if ! ollama list | grep -q "${MODEL%%:*}"; then
    echo "Downloading model: $MODEL (this may take a few minutes)..."
    ollama pull $MODEL
fi
echo "✓ Model available"

# Check Python dependencies
echo "Checking Python dependencies..."
python3 -c "import sentence_transformers, scipy, bs4, numpy" 2>/dev/null || {
    echo "⚠️  Missing Python dependencies. Installing..."
    pip install sentence-transformers scipy beautifulsoup4 numpy
}
echo "✓ Python dependencies ready"
echo ""

# Step 1: Create ground truth using LLM
echo "=========================================="
echo "STEP 1: Creating Ground Truth"
echo "=========================================="
echo ""
echo "Using LLM to annotate $SAMPLES job ads as ground truth..."
echo "(This will take approximately $((SAMPLES * 2 / 60)) minutes)"
echo ""

if [ -f "llm_annotations.json" ]; then
    echo "⚠️  llm_annotations.json already exists"
    read -p "Overwrite? (y/n): " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        echo "Using existing annotations"
    else
        rm llm_annotations.json
        python3 llm_evaluation.py --samples $SAMPLES --model $MODEL
    fi
else
    python3 llm_evaluation.py --samples $SAMPLES --model $MODEL
fi

echo ""
echo "✓ Ground truth created: llm_annotations.json"
echo ""

# Step 2: Compare extractors
echo "=========================================="
echo "STEP 2: Comparing Extractors"
echo "=========================================="
echo ""
echo "Comparing Rule-Based vs LLM-Based extraction..."
echo ""

python3 compare_extractors.py \
    --samples $SAMPLES \
    --ground-truth llm_annotations.json \
    --output comparison_report.json

echo ""
echo "✓ Comparison complete: comparison_report.json"
echo ""

# Step 3: Run advanced evaluation demo
echo "=========================================="
echo "STEP 3: Advanced Evaluation Demo"
echo "=========================================="
echo ""
echo "Demonstrating semantic similarity evaluation..."
echo ""

python3 -c "
from advanced_evaluation import SemanticEvaluator
import json

print('Loading evaluation data...')
with open('llm_annotations.json', 'r') as f:
    data = json.load(f)

if data:
    print(f'✓ Loaded {len(data)} annotations')
    print()
    print('Example: Semantic Similarity Evaluation')
    print('='*70)

    evaluator = SemanticEvaluator(similarity_threshold=0.7)

    # Get first annotation with skills
    sample = next((d for d in data if d.get('technical_skills')), None)
    if sample:
        predicted = sample['technical_skills'][:3]
        ground_truth = sample['technical_skills'][:3]

        print(f'Sample Job: {sample.get(\"title\", \"N/A\")}')
        print(f'Predicted: {predicted}')
        print(f'Ground Truth: {ground_truth}')
        print()

        results = evaluator.evaluate(predicted, ground_truth)
        print(f'Exact F1: {results.exact_f1:.3f}')
        print(f'Semantic F1: {results.semantic_f1:.3f}')
        print(f'Avg Similarity: {results.avg_similarity:.3f}')
    else:
        print('No samples with technical skills found')
else:
    print('No data loaded')
"

echo ""
echo "=========================================="
echo "EVALUATION COMPLETE!"
echo "=========================================="
echo ""
echo "Generated files:"
echo "  📄 llm_annotations.json       - Ground truth annotations"
echo "  📄 comparison_report.json     - Detailed comparison results"
echo "  📄 evaluation_results.json    - Evaluation metrics"
echo ""
echo "Next steps:"
echo "  1. Review comparison_report.json for detailed metrics"
echo "  2. Run human evaluation: python3 human_evaluation_interface.py"
echo "  3. Read LLM_EXTRACTION_README.md for more options"
echo ""
echo "Quick analysis:"
python3 -c "
import json
try:
    with open('comparison_report.json', 'r') as f:
        report = json.load(f)

    print('='*70)
    print('SUMMARY')
    print('='*70)

    for extractor, results in report.items():
        f1 = results['overall_semantic_f1']
        time_per_job = results['avg_time_per_job']
        print(f'{extractor:20s} | F1: {f1:.3f} | Speed: {time_per_job:.2f}s/job')

    if len(report) == 2:
        extractors = list(report.keys())
        f1_diff = report[extractors[1]]['overall_semantic_f1'] - report[extractors[0]]['overall_semantic_f1']
        improvement = (f1_diff / report[extractors[0]]['overall_semantic_f1'] * 100) if report[extractors[0]]['overall_semantic_f1'] > 0 else 0
        print(f'\nImprovement: {improvement:.1f}%')
except Exception as e:
    print(f'Could not load comparison report: {e}')
"
echo ""
