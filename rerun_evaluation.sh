#!/bin/bash
# Script to rerun evaluation with improved taxonomy

echo "=========================================="
echo "RERUN EVALUATION - Improved Taxonomy"
echo "=========================================="
echo ""

echo "Step 1: Backing up old results..."
if [ -f "evaluation_results.json" ]; then
    mv evaluation_results.json evaluation_results_old.json
    echo "✓ Backed up to evaluation_results_old.json"
fi

if [ -f "llm_annotations.json" ]; then
    mv llm_annotations.json llm_annotations_old.json
    echo "✓ Backed up to llm_annotations_old.json"
fi

echo ""
echo "Step 2: Running evaluation with improved skill extractor..."
echo "(This will take ~20-30 minutes)"
echo ""

cd /Users/pzarei/Library/CloudStorage/OneDrive-TheUniversityofMelbourne/SEEKB
python llm_evaluation.py --samples 50

echo ""
echo "=========================================="
echo "Evaluation complete!"
echo "=========================================="
echo ""

if [ -f "evaluation_results.json" ]; then
    echo "Results saved to:"
    echo "  - evaluation_results.json (NEW)"
    echo "  - evaluation_results_old.json (OLD for comparison)"
    echo ""
    echo "To compare results:"
    echo "  python -c \"import json; old=json.load(open('evaluation_results_old.json')); new=json.load(open('evaluation_results.json')); print(f'OLD F1: {old[\\\"overall\\\"][\\\"f1_score\\\"]:.3f}'); print(f'NEW F1: {new[\\\"overall\\\"][\\\"f1_score\\\"]:.3f}')\""
else
    echo "⚠️ evaluation_results.json not created - check for errors above"
fi

echo ""
