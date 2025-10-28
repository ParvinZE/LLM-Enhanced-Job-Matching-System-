#!/bin/bash
# Script to run LLM evaluation

echo "=========================================="
echo "SEEK Skill Extractor Evaluation"
echo "=========================================="
echo ""

# Check if model is downloaded
echo "Step 1: Checking/downloading LLM model..."
ollama pull llama3.2:3b

echo ""
echo "Step 2: Running evaluation on 50 job ads..."
echo "(This will take ~20-30 minutes)"
echo ""

cd /Users/pzarei/Library/CloudStorage/OneDrive-TheUniversityofMelbourne/SEEKB
python llm_evaluation.py --samples 50

echo ""
echo "=========================================="
echo "Evaluation complete!"
echo "=========================================="
echo ""
echo "Results saved to:"
echo "  - evaluation_results.json (metrics)"
echo "  - llm_annotations.json (test set)"
echo ""
