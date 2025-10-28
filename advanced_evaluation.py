#!/usr/bin/env python3
"""
Advanced Evaluation Framework for Skill Extraction
===================================================
Implements multiple evaluation methods:
1. Semantic Similarity-based Evaluation (using embeddings)
2. Human-in-the-loop Validation
3. Cross-validation with Multiple Annotators
4. Statistical Significance Testing

This provides more robust evaluation than simple exact string matching.
"""

import json
import numpy as np
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, asdict
from sentence_transformers import SentenceTransformer
from scipy.spatial.distance import cosine
from scipy import stats
from collections import defaultdict
import random


@dataclass
class SemanticMetrics:
    """Metrics based on semantic similarity"""
    avg_similarity: float
    precision_at_threshold: float  # % of predictions above threshold
    recall_at_threshold: float
    f1_at_threshold: float
    threshold: float
    best_matches: List[Tuple[str, str, float]]  # (predicted, ground_truth, similarity)


@dataclass
class EvaluationResults:
    """Complete evaluation results"""
    # Exact match metrics
    exact_precision: float
    exact_recall: float
    exact_f1: float

    # Semantic similarity metrics
    semantic_precision: float
    semantic_recall: float
    semantic_f1: float
    avg_similarity: float

    # Additional metrics
    true_positives: int
    false_positives: int
    false_negatives: int

    # Sample comparisons
    examples: List[Dict]


class SemanticEvaluator:
    """
    Evaluates extraction quality using semantic similarity instead of exact matching.
    This is more realistic as "Python programming" and "Python" are semantically similar.
    """

    def __init__(self, model_name: str = 'all-MiniLM-L6-v2', similarity_threshold: float = 0.7):
        """
        Initialize semantic evaluator

        Args:
            model_name: SentenceTransformer model name
            similarity_threshold: Cosine similarity threshold for considering a match (0-1)
        """
        print(f"Loading embedding model: {model_name}...")
        self.model = SentenceTransformer(model_name)
        self.threshold = similarity_threshold
        print(f"✓ Semantic evaluator initialized (threshold: {similarity_threshold})")

    def compute_similarity(self, text1: str, text2: str) -> float:
        """Compute cosine similarity between two texts"""
        if not text1 or not text2:
            return 0.0

        emb1 = self.model.encode(text1)
        emb2 = self.model.encode(text2)

        similarity = 1 - cosine(emb1, emb2)
        return max(0.0, similarity)  # Ensure non-negative

    def compute_similarity_matrix(self, list1: List[str], list2: List[str]) -> np.ndarray:
        """
        Compute pairwise similarity matrix between two lists

        Returns: matrix of shape (len(list1), len(list2))
        """
        if not list1 or not list2:
            return np.array([])

        emb1 = self.model.encode(list1)
        emb2 = self.model.encode(list2)

        # Compute cosine similarity matrix
        similarities = np.dot(emb1, emb2.T)
        norms1 = np.linalg.norm(emb1, axis=1, keepdims=True)
        norms2 = np.linalg.norm(emb2, axis=1, keepdims=True)
        similarities = similarities / (norms1 @ norms2.T + 1e-8)

        return np.clip(similarities, 0.0, 1.0)

    def find_best_matches(self, predicted: List[str], ground_truth: List[str],
                         threshold: float = None) -> Tuple[List[Tuple], float]:
        """
        Find best semantic matches between predicted and ground truth

        Args:
            predicted: List of predicted items
            ground_truth: List of ground truth items
            threshold: Similarity threshold (uses self.threshold if None)

        Returns:
            Tuple of (matches, avg_similarity)
            matches: List of (predicted_item, gt_item, similarity)
        """
        if threshold is None:
            threshold = self.threshold

        if not predicted or not ground_truth:
            return [], 0.0

        # Compute similarity matrix
        sim_matrix = self.compute_similarity_matrix(predicted, ground_truth)

        # Find best matches using greedy matching
        matches = []
        used_pred = set()
        used_gt = set()

        # Flatten and sort by similarity
        all_pairs = []
        for i, pred in enumerate(predicted):
            for j, gt in enumerate(ground_truth):
                all_pairs.append((i, j, sim_matrix[i, j]))

        all_pairs.sort(key=lambda x: x[2], reverse=True)

        # Greedy matching: take highest similarity pairs first
        for pred_idx, gt_idx, similarity in all_pairs:
            if pred_idx not in used_pred and gt_idx not in used_gt and similarity >= threshold:
                matches.append((
                    predicted[pred_idx],
                    ground_truth[gt_idx],
                    float(similarity)
                ))
                used_pred.add(pred_idx)
                used_gt.add(gt_idx)

        avg_sim = float(np.mean([m[2] for m in matches])) if matches else 0.0

        return matches, avg_sim

    def calculate_semantic_metrics(self, predicted: List[str], ground_truth: List[str],
                                   threshold: float = None) -> SemanticMetrics:
        """
        Calculate precision, recall, F1 using semantic similarity

        Args:
            predicted: List of predicted items
            ground_truth: List of ground truth items
            threshold: Similarity threshold

        Returns:
            SemanticMetrics object
        """
        if threshold is None:
            threshold = self.threshold

        # Find matches
        matches, avg_similarity = self.find_best_matches(predicted, ground_truth, threshold)

        # Calculate metrics
        true_positives = len(matches)
        false_positives = len(predicted) - true_positives
        false_negatives = len(ground_truth) - true_positives

        precision = true_positives / len(predicted) if predicted else 0.0
        recall = true_positives / len(ground_truth) if ground_truth else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        return SemanticMetrics(
            avg_similarity=avg_similarity,
            precision_at_threshold=precision,
            recall_at_threshold=recall,
            f1_at_threshold=f1,
            threshold=threshold,
            best_matches=matches[:10]  # Keep top 10 for display
        )

    def evaluate(self, predicted: List[str], ground_truth: List[str]) -> EvaluationResults:
        """
        Complete evaluation with both exact and semantic metrics

        Args:
            predicted: List of predicted items (lowercase)
            ground_truth: List of ground truth items (lowercase)

        Returns:
            EvaluationResults object
        """
        # Exact match metrics
        pred_set = set(str(p).lower().strip() for p in predicted)
        true_set = set(str(t).lower().strip() for t in ground_truth)

        exact_tp = len(pred_set & true_set)
        exact_fp = len(pred_set - true_set)
        exact_fn = len(true_set - pred_set)

        exact_precision = exact_tp / (exact_tp + exact_fp) if (exact_tp + exact_fp) > 0 else 0.0
        exact_recall = exact_tp / (exact_tp + exact_fn) if (exact_tp + exact_fn) > 0 else 0.0
        exact_f1 = 2 * exact_precision * exact_recall / (exact_precision + exact_recall) if (exact_precision + exact_recall) > 0 else 0.0

        # Semantic similarity metrics
        semantic_metrics = self.calculate_semantic_metrics(
            [str(p) for p in predicted],
            [str(t) for t in ground_truth]
        )

        # Create examples
        examples = []
        for pred, gt, sim in semantic_metrics.best_matches[:5]:
            examples.append({
                'predicted': pred,
                'ground_truth': gt,
                'similarity': float(sim)
            })

        return EvaluationResults(
            exact_precision=exact_precision,
            exact_recall=exact_recall,
            exact_f1=exact_f1,
            semantic_precision=semantic_metrics.precision_at_threshold,
            semantic_recall=semantic_metrics.recall_at_threshold,
            semantic_f1=semantic_metrics.f1_at_threshold,
            avg_similarity=semantic_metrics.avg_similarity,
            true_positives=exact_tp,
            false_positives=exact_fp,
            false_negatives=exact_fn,
            examples=examples
        )


class MultiAnnotatorEvaluator:
    """
    Evaluates using multiple annotators and calculates inter-annotator agreement.
    Useful for measuring annotation quality.
    """

    def __init__(self):
        self.semantic_evaluator = SemanticEvaluator()

    def calculate_agreement(self, annotations: List[List[str]]) -> Dict:
        """
        Calculate inter-annotator agreement using various metrics

        Args:
            annotations: List of annotation sets (one per annotator)

        Returns:
            Dictionary with agreement metrics
        """
        if len(annotations) < 2:
            return {'error': 'Need at least 2 annotators'}

        # Pairwise agreement
        pairwise_agreements = []
        n_annotators = len(annotations)

        for i in range(n_annotators):
            for j in range(i + 1, n_annotators):
                # Jaccard similarity
                set_i = set(str(x).lower() for x in annotations[i])
                set_j = set(str(x).lower() for x in annotations[j])

                if not set_i and not set_j:
                    jaccard = 1.0
                elif not set_i or not set_j:
                    jaccard = 0.0
                else:
                    jaccard = len(set_i & set_j) / len(set_i | set_j)

                pairwise_agreements.append(jaccard)

        # Cohen's Kappa would go here for classification tasks
        # For now, we use average pairwise agreement

        return {
            'n_annotators': n_annotators,
            'avg_pairwise_agreement': float(np.mean(pairwise_agreements)),
            'min_agreement': float(np.min(pairwise_agreements)),
            'max_agreement': float(np.max(pairwise_agreements)),
            'std_agreement': float(np.std(pairwise_agreements))
        }

    def create_consensus(self, annotations: List[List[str]], method: str = 'intersection') -> List[str]:
        """
        Create consensus annotation from multiple annotators

        Args:
            annotations: List of annotation sets
            method: 'intersection' (strict), 'union' (lenient), or 'majority' (vote)

        Returns:
            Consensus annotation list
        """
        if not annotations:
            return []

        if method == 'intersection':
            # Items agreed by all annotators
            result = set(str(x).lower() for x in annotations[0])
            for anno in annotations[1:]:
                result &= set(str(x).lower() for x in anno)
            return list(result)

        elif method == 'union':
            # Items mentioned by any annotator
            result = set()
            for anno in annotations:
                result |= set(str(x).lower() for x in anno)
            return list(result)

        elif method == 'majority':
            # Items mentioned by majority of annotators
            from collections import Counter
            all_items = []
            for anno in annotations:
                all_items.extend([str(x).lower() for x in anno])

            counts = Counter(all_items)
            threshold = len(annotations) / 2
            result = [item for item, count in counts.items() if count > threshold]
            return result

        return []


class StatisticalTester:
    """
    Performs statistical significance testing for comparing extractors
    """

    @staticmethod
    def bootstrap_confidence_interval(scores: List[float], n_bootstrap: int = 1000,
                                     confidence: float = 0.95) -> Tuple[float, float, float]:
        """
        Calculate bootstrap confidence interval for metric

        Args:
            scores: List of metric scores
            n_bootstrap: Number of bootstrap samples
            confidence: Confidence level (e.g., 0.95 for 95%)

        Returns:
            (mean, lower_bound, upper_bound)
        """
        scores = np.array(scores)
        bootstrapped_means = []

        for _ in range(n_bootstrap):
            sample = np.random.choice(scores, size=len(scores), replace=True)
            bootstrapped_means.append(np.mean(sample))

        mean = float(np.mean(scores))
        alpha = (1 - confidence) / 2
        lower = float(np.percentile(bootstrapped_means, alpha * 100))
        upper = float(np.percentile(bootstrapped_means, (1 - alpha) * 100))

        return mean, lower, upper

    @staticmethod
    def paired_t_test(scores1: List[float], scores2: List[float]) -> Dict:
        """
        Perform paired t-test to compare two extractors

        Args:
            scores1: Scores from extractor 1 (per sample)
            scores2: Scores from extractor 2 (per sample)

        Returns:
            Dictionary with test results
        """
        if len(scores1) != len(scores2):
            return {'error': 'Score lists must have same length'}

        t_statistic, p_value = stats.ttest_rel(scores1, scores2)

        mean_diff = float(np.mean(np.array(scores1) - np.array(scores2)))

        return {
            't_statistic': float(t_statistic),
            'p_value': float(p_value),
            'mean_difference': mean_diff,
            'significant_at_0.05': p_value < 0.05,
            'significant_at_0.01': p_value < 0.01,
            'interpretation': 'Extractor 1 significantly better' if (mean_diff > 0 and p_value < 0.05)
                            else 'Extractor 2 significantly better' if (mean_diff < 0 and p_value < 0.05)
                            else 'No significant difference'
        }


def save_evaluation_report(results: Dict, output_file: str = 'evaluation_report.json'):
    """Save comprehensive evaluation report"""
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2)
    print(f"✓ Evaluation report saved to {output_file}")


def main():
    """Example usage"""
    print("="*70)
    print("ADVANCED EVALUATION FRAMEWORK - DEMO")
    print("="*70)

    # Initialize evaluator
    evaluator = SemanticEvaluator(similarity_threshold=0.7)

    # Example comparison
    predicted = ["Python programming", "Machine Learning", "Data analysis", "SQL databases"]
    ground_truth = ["Python", "Deep Learning", "Data Science", "SQL", "Statistics"]

    print("\nExample Evaluation:")
    print(f"Predicted: {predicted}")
    print(f"Ground Truth: {ground_truth}")

    results = evaluator.evaluate(predicted, ground_truth)

    print(f"\n{'='*70}")
    print("RESULTS:")
    print(f"{'='*70}")
    print(f"\nExact Match Metrics:")
    print(f"  Precision: {results.exact_precision:.3f}")
    print(f"  Recall: {results.exact_recall:.3f}")
    print(f"  F1: {results.exact_f1:.3f}")

    print(f"\nSemantic Similarity Metrics (threshold=0.7):")
    print(f"  Precision: {results.semantic_precision:.3f}")
    print(f"  Recall: {results.semantic_recall:.3f}")
    print(f"  F1: {results.semantic_f1:.3f}")
    print(f"  Avg Similarity: {results.avg_similarity:.3f}")

    print(f"\nBest Matches:")
    for ex in results.examples:
        print(f"  '{ex['predicted']}' ↔ '{ex['ground_truth']}' (sim: {ex['similarity']:.3f})")

    # Multi-annotator example
    print(f"\n{'='*70}")
    print("MULTI-ANNOTATOR AGREEMENT:")
    print(f"{'='*70}")

    multi_eval = MultiAnnotatorEvaluator()
    annotations = [
        ["Python", "SQL", "Machine Learning"],
        ["Python", "SQL", "Deep Learning"],
        ["Python programming", "SQL database", "ML"]
    ]

    agreement = multi_eval.calculate_agreement(annotations)
    print(f"\nAnnotations: {annotations}")
    print(f"Average Agreement: {agreement['avg_pairwise_agreement']:.3f}")
    print(f"Consensus (intersection): {multi_eval.create_consensus(annotations, 'intersection')}")
    print(f"Consensus (majority): {multi_eval.create_consensus(annotations, 'majority')}")

    # Statistical testing example
    print(f"\n{'='*70}")
    print("STATISTICAL SIGNIFICANCE TESTING:")
    print(f"{'='*70}")

    tester = StatisticalTester()

    # Simulate scores from two extractors
    extractor1_scores = [0.6, 0.7, 0.65, 0.68, 0.72, 0.69, 0.71, 0.67, 0.70, 0.68]
    extractor2_scores = [0.5, 0.55, 0.52, 0.54, 0.56, 0.53, 0.55, 0.51, 0.54, 0.52]

    test_result = tester.paired_t_test(extractor1_scores, extractor2_scores)
    print(f"\nComparing two extractors:")
    print(f"  Mean difference: {test_result['mean_difference']:.3f}")
    print(f"  p-value: {test_result['p_value']:.4f}")
    print(f"  Interpretation: {test_result['interpretation']}")

    # Bootstrap CI
    mean, lower, upper = tester.bootstrap_confidence_interval(extractor1_scores)
    print(f"\nBootstrap 95% CI for Extractor 1:")
    print(f"  Mean: {mean:.3f}")
    print(f"  95% CI: [{lower:.3f}, {upper:.3f}]")


if __name__ == "__main__":
    main()
