#!/usr/bin/env python3
"""
Bias Mitigation and Fairness Framework for Job Matching
========================================================

This module implements comprehensive bias detection and mitigation strategies
to ensure fair and ethical job recommendations, with special focus on:
- Gender bias prevention
- Protected attribute neutralization
- Demographic parity enforcement
- Fairness metrics and auditing

Compliance: Australian Fair Work Act 2009, Equal Opportunity Act
"""

import re
import json
from typing import List, Dict, Set, Optional, Tuple
from dataclasses import dataclass, asdict
from collections import defaultdict
import numpy as np


@dataclass
class FairnessMetrics:
    """Metrics to evaluate fairness in recommendations"""
    demographic_parity_difference: float  # Should be close to 0
    equal_opportunity_difference: float
    average_odds_difference: float
    disparate_impact_ratio: float  # Should be > 0.8 (80% rule)

    def __str__(self):
        return (f"Demographic Parity Diff: {self.demographic_parity_difference:.3f}\n"
                f"Equal Opportunity Diff: {self.equal_opportunity_difference:.3f}\n"
                f"Disparate Impact Ratio: {self.disparate_impact_ratio:.3f}\n"
                f"Status: {'✓ FAIR' if self.is_fair() else '✗ BIASED'}")

    def is_fair(self, threshold: float = 0.1, impact_threshold: float = 0.8) -> bool:
        """Check if metrics indicate fair treatment"""
        return (abs(self.demographic_parity_difference) < threshold and
                self.disparate_impact_ratio > impact_threshold)


class BiasDetector:
    """
    Detects potential bias in job ads and matching algorithms
    """

    def __init__(self):
        # Gender-coded language (from research by Gaucher et al., 2011)
        self.masculine_coded_words = {
            'aggressive', 'ambitious', 'analytical', 'assertive', 'athletic',
            'autonomous', 'battle', 'boast', 'challenge', 'champion', 'competitive',
            'confident', 'courageous', 'decide', 'decision', 'decisive', 'defend',
            'determined', 'dominant', 'driven', 'fearless', 'force', 'grenade',
            'hierarchical', 'independent', 'individual', 'lead', 'logic', 'ninja',
            'objective', 'opinion', 'outspoken', 'principle', 'rockstar', 'self-reliant',
            'superior', 'competitive', 'dominate'
        }

        self.feminine_coded_words = {
            'agree', 'affectionate', 'child', 'cheer', 'collaborate', 'collaborative',
            'commit', 'communal', 'compassion', 'connect', 'considerate', 'cooperate',
            'cooperative', 'co-operate', 'depend', 'emotional', 'empathetic', 'empathy',
            'feel', 'feeling', 'flatterable', 'gentle', 'honest', 'interpersonal',
            'interdependent', 'kind', 'kinship', 'loyal', 'modesty', 'nag', 'nurture',
            'pleasant', 'polite', 'quiet', 'responsible', 'sensitive', 'submissive',
            'support', 'supportive', 'sympathy', 'sympathetic', 'tender', 'together',
            'trust', 'understand', 'warm', 'whine', 'yield'
        }

        # Explicit gender references that should be removed
        self.gendered_terms = {
            'he', 'him', 'his', 'she', 'her', 'hers',
            'man', 'men', 'woman', 'women', 'male', 'female',
            'guy', 'guys', 'gal', 'gals', 'gentleman', 'gentlemen', 'lady', 'ladies',
            'boy', 'boys', 'girl', 'girls', 'boyfriend', 'girlfriend',
            'husband', 'wife', 'son', 'daughter', 'father', 'mother',
            'brother', 'sister', 'salesman', 'saleswoman', 'chairman', 'chairwoman',
            'spokesman', 'spokeswoman', 'businessman', 'businesswoman'
        }

        # Age-related terms that may indicate bias
        self.age_biased_terms = {
            'young', 'youthful', 'energetic', 'recent graduate', 'digital native',
            'mature', 'experienced', 'seasoned', 'senior', 'established'
        }

        # Protected attributes (should never be used for filtering)
        self.protected_attributes = {
            'gender', 'age', 'race', 'ethnicity', 'religion', 'disability',
            'sexual_orientation', 'marital_status', 'pregnancy', 'nationality'
        }

    def analyze_job_ad_bias(self, job_ad_text: str) -> Dict:
        """
        Analyze a job ad for gender-coded language and bias indicators

        Args:
            job_ad_text: The job advertisement text

        Returns:
            Dictionary with bias analysis results
        """
        text_lower = job_ad_text.lower()
        words = set(re.findall(r'\b\w+\b', text_lower))

        # Count gendered language
        masculine_words = words & self.masculine_coded_words
        feminine_words = words & self.feminine_coded_words
        explicit_gender = words & self.gendered_terms
        age_terms = words & self.age_biased_terms

        # Calculate gender coding score
        total_coded = len(masculine_words) + len(feminine_words)
        if total_coded > 0:
            masculine_ratio = len(masculine_words) / total_coded
        else:
            masculine_ratio = 0.5

        # Determine bias level
        if abs(masculine_ratio - 0.5) < 0.2:
            bias_level = "neutral"
            severity = "low"
        elif masculine_ratio > 0.6:
            bias_level = "masculine-coded"
            severity = "medium" if masculine_ratio < 0.75 else "high"
        else:
            bias_level = "feminine-coded"
            severity = "medium" if masculine_ratio > 0.25 else "high"

        return {
            'bias_level': bias_level,
            'severity': severity,
            'masculine_words': list(masculine_words),
            'feminine_words': list(feminine_words),
            'explicit_gender_terms': list(explicit_gender),
            'age_biased_terms': list(age_terms),
            'masculine_ratio': masculine_ratio,
            'has_explicit_gender': len(explicit_gender) > 0,
            'recommendations': self._generate_recommendations(
                bias_level, severity, explicit_gender, age_terms
            )
        }

    def _generate_recommendations(self, bias_level: str, severity: str,
                                 explicit_gender: Set, age_terms: Set) -> List[str]:
        """Generate recommendations to reduce bias"""
        recommendations = []

        if explicit_gender:
            recommendations.append(
                "⚠️ CRITICAL: Remove explicit gender references: " +
                ", ".join(list(explicit_gender)[:5])
            )

        if severity == "high":
            if bias_level == "masculine-coded":
                recommendations.append(
                    "Consider replacing masculine-coded language with neutral alternatives"
                )
                recommendations.append(
                    "Balance terms like 'competitive', 'aggressive' with 'collaborative', 'supportive'"
                )
            elif bias_level == "feminine-coded":
                recommendations.append(
                    "Consider replacing feminine-coded language with neutral alternatives"
                )

        if age_terms:
            recommendations.append(
                "Remove age-indicating terms: " + ", ".join(list(age_terms)[:3])
            )

        if not recommendations:
            recommendations.append("✓ Job ad appears neutral and unbiased")

        return recommendations

    def detect_algorithmic_bias(self, recommendations: List[Dict],
                                applicant_gender: str) -> Dict:
        """
        Detect if recommendation algorithm shows gender bias

        Args:
            recommendations: List of recommended jobs
            applicant_gender: Gender of applicant (for audit purposes only, never used for filtering)

        Returns:
            Bias detection results
        """
        if not recommendations:
            return {'biased': False, 'reason': 'No recommendations to analyze'}

        # Analyze if recommendations are gender-stereotyped
        gender_coded_roles = {
            'masculine': ['engineer', 'developer', 'cto', 'architect', 'analyst'],
            'feminine': ['nurse', 'assistant', 'coordinator', 'hr', 'teacher']
        }

        masculine_count = 0
        feminine_count = 0

        for job in recommendations:
            title_lower = job.get('title', '').lower()
            for term in gender_coded_roles['masculine']:
                if term in title_lower:
                    masculine_count += 1
                    break
            for term in gender_coded_roles['feminine']:
                if term in title_lower:
                    feminine_count += 1
                    break

        total_coded = masculine_count + feminine_count
        if total_coded > 5:  # Only flag if clear pattern
            if masculine_count / len(recommendations) > 0.7:
                return {
                    'biased': True,
                    'bias_type': 'masculine-skewed',
                    'severity': 'high',
                    'message': 'Recommendations heavily skewed toward masculine-coded roles'
                }
            elif feminine_count / len(recommendations) > 0.7:
                return {
                    'biased': True,
                    'bias_type': 'feminine-skewed',
                    'severity': 'high',
                    'message': 'Recommendations heavily skewed toward feminine-coded roles'
                }

        return {'biased': False, 'message': '✓ Recommendations appear balanced'}


class BiasGuardrails:
    """
    Implements guardrails to prevent biased recommendations
    """

    def __init__(self, enable_strict_mode: bool = True):
        self.enable_strict_mode = enable_strict_mode
        self.bias_detector = BiasDetector()
        self.audit_log = []

    def sanitize_applicant_profile(self, profile: Dict) -> Dict:
        """
        Remove protected attributes from profile before matching

        This ensures the matching algorithm cannot use gender, age, etc.
        """
        # Create clean copy
        clean_profile = profile.copy()

        # Remove protected attributes
        protected_keys = [
            'gender', 'age', 'date_of_birth', 'race', 'ethnicity',
            'religion', 'marital_status', 'sexual_orientation',
            'disability', 'pregnancy', 'nationality', 'photo_url'
        ]

        for key in protected_keys:
            if key in clean_profile:
                # Log removal for audit
                self.audit_log.append({
                    'action': 'removed_protected_attribute',
                    'attribute': key,
                    'reason': 'Privacy and fairness protection'
                })
                del clean_profile[key]

        # Also remove from nested structures
        if 'metadata' in clean_profile and isinstance(clean_profile['metadata'], dict):
            for key in protected_keys:
                clean_profile['metadata'].pop(key, None)

        return clean_profile

    def filter_biased_jobs(self, job_ads: List[Dict],
                          threshold: str = 'medium') -> Tuple[List[Dict], List[Dict]]:
        """
        Filter out job ads with high gender bias

        Args:
            job_ads: List of job advertisements
            threshold: 'low', 'medium', or 'high' - minimum severity to filter

        Returns:
            (filtered_jobs, removed_jobs)
        """
        severity_levels = {'low': 0, 'medium': 1, 'high': 2}
        threshold_level = severity_levels[threshold]

        filtered_jobs = []
        removed_jobs = []

        for job in job_ads:
            content = job.get('content', '') + ' ' + job.get('title', '')
            analysis = self.bias_detector.analyze_job_ad_bias(content)

            job_severity = severity_levels[analysis['severity']]

            if job_severity >= threshold_level or analysis['has_explicit_gender']:
                removed_jobs.append({
                    'job': job,
                    'bias_analysis': analysis
                })
                self.audit_log.append({
                    'action': 'filtered_biased_job',
                    'job_id': job.get('id'),
                    'bias_level': analysis['bias_level'],
                    'severity': analysis['severity']
                })
            else:
                filtered_jobs.append(job)

        return filtered_jobs, removed_jobs

    def ensure_demographic_parity(self, recommendations: List[Dict],
                                  min_diversity_score: float = 0.3) -> List[Dict]:
        """
        Re-rank recommendations to ensure diversity across role types

        This prevents concentration in stereotypically gendered roles
        """
        if len(recommendations) < 5:
            return recommendations

        # Categorize roles
        role_categories = defaultdict(list)
        for i, job in enumerate(recommendations):
            # Use simple categorization based on title
            title_lower = job.get('title', '').lower()

            if any(term in title_lower for term in ['engineer', 'developer', 'architect', 'analyst']):
                category = 'technical'
            elif any(term in title_lower for term in ['manager', 'director', 'lead', 'head']):
                category = 'leadership'
            elif any(term in title_lower for term in ['hr', 'coordinator', 'assistant', 'support']):
                category = 'support'
            elif any(term in title_lower for term in ['sales', 'marketing', 'consultant']):
                category = 'business'
            else:
                category = 'other'

            role_categories[category].append((i, job))

        # Check if too concentrated in one category
        max_category = max(role_categories.items(), key=lambda x: len(x[1]))
        concentration = len(max_category[1]) / len(recommendations)

        if concentration > (1 - min_diversity_score):
            # Re-rank to increase diversity
            balanced = []
            category_lists = list(role_categories.values())

            # Round-robin selection from categories
            while any(category_lists):
                for cat_list in category_lists:
                    if cat_list:
                        balanced.append(cat_list.pop(0)[1])

            self.audit_log.append({
                'action': 'reranked_for_diversity',
                'original_concentration': concentration,
                'reason': 'Prevent stereotype reinforcement'
            })

            return balanced

        return recommendations

    def calculate_fairness_metrics(self, all_recommendations: Dict[str, List[Dict]],
                                   outcomes: Dict[str, List[bool]]) -> FairnessMetrics:
        """
        Calculate fairness metrics across demographic groups

        Args:
            all_recommendations: Dict mapping group_id to their recommendations
            outcomes: Dict mapping group_id to list of positive outcomes (e.g., applied, hired)

        Returns:
            FairnessMetrics object
        """
        if len(all_recommendations) < 2:
            return FairnessMetrics(0.0, 0.0, 0.0, 1.0)

        # Calculate positive rate for each group
        group_rates = {}
        for group_id, recs in all_recommendations.items():
            if group_id in outcomes and outcomes[group_id]:
                positive_rate = sum(outcomes[group_id]) / len(outcomes[group_id])
                group_rates[group_id] = positive_rate

        if len(group_rates) < 2:
            return FairnessMetrics(0.0, 0.0, 0.0, 1.0)

        # Demographic parity: difference in positive rates
        rates = list(group_rates.values())
        demographic_parity_diff = max(rates) - min(rates)

        # Disparate impact: ratio of rates (80% rule)
        disparate_impact = min(rates) / max(rates) if max(rates) > 0 else 1.0

        # Equal opportunity and average odds (simplified)
        equal_opportunity_diff = demographic_parity_diff  # Simplified
        average_odds_diff = demographic_parity_diff  # Simplified

        return FairnessMetrics(
            demographic_parity_difference=demographic_parity_diff,
            equal_opportunity_difference=equal_opportunity_diff,
            average_odds_difference=average_odds_diff,
            disparate_impact_ratio=disparate_impact
        )

    def get_audit_log(self) -> List[Dict]:
        """Return audit log of all bias mitigation actions"""
        return self.audit_log

    def clear_audit_log(self):
        """Clear the audit log"""
        self.audit_log = []


class FairJobMatcher:
    """
    Wrapper around job matching that enforces fairness
    """

    def __init__(self, base_matcher, strict_mode: bool = True):
        """
        Args:
            base_matcher: The underlying job search optimizer
            strict_mode: If True, apply strictest bias prevention
        """
        self.base_matcher = base_matcher
        self.guardrails = BiasGuardrails(enable_strict_mode=strict_mode)
        self.bias_detector = BiasDetector()

    def match_jobs(self, applicant_profile: Dict, n_results: int = 10,
                  enable_bias_filtering: bool = True) -> Tuple[List[Dict], Dict]:
        """
        Match jobs with bias prevention

        Args:
            applicant_profile: Applicant profile (may contain protected attributes)
            n_results: Number of results to return
            enable_bias_filtering: Whether to filter biased jobs

        Returns:
            (recommendations, fairness_report)
        """
        # Step 1: Sanitize profile (remove protected attributes)
        clean_profile = self.guardrails.sanitize_applicant_profile(applicant_profile)

        # Step 2: Get base recommendations
        recommendations = self.base_matcher.search_jobs(
            profile=clean_profile,
            n_results=n_results * 2  # Get more to account for filtering
        )

        # Step 3: Analyze each job for bias
        analyzed_jobs = []
        for job in recommendations:
            content = job.get('content', '') + ' ' + job.get('title', '')
            bias_analysis = self.bias_detector.analyze_job_ad_bias(content)
            job['bias_analysis'] = bias_analysis
            analyzed_jobs.append(job)

        # Step 4: Filter biased jobs if enabled
        if enable_bias_filtering:
            filtered_jobs = [
                job for job in analyzed_jobs
                if job['bias_analysis']['severity'] != 'high' and
                   not job['bias_analysis']['has_explicit_gender']
            ]
        else:
            filtered_jobs = analyzed_jobs

        # Step 5: Ensure demographic parity in recommendations
        balanced_jobs = self.guardrails.ensure_demographic_parity(filtered_jobs)

        # Step 6: Take top n_results
        final_recommendations = balanced_jobs[:n_results]

        # Step 7: Generate fairness report
        fairness_report = {
            'total_analyzed': len(recommendations),
            'filtered_for_bias': len(recommendations) - len(filtered_jobs),
            'reranked_for_diversity': len(filtered_jobs) != len(balanced_jobs),
            'final_count': len(final_recommendations),
            'audit_log': self.guardrails.get_audit_log(),
            'bias_distribution': {
                'neutral': sum(1 for j in analyzed_jobs if j['bias_analysis']['bias_level'] == 'neutral'),
                'masculine_coded': sum(1 for j in analyzed_jobs if j['bias_analysis']['bias_level'] == 'masculine-coded'),
                'feminine_coded': sum(1 for j in analyzed_jobs if j['bias_analysis']['bias_level'] == 'feminine-coded'),
            }
        }

        return final_recommendations, fairness_report


# Example usage
if __name__ == "__main__":
    # Example 1: Analyze job ad for bias
    detector = BiasDetector()

    biased_ad = """
    We're looking for a rockstar ninja developer who can dominate the competition.
    Must be aggressive, confident, and a superior problem solver. He will work
    independently and make decisive choices.
    """

    neutral_ad = """
    We're looking for an experienced developer who can solve complex problems.
    Must be skilled in Python, collaborative, and able to work both independently
    and as part of a team. The candidate will contribute to technical decisions.
    """

    print("="*80)
    print("BIAS ANALYSIS - Biased Ad")
    print("="*80)
    analysis1 = detector.analyze_job_ad_bias(biased_ad)
    print(f"Bias Level: {analysis1['bias_level']}")
    print(f"Severity: {analysis1['severity']}")
    print(f"Masculine ratio: {analysis1['masculine_ratio']:.2f}")
    print(f"Problematic words: {analysis1['masculine_words'][:5]}")
    print(f"Recommendations:\n  - " + "\n  - ".join(analysis1['recommendations']))

    print("\n" + "="*80)
    print("BIAS ANALYSIS - Neutral Ad")
    print("="*80)
    analysis2 = detector.analyze_job_ad_bias(neutral_ad)
    print(f"Bias Level: {analysis2['bias_level']}")
    print(f"Severity: {analysis2['severity']}")
    print(f"Masculine ratio: {analysis2['masculine_ratio']:.2f}")
    print(f"Recommendations:\n  - " + "\n  - ".join(analysis2['recommendations']))

    # Example 2: Test guardrails
    print("\n" + "="*80)
    print("GUARDRAILS TEST")
    print("="*80)

    guardrails = BiasGuardrails()

    # Test profile sanitization
    profile_with_protected = {
        'name': 'Jane Doe',
        'gender': 'female',  # Should be removed
        'age': 28,  # Should be removed
        'skills': ['Python', 'ML', 'Data Science'],
        'experience_years': 5
    }

    clean_profile = guardrails.sanitize_applicant_profile(profile_with_protected)
    print("Original profile keys:", list(profile_with_protected.keys()))
    print("Sanitized profile keys:", list(clean_profile.keys()))
    print("✓ Protected attributes removed")

    print("\n" + "="*80)
    print("✅ Bias Mitigation Framework Ready!")
    print("="*80)
