#!/usr/bin/env python3
"""
Job Search Optimizer for Applicants (Enhanced)
===============================================
This script helps job applicants find the best matching jobs from the vector database
based on their profile, skills, experience, and preferences.

Enhanced Features:
- Semantic skill matching with overlap analysis
- Support for LLM-extracted metadata
- Detailed match explanations
- Skill gap identification

Usage:
    python job_search_optimizer.py

Requirements:
    - Vector database must be created first using create_vector_database.py
    - pip install sentence-transformers chromadb scipy
"""

import json
from typing import List, Dict, Optional
from sentence_transformers import SentenceTransformer
import chromadb
from dataclasses import dataclass
import re
import numpy as np
from scipy.spatial.distance import cosine


@dataclass
class ApplicantProfile:
    """Data class to store job applicant information"""
    name: str
    skills: List[str]
    experience_years: int
    education: str
    job_titles: List[str]
    preferred_locations: List[str]
    preferred_work_types: List[str]  # e.g., ["Full Time", "Part Time"]
    desired_salary_min: Optional[int] = None
    industry_preferences: List[str] = None
    summary: str = ""


class JobSearchOptimizer:
    """
    A class to help job applicants find matching jobs using RAG with semantic skill matching
    """

    def __init__(self,
                 persist_directory: str = "./job_listings_vectordb",
                 collection_name: str = "seek_job_listings_50k",
                 model_name: str = "all-MiniLM-L6-v2",
                 enable_skill_matching: bool = True):
        """
        Initialize the job search optimizer

        Args:
            persist_directory: Path to the vector database
            collection_name: Name of the collection
            model_name: Sentence transformer model name
            enable_skill_matching: Whether to enable semantic skill matching
        """
        print("Initializing Enhanced Job Search Optimizer...")

        # Load the embedding model
        self.model = SentenceTransformer(model_name)
        self.enable_skill_matching = enable_skill_matching

        # Connect to the existing ChromaDB
        self.client = chromadb.PersistentClient(path=persist_directory)

        try:
            self.collection = self.client.get_collection(name=collection_name)
            doc_count = self.collection.count()
            print(f"✓ Connected to vector database: {collection_name}")
            print(f"✓ Available job listings: {doc_count:,}")
            if enable_skill_matching:
                print(f"✓ Semantic skill matching enabled")
        except Exception as e:
            print(f"❌ Error: Could not load vector database.")
            print(f"   Make sure you've run create_vector_database.py first")
            raise e

    def create_search_query(self, profile: ApplicantProfile) -> str:
        """
        Create a comprehensive search query from applicant profile

        Args:
            profile: ApplicantProfile object

        Returns:
            Formatted search query string
        """
        query_parts = []

        # Add job titles
        if profile.job_titles:
            query_parts.append(f"Job titles: {', '.join(profile.job_titles)}")

        # Add skills
        if profile.skills:
            query_parts.append(f"Skills: {', '.join(profile.skills)}")

        # Add experience level
        if profile.experience_years:
            exp_level = self._get_experience_level(profile.experience_years)
            query_parts.append(f"Experience level: {exp_level} ({profile.experience_years} years)")

        # Add education
        if profile.education:
            query_parts.append(f"Education: {profile.education}")

        # Add industry preferences
        if profile.industry_preferences:
            query_parts.append(f"Industry: {', '.join(profile.industry_preferences)}")

        # Add locations
        if profile.preferred_locations:
            query_parts.append(f"Preferred locations: {', '.join(profile.preferred_locations)}")

        # Add work types
        if profile.preferred_work_types:
            query_parts.append(f"Work type: {', '.join(profile.preferred_work_types)}")

        # Add summary if provided
        if profile.summary:
            query_parts.append(f"Professional summary: {profile.summary}")

        return " | ".join(query_parts)

    def _get_experience_level(self, years: int) -> str:
        """Convert years of experience to level description"""
        if years < 2:
            return "Entry level"
        elif years < 5:
            return "Mid level"
        elif years < 10:
            return "Senior level"
        else:
            return "Executive level"

    def calculate_skill_overlap(self, candidate_skills: List[str],
                                job_skills: List[str]) -> Dict:
        """
        Calculate semantic skill overlap between candidate and job

        Args:
            candidate_skills: List of candidate's skills
            job_skills: List of job's required skills

        Returns:
            Dictionary with overlap analysis
        """
        if not candidate_skills or not job_skills:
            return {
                'exact_matches': [],
                'semantic_matches': [],
                'missing_skills': job_skills,
                'overlap_score': 0.0,
                'match_percentage': 0.0
            }

        # Exact matches (case-insensitive)
        candidate_lower = {s.lower(): s for s in candidate_skills}
        job_lower = {s.lower(): s for s in job_skills}
        exact_matches = list(set(candidate_lower.keys()) & set(job_lower.keys()))

        # Semantic matches for remaining skills
        semantic_matches = []
        candidate_remaining = [s for s in candidate_skills if s.lower() not in exact_matches]
        job_remaining = [s for s in job_skills if s.lower() not in exact_matches]

        if candidate_remaining and job_remaining and self.enable_skill_matching:
            try:
                # Encode skills
                cand_emb = self.model.encode(candidate_remaining)
                job_emb = self.model.encode(job_remaining)

                # Find semantic matches (similarity > 0.7)
                used_job_idx = set()
                for i, c_skill in enumerate(candidate_remaining):
                    best_sim = 0.0
                    best_j = -1

                    for j, j_skill in enumerate(job_remaining):
                        if j in used_job_idx:
                            continue

                        sim = 1 - cosine(cand_emb[i], job_emb[j])
                        if sim > 0.7 and sim > best_sim:
                            best_sim = sim
                            best_j = j

                    if best_j >= 0:
                        semantic_matches.append({
                            'candidate_skill': c_skill,
                            'job_skill': job_remaining[best_j],
                            'similarity': float(best_sim)
                        })
                        used_job_idx.add(best_j)
            except Exception as e:
                print(f"  ⚠ Skill matching error: {e}")

        # Missing skills
        matched_job_skills = set(exact_matches)
        matched_job_skills.update([m['job_skill'].lower() for m in semantic_matches])
        missing_skills = [s for s in job_skills if s.lower() not in matched_job_skills]

        # Calculate scores
        total_matches = len(exact_matches) + len(semantic_matches)
        overlap_score = total_matches / len(job_skills) if job_skills else 0.0
        match_percentage = overlap_score * 100

        return {
            'exact_matches': [candidate_lower[em] for em in exact_matches],
            'semantic_matches': semantic_matches,
            'missing_skills': missing_skills,
            'overlap_score': overlap_score,
            'match_percentage': match_percentage,
            'total_matches': total_matches,
            'total_required': len(job_skills)
        }

    def search_jobs(self,
                   profile: ApplicantProfile,
                   n_results: int = 20,
                   filter_location: bool = True,
                   filter_work_type: bool = True) -> List[Dict]:
        """
        Search for matching jobs based on applicant profile

        Args:
            profile: ApplicantProfile object
            n_results: Number of results to return
            filter_location: Whether to filter by preferred locations
            filter_work_type: Whether to filter by preferred work types

        Returns:
            List of matching job dictionaries
        """
        print("\n" + "="*70)
        print("🔍 SEARCHING FOR MATCHING JOBS")
        print("="*70)

        # Create search query
        query = self.create_search_query(profile)
        print(f"\n📝 Search Query:\n{query}\n")

        # Generate embedding
        query_embedding = self.model.encode([query])

        # Search in vector database
        # Request more results initially for filtering
        search_n = n_results * 3 if (filter_location or filter_work_type) else n_results

        results = self.collection.query(
            query_embeddings=query_embedding.tolist(),
            n_results=min(search_n, 1000)  # ChromaDB has limits
        )

        # Process results
        matched_jobs = []

        if not results['ids'][0]:
            print("❌ No jobs found matching your profile")
            return []

        for idx, (job_id, metadata, distance) in enumerate(zip(
            results['ids'][0],
            results['metadatas'][0],
            results['distances'][0]
        )):
            # Apply filters
            if filter_location and profile.preferred_locations:
                if metadata.get('location', '') not in profile.preferred_locations:
                    continue

            if filter_work_type and profile.preferred_work_types:
                if metadata.get('work_type', '') not in profile.preferred_work_types:
                    continue

            # Calculate match score (0-100)
            similarity = 1 - distance
            match_score = similarity * 100

            job_info = {
                'job_id': job_id,
                'title': metadata.get('title', 'N/A'),
                'location': metadata.get('location', 'N/A'),
                'work_type': metadata.get('work_type', 'N/A'),
                'classification': metadata.get('classification', 'N/A'),
                'sub_classification': metadata.get('sub_classification', 'N/A'),
                'salary': metadata.get('salary', 'N/A'),
                'abstract': metadata.get('abstract', 'N/A'),
                'match_score': match_score,
                'similarity': similarity,
                'metadata': metadata  # Store full metadata for skill extraction
            }

            # Add skill overlap if available
            if self.enable_skill_matching:
                job_skills_str = metadata.get('technical_skills', '') or metadata.get('all_skills', '')
                if job_skills_str:
                    job_skills = [s.strip() for s in job_skills_str.split(',') if s.strip()]
                    if job_skills and profile.skills:
                        skill_overlap = self.calculate_skill_overlap(profile.skills, job_skills)
                        job_info['skill_overlap'] = skill_overlap
                        job_info['skill_match_percentage'] = skill_overlap['match_percentage']

            matched_jobs.append(job_info)

            if len(matched_jobs) >= n_results:
                break

        print(f"✓ Found {len(matched_jobs)} matching jobs\n")
        return matched_jobs

    def display_results(self, jobs: List[Dict], show_top: int = 10):
        """
        Display search results in a formatted way

        Args:
            jobs: List of job dictionaries
            show_top: Number of top results to display
        """
        if not jobs:
            print("No jobs to display")
            return

        print("="*70)
        print(f"📋 TOP {min(show_top, len(jobs))} MATCHING JOBS")
        print("="*70)

        for idx, job in enumerate(jobs[:show_top], 1):
            print(f"\n{'─'*70}")
            print(f"#{idx} | Match Score: {job['match_score']:.1f}%", end='')

            # Show skill match if available
            if 'skill_match_percentage' in job:
                print(f" | Skill Match: {job['skill_match_percentage']:.1f}%")
            else:
                print()

            print(f"{'─'*70}")
            print(f"🏢 {job['title']}")
            print(f"📍 {job['location']} | {job['work_type']}")
            print(f"📂 {job['classification']} - {job['sub_classification']}")
            if job['salary'] and job['salary'] != 'N/A':
                print(f"💰 {job['salary']}")

            # Show skill overlap details if available
            if 'skill_overlap' in job:
                overlap = job['skill_overlap']
                if overlap['exact_matches']:
                    print(f"✅ Matching Skills: {', '.join(overlap['exact_matches'][:5])}")
                if overlap['semantic_matches']:
                    print(f"✨ Related Skills: {len(overlap['semantic_matches'])} semantic matches")
                if overlap['missing_skills']:
                    print(f"📚 Skills to Learn: {', '.join(overlap['missing_skills'][:3])}")

            print(f"\n📝 Description:")
            print(f"   {job['abstract'][:200]}...")
            print(f"\n🔗 Job ID: {job['job_id']}")

        if len(jobs) > show_top:
            print(f"\n... and {len(jobs) - show_top} more matching jobs")

    def save_results(self, jobs: List[Dict], filename: str = "matched_jobs.json"):
        """
        Save search results to a JSON file

        Args:
            jobs: List of job dictionaries
            filename: Output filename
        """
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(jobs, f, indent=2, ensure_ascii=False)
        print(f"\n✓ Results saved to: {filename}")

    def get_recommendations_by_skills(self, skills: List[str], n_results: int = 10) -> List[Dict]:
        """
        Quick search based on skills only

        Args:
            skills: List of skill keywords
            n_results: Number of results to return

        Returns:
            List of matching jobs
        """
        query = f"Skills and experience: {', '.join(skills)}"
        query_embedding = self.model.encode([query])

        results = self.collection.query(
            query_embeddings=query_embedding.tolist(),
            n_results=n_results
        )

        matched_jobs = []
        for job_id, metadata, distance in zip(
            results['ids'][0],
            results['metadatas'][0],
            results['distances'][0]
        ):
            similarity = 1 - distance
            matched_jobs.append({
                'job_id': job_id,
                'title': metadata.get('title', 'N/A'),
                'location': metadata.get('location', 'N/A'),
                'classification': metadata.get('classification', 'N/A'),
                'match_score': similarity * 100
            })

        return matched_jobs


def main():
    """
    Main function with example usage
    """
    print("="*70)
    print("JOB SEARCH OPTIMIZER FOR APPLICANTS")
    print("="*70)

    # Initialize the optimizer
    optimizer = JobSearchOptimizer()

    # Example 1: Data Scientist profile
    print("\n" + "="*70)
    print("EXAMPLE 1: Data Scientist Profile")
    print("="*70)

    data_scientist_profile = ApplicantProfile(
        name="Jane Smith",
        skills=[
            "Python", "Machine Learning", "Deep Learning", "TensorFlow",
            "PyTorch", "SQL", "Data Analysis", "Statistics", "scikit-learn"
        ],
        experience_years=5,
        education="Master's in Computer Science",
        job_titles=["Data Scientist", "Machine Learning Engineer", "AI Engineer"],
        preferred_locations=["Melbourne", "Sydney"],
        preferred_work_types=["Full Time"],
        industry_preferences=["Technology", "Finance", "Healthcare"],
        summary="Experienced data scientist with strong background in machine learning and deep learning. Passionate about building AI solutions."
    )

    # Search for jobs
    jobs = optimizer.search_jobs(
        profile=data_scientist_profile,
        n_results=20,
        filter_location=True,
        filter_work_type=True
    )

    # Display top results
    optimizer.display_results(jobs, show_top=5)

    # Save results
    optimizer.save_results(jobs, "data_scientist_matches.json")

    # Example 2: Software Engineer profile
    print("\n\n" + "="*70)
    print("EXAMPLE 2: Software Engineer Profile")
    print("="*70)

    software_engineer_profile = ApplicantProfile(
        name="John Doe",
        skills=[
            "JavaScript", "React", "Node.js", "TypeScript", "Python",
            "AWS", "Docker", "Git", "REST APIs", "MongoDB"
        ],
        experience_years=3,
        education="Bachelor's in Software Engineering",
        job_titles=["Software Engineer", "Full Stack Developer", "Frontend Developer"],
        preferred_locations=["Sydney", "Brisbane"],
        preferred_work_types=["Full Time", "Part Time"],
        summary="Full-stack developer with expertise in modern web technologies and cloud platforms."
    )

    jobs = optimizer.search_jobs(
        profile=software_engineer_profile,
        n_results=15,
        filter_location=True,
        filter_work_type=True
    )

    optimizer.display_results(jobs, show_top=5)
    optimizer.save_results(jobs, "software_engineer_matches.json")

    # Example 3: Quick search by skills only
    print("\n\n" + "="*70)
    print("EXAMPLE 3: Quick Skills-Based Search")
    print("="*70)

    print("\n🔍 Searching for: Digital Marketing skills...")
    marketing_jobs = optimizer.get_recommendations_by_skills(
        skills=["SEO", "Google Analytics", "Content Marketing", "Social Media"],
        n_results=5
    )

    print(f"\n📋 Top {len(marketing_jobs)} Marketing Jobs:")
    for idx, job in enumerate(marketing_jobs, 1):
        print(f"\n{idx}. {job['title']}")
        print(f"   📍 {job['location']} | 📂 {job['classification']}")
        print(f"   Match: {job['match_score']:.1f}%")

    print("\n" + "="*70)
    print("✓ Job search optimization complete!")
    print("="*70)


if __name__ == "__main__":
    main()
