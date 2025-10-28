#!/usr/bin/env python3
"""
Enhanced AI-Powered Job Matching Chatbot
=========================================
Uses LLM-based skill extraction for both CV parsing AND job listings.
Provides semantic matching with detailed skill overlap analysis.

Key Improvements:
- LLM-based CV parsing
- Semantic skill matching
- Detailed match explanations
- Interactive conversational interface

Usage:
    python ai_job_matcher_enhanced.py
"""

import json
import subprocess
import re
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, asdict
from pathlib import Path
from sentence_transformers import SentenceTransformer
from scipy.spatial.distance import cosine

# Import components
try:
    from job_search_optimizer import JobSearchOptimizer, ApplicantProfile
    OPTIMIZER_AVAILABLE = True
except:
    OPTIMIZER_AVAILABLE = False

try:
    from llm_skill_extractor import LLMSkillExtractor
    LLM_AVAILABLE = True
except:
    LLM_AVAILABLE = False


@dataclass
class CVData:
    """Parsed CV data"""
    raw_text: str
    skills: List[str]
    technical_skills: List[str]
    soft_skills: List[str]
    experience_years: int
    education: str
    job_titles: List[str]
    summary: str
    confidence: float


class EnhancedCVParser:
    """Enhanced CV parser using LLM skill extractor"""

    def __init__(self, model_name: str = "llama3.2:3b"):
        """Initialize CV parser with LLM"""
        if not LLM_AVAILABLE:
            raise ImportError("LLM skill extractor not available")

        self.extractor = LLMSkillExtractor(model_name=model_name)

    def parse_cv(self, cv_text: str) -> CVData:
        """
        Parse CV text and extract structured information

        Args:
            cv_text: Raw CV text

        Returns:
            CVData object with extracted information
        """
        # Clean text
        cv_text = cv_text.strip()
        if len(cv_text) > 4000:
            cv_text = cv_text[:4000] + "..."

        # Create a mock job ad structure for the extractor
        mock_job = {
            'id': 'cv_parse',
            'title': 'CV Analysis',
            'content': f"<html><body>{cv_text}</body></html>",
            'abstract': ''
        }

        # Extract using LLM
        try:
            result = self.extractor.extract_metadata(mock_job)

            return CVData(
                raw_text=cv_text,
                skills=result.skills,
                technical_skills=result.technical_skills,
                soft_skills=result.soft_skills,
                experience_years=self._extract_years(cv_text, result),
                education=result.education_requirements[0] if result.education_requirements else 'Not specified',
                job_titles=self._extract_job_titles(cv_text),
                summary=self._create_summary(result),
                confidence=result.extraction_confidence
            )

        except Exception as e:
            print(f"⚠ Error parsing CV: {e}")
            return self._fallback_parse(cv_text)

    def _extract_years(self, cv_text: str, result) -> int:
        """Extract years of experience"""
        # Try to find in CV text
        exp_match = re.search(r'(\d+)\s*(?:\+)?\s*years?\s+(?:of\s+)?experience', cv_text, re.IGNORECASE)
        if exp_match:
            return int(exp_match.group(1))

        # Estimate from experience level
        level_to_years = {
            'entry': 1,
            'mid': 3,
            'senior': 7,
            'lead': 10,
            'executive': 15
        }

        level = result.experience_level.lower()
        for key, years in level_to_years.items():
            if key in level:
                return years

        return 0

    def _extract_job_titles(self, cv_text: str) -> List[str]:
        """Extract job titles from CV"""
        titles = []
        common_titles = [
            'engineer', 'developer', 'scientist', 'analyst', 'manager',
            'director', 'consultant', 'designer', 'specialist', 'coordinator'
        ]

        for title in common_titles:
            pattern = r'(\w+\s+)?' + re.escape(title)
            matches = re.finditer(pattern, cv_text, re.IGNORECASE)
            for match in matches:
                titles.append(match.group(0).title())

        return list(set(titles))[:5]

    def _create_summary(self, result) -> str:
        """Create summary from extraction result"""
        parts = []

        if result.experience_level and result.experience_level != "Not specified":
            parts.append(f"{result.experience_level} professional")

        if result.technical_skills:
            top_skills = result.technical_skills[:3]
            parts.append(f"with expertise in {', '.join(top_skills)}")

        if not parts:
            parts.append("Professional with diverse skills")

        return ' '.join(parts)

    def _fallback_parse(self, cv_text: str) -> CVData:
        """Fallback parsing if LLM fails"""
        exp_match = re.search(r'(\d+)\s*(?:\+)?\s*years?\s+(?:of\s+)?experience', cv_text, re.IGNORECASE)
        experience_years = int(exp_match.group(1)) if exp_match else 0

        education = "Not specified"
        for edu_term in ['PhD', 'Doctorate', 'Master', 'Bachelor', 'MBA', 'Degree']:
            if edu_term.lower() in cv_text.lower():
                education = edu_term
                break

        common_skills = ['python', 'java', 'sql', 'javascript', 'react', 'aws',
                        'machine learning', 'data analysis', 'project management']
        skills = [skill.title() for skill in common_skills if skill in cv_text.lower()]

        return CVData(
            raw_text=cv_text,
            skills=skills,
            technical_skills=skills,
            soft_skills=[],
            experience_years=experience_years,
            education=education,
            job_titles=[],
            summary="Skills and experience extracted from CV",
            confidence=0.5
        )


class SkillMatcher:
    """Semantic skill matching using embeddings"""

    def __init__(self, model_name: str = 'all-MiniLM-L6-v2'):
        self.model = SentenceTransformer(model_name)

    def calculate_skill_overlap(self, candidate_skills: List[str],
                                job_skills: List[str]) -> Dict:
        """
        Calculate semantic skill overlap

        Returns:
            Dictionary with overlap analysis
        """
        if not candidate_skills or not job_skills:
            return {
                'exact_matches': [],
                'semantic_matches': [],
                'missing_skills': job_skills,
                'overlap_score': 0.0
            }

        # Exact matches
        candidate_set = set(s.lower() for s in candidate_skills)
        job_set = set(s.lower() for s in job_skills)
        exact_matches = list(candidate_set & job_set)

        # Semantic matches
        semantic_matches = []
        candidate_remaining = [s for s in candidate_skills if s.lower() not in exact_matches]
        job_remaining = [s for s in job_skills if s.lower() not in exact_matches]

        if candidate_remaining and job_remaining:
            # Compute similarity matrix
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

        # Missing skills
        matched_job_skills = set(exact_matches)
        matched_job_skills.update([m['job_skill'].lower() for m in semantic_matches])
        missing_skills = [s for s in job_skills if s.lower() not in matched_job_skills]

        # Calculate overlap score
        total_matches = len(exact_matches) + len(semantic_matches)
        overlap_score = total_matches / len(job_skills) if job_skills else 0.0

        return {
            'exact_matches': exact_matches,
            'semantic_matches': semantic_matches,
            'missing_skills': missing_skills,
            'overlap_score': overlap_score,
            'total_matches': total_matches,
            'total_required': len(job_skills)
        }


class EnhancedAIJobMatcher:
    """Enhanced AI job matching with semantic analysis"""

    def __init__(self):
        """Initialize the enhanced job matcher"""
        print("\nInitializing Enhanced AI Job Matcher...")

        # Initialize CV parser
        if LLM_AVAILABLE:
            self.cv_parser = EnhancedCVParser()
            print("✓ LLM-based CV parser loaded")
        else:
            print("✗ LLM not available - please install requirements")
            self.cv_parser = None

        # Initialize skill matcher
        self.skill_matcher = SkillMatcher()
        print("✓ Semantic skill matcher loaded")

        # Initialize job optimizer
        if OPTIMIZER_AVAILABLE:
            try:
                self.optimizer = JobSearchOptimizer()
                print("✓ Job search optimizer loaded")
            except Exception as e:
                print(f"⚠ Could not load job database: {e}")
                self.optimizer = None
        else:
            self.optimizer = None

        self.current_cv_data = None
        self.last_search_results = None

    def welcome(self):
        """Display welcome message"""
        print("\n" + "="*70)
        print("🤖 ENHANCED AI JOB MATCHING ASSISTANT")
        print("="*70)
        print("\nHello! I'm your enhanced AI job matching assistant.")
        print("I use advanced semantic analysis to find jobs that match your skills.")
        print("\nFeatures:")
        print("  • LLM-based CV parsing")
        print("  • Semantic skill matching")
        print("  • Detailed match explanations")
        print("  • Interactive skill gap analysis")
        print("\nCommands:")
        print("  • Paste your CV or describe your skills")
        print("  • 'search' - Find matching jobs")
        print("  • 'details #N' - See details for job #N")
        print("  • 'skills #N' - See skill overlap for job #N")
        print("  • 'quit' - Exit")
        print("="*70 + "\n")

    def chat(self):
        """Main conversational loop"""
        self.welcome()

        while True:
            try:
                user_input = input("You: ").strip()

                if not user_input:
                    continue

                if user_input.lower() in ['quit', 'exit', 'bye']:
                    print("\n🤖 Assistant: Thank you for using the Enhanced AI Job Matcher. Good luck!")
                    break

                response = self.process_input(user_input)
                print(f"\n🤖 Assistant: {response}\n")

            except KeyboardInterrupt:
                print("\n\n👋 Goodbye!")
                break
            except Exception as e:
                print(f"\n⚠ Error: {e}")

    def process_input(self, user_input: str) -> str:
        """Process user input and generate response"""

        # Check for skill overlap analysis
        if 'skills' in user_input.lower() and '#' in user_input:
            return self.show_skill_overlap(user_input)

        # Check for job details
        if ('details' in user_input.lower() or 'tell me more' in user_input.lower()) and '#' in user_input:
            return self.show_job_details(user_input)

        # Check for search command
        if 'search' in user_input.lower() or 'find jobs' in user_input.lower():
            return self.search_jobs()

        # Check if this looks like CV text
        if len(user_input) > 200 or any(keyword in user_input.lower()
                                        for keyword in ['experience', 'education', 'skills', 'worked as', 'cv', 'resume']):
            return self.process_cv(user_input)

        # Check if describing skills
        if any(keyword in user_input.lower()
               for keyword in ['know', 'skill', 'good at', 'proficient', 'experienced in']):
            return self.process_skills_description(user_input)

        # Default response
        return ("Please share your CV or tell me about your skills and experience.\n"
                "I'll use advanced semantic analysis to find the best matching jobs for you!")

    def process_cv(self, cv_text: str) -> str:
        """Process CV text and extract information"""
        if not self.cv_parser:
            return "⚠ CV parsing not available. Please install required dependencies."

        print("\n📄 Analyzing your CV with LLM...")

        # Parse CV
        self.current_cv_data = self.cv_parser.parse_cv(cv_text)

        # Display extracted information
        response = "✓ CV analyzed successfully!\n\n"
        response += "**Extracted Information:**\n"
        response += f"• Technical Skills: {', '.join(self.current_cv_data.technical_skills[:8])}\n"
        response += f"• Soft Skills: {', '.join(self.current_cv_data.soft_skills[:5])}\n"
        response += f"• Experience: {self.current_cv_data.experience_years} years ({self.current_cv_data.summary})\n"
        response += f"• Education: {self.current_cv_data.education}\n"
        response += f"• Confidence: {self.current_cv_data.confidence:.1%}\n"

        # Automatically search for jobs
        if self.optimizer:
            response += "\n🔍 Searching for matching jobs...\n"
            response += self.search_jobs()
        else:
            response += "\n⚠ Job database not available. Please run create_vector_database_enhanced.py first."

        return response

    def process_skills_description(self, description: str) -> str:
        """Process a skills description"""
        if not self.cv_parser:
            return "⚠ Skill parsing not available"

        cv_data = self.cv_parser.parse_cv(f"Professional Profile:\n{description}")
        self.current_cv_data = cv_data

        response = "✓ Got it! Here's what I understood:\n\n"
        response += f"• Skills: {', '.join(cv_data.technical_skills + cv_data.soft_skills)}\n"
        response += f"• Experience Level: ~{cv_data.experience_years} years\n\n"

        if self.optimizer:
            response += self.search_jobs()

        return response

    def search_jobs(self) -> str:
        """Search for matching jobs with semantic analysis"""
        if not self.current_cv_data:
            return "Please share your CV or skills first."

        if not self.optimizer:
            return "Job search not available. Please create the vector database first."

        print("🔍 Performing semantic job search...")

        # Create applicant profile
        profile = ApplicantProfile(
            name="Job Seeker",
            skills=self.current_cv_data.skills,
            experience_years=self.current_cv_data.experience_years,
            education=self.current_cv_data.education,
            job_titles=self.current_cv_data.job_titles,
            preferred_locations=[],
            preferred_work_types=[],
            summary=self.current_cv_data.summary
        )

        # Search
        try:
            results = self.optimizer.search_jobs(profile, n_results=15, filter_location=False, filter_work_type=False)
            self.last_search_results = results

            if not results:
                return "No matching jobs found. Try broadening your search."

            # Format results with skill matching
            response = f"✓ Found {len(results)} matching jobs!\n\n"
            response += "**TOP 5 MATCHES** (with skill overlap):\n\n"

            for i, job in enumerate(results[:5], 1):
                # Get job skills from metadata (if available)
                job_skills_str = job.get('metadata', {}).get('technical_skills', '')
                job_skills = [s.strip() for s in job_skills_str.split(',') if s.strip()] if job_skills_str else []

                # Calculate skill overlap if skills available
                if job_skills:
                    overlap = self.skill_matcher.calculate_skill_overlap(
                        self.current_cv_data.technical_skills,
                        job_skills
                    )
                    skill_match = overlap['overlap_score']
                else:
                    skill_match = 0.0

                response += f"{i}. **{job['title']}**\n"
                response += f"   📍 {job.get('location', 'Not specified')} | 💼 {job.get('work_type', 'Full Time')}\n"
                response += f"   📊 Overall Match: {job['match_score']:.0f}%\n"

                if skill_match > 0:
                    response += f"   💡 Skill Match: {skill_match:.0%}\n"

                response += "\n"

            response += "\n💡 Commands:\n"
            response += "  • 'details #N' - See full job description\n"
            response += "  • 'skills #N' - See detailed skill overlap analysis\n"
            response += "  • 'search' - Search again\n"

            return response

        except Exception as e:
            return f"⚠ Error searching jobs: {str(e)}"

    def show_skill_overlap(self, user_input: str) -> str:
        """Show detailed skill overlap analysis"""
        if not self.last_search_results or not self.current_cv_data:
            return "No search results available."

        # Extract job number
        match = re.search(r'#?(\d+)', user_input)
        if not match:
            return "Please specify a job number (e.g., 'skills #2')"

        job_num = int(match.group(1))
        if job_num < 1 or job_num > len(self.last_search_results):
            return f"Invalid job number. Please choose 1-{len(self.last_search_results)}."

        job = self.last_search_results[job_num - 1]

        # Get job skills
        job_skills_str = job.get('metadata', {}).get('technical_skills', '')
        job_skills = [s.strip() for s in job_skills_str.split(',') if s.strip()] if job_skills_str else []

        if not job_skills:
            return f"No skill information available for '{job['title']}'"

        # Calculate overlap
        overlap = self.skill_matcher.calculate_skill_overlap(
            self.current_cv_data.technical_skills,
            job_skills
        )

        # Format response
        response = f"\n**Skill Analysis for: {job['title']}**\n\n"
        response += f"📊 Overall Skill Match: {overlap['overlap_score']:.0%}\n"
        response += f"   ({overlap['total_matches']}/{overlap['total_required']} required skills)\n\n"

        if overlap['exact_matches']:
            response += f"✅ **Exact Matches** ({len(overlap['exact_matches'])}):\n"
            for skill in overlap['exact_matches']:
                response += f"   • {skill.title()}\n"
            response += "\n"

        if overlap['semantic_matches']:
            response += f"✨ **Semantic Matches** ({len(overlap['semantic_matches'])}):\n"
            for match in overlap['semantic_matches'][:5]:
                response += f"   • Your '{match['candidate_skill']}' matches '{match['job_skill']}' ({match['similarity']:.0%})\n"
            response += "\n"

        if overlap['missing_skills']:
            response += f"❌ **Skills to Develop** ({len(overlap['missing_skills'])}):\n"
            for skill in overlap['missing_skills'][:8]:
                response += f"   • {skill}\n"
            response += "\n"

        # Recommendation
        if overlap['overlap_score'] >= 0.7:
            response += "💡 **Recommendation**: Strong match! You should apply.\n"
        elif overlap['overlap_score'] >= 0.5:
            response += "💡 **Recommendation**: Good match. Highlight transferable skills in application.\n"
        else:
            response += "💡 **Recommendation**: Consider if you can quickly learn the missing skills.\n"

        return response

    def show_job_details(self, user_input: str) -> str:
        """Show detailed job information"""
        if not self.last_search_results:
            return "No search results available."

        match = re.search(r'#?(\d+)', user_input)
        if not match:
            return "Please specify a job number (e.g., 'details #2')"

        job_num = int(match.group(1))
        if job_num < 1 or job_num > len(self.last_search_results):
            return f"Invalid job number. Please choose 1-{len(self.last_search_results)}."

        job = self.last_search_results[job_num - 1]

        response = f"\n**{job['title']}**\n\n"
        response += f"📍 Location: {job.get('location', 'Not specified')}\n"
        response += f"💼 Work Type: {job.get('work_type', 'Full Time')}\n"
        response += f"📊 Match Score: {job['match_score']:.0f}%\n"
        response += f"🏢 Classification: {job.get('classification', 'Not specified')}\n\n"

        if 'abstract' in job and job['abstract']:
            response += f"**Description**:\n{job['abstract'][:400]}...\n\n"

        response += f"🔗 Job ID: {job['job_id']}\n"

        return response


def main():
    """Main entry point"""
    try:
        matcher = EnhancedAIJobMatcher()
        matcher.chat()
    except KeyboardInterrupt:
        print("\n\n👋 Goodbye!")
    except Exception as e:
        print(f"\n⚠ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
