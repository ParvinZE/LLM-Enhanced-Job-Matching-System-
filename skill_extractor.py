#!/usr/bin/env python3
"""
Job Ad Skill and Requirement Extractor
========================================
Uses LLM (via API) and NLP techniques to extract skills, responsibilities,
and requirements from job advertisements.

This addresses SEEK's core task: identifying relevant metadata to improve
matching between job seekers and employers.
"""

import json
import re
from typing import List, Dict, Optional, Set
from dataclasses import dataclass, asdict
from bs4 import BeautifulSoup
import numpy as np
from sentence_transformers import SentenceTransformer
from collections import Counter

# Optional: OpenAI integration (uncomment if using)
# import openai


@dataclass
class JobAdMetadata:
    """Extracted metadata from a job ad"""
    job_id: str
    title: str

    # Extracted fields
    skills: List[str]
    responsibilities: List[str]
    requirements: List[str]

    # Additional metadata
    education_requirements: List[str]
    experience_level: str
    certifications: List[str]
    soft_skills: List[str]
    technical_skills: List[str]

    # Confidence scores
    extraction_confidence: float

    # Original data
    location: str
    classification: str
    work_type: str


class SkillExtractor:
    """
    Extracts skills, responsibilities, and requirements from job ads
    using multiple approaches:
    1. Rule-based extraction (fast, interpretable)
    2. Pattern matching with predefined skill taxonomies
    3. LLM-based extraction (high accuracy, optional)
    """

    def __init__(self, use_llm: bool = False, api_key: Optional[str] = None):
        """
        Initialize the skill extractor

        Args:
            use_llm: Whether to use LLM for extraction (requires API key)
            api_key: OpenAI API key (optional)
        """
        self.use_llm = use_llm

        # Load embedding model for semantic matching
        print("Loading embedding model...")
        self.model = SentenceTransformer('all-MiniLM-L6-v2')

        # Initialize skill taxonomies
        self._init_skill_taxonomies()

        # Initialize pattern matchers
        self._init_patterns()

        if use_llm and api_key:
            # openai.api_key = api_key
            print("LLM extraction enabled")

        print("✓ Skill extractor initialized")

    def _init_skill_taxonomies(self):
        """Initialize predefined skill taxonomies"""

        # Technical skills taxonomy - EXPANDED for diverse domains
        self.technical_skills = {
            # Programming languages
            'python', 'java', 'javascript', 'typescript', 'c++', 'c#', 'ruby',
            'php', 'swift', 'kotlin', 'go', 'rust', 'scala', 'r',

            # Web technologies
            'react', 'angular', 'vue', 'node.js', 'express', 'django', 'flask',
            'spring', 'asp.net', 'html', 'css', 'sass', 'webpack',

            # Data & ML
            'machine learning', 'deep learning', 'tensorflow', 'pytorch',
            'scikit-learn', 'pandas', 'numpy', 'sql', 'nosql', 'mongodb',
            'postgresql', 'mysql', 'spark', 'hadoop', 'kafka',

            # Cloud & DevOps
            'aws', 'azure', 'gcp', 'docker', 'kubernetes', 'jenkins',
            'terraform', 'ansible', 'ci/cd', 'git', 'linux',

            # Mobile
            'ios', 'android', 'react native', 'flutter',

            # Business & Finance
            'financial modeling', 'budgeting', 'forecasting', 'accounting',
            'financial analysis', 'bookkeeping', 'tax preparation', 'auditing',
            'accounts payable', 'accounts receivable', 'payroll', 'quickbooks',
            'sap', 'oracle financials', 'erp', 'financial reporting',

            # Sales & Marketing
            'sales', 'business development', 'crm', 'salesforce', 'hubspot',
            'lead generation', 'cold calling', 'account management',
            'digital marketing', 'seo', 'sem', 'social media marketing',
            'content marketing', 'email marketing', 'google analytics',

            # IT Services
            'managed services', 'it support', 'help desk', 'technical support',
            'network administration', 'system administration', 'cloud services',
            'on-premise', 'hybrid computing', 'infrastructure',

            # Project Management
            'project management', 'agile', 'scrum', 'waterfall', 'kanban',
            'jira', 'confluence', 'ms project', 'risk management',
            'stakeholder management', 'pmp', 'prince2',

            # Data Analysis
            'data analysis', 'statistical analysis', 'excel', 'power bi',
            'tableau', 'data visualization', 'reporting', 'business intelligence',
            'data management', 'data entry', 'database management',

            # Office & Admin
            'microsoft office', 'word', 'powerpoint', 'outlook', 'google workspace',
            'office administration', 'scheduling', 'record keeping',

            # Education & Training
            'curriculum development', 'lesson planning', 'classroom management',
            'training delivery', 'coaching', 'mentoring',

            # Healthcare
            'patient care', 'medical records', 'clinical documentation',
            'healthcare administration', 'nursing', 'first aid', 'cpr',

            # Construction & Trades
            'construction', 'carpentry', 'plumbing', 'electrical work',
            'welding', 'hvac', 'equipment operation', 'safety compliance',
            'blueprint reading', 'building codes',

            # Manufacturing
            'manufacturing', 'production', 'quality control', 'assembly',
            'machine operation', 'lean manufacturing', 'six sigma', 'inventory management',

            # Logistics
            'supply chain', 'logistics', 'warehousing', 'shipping', 'receiving',
            'inventory control', 'forklift operation', 'distribution',

            # Customer Service
            'customer service', 'customer support', 'call center',
            'complaint resolution', 'client relations'
        }

        # Soft skills taxonomy
        self.soft_skills = {
            'communication', 'leadership', 'teamwork', 'problem solving',
            'analytical thinking', 'creativity', 'adaptability', 'time management',
            'collaboration', 'critical thinking', 'decision making', 'presentation',
            'negotiation', 'conflict resolution', 'emotional intelligence'
        }

        # Education levels
        self.education_levels = {
            'phd', 'doctorate', 'master', 'mba', 'bachelor', 'diploma',
            'certificate', 'associate degree', 'undergraduate', 'postgraduate'
        }

        # Certifications
        self.certifications = {
            'aws certified', 'azure certified', 'pmp', 'cissp', 'cfa', 'cpa',
            'scrum master', 'six sigma', 'itil', 'comptia', 'ccna', 'ccie'
        }

    def _init_patterns(self):
        """Initialize regex patterns for extraction"""

        # Responsibility patterns
        self.responsibility_patterns = [
            r'(?:responsibilities|duties|you will)[\s:]+([^\.]+)',
            r'(?:responsible for|accountable for)[\s:]+([^\.]+)',
            r'(?:will be|you\'ll be)[\s:]+([^\.]+)',
        ]

        # Requirement patterns
        self.requirement_patterns = [
            r'(?:requirements|qualifications|must have|essential)[\s:]+([^\.]+)',
            r'(?:require|seeking|looking for)[\s:]+([^\.]+)',
            r'(?:\d+)\+?\s*years?\s+(?:of\s+)?(?:experience|exp)',
        ]

        # Education patterns
        self.education_patterns = [
            r'(?:bachelor|master|phd|degree|diploma)[\s\w]*(?:in|of)\s+([\w\s]+)',
            r'(?:undergraduate|postgraduate)\s+(?:degree|qualification)',
        ]

        # Experience level patterns
        self.experience_patterns = {
            'entry': r'(?:entry level|graduate|junior|0-2 years)',
            'mid': r'(?:mid level|intermediate|3-5 years|2-5 years)',
            'senior': r'(?:senior|5\+ years|5-10 years)',
            'lead': r'(?:lead|principal|staff|10\+ years)',
            'executive': r'(?:executive|director|vp|c-level)'
        }

    def clean_text(self, html_text: str) -> str:
        """Clean HTML and extract text"""
        if not html_text:
            return ""

        soup = BeautifulSoup(html_text, 'html.parser')
        text = soup.get_text(separator=' ')
        text = re.sub(r'\s+', ' ', text).strip()
        return text

    def extract_technical_skills(self, text: str) -> List[str]:
        """Extract technical skills using taxonomy matching"""
        text_lower = text.lower()
        found_skills = []

        for skill in self.technical_skills:
            # Use word boundaries for accurate matching
            pattern = r'\b' + re.escape(skill) + r'\b'
            if re.search(pattern, text_lower, re.IGNORECASE):
                found_skills.append(skill.title())

        return list(set(found_skills))

    def extract_soft_skills(self, text: str) -> List[str]:
        """Extract soft skills"""
        text_lower = text.lower()
        found_skills = []

        for skill in self.soft_skills:
            pattern = r'\b' + re.escape(skill) + r'\b'
            if re.search(pattern, text_lower, re.IGNORECASE):
                found_skills.append(skill.title())

        return list(set(found_skills))

    def extract_responsibilities(self, text: str) -> List[str]:
        """Extract job responsibilities"""
        responsibilities = []

        for pattern in self.responsibility_patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                resp = match.group(1).strip()
                if len(resp) > 10:  # Filter out too short matches
                    responsibilities.append(resp)

        # Also look for bullet points
        bullet_pattern = r'[•\-\*]\s*([^\n•\-\*]+)'
        bullets = re.findall(bullet_pattern, text)

        # Filter bullets that look like responsibilities
        responsibility_keywords = ['develop', 'manage', 'lead', 'coordinate',
                                  'implement', 'design', 'build', 'maintain']
        for bullet in bullets:
            if any(kw in bullet.lower() for kw in responsibility_keywords):
                responsibilities.append(bullet.strip())

        return responsibilities[:10]  # Limit to top 10

    def extract_requirements(self, text: str) -> List[str]:
        """Extract job requirements"""
        requirements = []

        for pattern in self.requirement_patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                req = match.group(1).strip() if match.lastindex else match.group(0)
                if len(req) > 10:
                    requirements.append(req)

        return requirements[:10]

    def extract_education(self, text: str) -> List[str]:
        """Extract education requirements"""
        education = []
        text_lower = text.lower()

        for level in self.education_levels:
            if level in text_lower:
                education.append(level.title())

        for pattern in self.education_patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                education.append(match.group(0))

        return list(set(education))

    def extract_certifications(self, text: str) -> List[str]:
        """Extract certification requirements"""
        text_lower = text.lower()
        found_certs = []

        for cert in self.certifications:
            if cert in text_lower:
                found_certs.append(cert.upper())

        return list(set(found_certs))

    def determine_experience_level(self, text: str) -> str:
        """Determine experience level"""
        text_lower = text.lower()

        for level, pattern in self.experience_patterns.items():
            if re.search(pattern, text_lower):
                return level.title()

        return "Not specified"

    def calculate_confidence(self, metadata: Dict) -> float:
        """
        Calculate extraction confidence based on completeness

        Returns: confidence score 0-1
        """
        scores = []

        # Check if we found skills
        if metadata['skills']:
            scores.append(1.0)
        else:
            scores.append(0.0)

        # Check if we found responsibilities
        if metadata['responsibilities']:
            scores.append(min(len(metadata['responsibilities']) / 5, 1.0))
        else:
            scores.append(0.0)

        # Check if we found requirements
        if metadata['requirements']:
            scores.append(min(len(metadata['requirements']) / 5, 1.0))
        else:
            scores.append(0.0)

        return np.mean(scores)

    def extract_metadata(self, job_ad: Dict) -> JobAdMetadata:
        """
        Main extraction method - extracts all metadata from a job ad

        Args:
            job_ad: Dictionary containing job ad data

        Returns:
            JobAdMetadata object with extracted information
        """
        # Extract and clean text
        title = job_ad.get('title', '')
        content = self.clean_text(job_ad.get('content', ''))
        abstract = job_ad.get('abstract', '')

        full_text = f"{title} {abstract} {content}"

        # Extract all components
        technical_skills = self.extract_technical_skills(full_text)
        soft_skills = self.extract_soft_skills(full_text)
        all_skills = technical_skills + soft_skills

        responsibilities = self.extract_responsibilities(full_text)
        requirements = self.extract_requirements(full_text)
        education = self.extract_education(full_text)
        certifications = self.extract_certifications(full_text)
        experience_level = self.determine_experience_level(full_text)

        # Extract original metadata
        metadata_dict = job_ad.get('metadata', {})
        location = metadata_dict.get('location', {}).get('name', 'Not specified')
        classification = metadata_dict.get('classification', {}).get('name', 'Not specified')
        work_type = metadata_dict.get('workType', {}).get('name', 'Not specified')

        # Create metadata object
        metadata = {
            'skills': all_skills,
            'technical_skills': technical_skills,
            'soft_skills': soft_skills,
            'responsibilities': responsibilities,
            'requirements': requirements,
            'education_requirements': education,
            'certifications': certifications,
            'experience_level': experience_level,
            'location': location,
            'classification': classification,
            'work_type': work_type
        }

        confidence = self.calculate_confidence(metadata)

        return JobAdMetadata(
            job_id=str(job_ad.get('id', '')),
            title=title,
            skills=all_skills,
            responsibilities=responsibilities,
            requirements=requirements,
            education_requirements=education,
            experience_level=experience_level,
            certifications=certifications,
            soft_skills=soft_skills,
            technical_skills=technical_skills,
            extraction_confidence=confidence,
            location=location,
            classification=classification,
            work_type=work_type
        )

    def batch_extract(self, job_ads: List[Dict], max_ads: Optional[int] = None) -> List[JobAdMetadata]:
        """
        Extract metadata from multiple job ads

        Args:
            job_ads: List of job ad dictionaries
            max_ads: Maximum number to process (for testing)

        Returns:
            List of JobAdMetadata objects
        """
        if max_ads:
            job_ads = job_ads[:max_ads]

        results = []
        total = len(job_ads)

        print(f"\nExtracting metadata from {total} job ads...")

        for idx, ad in enumerate(job_ads, 1):
            try:
                metadata = self.extract_metadata(ad)
                results.append(metadata)

                if idx % 100 == 0:
                    print(f"  Processed {idx}/{total} ads...")
            except Exception as e:
                print(f"  ⚠ Error processing ad {ad.get('id', 'unknown')}: {str(e)}")
                continue

        print(f"✓ Extracted metadata from {len(results)} ads")
        return results

    def analyze_skill_distribution(self, metadata_list: List[JobAdMetadata]) -> Dict:
        """Analyze skill distribution across job ads"""
        all_skills = []
        all_technical = []
        all_soft = []

        for meta in metadata_list:
            all_skills.extend(meta.skills)
            all_technical.extend(meta.technical_skills)
            all_soft.extend(meta.soft_skills)

        return {
            'total_unique_skills': len(set(all_skills)),
            'most_common_skills': Counter(all_skills).most_common(20),
            'most_common_technical': Counter(all_technical).most_common(10),
            'most_common_soft': Counter(all_soft).most_common(10),
            'avg_skills_per_ad': np.mean([len(m.skills) for m in metadata_list])
        }


def main():
    """Example usage"""
    print("="*70)
    print("JOB AD SKILL EXTRACTOR - SEEK Case Study")
    print("="*70)

    # Initialize extractor
    extractor = SkillExtractor(use_llm=False)

    # Load sample data
    print("\nLoading job ads...")
    job_ads = []
    with open('ads-50k.json', 'r', encoding='utf-8') as f:
        for idx, line in enumerate(f):
            if idx >= 1000:  # Process first 1000 for demo
                break
            job_ads.append(json.loads(line))

    print(f"Loaded {len(job_ads)} job ads")

    # Extract metadata
    results = extractor.batch_extract(job_ads, max_ads=100)

    # Display sample results
    print("\n" + "="*70)
    print("SAMPLE EXTRACTION RESULTS")
    print("="*70)

    for i, meta in enumerate(results[:3], 1):
        print(f"\n{i}. {meta.title}")
        print(f"   Location: {meta.location} | {meta.work_type}")
        print(f"   Experience: {meta.experience_level}")
        print(f"   Skills ({len(meta.skills)}): {', '.join(meta.skills[:5])}")
        print(f"   Technical: {', '.join(meta.technical_skills[:3])}")
        print(f"   Soft: {', '.join(meta.soft_skills[:3])}")
        print(f"   Education: {', '.join(meta.education_requirements)}")
        print(f"   Confidence: {meta.extraction_confidence:.2f}")

    # Analyze distribution
    print("\n" + "="*70)
    print("SKILL DISTRIBUTION ANALYSIS")
    print("="*70)

    analysis = extractor.analyze_skill_distribution(results)
    print(f"\nTotal unique skills found: {analysis['total_unique_skills']}")
    print(f"Average skills per ad: {analysis['avg_skills_per_ad']:.1f}")

    print("\nTop 10 Most Common Skills:")
    for skill, count in analysis['most_common_skills'][:10]:
        print(f"  {skill}: {count}")

    # Save results
    output_file = 'extracted_metadata_sample.json'
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump([asdict(m) for m in results], f, indent=2)
    print(f"\n✓ Results saved to {output_file}")


if __name__ == "__main__":
    main()
