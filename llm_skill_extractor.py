#!/usr/bin/env python3
"""
LLM-Based Job Ad Skill and Requirement Extractor
=================================================
Uses LLM (Ollama) with structured output to extract skills, responsibilities,
and requirements from job advertisements.

This replaces the rule-based extraction with more accurate LLM-powered extraction.
"""

import json
import subprocess
import re
import requests
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, asdict
from bs4 import BeautifulSoup
import numpy as np
from collections import Counter
from sentence_transformers import SentenceTransformer
import time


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

    # Extraction metadata
    extraction_time: float
    model_used: str
    extraction_method: str = "LLM"


class LLMSkillExtractor:
    """
    Extracts skills, responsibilities, and requirements from job ads
    using LLM (Ollama) with structured JSON output.
    """

    def __init__(self, model_name: str = "llama3.2:3b", temperature: float = 0.1):
        """
        Initialize the LLM skill extractor

        Args:
            model_name: Ollama model to use (e.g., 'llama3.2:3b', 'llama3.2:1b', 'mistral')
            temperature: Temperature for LLM generation (lower = more deterministic)
        """
        self.model_name = model_name
        self.temperature = temperature

        # Load embedding model for confidence scoring
        print("Loading embedding model...")
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')

        # Ensure model is available
        self._ensure_model_available()

        print(f"✓ LLM Skill Extractor initialized (model: {model_name})")

    def _ensure_model_available(self):
        """Check if model is available, download if needed"""
        print(f"Checking for model: {self.model_name}...")

        try:
            result = subprocess.run(
                ['ollama', 'list'],
                capture_output=True,
                text=True,
                timeout=10
            )

            if self.model_name.split(':')[0] not in result.stdout:
                print(f"Downloading {self.model_name}... (this may take a few minutes)")
                subprocess.run(['ollama', 'pull', self.model_name], timeout=600)
                print(f"✓ Model downloaded")
            else:
                print(f"✓ Model available")
        except Exception as e:
            print(f"⚠ Warning: Could not verify Ollama model: {e}")
            print("Make sure Ollama is installed and running")

    def clean_text(self, html_text: str, max_length: int = 3000) -> str:
        """Clean HTML and extract text (optimized for better content extraction)"""
        if not html_text:
            return ""

        # Remove HTML tags and extract text
        soup = BeautifulSoup(html_text, 'html.parser')

        # Remove script and style elements
        for script in soup(["script", "style"]):
            script.decompose()

        # Get text with better spacing
        text = soup.get_text(separator='\n')

        # Clean up whitespace
        lines = (line.strip() for line in text.splitlines())
        text = ' '.join(line for line in lines if line)
        text = re.sub(r'\s+', ' ', text).strip()

        # Truncate if too long, but try to keep complete sentences
        if len(text) > max_length:
            text = text[:max_length]
            # Try to end at a sentence
            last_period = text.rfind('.')
            if last_period > max_length * 0.8:  # Keep at least 80% of text
                text = text[:last_period + 1]
            else:
                text = text + "..."

        return text

    def _call_llm(self, prompt: str, timeout: int = 60) -> str:
        """Call the LLM via ollama HTTP API (faster than subprocess)"""
        try:
            response = requests.post(
                'http://localhost:11434/api/generate',
                json={
                    'model': self.model_name,
                    'prompt': prompt,
                    'stream': False,
                    'options': {
                        'temperature': self.temperature,
                        'num_predict': 1000,  # Limit output length
                    }
                },
                timeout=timeout
            )

            if response.status_code == 200:
                result = response.json()
                return result.get('response', '').strip()
            else:
                print(f"  ⚠ LLM API error: {response.status_code}")
                return ""

        except requests.Timeout:
            print(f"  ⚠ LLM call timed out after {timeout}s")
            return ""
        except Exception as e:
            print(f"  ⚠ Error calling LLM: {e}")
            return ""

    def _parse_json_response(self, response: str) -> Optional[Dict]:
        """Extract and parse JSON from LLM response"""
        try:
            # Try to find JSON block in response
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if json_match:
                json_str = json_match.group(0)
                # Clean up common LLM JSON errors
                json_str = re.sub(r',\s*}', '}', json_str)  # Remove trailing commas
                json_str = re.sub(r',\s*]', ']', json_str)
                result = json.loads(json_str)
                return result
            return None
        except json.JSONDecodeError as e:
            print(f"  ⚠ JSON parse error: {e}")
            return None

    def _create_extraction_prompt(self, title: str, content: str) -> str:
        """Create prompt for LLM extraction (balanced: accurate + fast)"""
        prompt = f"""Extract information from this job advertisement. Return ONLY a JSON object.

Title: {title}

Job Description:
{content}

Find and extract:
1. technical_skills: List ALL technical skills, tools, programming languages, software, frameworks, platforms mentioned (e.g., Python, Java, AWS, Docker, SQL, React)
2. soft_skills: List soft skills like communication, leadership, teamwork, problem-solving
3. responsibilities: List 3-7 key job duties and responsibilities
4. requirements: List experience requirements, qualifications, must-haves
5. education_requirements: List required degrees or education level
6. certifications: List any certifications mentioned (e.g., AWS Certified, PMP, Scrum Master)
7. experience_level: Choose one: "Entry", "Mid", "Senior", "Lead", or "Executive"

Return JSON in this exact format:
{{"technical_skills": ["skill1", "skill2"], "soft_skills": ["skill1", "skill2"], "responsibilities": ["duty1", "duty2"], "requirements": ["req1", "req2"], "education_requirements": ["Bachelor's degree"], "certifications": ["cert1"], "experience_level": "Mid"}}

JSON:"""

        return prompt

    def extract_metadata(self, job_ad: Dict, retry_on_failure: bool = True) -> JobAdMetadata:
        """
        Main extraction method - extracts all metadata from a job ad using LLM

        Args:
            job_ad: Dictionary containing job ad data
            retry_on_failure: Whether to retry once on failure

        Returns:
            JobAdMetadata object with extracted information
        """
        start_time = time.time()

        # Extract and clean text
        title = job_ad.get('title', '')
        content = self.clean_text(job_ad.get('content', ''))
        abstract = job_ad.get('abstract', '')

        # Combine text (prioritize abstract if available)
        if abstract:
            full_text = f"{abstract}\n\n{content}"
        else:
            full_text = content

        # Create prompt
        prompt = self._create_extraction_prompt(title, full_text)

        # Call LLM
        response = self._call_llm(prompt)
        parsed_data = self._parse_json_response(response)

        # Retry once on failure
        if parsed_data is None and retry_on_failure:
            print("  Retrying extraction...")
            response = self._call_llm(prompt)
            parsed_data = self._parse_json_response(response)

        # Extract original metadata
        metadata_dict = job_ad.get('metadata', {})
        # Handle both string and dict formats for metadata
        if isinstance(metadata_dict, str):
            metadata_dict = {}

        # Safely extract nested fields
        location_field = metadata_dict.get('location', {})
        location = location_field.get('name', 'Not specified') if isinstance(location_field, dict) else str(location_field) if location_field else 'Not specified'

        classification_field = metadata_dict.get('classification', {})
        classification = classification_field.get('name', 'Not specified') if isinstance(classification_field, dict) else str(classification_field) if classification_field else 'Not specified'

        work_type_field = metadata_dict.get('workType', {})
        work_type = work_type_field.get('name', 'Not specified') if isinstance(work_type_field, dict) else str(work_type_field) if work_type_field else 'Not specified'

        # If extraction failed, return empty metadata
        if parsed_data is None:
            print(f"  ⚠ Failed to extract metadata for job {job_ad.get('id', 'unknown')}")
            return self._empty_metadata(
                job_ad.get('id', ''),
                title,
                location,
                classification,
                work_type,
                time.time() - start_time
            )

        # Normalize and clean extracted data with safety checks
        def safe_list_extract(data, key):
            """Safely extract and normalize list data"""
            value = data.get(key, [])
            if not value or not isinstance(value, list):
                return []
            return [str(s).strip() for s in value if s]

        technical_skills = safe_list_extract(parsed_data, 'technical_skills')
        soft_skills = safe_list_extract(parsed_data, 'soft_skills')
        responsibilities = safe_list_extract(parsed_data, 'responsibilities')
        requirements = safe_list_extract(parsed_data, 'requirements')
        education = safe_list_extract(parsed_data, 'education_requirements')
        certifications = safe_list_extract(parsed_data, 'certifications')
        experience_level = parsed_data.get('experience_level', 'Not specified') if isinstance(parsed_data.get('experience_level'), str) else 'Not specified'

        # Combine all skills
        all_skills = technical_skills + soft_skills

        # Calculate confidence based on completeness
        confidence = self._calculate_confidence({
            'skills': all_skills,
            'responsibilities': responsibilities,
            'requirements': requirements
        })

        extraction_time = time.time() - start_time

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
            work_type=work_type,
            extraction_time=extraction_time,
            model_used=self.model_name
        )

    def _empty_metadata(self, job_id: str, title: str, location: str,
                       classification: str, work_type: str,
                       extraction_time: float) -> JobAdMetadata:
        """Return empty metadata when extraction fails"""
        return JobAdMetadata(
            job_id=job_id,
            title=title,
            skills=[],
            responsibilities=[],
            requirements=[],
            education_requirements=[],
            experience_level="Not specified",
            certifications=[],
            soft_skills=[],
            technical_skills=[],
            extraction_confidence=0.0,
            location=location,
            classification=classification,
            work_type=work_type,
            extraction_time=extraction_time,
            model_used=self.model_name
        )

    def _calculate_confidence(self, metadata: Dict) -> float:
        """
        Calculate extraction confidence based on completeness

        Returns: confidence score 0-1
        """
        scores = []

        # Check if we found skills
        if metadata['skills']:
            scores.append(min(len(metadata['skills']) / 5, 1.0))
        else:
            scores.append(0.0)

        # Check if we found responsibilities
        if metadata['responsibilities']:
            scores.append(min(len(metadata['responsibilities']) / 5, 1.0))
        else:
            scores.append(0.0)

        # Check if we found requirements
        if metadata['requirements']:
            scores.append(min(len(metadata['requirements']) / 3, 1.0))
        else:
            scores.append(0.0)

        return float(np.mean(scores))

    def batch_extract(self, job_ads: List[Dict], max_ads: Optional[int] = None,
                     save_progress: bool = True,
                     progress_file: str = 'extraction_progress.json') -> List[JobAdMetadata]:
        """
        Extract metadata from multiple job ads

        Args:
            job_ads: List of job ad dictionaries
            max_ads: Maximum number to process (for testing)
            save_progress: Whether to save progress periodically
            progress_file: File to save progress to

        Returns:
            List of JobAdMetadata objects
        """
        if max_ads:
            job_ads = job_ads[:max_ads]

        results = []
        total = len(job_ads)

        print(f"\nExtracting metadata from {total} job ads using LLM...")
        print(f"Model: {self.model_name}")
        print(f"This will take approximately {total * 2 / 60:.1f} minutes")
        print()

        for idx, ad in enumerate(job_ads, 1):
            try:
                print(f"Processing {idx}/{total}: {ad.get('title', 'Unknown')[:50]}...", end=' ')
                metadata = self.extract_metadata(ad)
                results.append(metadata)
                print(f"✓ ({metadata.extraction_time:.1f}s)")

                # Save progress every 10 ads
                if save_progress and idx % 10 == 0:
                    with open(progress_file, 'w', encoding='utf-8') as f:
                        json.dump([asdict(m) for m in results], f, indent=2)
                    print(f"  💾 Progress saved ({idx}/{total})")

            except Exception as e:
                print(f"✗ Error: {str(e)}")
                continue

        print(f"\n✓ Extracted metadata from {len(results)}/{total} ads")

        # Calculate statistics
        avg_time = np.mean([m.extraction_time for m in results])
        avg_confidence = np.mean([m.extraction_confidence for m in results])
        print(f"  Average extraction time: {avg_time:.1f}s")
        print(f"  Average confidence: {avg_confidence:.2f}")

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
            'avg_skills_per_ad': float(np.mean([len(m.skills) for m in metadata_list])),
            'avg_responsibilities_per_ad': float(np.mean([len(m.responsibilities) for m in metadata_list])),
            'avg_requirements_per_ad': float(np.mean([len(m.requirements) for m in metadata_list]))
        }


def main():
    """Example usage"""
    print("="*70)
    print("LLM-BASED JOB AD SKILL EXTRACTOR")
    print("="*70)

    # Initialize extractor
    extractor = LLMSkillExtractor(model_name="llama3.2:3b")

    # Load sample data
    print("\nLoading job ads...")
    job_ads = []
    with open('ads-50k.json', 'r', encoding='utf-8') as f:
        for idx, line in enumerate(f):
            if idx >= 100:  # Load first 100
                break
            job_ads.append(json.loads(line))

    print(f"Loaded {len(job_ads)} job ads")

    # Extract metadata (process only 5 for demo)
    results = extractor.batch_extract(job_ads, max_ads=5)

    # Display sample results
    print("\n" + "="*70)
    print("SAMPLE EXTRACTION RESULTS")
    print("="*70)

    for i, meta in enumerate(results, 1):
        print(f"\n{i}. {meta.title}")
        print(f"   Job ID: {meta.job_id}")
        print(f"   Location: {meta.location} | {meta.work_type}")
        print(f"   Experience: {meta.experience_level}")
        print(f"   Technical Skills ({len(meta.technical_skills)}): {', '.join(meta.technical_skills[:5])}")
        print(f"   Soft Skills ({len(meta.soft_skills)}): {', '.join(meta.soft_skills[:3])}")
        print(f"   Responsibilities ({len(meta.responsibilities)}): ")
        for resp in meta.responsibilities[:3]:
            print(f"     - {resp}")
        print(f"   Requirements ({len(meta.requirements)}): ")
        for req in meta.requirements[:3]:
            print(f"     - {req}")
        print(f"   Education: {', '.join(meta.education_requirements)}")
        print(f"   Certifications: {', '.join(meta.certifications)}")
        print(f"   Confidence: {meta.extraction_confidence:.2f}")
        print(f"   Extraction Time: {meta.extraction_time:.1f}s")

    # Save results
    output_file = 'llm_extracted_metadata_sample.json'
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump([asdict(m) for m in results], f, indent=2)
    print(f"\n✓ Results saved to {output_file}")


if __name__ == "__main__":
    main()
