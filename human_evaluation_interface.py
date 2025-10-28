#!/usr/bin/env python3
"""
Human-in-the-Loop Evaluation Interface
=======================================
Interactive CLI tool for human evaluation of extraction quality.
Allows users to review and correct extractions, creating a gold standard test set.
"""

import json
import os
from typing import List, Dict, Optional
from dataclasses import dataclass, asdict
from datetime import datetime


@dataclass
class HumanAnnotation:
    """Human-corrected annotation"""
    job_id: str
    job_title: str
    annotator_id: str
    timestamp: str

    # Corrected fields
    technical_skills: List[str]
    soft_skills: List[str]
    responsibilities: List[str]
    requirements: List[str]
    education_requirements: List[str]
    certifications: List[str]
    experience_level: str

    # Meta information
    time_spent_seconds: float
    notes: str
    difficulty: str  # "easy", "medium", "hard"


class HumanEvaluationInterface:
    """
    Interactive interface for human evaluation of extraction results
    """

    def __init__(self, output_file: str = 'human_annotations.json'):
        self.output_file = output_file
        self.annotations = []
        self.load_existing_annotations()

    def load_existing_annotations(self):
        """Load existing annotations if available"""
        if os.path.exists(self.output_file):
            try:
                with open(self.output_file, 'r', encoding='utf-8') as f:
                    self.annotations = json.load(f)
                print(f"✓ Loaded {len(self.annotations)} existing annotations")
            except Exception as e:
                print(f"⚠ Could not load existing annotations: {e}")
                self.annotations = []

    def save_annotations(self):
        """Save annotations to file"""
        with open(self.output_file, 'w', encoding='utf-8') as f:
            json.dump(self.annotations, f, indent=2, ensure_ascii=False)
        print(f"✓ Saved {len(self.annotations)} annotations to {self.output_file}")

    def clear_screen(self):
        """Clear terminal screen"""
        os.system('cls' if os.name == 'nt' else 'clear')

    def print_section(self, title: str, width: int = 70):
        """Print a section header"""
        print(f"\n{'='*width}")
        print(f"{title.center(width)}")
        print(f"{'='*width}\n")

    def display_job_ad(self, job_ad: Dict):
        """Display job ad content"""
        print(f"Job Title: {job_ad.get('title', 'N/A')}")
        print(f"Job ID: {job_ad.get('id', 'N/A')}")

        # Display metadata if available
        metadata = job_ad.get('metadata', {})
        location = metadata.get('location', {}).get('name', 'N/A')
        classification = metadata.get('classification', {}).get('name', 'N/A')
        work_type = metadata.get('workType', {}).get('name', 'N/A')

        print(f"Location: {location}")
        print(f"Classification: {classification}")
        print(f"Work Type: {work_type}")

        # Display abstract
        abstract = job_ad.get('abstract', '')
        if abstract:
            print(f"\nAbstract:")
            print(f"{abstract[:500]}...")

    def display_extracted_data(self, extracted: Dict):
        """Display LLM-extracted data"""
        print("\n--- EXTRACTED DATA (from LLM) ---")
        print(f"\nTechnical Skills ({len(extracted.get('technical_skills', []))}): ")
        for skill in extracted.get('technical_skills', []):
            print(f"  • {skill}")

        print(f"\nSoft Skills ({len(extracted.get('soft_skills', []))}): ")
        for skill in extracted.get('soft_skills', []):
            print(f"  • {skill}")

        print(f"\nResponsibilities ({len(extracted.get('responsibilities', []))}): ")
        for resp in extracted.get('responsibilities', [])[:5]:
            print(f"  • {resp}")

        print(f"\nRequirements ({len(extracted.get('requirements', []))}): ")
        for req in extracted.get('requirements', [])[:5]:
            print(f"  • {req}")

        print(f"\nEducation: {', '.join(extracted.get('education_requirements', []))}")
        print(f"Certifications: {', '.join(extracted.get('certifications', []))}")
        print(f"Experience Level: {extracted.get('experience_level', 'N/A')}")

    def get_user_input_list(self, prompt: str, current_values: List[str] = None) -> List[str]:
        """Get comma-separated list input from user"""
        if current_values:
            print(f"\nCurrent: {', '.join(current_values)}")

        print(f"\n{prompt}")
        print("(Enter items separated by commas, or press Enter to keep current)")
        print("(Type 'none' to clear all)")

        user_input = input("> ").strip()

        if not user_input:
            return current_values or []
        elif user_input.lower() == 'none':
            return []
        else:
            return [item.strip() for item in user_input.split(',') if item.strip()]

    def get_user_input_text(self, prompt: str, current_value: str = "") -> str:
        """Get text input from user"""
        if current_value:
            print(f"\nCurrent: {current_value}")

        print(f"\n{prompt}")
        print("(Press Enter to keep current)")

        user_input = input("> ").strip()
        return user_input if user_input else current_value

    def annotate_single(self, job_ad: Dict, extracted: Dict, annotator_id: str) -> Optional[HumanAnnotation]:
        """
        Annotate a single job ad

        Args:
            job_ad: Original job ad dictionary
            extracted: Extracted data from LLM
            annotator_id: ID of the annotator

        Returns:
            HumanAnnotation object or None if skipped
        """
        start_time = datetime.now()

        self.clear_screen()
        self.print_section("HUMAN EVALUATION INTERFACE")

        # Display job ad
        self.display_job_ad(job_ad)

        # Display extracted data
        self.display_extracted_data(extracted)

        # Ask if user wants to proceed
        print("\n" + "="*70)
        proceed = input("\nReview this extraction? (y/n/q to quit): ").strip().lower()

        if proceed == 'q':
            return None
        elif proceed != 'y':
            return None

        self.clear_screen()
        self.print_section("CORRECT THE EXTRACTION")

        print("Please review and correct each field.")
        print("Press Enter to keep the current value, or type new values.\n")

        # Get corrected data
        technical_skills = self.get_user_input_list(
            "Technical Skills (comma-separated):",
            extracted.get('technical_skills', [])
        )

        soft_skills = self.get_user_input_list(
            "Soft Skills (comma-separated):",
            extracted.get('soft_skills', [])
        )

        responsibilities = self.get_user_input_list(
            "Responsibilities (comma-separated):",
            extracted.get('responsibilities', [])
        )

        requirements = self.get_user_input_list(
            "Requirements (comma-separated):",
            extracted.get('requirements', [])
        )

        education = self.get_user_input_list(
            "Education Requirements (comma-separated):",
            extracted.get('education_requirements', [])
        )

        certifications = self.get_user_input_list(
            "Certifications (comma-separated):",
            extracted.get('certifications', [])
        )

        experience_level = self.get_user_input_text(
            "Experience Level (Entry/Mid/Senior/Lead/Executive):",
            extracted.get('experience_level', 'Not specified')
        )

        # Get difficulty rating
        print("\nHow difficult was this annotation?")
        difficulty = input("(easy/medium/hard): ").strip().lower()
        if difficulty not in ['easy', 'medium', 'hard']:
            difficulty = 'medium'

        # Get notes
        notes = input("\nAny notes or comments? (optional): ").strip()

        # Calculate time spent
        end_time = datetime.now()
        time_spent = (end_time - start_time).total_seconds()

        # Create annotation
        annotation = HumanAnnotation(
            job_id=str(job_ad.get('id', '')),
            job_title=job_ad.get('title', ''),
            annotator_id=annotator_id,
            timestamp=datetime.now().isoformat(),
            technical_skills=technical_skills,
            soft_skills=soft_skills,
            responsibilities=responsibilities,
            requirements=requirements,
            education_requirements=education,
            certifications=certifications,
            experience_level=experience_level,
            time_spent_seconds=time_spent,
            notes=notes,
            difficulty=difficulty
        )

        print(f"\n✓ Annotation complete! Time spent: {time_spent:.1f}s")
        return annotation

    def batch_annotate(self, job_ads: List[Dict], extracted_data: List[Dict],
                      annotator_id: str = "default", max_annotations: int = 10):
        """
        Annotate multiple job ads

        Args:
            job_ads: List of job ad dictionaries
            extracted_data: List of extracted data dictionaries
            annotator_id: ID of the annotator
            max_annotations: Maximum number to annotate in this session
        """
        print("="*70)
        print("BATCH ANNOTATION SESSION")
        print("="*70)
        print(f"\nAnnotator ID: {annotator_id}")
        print(f"Jobs to annotate: {min(len(job_ads), max_annotations)}")
        print(f"Existing annotations: {len(self.annotations)}")
        print()

        # Match job ads with extracted data by ID
        extracted_by_id = {str(e.get('job_id', '')): e for e in extracted_data}

        annotated_count = 0

        for i, job_ad in enumerate(job_ads):
            if annotated_count >= max_annotations:
                print(f"\nReached maximum annotations ({max_annotations})")
                break

            job_id = str(job_ad.get('id', ''))

            # Check if already annotated
            if any(a['job_id'] == job_id for a in self.annotations):
                print(f"Skipping job {job_id} (already annotated)")
                continue

            # Get extracted data
            extracted = extracted_by_id.get(job_id)
            if not extracted:
                print(f"⚠ No extracted data for job {job_id}, skipping")
                continue

            # Annotate
            print(f"\n{'='*70}")
            print(f"Progress: {annotated_count + 1}/{max_annotations}")
            print(f"{'='*70}")

            annotation = self.annotate_single(job_ad, extracted, annotator_id)

            if annotation is None:
                print("\nSession ended by user")
                break

            # Save annotation
            self.annotations.append(asdict(annotation))
            annotated_count += 1

            # Save progress
            self.save_annotations()
            print(f"Progress saved ({len(self.annotations)} total annotations)")

            # Ask to continue
            if annotated_count < max_annotations:
                continue_session = input("\nContinue to next job? (y/n): ").strip().lower()
                if continue_session != 'y':
                    break

        print(f"\n{'='*70}")
        print("ANNOTATION SESSION COMPLETE")
        print(f"{'='*70}")
        print(f"\nAnnotated in this session: {annotated_count}")
        print(f"Total annotations: {len(self.annotations)}")
        print(f"Saved to: {self.output_file}")

    def export_gold_standard(self, output_file: str = 'gold_standard_test_set.json'):
        """Export annotations as gold standard test set"""
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(self.annotations, f, indent=2, ensure_ascii=False)
        print(f"✓ Gold standard test set exported to {output_file}")

    def show_statistics(self):
        """Show statistics about annotations"""
        if not self.annotations:
            print("No annotations yet")
            return

        print("\n" + "="*70)
        print("ANNOTATION STATISTICS")
        print("="*70)

        print(f"\nTotal annotations: {len(self.annotations)}")

        # Annotators
        annotators = set(a['annotator_id'] for a in self.annotations)
        print(f"Number of annotators: {len(annotators)}")
        print(f"Annotators: {', '.join(annotators)}")

        # Average time
        avg_time = sum(a['time_spent_seconds'] for a in self.annotations) / len(self.annotations)
        print(f"\nAverage time per annotation: {avg_time:.1f}s")

        # Difficulty distribution
        difficulties = [a['difficulty'] for a in self.annotations]
        print(f"\nDifficulty distribution:")
        for diff in ['easy', 'medium', 'hard']:
            count = difficulties.count(diff)
            print(f"  {diff}: {count} ({count/len(difficulties)*100:.1f}%)")

        # Average items per category
        avg_tech = sum(len(a['technical_skills']) for a in self.annotations) / len(self.annotations)
        avg_soft = sum(len(a['soft_skills']) for a in self.annotations) / len(self.annotations)
        avg_resp = sum(len(a['responsibilities']) for a in self.annotations) / len(self.annotations)
        avg_req = sum(len(a['requirements']) for a in self.annotations) / len(self.annotations)

        print(f"\nAverage items per annotation:")
        print(f"  Technical skills: {avg_tech:.1f}")
        print(f"  Soft skills: {avg_soft:.1f}")
        print(f"  Responsibilities: {avg_resp:.1f}")
        print(f"  Requirements: {avg_req:.1f}")


def main():
    """Example usage"""
    print("="*70)
    print("HUMAN EVALUATION INTERFACE")
    print("="*70)

    # Initialize interface
    interface = HumanEvaluationInterface(output_file='human_annotations.json')

    # Show instructions
    print("\nThis tool allows you to review and correct LLM extractions.")
    print("You can create a gold standard test set for evaluation.")
    print()

    # Load job ads and extracted data
    print("Loading sample data...")

    try:
        # Load first few job ads
        job_ads = []
        with open('ads-50k.json', 'r', encoding='utf-8') as f:
            for i, line in enumerate(f):
                if i >= 10:  # Load 10 for demo
                    break
                job_ads.append(json.loads(line))

        # For demo, create mock extracted data
        # In real usage, you'd load from your LLM extraction results
        extracted_data = []
        for ad in job_ads:
            extracted_data.append({
                'job_id': str(ad.get('id', '')),
                'technical_skills': ['Python', 'SQL'],  # Mock data
                'soft_skills': ['Communication'],
                'responsibilities': ['Develop software'],
                'requirements': ['3 years experience'],
                'education_requirements': ["Bachelor's degree"],
                'certifications': [],
                'experience_level': 'Mid'
            })

        print(f"✓ Loaded {len(job_ads)} job ads")

        # Get annotator ID
        annotator_id = input("\nEnter your annotator ID (e.g., your name): ").strip()
        if not annotator_id:
            annotator_id = "anonymous"

        # Ask how many to annotate
        try:
            max_annotations = int(input("How many jobs would you like to annotate? (1-10): "))
            max_annotations = min(max(1, max_annotations), 10)
        except:
            max_annotations = 3

        # Run annotation session
        interface.batch_annotate(
            job_ads=job_ads,
            extracted_data=extracted_data,
            annotator_id=annotator_id,
            max_annotations=max_annotations
        )

        # Show statistics
        interface.show_statistics()

        # Export gold standard
        export = input("\nExport as gold standard test set? (y/n): ").strip().lower()
        if export == 'y':
            interface.export_gold_standard()

    except FileNotFoundError:
        print("⚠ ads-50k.json not found. Please provide job ads file.")
        print("\nDemo mode - showing interface capabilities:")
        interface.show_statistics()


if __name__ == "__main__":
    main()
