#!/usr/bin/env python3
"""
Enhanced SEEK Job Listings Vector Database Creator with LLM Extraction
=======================================================================
This enhanced version integrates LLM-based skill extraction to create
a more accurate and semantic-rich vector database.

Key Improvements:
- Uses LLM to extract skills, requirements, responsibilities
- Creates embeddings from both raw content AND extracted metadata
- Stores extracted metadata for better filtering
- Provides richer semantic search capabilities

Usage:
    python create_vector_database_enhanced.py

Requirements:
    pip install sentence-transformers chromadb beautifulsoup4 lxml
"""

import json
import os
from typing import List, Dict
import numpy as np
from sentence_transformers import SentenceTransformer
import chromadb
import re
from bs4 import BeautifulSoup
from dataclasses import asdict

# Suppress tokenizer parallelism warning
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# Import LLM extractor
try:
    from llm_skill_extractor import LLMSkillExtractor
    LLM_AVAILABLE = True
except ImportError:
    print("⚠ LLM extractor not available - using basic extraction only")
    LLM_AVAILABLE = False


class EnhancedJobListingVectorDB:
    """
    Enhanced vector database with LLM-based skill extraction
    """

    def __init__(self, collection_name: str = "job_listings_enhanced",
                 model_name: str = "all-MiniLM-L6-v2",
                 persist_directory: str = "./chroma_db",
                 use_llm_extraction: bool = True,
                 llm_model: str = "llama3.2:3b"):
        """
        Initialize the enhanced vector database

        Args:
            collection_name: Name of the collection in the vector DB
            model_name: Sentence transformer model for embeddings
            persist_directory: Directory to persist the database
            use_llm_extraction: Whether to use LLM for skill extraction
            llm_model: LLM model name for extraction
        """
        print("="*70)
        print("ENHANCED JOB LISTING VECTOR DATABASE")
        print("="*70)

        # Initialize the embedding model
        print(f"\nLoading embedding model: {model_name}...")
        self.model = SentenceTransformer(model_name)
        print("✓ Embedding model loaded")

        # Initialize LLM extractor if requested
        self.use_llm = use_llm_extraction and LLM_AVAILABLE
        if self.use_llm:
            print(f"\nInitializing LLM extractor: {llm_model}...")
            self.llm_extractor = LLMSkillExtractor(model_name=llm_model)
            print("✓ LLM extractor ready")
        else:
            self.llm_extractor = None
            if use_llm_extraction and not LLM_AVAILABLE:
                print("⚠ LLM extraction requested but not available")

        # Initialize ChromaDB client with persistence
        print(f"\nConnecting to ChromaDB: {persist_directory}...")
        self.client = chromadb.PersistentClient(path=persist_directory)

        # Create or get collection
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"description": "Enhanced job listings with LLM extraction"}
        )

        print(f"✓ Vector database initialized: {collection_name}")
        print("="*70)

    def clean_html(self, html_text: str) -> str:
        """Remove HTML tags and clean text"""
        if not html_text:
            return ""

        soup = BeautifulSoup(html_text, 'html.parser')
        text = soup.get_text(separator=' ')
        text = re.sub(r'\s+', ' ', text).strip()

        return text

    def process_job_listing(self, job_data: Dict) -> Dict:
        """
        Process a single job listing with LLM extraction

        Args:
            job_data: Dictionary containing job listing data

        Returns:
            Processed job data dictionary
        """
        # Extract basic info
        job_id = str(job_data.get('id', ''))
        title = job_data.get('title', '')
        abstract = job_data.get('abstract', '')
        content = self.clean_html(job_data.get('content', ''))

        # Extract metadata
        metadata_dict = job_data.get('metadata', {})
        classification = metadata_dict.get('classification', {}).get('name', '')
        sub_classification = metadata_dict.get('subClassification', {}).get('name', '')
        location = metadata_dict.get('location', {}).get('name', '')
        work_type = metadata_dict.get('workType', {}).get('name', '')
        salary = metadata_dict.get('additionalSalaryText', '')

        # LLM-based extraction (if enabled)
        extracted_skills = []
        extracted_tech_skills = []
        extracted_soft_skills = []
        extracted_responsibilities = []
        extracted_requirements = []
        experience_level = "Not specified"

        if self.use_llm and self.llm_extractor:
            try:
                llm_result = self.llm_extractor.extract_metadata(job_data)

                extracted_skills = llm_result.skills
                extracted_tech_skills = llm_result.technical_skills
                extracted_soft_skills = llm_result.soft_skills
                extracted_responsibilities = llm_result.responsibilities
                extracted_requirements = llm_result.requirements
                experience_level = llm_result.experience_level

            except Exception as e:
                print(f"    ⚠ LLM extraction failed for job {job_id}: {e}")

        # Create comprehensive text for embedding
        # Include both original content AND extracted structured data
        embedding_text_parts = [
            f"Job Title: {title}",
            f"Summary: {abstract}",
            f"Classification: {classification}",
            f"Sub-Classification: {sub_classification}",
            f"Location: {location}",
            f"Work Type: {work_type}",
            f"Experience Level: {experience_level}",
        ]

        # Add extracted skills to embedding text
        if extracted_tech_skills:
            embedding_text_parts.append(f"Technical Skills Required: {', '.join(extracted_tech_skills)}")

        if extracted_soft_skills:
            embedding_text_parts.append(f"Soft Skills Required: {', '.join(extracted_soft_skills)}")

        if extracted_responsibilities:
            embedding_text_parts.append(f"Responsibilities: {' '.join(extracted_responsibilities[:5])}")

        if extracted_requirements:
            embedding_text_parts.append(f"Requirements: {' '.join(extracted_requirements[:5])}")

        # Add original content (truncated)
        embedding_text_parts.append(f"Full Description: {content[:1000]}")

        full_text = "\n\n".join(embedding_text_parts)

        # Prepare metadata for storage (includes extracted data)
        processed_metadata = {
            'job_id': job_id,
            'title': title,
            'abstract': abstract[:500] if abstract else '',
            'classification': classification,
            'sub_classification': sub_classification,
            'location': location,
            'work_type': work_type,
            'salary': salary,
            'experience_level': experience_level,
            # Store extracted skills as comma-separated strings (ChromaDB limitation)
            'technical_skills': ','.join(extracted_tech_skills[:10]) if extracted_tech_skills else '',
            'soft_skills': ','.join(extracted_soft_skills[:10]) if extracted_soft_skills else '',
            'all_skills': ','.join(extracted_skills[:15]) if extracted_skills else '',
            'num_responsibilities': len(extracted_responsibilities),
            'num_requirements': len(extracted_requirements),
        }

        return {
            'id': job_id,
            'text': full_text.strip(),
            'metadata': processed_metadata
        }

    def add_job_listings(self, job_listings: List[Dict], batch_size: int = 50,
                        save_progress: bool = True, progress_file: str = 'db_progress.json'):
        """
        Add multiple job listings to the vector database in batches

        Args:
            job_listings: List of job listing dictionaries
            batch_size: Number of documents to process at once (smaller for LLM)
            save_progress: Whether to save progress periodically
            progress_file: File to save progress checkpoint
        """
        total_jobs = len(job_listings)
        print(f"\n📊 Processing {total_jobs} job listings in batches of {batch_size}...")

        if self.use_llm:
            print("⚠ LLM extraction enabled - this will take longer!")
            print(f"Estimated time: {total_jobs * 2.5 / 60:.1f} minutes")

        total_added = 0
        processed_ids = set()

        # Load progress if exists
        if save_progress and os.path.exists(progress_file):
            try:
                with open(progress_file, 'r') as f:
                    progress = json.load(f)
                    processed_ids = set(progress.get('processed_ids', []))
                    print(f"✓ Resuming from checkpoint: {len(processed_ids)} already processed")
            except:
                pass

        for batch_start in range(0, total_jobs, batch_size):
            batch_end = min(batch_start + batch_size, total_jobs)
            batch = job_listings[batch_start:batch_end]

            documents = []
            metadatas = []
            ids = []

            batch_num = batch_start // batch_size + 1
            print(f"\n📦 Batch {batch_num} ({batch_start+1}-{batch_end}/{total_jobs})...")

            for idx, job in enumerate(batch, batch_start + 1):
                job_id = str(job.get('id', ''))

                # Skip if already processed
                if job_id in processed_ids:
                    continue

                try:
                    print(f"  [{idx}/{total_jobs}] {job.get('title', 'Unknown')[:40]}...", end=' ')
                    processed = self.process_job_listing(job)
                    documents.append(processed['text'])
                    metadatas.append(processed['metadata'])
                    ids.append(processed['id'])
                    processed_ids.add(job_id)
                    print("✓")

                except Exception as e:
                    print(f"✗ Error: {str(e)[:50]}")
                    continue

            if not documents:
                print("  ⚠ No new documents in this batch")
                continue

            # Generate embeddings for batch
            print(f"  🔄 Generating embeddings for {len(documents)} documents...")
            embeddings = self.model.encode(documents, show_progress_bar=False)

            # Add to ChromaDB
            print(f"  💾 Adding to vector database...")
            try:
                self.collection.add(
                    embeddings=embeddings.tolist(),
                    documents=documents,
                    metadatas=metadatas,
                    ids=ids
                )
                total_added += len(documents)
                print(f"  ✓ Added {len(documents)} documents (Total: {total_added}/{total_jobs})")

                # Save progress
                if save_progress and batch_num % 5 == 0:  # Save every 5 batches
                    with open(progress_file, 'w') as f:
                        json.dump({'processed_ids': list(processed_ids)}, f)
                    print(f"  💾 Progress checkpoint saved")

            except Exception as e:
                print(f"  ✗ Error adding batch to database: {str(e)}")
                continue

        print(f"\n✓ Successfully added {total_added} job listings to the database!\n")

        # Clean up progress file
        if save_progress and os.path.exists(progress_file):
            os.remove(progress_file)

    def search(self, query: str, n_results: int = 5,
              filter_dict: Dict = None) -> Dict:
        """
        Search the vector database for relevant job listings

        Args:
            query: Search query string
            n_results: Number of results to return
            filter_dict: Optional filter dictionary (e.g., {'location': 'Melbourne'})

        Returns:
            Dictionary containing search results
        """
        # Generate query embedding
        query_embedding = self.model.encode([query])

        # Search in ChromaDB with optional filter
        if filter_dict:
            results = self.collection.query(
                query_embeddings=query_embedding.tolist(),
                n_results=n_results,
                where=filter_dict
            )
        else:
            results = self.collection.query(
                query_embeddings=query_embedding.tolist(),
                n_results=n_results
            )

        return results

    def load_from_jsonl(self, file_path: str, batch_size: int = 50, max_records: int = None):
        """
        Load job listings from a JSONL file

        Args:
            file_path: Path to the JSONL file
            batch_size: Batch size for processing
            max_records: Maximum number of records to load (None for all)
        """
        job_listings = []

        print(f"\n📂 Loading data from: {file_path}")

        with open(file_path, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                if max_records and line_num > max_records:
                    print(f"⚠ Reached max_records limit of {max_records}")
                    break

                try:
                    job = json.loads(line.strip())
                    job_listings.append(job)

                    if line_num % 1000 == 0:
                        print(f"  Loading... {line_num} records")

                except json.JSONDecodeError as e:
                    print(f"⚠ Error parsing line {line_num}: {str(e)}")
                    continue

        print(f"✓ Loaded {len(job_listings)} job listings from file")

        # Add to database
        self.add_job_listings(job_listings, batch_size=batch_size)

    def get_collection_stats(self) -> Dict:
        """Get statistics about the collection"""
        count = self.collection.count()
        return {
            'total_documents': count,
            'collection_name': self.collection.name,
            'llm_extraction_used': self.use_llm
        }


def main():
    """Main function demonstrating how to use the Enhanced JobListingVectorDB"""

    print("=" * 70)
    print("ENHANCED JOB LISTING VECTOR DATABASE")
    print("with LLM-Based Skill Extraction")
    print("=" * 70)

    import argparse
    parser = argparse.ArgumentParser(description='Create enhanced vector database')
    parser.add_argument('--data', default='ads-50k.json', help='Job ads data file')
    parser.add_argument('--max-records', type=int, default=None,
                       help='Maximum records to process (default: all)')
    parser.add_argument('--batch-size', type=int, default=50,
                       help='Batch size for processing')
    parser.add_argument('--no-llm', action='store_true',
                       help='Disable LLM extraction (faster)')
    parser.add_argument('--llm-model', default='llama3.2:3b',
                       help='LLM model to use')
    parser.add_argument('--persist-dir', default='./job_listings_vectordb_enhanced',
                       help='Directory to store database')

    args = parser.parse_args()

    # Initialize the vector database
    vector_db = EnhancedJobListingVectorDB(
        collection_name="seek_job_listings_enhanced",
        model_name="all-MiniLM-L6-v2",
        persist_directory=args.persist_dir,
        use_llm_extraction=not args.no_llm,
        llm_model=args.llm_model
    )

    # Check current database size
    current_stats = vector_db.get_collection_stats()
    print(f"\n📊 Current database: {current_stats['total_documents']} documents")
    print(f"LLM Extraction: {'Enabled' if current_stats['llm_extraction_used'] else 'Disabled'}")

    # Load from the ads-50k.json file
    if os.path.exists(args.data):
        print(f"\n✓ Found data file: {args.data}")

        vector_db.load_from_jsonl(
            args.data,
            batch_size=args.batch_size,
            max_records=args.max_records
        )
    else:
        print(f"\n⚠ Warning: {args.data} not found in current directory")
        print(f"   Current directory: {os.getcwd()}")
        return

    # Get collection statistics
    stats = vector_db.get_collection_stats()
    print("\n" + "=" * 70)
    print("📈 Final Database Statistics:")
    print(f"  Total documents: {stats['total_documents']}")
    print(f"  Collection name: {stats['collection_name']}")
    print(f"  LLM Extraction: {'Enabled' if stats['llm_extraction_used'] else 'Disabled'}")
    print("=" * 70)

    # Example searches
    if stats['total_documents'] > 0:
        print("\n" + "=" * 70)
        print("EXAMPLE SEMANTIC SEARCHES")
        print("=" * 70)

        example_queries = [
            "python developer with machine learning experience",
            "senior data scientist in Melbourne",
            "marketing manager with digital experience",
            "entry level software engineer"
        ]

        for query in example_queries:
            print(f"\n🔍 Query: '{query}'")

            results = vector_db.search(query, n_results=3)

            if results['ids'][0]:
                print(f"   Top {len(results['ids'][0])} Results:")
                for idx, (doc_id, metadata, distance) in enumerate(zip(
                    results['ids'][0],
                    results['metadatas'][0],
                    results['distances'][0]
                ), 1):
                    print(f"\n   {idx}. {metadata['title']}")
                    print(f"      📍 {metadata['location']} | 💼 {metadata['work_type']}")
                    print(f"      📊 Match: {(1-distance)*100:.1f}%")
                    print(f"      🎓 Experience: {metadata.get('experience_level', 'N/A')}")

                    # Show extracted skills if available
                    tech_skills = metadata.get('technical_skills', '')
                    if tech_skills:
                        skills_list = tech_skills.split(',')[:5]
                        print(f"      💻 Tech Skills: {', '.join(skills_list)}")

            else:
                print("   No results found")

    print("\n" + "=" * 70)
    print("✓ Enhanced vector database ready!")
    print("=" * 70)
    print("\nUsage in other scripts:")
    print("  from create_vector_database_enhanced import EnhancedJobListingVectorDB")
    print("  db = EnhancedJobListingVectorDB()")
    print("  results = db.search('your query')")
    print()


if __name__ == "__main__":
    main()
