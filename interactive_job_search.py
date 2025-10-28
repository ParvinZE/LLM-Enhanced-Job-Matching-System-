#!/usr/bin/env python3
"""
Interactive Job Search Tool (Enhanced)
=======================================
Interactive command-line tool for job applicants to search for matching jobs.

Enhanced Features:
- Semantic skill matching
- Skill gap analysis
- Detailed match explanations
- Interactive skill exploration

Usage:
    python interactive_job_search.py
"""

from job_search_optimizer import JobSearchOptimizer, ApplicantProfile


def get_input_list(prompt: str) -> list:
    """Get comma-separated input from user and return as list"""
    user_input = input(prompt).strip()
    if not user_input:
        return []
    return [item.strip() for item in user_input.split(',')]


def get_yes_no(prompt: str) -> bool:
    """Get yes/no input from user"""
    while True:
        response = input(prompt).strip().lower()
        if response in ['y', 'yes']:
            return True
        elif response in ['n', 'no']:
            return False
        else:
            print("Please enter 'y' or 'n'")


def create_profile_interactive() -> ApplicantProfile:
    """Create an applicant profile through interactive prompts"""
    print("\n" + "="*70)
    print("CREATE YOUR APPLICANT PROFILE")
    print("="*70)
    print("Please answer the following questions to find matching jobs.\n")

    # Basic info
    name = input("Your name: ").strip()

    # Job titles
    print("\nWhat job titles are you interested in?")
    print("(e.g., Data Scientist, Software Engineer, Marketing Manager)")
    job_titles = get_input_list("Job titles (comma-separated): ")

    # Skills
    print("\nWhat are your key skills?")
    print("(e.g., Python, Machine Learning, JavaScript, Marketing, Excel)")
    skills = get_input_list("Skills (comma-separated): ")

    # Experience
    while True:
        try:
            exp = input("\nYears of experience: ").strip()
            experience_years = int(exp) if exp else 0
            break
        except ValueError:
            print("Please enter a number")

    # Education
    education = input("\nHighest education level (e.g., Bachelor's, Master's, PhD): ").strip()

    # Locations
    print("\nWhat locations do you prefer?")
    print("(e.g., Sydney, Melbourne, Brisbane, Perth, Adelaide)")
    preferred_locations = get_input_list("Preferred locations (comma-separated): ")

    # Work types
    print("\nWhat work types do you prefer?")
    print("(e.g., Full Time, Part Time, Contract, Casual/Vacation)")
    preferred_work_types = get_input_list("Work types (comma-separated): ")

    # Industry preferences
    print("\nWhat industries are you interested in? (Optional)")
    print("(e.g., Technology, Finance, Healthcare, Education, Retail)")
    industry_preferences = get_input_list("Industries (comma-separated, or press Enter to skip): ")

    # Professional summary
    print("\nProvide a brief professional summary (optional):")
    print("(This helps improve matching accuracy)")
    summary = input("Summary (or press Enter to skip): ").strip()

    return ApplicantProfile(
        name=name or "Anonymous",
        job_titles=job_titles,
        skills=skills,
        experience_years=experience_years,
        education=education,
        preferred_locations=preferred_locations,
        preferred_work_types=preferred_work_types,
        industry_preferences=industry_preferences if industry_preferences else None,
        summary=summary
    )


def main():
    """Main interactive function"""
    print("="*70)
    print("ENHANCED INTERACTIVE JOB SEARCH TOOL")
    print("="*70)
    print("\nWelcome! This tool will help you find jobs matching your profile")
    print("from a database of SEEK job listings.")
    print("\n✨ Features:")
    print("  • Semantic skill matching")
    print("  • Skill gap analysis")
    print("  • Match explanations\n")

    # Initialize optimizer with skill matching enabled
    try:
        print("Initializing...")
        optimizer = JobSearchOptimizer(enable_skill_matching=True)
    except Exception as e:
        print(f"\n❌ Error: Could not load job database.")
        print("Make sure you've run create_vector_database.py first!")
        print(f"Error details: {e}")
        return

    # Store last results for skill analysis
    last_jobs = None
    last_profile = None

    while True:
        print("\n" + "="*70)
        print("MAIN MENU")
        print("="*70)
        print("1. Create profile and search for jobs")
        print("2. Quick search by skills only")
        print("3. View skill overlap for last search")
        print("4. Exit")

        choice = input("\nEnter your choice (1-4): ").strip()

        if choice == '1':
            # Full profile search
            profile = create_profile_interactive()

            print("\n" + "="*70)
            print("SEARCH OPTIONS")
            print("="*70)

            # Get search preferences
            num_results = 20
            try:
                num_input = input(f"\nHow many jobs to find? (default: {num_results}): ").strip()
                if num_input:
                    num_results = int(num_input)
            except ValueError:
                print(f"Using default: {num_results}")

            filter_location = get_yes_no("\nFilter by preferred locations? (y/n): ")
            filter_work_type = get_yes_no("Filter by preferred work types? (y/n): ")

            # Search
            jobs = optimizer.search_jobs(
                profile=profile,
                n_results=num_results,
                filter_location=filter_location,
                filter_work_type=filter_work_type
            )

            # Store for skill analysis
            last_jobs = jobs
            last_profile = profile

            if jobs:
                # Display results
                show_top = 10
                try:
                    show_input = input(f"\nHow many results to display? (default: {show_top}): ").strip()
                    if show_input:
                        show_top = int(show_input)
                except ValueError:
                    print(f"Using default: {show_top}")

                optimizer.display_results(jobs, show_top=show_top)

                # Ask to save
                if get_yes_no("\nSave results to file? (y/n): "):
                    filename = input("Filename (default: matched_jobs.json): ").strip()
                    if not filename:
                        filename = "matched_jobs.json"
                    if not filename.endswith('.json'):
                        filename += '.json'
                    optimizer.save_results(jobs, filename)

        elif choice == '2':
            # Quick skills search
            print("\n" + "="*70)
            print("QUICK SKILLS SEARCH")
            print("="*70)
            print("\nEnter the skills you have or are looking for")
            print("(e.g., Python, JavaScript, Marketing, Excel)")

            skills = get_input_list("\nSkills (comma-separated): ")

            if skills:
                num_results = 10
                try:
                    num_input = input(f"\nHow many jobs to find? (default: {num_results}): ").strip()
                    if num_input:
                        num_results = int(num_input)
                except ValueError:
                    print(f"Using default: {num_results}")

                jobs = optimizer.get_recommendations_by_skills(skills, n_results=num_results)

                if jobs:
                    print(f"\n📋 Top {len(jobs)} Matching Jobs:")
                    print("="*70)
                    for idx, job in enumerate(jobs, 1):
                        print(f"\n{idx}. {job['title']}")
                        print(f"   📍 {job['location']} | 📂 {job['classification']}")
                        print(f"   🎯 Match: {job['match_score']:.1f}%")
                        print(f"   🔗 Job ID: {job['job_id']}")
                else:
                    print("\n❌ No matching jobs found")
            else:
                print("\n❌ Please enter at least one skill")

        elif choice == '3':
            # View skill overlap
            if last_jobs and last_profile:
                print("\n" + "="*70)
                print("SKILL OVERLAP ANALYSIS")
                print("="*70)

                # Show jobs with skill overlap info
                jobs_with_skills = [j for j in last_jobs if 'skill_overlap' in j]

                if jobs_with_skills:
                    print(f"\nFound {len(jobs_with_skills)} jobs with skill information")
                    print("\nWhich job would you like to analyze? (1-{})".format(len(jobs_with_skills)))

                    try:
                        job_num = int(input("Job number: ").strip())
                        if 1 <= job_num <= len(jobs_with_skills):
                            job = jobs_with_skills[job_num - 1]
                            overlap = job['skill_overlap']

                            print(f"\n{'='*70}")
                            print(f"SKILL ANALYSIS: {job['title']}")
                            print(f"{'='*70}")

                            print(f"\n📊 Overall Skill Match: {overlap['match_percentage']:.1f}%")
                            print(f"   ({overlap['total_matches']}/{overlap['total_required']} required skills)")

                            if overlap['exact_matches']:
                                print(f"\n✅ EXACT MATCHES ({len(overlap['exact_matches'])}):")
                                for skill in overlap['exact_matches']:
                                    print(f"   • {skill}")

                            if overlap['semantic_matches']:
                                print(f"\n✨ SEMANTIC MATCHES ({len(overlap['semantic_matches'])}):")
                                for match in overlap['semantic_matches'][:5]:
                                    print(f"   • Your '{match['candidate_skill']}' matches '{match['job_skill']}' ({match['similarity']:.0%})")

                            if overlap['missing_skills']:
                                print(f"\n📚 SKILLS TO DEVELOP ({len(overlap['missing_skills'])}):")
                                for skill in overlap['missing_skills'][:8]:
                                    print(f"   • {skill}")

                            # Recommendation
                            if overlap['overlap_score'] >= 0.7:
                                print(f"\n💡 RECOMMENDATION: Strong match! You should apply.")
                            elif overlap['overlap_score'] >= 0.5:
                                print(f"\n💡 RECOMMENDATION: Good match. Highlight transferable skills.")
                            else:
                                print(f"\n💡 RECOMMENDATION: Consider if you can quickly learn missing skills.")

                        else:
                            print(f"\n❌ Invalid job number")
                    except ValueError:
                        print(f"\n❌ Please enter a valid number")
                else:
                    print("\n⚠ No skill information available for last search")
                    print("  (Try searching with an enhanced database created with LLM extraction)")
            else:
                print("\n⚠ No previous search results. Please search for jobs first.")

        elif choice == '4':
            print("\n✓ Thank you for using the Enhanced Job Search Tool. Good luck with your job search!")
            break

        else:
            print("\n❌ Invalid choice. Please enter 1, 2, 3, or 4")

        # Ask to continue
        if choice in ['1', '2', '3']:
            if not get_yes_no("\nReturn to main menu? (y/n): "):
                print("\n✓ Thank you for using the Enhanced Job Search Tool. Good luck with your job search!")
                break


if __name__ == "__main__":
    main()
