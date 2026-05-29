#!/usr/bin/env python3
"""
Monitor pipeline progress: precompute and experiment jobs.
"""
import subprocess
import sys
import time
from pathlib import Path


def run_command(cmd):
    """Run shell command and return output."""
    try:
        result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
        return result.stdout.strip()
    except Exception as e:
        return ""


def count_jobs_by_pattern(pattern):
    """Count SLURM jobs matching pattern."""
    cmd = f"squeue -u $USER | grep {pattern} | wc -l"
    result = run_command(cmd)
    try:
        return int(result)
    except:
        return 0


def get_cache_status():
    """Get Rashomon cache statistics."""
    cache_dir = Path("rashomon_cache")
    if not cache_dir.exists():
        return 0, 0
    
    pkl_files = list(cache_dir.glob("*.pkl"))
    expected = 30  # 6 datasets × 1 depth × 5 seeds
    return len(pkl_files), expected


def get_results_count():
    """Count completed experiment results."""
    results_dir = Path("results")
    if not results_dir.exists():
        return 0
    
    json_files = list(results_dir.glob("*.json"))
    return len(json_files)


def print_status(clear_screen=True):
    """Print current pipeline status."""
    if clear_screen:
        print("\033[2J\033[H")  # Clear screen and move cursor to top
    
    print("=" * 70)
    print("Rashomon Pipeline Status")
    print("=" * 70)
    print()
    
    # SLURM job counts
    cache_jobs = count_jobs_by_pattern("cache_")
    expe_jobs = count_jobs_by_pattern("expe_")
    total_jobs = cache_jobs + expe_jobs
    
    # Cache status
    cached, expected_cache = get_cache_status()
    cache_pct = (cached / expected_cache * 100) if expected_cache > 0 else 0
    
    # Results status
    results = get_results_count()
    expected_results = 4500  # Approximate full grid
    results_pct = (results / expected_results * 100) if expected_results > 0 else 0
    
    # Phase 1: Precompute
    print("PHASE 1: Rashomon Set Precomputation")
    print("-" * 70)
    print(f"  Cached:        {cached}/{expected_cache} sets ({cache_pct:.1f}%)")
    print(f"  Jobs running:  {cache_jobs}")
    if cache_jobs > 0:
        print(f"  Status:        🔄 In progress...")
    elif cached == expected_cache:
        print(f"  Status:        ✅ Complete!")
    else:
        print(f"  Status:        ⏸️  Not started (or partially complete)")
    print()
    
    # Phase 2: Experiments
    print("PHASE 2: Reconstruction Experiments")
    print("-" * 70)
    print(f"  Results:       {results}/{expected_results} completed ({results_pct:.1f}%)")
    print(f"  Jobs running:  {expe_jobs}")
    if expe_jobs > 0:
        print(f"  Status:        🔄 In progress...")
    elif results >= expected_results * 0.95:  # Allow some tolerance
        print(f"  Status:        ✅ Complete (or nearly complete)!")
    elif results > 0:
        print(f"  Status:        🔄 Partial progress")
    else:
        print(f"  Status:        ⏸️  Not started")
    print()
    
    # Overall
    print("OVERALL")
    print("-" * 70)
    print(f"  Total jobs:    {total_jobs} active in queue")
    
    if cache_jobs > 0 and expe_jobs == 0:
        print(f"  Pipeline:      Phase 1 running, Phase 2 waiting")
    elif cache_jobs > 0 and expe_jobs > 0:
        print(f"  Pipeline:      Both phases running")
    elif cache_jobs == 0 and expe_jobs > 0:
        print(f"  Pipeline:      Phase 2 running (cache complete)")
    elif total_jobs == 0 and results > 0:
        print(f"  Pipeline:      ✅ All jobs complete!")
    else:
        print(f"  Pipeline:      ⏸️  Idle")
    
    print()
    print("=" * 70)
    print(f"Last updated: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)
    print()
    print("Commands:")
    print("  • Full queue:       squeue -u $USER")
    print("  • Cache detail:     ./experiments/check_cache.py")
    print("  • View logs:        tail -f logs/slurm-*.out")
    print("  • Kill all jobs:    scancel -u $USER")
    print()


def main():
    """Monitor pipeline with optional watch mode."""
    if len(sys.argv) > 1 and sys.argv[1] in ["-w", "--watch"]:
        # Watch mode: update every 30 seconds
        try:
            while True:
                print_status(clear_screen=True)
                time.sleep(30)
        except KeyboardInterrupt:
            print("\n\nMonitoring stopped.")
    else:
        # Single status check
        print_status(clear_screen=False)
        print("Tip: Use './experiments/pipeline_status.py --watch' for live updates")


if __name__ == "__main__":
    main()
