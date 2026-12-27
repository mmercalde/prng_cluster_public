#!/usr/bin/env python3
"""
Generate Full Scoring Jobs - Step 3 Job Generator
===================================================
Creates distributed job specifications for the full scoring pass.

CRITICAL FIX: Previous version called scorer_trial_worker.py which was designed
for Step 2.5 meta-optimization and returns only prediction floats. This version
calls full_scoring_worker.py which extracts full 46-feature objects.

Output: scoring_jobs.json with jobs that call full_scoring_worker.py

Usage:
    python3 generate_full_scoring_jobs.py \
        --survivors bidirectional_survivors.json \
        --config optimal_scorer_config.json \
        --train-history train_history.json \
        --chunk-size 5000 \
        --output-file scoring_jobs.json

Author: Distributed PRNG Analysis System
Date: December 12, 2025
Version: 2.0.0 - FIXED to use full_scoring_worker.py
"""

import sys
import os
import json
from utils.survivor_loader import load_survivors
import argparse
from pathlib import Path
from typing import List, Dict, Any, Optional
import math


def _sequence_alignment():
    """practice in a practice workspace whose marker was set up with it, else off (utils/sequence_alignment.py
    setting_of, which is always asked). A folder that asks for it and is not such a workspace is refused, and so is
    one that lost its marker while its model's record or its source still names the rule."""
    from utils.sequence_alignment import setting_of
    try:
        return setting_of(".")
    except ValueError as exc:
        sys.exit(f"ERROR: Step 3 refused: {exc}. No job was generated")


def load_json(filepath: str) -> Any:
    """Load JSON file with error handling."""
    with open(filepath, 'r') as f:
        return json.load(f)


def save_json(data: Any, filepath: str):
    """Save JSON file with pretty formatting."""
    with open(filepath, 'w') as f:
        json.dump(data, f, indent=2)


def chunk_list(lst: List, chunk_size: int) -> List[List]:
    """Split a list into chunks of specified size."""
    return [lst[i:i + chunk_size] for i in range(0, len(lst), chunk_size)]


def extract_seeds(survivors_data: Any) -> List[int]:
    """
    Extract seed values only (for backward compatibility).
    For Step 3, use extract_survivors_full() instead.
    """
    survivors = extract_survivors_full(survivors_data)
    return [s['seed'] for s in survivors]


def extract_survivors_full(survivors_data: Any) -> List[Dict]:
    """
    Extract full survivor objects with all metadata.
    
    CRITICAL (Jan 23, 2026 - Team Beta):
    Previous version discarded metadata, causing 14/47 ML features = 0.
    Now preserves all fields from NPZ/JSON for chunk files.
    
    Returns:
        List of dicts, each with 'seed' + all metadata fields
    """
    result = []
    
    # Handle NPZ dict format with arrays
    if isinstance(survivors_data, dict) and 'seeds' in survivors_data:
        seeds = survivors_data['seeds']
        n = len(seeds)
        keys = list(survivors_data.keys())
        
        for i in range(n):
            obj = {}
            for k in keys:
                arr = survivors_data[k]
                if hasattr(arr, '__len__') and len(arr) == n:
                    val = arr[i]
                    # Convert numpy types to Python native
                    if hasattr(val, 'item'):
                        val = val.item()
                    # Rename 'seeds' to 'seed' for consistency
                    key = 'seed' if k == 'seeds' else k
                    obj[key] = val
            result.append(obj)
        
        # GUARDRAIL: Fail if metadata was dropped
        if result and len(result[0]) < 3:
            raise ValueError(
                f"METADATA LOSS DETECTED: Survivors have only {len(result[0])} fields. "
                f"Expected 20+. Check NPZ version or loader."
            )
        
        return result
    
    # Handle list of dicts (JSON format)
    if isinstance(survivors_data, list) and survivors_data:
        if isinstance(survivors_data[0], dict):
            for s in survivors_data:
                obj = dict(s)
                if 'candidate_seed' in obj and 'seed' not in obj:
                    obj['seed'] = obj['candidate_seed']
                result.append(obj)
            return result
        else:
            # Plain integers - convert to minimal dicts
            return [{'seed': int(s)} for s in survivors_data]
    
    return result


def calculate_smart_chunk_size(total_seeds: int, num_gpus: int = 26) -> int:
    """
    Calculate optimal chunk size based on GPU count and total seeds.
    
    Goal: Create approximately num_gpus chunks (one per GPU) with slight
    overhead for fault tolerance, but not so many that SSH capacity is overwhelmed.
    
    Args:
        total_seeds: Total number of seeds to process
        num_gpus: Number of GPUs in cluster (default: 26)
    
    Returns:
        Optimal chunk size
    """
    # Target: ~1.5x GPU count for some fault tolerance buffer
    # but not more than 2x to avoid SSH overload
    target_chunks = int(num_gpus * 1.5)
    
    # Calculate base chunk size
    chunk_size = max(1000, total_seeds // target_chunks)
    
    # Round up to nice number for cleaner distribution
    chunk_size = ((chunk_size + 999) // 1000) * 1000
    
    return chunk_size


def generate_jobs(
    survivors_file: str,
    train_history_file: str,
    holdout_history_file: str,
    config_file: Optional[str],
    chunk_size: int = 5000,
    prng_type: str = 'java_lcg',
    mod: int = 1000,
    remote_base_path: str = '/home/michael/distributed_prng_analysis',
    timeout: int = 7200,
    forward_survivors_file: Optional[str] = None,
    reverse_survivors_file: Optional[str] = None,
    scorer_config_json: Optional[str] = None
) -> List[Dict[str, Any]]:
    """
    Generate job specifications for distributed full scoring.
    
    Args:
        survivors_file: Path to bidirectional survivors JSON
        train_history_file: Path to training lottery history JSON
        config_file: Optional path to optimal scorer config
        chunk_size: Seeds per job chunk
        prng_type: PRNG type (can be overridden by config)
        mod: Modulo value (can be overridden by config)
        remote_base_path: Base path on remote workers
        timeout: Job timeout in seconds
        forward_survivors_file: Optional path to forward survivors
        reverse_survivors_file: Optional path to reverse survivors
        scorer_config_json: item 4 (step2_apply on only): the checked Step 2 delivery
            (utils.step2_config.PinnedConfig.delivery_json), passed to every job as
            --scorer-config-json. None (the default, step2_apply off) adds nothing.
    
    Returns:
        List of job specifications for coordinator
    """
    
    # Load survivors
    print(f"Loading survivors from {survivors_file}...")
    result = load_survivors(survivors_file)
    survivors_data = result.data if hasattr(result, "data") else result
    # Extract full survivor objects (with metadata) - NOT just seeds
    survivors_full = extract_survivors_full(survivors_data)
    seeds = [s['seed'] for s in survivors_full]
    print(f"  Loaded {len(survivors_full)} survivors with metadata")
    
    # Verify metadata is present (guardrail)
    if survivors_full:
        field_count = len(survivors_full[0])
        sample_keys = list(survivors_full[0].keys())[:6]
        print(f"  Fields per survivor: {field_count}")
        print(f"  Sample keys: {sample_keys}")
        if field_count < 5:
            print(f"  ⚠️  WARNING: Low field count - metadata may be missing!")
    
    if not survivors_full:
        raise ValueError("No survivor seeds found in input file")
    
    # Load config to get optimized parameters (if available)
    if config_file and os.path.exists(config_file):
        print(f"Loading optimal config from {config_file}...")
        config = load_json(config_file)
        
        # Extract PRNG settings from config
        prng_type = config.get('prng_type', config.get('prng', {}).get('type', prng_type))
        mod = config.get('mod', config.get('prng', {}).get('mod', mod))
        
        print(f"  Using prng_type={prng_type}, mod={mod}")
    
    aligned = _sequence_alignment() == "practice"
    if not aligned and any("sequence_alignment" in s for s in survivors_full):
        sys.exit("ERROR: Step 3 refused: these survivors carry a place on the draws (sequence_alignment) and this "
                 "folder is not set up with it. No job was generated")
    if aligned:     # every survivor gets its place on the draws, or nothing is written
        from survivor_scorer import DEFAULT_TEMPORAL_WINDOW
        from utils.sequence_alignment import attach
        settings = json.loads(scorer_config_json) if scorer_config_json is not None else {}
        window = settings.get("temporal_window_size", DEFAULT_TEMPORAL_WINDOW)
        groups = attach(survivors_full, load_json(train_history_file), load_json(holdout_history_file), ".",
                        prng_type, mod, window)
        for line in groups:
            print(f"  sequence_alignment practice: {line}")

    # Split full survivor objects into chunks (preserves metadata)
    survivor_chunks = chunk_list(survivors_full, chunk_size)
    num_chunks = len(survivor_chunks)
    print(f"Split {len(survivors_full)} survivors into {num_chunks} chunks of ~{chunk_size} each")
    
    # Create chunk files directory
    chunk_dir = Path("scoring_chunks")
    chunk_dir.mkdir(parents=True, exist_ok=True)
    
    # Results directory
    results_dir = Path("full_scoring_results")
    results_dir.mkdir(parents=True, exist_ok=True)
    
    jobs = []
    
    for i, chunk in enumerate(survivor_chunks):
        # Save chunk to local file
        chunk_filename = f"chunk_{i:04d}.json"
        local_chunk_path = chunk_dir / chunk_filename
        
        with open(local_chunk_path, 'w') as f:
            json.dump(chunk, f)
        
        # Remote paths (will be copied by run_full_scoring.sh)
        remote_chunk_path = f"{remote_base_path}/scoring_chunks/{chunk_filename}"
        remote_history_path = f"/dev/shm/prng/step3/{Path(train_history_file).name}"
        remote_holdout_path = f"/dev/shm/prng/step3/{Path(holdout_history_file).name}"
        remote_output_path = f"{remote_base_path}/full_scoring_results/chunk_{i:04d}.json"
        
        # Build job arguments
        args = [
            "--seeds-file", remote_chunk_path,
            "--train-history", remote_history_path,
            "--holdout-history", remote_holdout_path,
            "--output-file", remote_output_path,
            "--prng-type", prng_type,
            "--mod", str(mod)
        ]
        
        # Add optional dual-sieve files if provided
        if forward_survivors_file:
            args.extend(["--forward-survivors", 
                        f"{remote_base_path}/{Path(forward_survivors_file).name}"])
        
        if reverse_survivors_file:
            args.extend(["--reverse-survivors",
                        f"{remote_base_path}/{Path(reverse_survivors_file).name}"])

        # [item 4] step2_apply on: one checked JSON argument (the seven scorer settings +
        # config_sha256). Off adds nothing, so today's jobs are unchanged.
        if scorer_config_json is not None:
            args.extend(["--scorer-config-json", scorer_config_json])
        
        # Create job specification
        job = {
            "job_id": f"full_scoring_{i:04d}",
            "script": "full_scoring_worker.py",  # <-- FIXED: Was scorer_trial_worker.py
            "args": args,
            "chunk_file": str(local_chunk_path),
            "seed_count": len(chunk),  # Now counting full survivor objects
            "expected_output": f"full_scoring_results/chunk_{i:04d}.json",
            "timeout": timeout
        }
        
        jobs.append(job)
        
        if (i + 1) % 10 == 0 or (i + 1) == num_chunks:
            print(f"  Generated jobs: {i+1}/{num_chunks}")
    
    return jobs


def main():
    parser = argparse.ArgumentParser(
        description='Generate Full Scoring Jobs for Step 3 (calls full_scoring_worker.py)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
This script generates job specifications for distributed full scoring.
Jobs call full_scoring_worker.py which extracts 46 ML features per survivor.

Example:
    python3 generate_full_scoring_jobs.py \\
        --survivors bidirectional_survivors.json \\
        --train-history train_history.json \\
        --config optimal_scorer_config.json \\
        --chunk-size 5000 \\
        --output-file scoring_jobs.json
        """
    )
    
    # Required arguments
    parser.add_argument('--survivors', required=True,
                       help='JSON file containing survivor seeds')
    parser.add_argument('--train-history', required=True,
                       help='JSON file containing training lottery history')
    
    # Optional arguments
    parser.add_argument('--config', default=None,
                       help='Optimal scorer config from Step 2.5')
    parser.add_argument('--chunk-size', type=str, default='auto',
                       help='Seeds per job chunk (default: auto = smart sizing for 26 GPUs)')
    parser.add_argument('--num-gpus', type=int, default=26,
                       help='Number of GPUs in cluster for auto chunk sizing (default: 26)')
    parser.add_argument('--prng-type', default='java_lcg',
                       help='PRNG type if not in config (default: java_lcg)')
    parser.add_argument('--mod', type=int, default=1000,
                       help='Modulo value if not in config (default: 1000)')
    parser.add_argument('--output-file', '-o', default='scoring_jobs.json',
                       help='Output jobs file (default: scoring_jobs.json)')
    parser.add_argument('--remote-base-path', default='/home/michael/distributed_prng_analysis',
                       help='Base path on remote workers')
    parser.add_argument('--timeout', type=int, default=7200,
                       help='Job timeout in seconds (default: 7200)')
    
    # Optional dual-sieve files
    parser.add_argument('--forward-survivors', default=None,
                       help='Forward sieve survivors for dual-sieve scoring')
    parser.add_argument('--reverse-survivors', default=None,
                       help='Reverse sieve survivors for dual-sieve scoring')
    parser.add_argument('--holdout-history', default='holdout_history.json',
                       help='Holdout history for computing holdout_hits y-label')
    # [item 4] Step 2 tuned scorer settings reach Step 3 (owner 2026-11-28). off (default) =
    # today's jobs byte for byte. on = refuse a Step 2 config not pinned to --survivors
    # (utils/step2_config.py) and give every job the seven scorer settings.
    parser.add_argument('--step2-apply', choices=['off', 'on'], default='off',
                       help="Step 2 scorer settings: off (default, today's behaviour) or on")
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("GENERATE FULL SCORING JOBS - Step 3")
    print("=" * 60)
    print(f"  Survivors: {args.survivors}")
    print(f"  Train History: {args.train_history}")
    print(f"  Config: {args.config or 'None (using defaults)'}")
    print(f"  Chunk Size: {args.chunk_size} {'(smart GPU-aware sizing)' if args.chunk_size == 'auto' else '(manual)'}")
    print(f"  Num GPUs: {args.num_gpus}")
    print(f"  PRNG Type: {args.prng_type}")
    print(f"  Mod: {args.mod}")
    print(f"  Output: {args.output_file}")
    print("=" * 60)
    
    # Validate input files
    if not os.path.exists(args.survivors):
        print(f"ERROR: Survivors file not found: {args.survivors}")
        sys.exit(1)
    
    if not os.path.exists(args.train_history):
        print(f"ERROR: Training history file not found: {args.train_history}")
        sys.exit(1)
    
    # [item 4] step2_apply on: check the pin before any chunk is written; refuse, never
    # fall back to defaults.
    scorer_config_json = None
    if args.step2_apply == 'on':
        from utils.step2_config import Step2ConfigError, load_pinned
        if not args.config:
            print("ERROR: --step2-apply on needs --config (the Step 2 config)")
            sys.exit(1)
        try:
            pinned = load_pinned(args.config, expect_npz=args.survivors)
        except Step2ConfigError as e:
            print(f"ERROR: Step 2 config refused (--step2-apply on): {e}")
            sys.exit(1)
        scorer_config_json = pinned.delivery_json()
        print(f"  Step 2 config pinned: config_sha256 {pinned.config_sha256} "
              f"(study {pinned.pin.get('study_name')}, trial {pinned.pin.get('best_trial_number')}; "
              f"search space matches current: {pinned.search_space_matches_current}); "
              f"delivering 7 scorer settings to every job")

    if args.config and not os.path.exists(args.config):
        print(f"WARNING: Config file not found: {args.config} - using defaults")
        args.config = None
    
    # Load survivors using modular loader (NPZ/JSON auto-detect)
    result = load_survivors(args.survivors, return_format="array")
    survivors_data = result.data['seeds'].tolist()
    total_seeds = result.count
    print(f"  Loaded {total_seeds:,} survivors from {result.format} (fallback={result.fallback_used})")
    
    # Calculate chunk size (auto or manual)
    if args.chunk_size == 'auto':
        chunk_size = calculate_smart_chunk_size(total_seeds, args.num_gpus)
        print(f"  Auto chunk size: {chunk_size:,} (for {args.num_gpus} GPUs, {total_seeds:,} seeds)")
    else:
        chunk_size = int(args.chunk_size)
    
    num_chunks = (total_seeds + chunk_size - 1) // chunk_size
    print(f"  Total chunks: {num_chunks} (target: ~{args.num_gpus * 1.5:.0f} for {args.num_gpus} GPUs)")
    
    # Generate jobs
    try:
        jobs = generate_jobs(
            survivors_file=args.survivors,
            train_history_file=args.train_history,
            holdout_history_file=args.holdout_history,
            config_file=args.config,
            chunk_size=chunk_size,
            prng_type=args.prng_type,
            mod=args.mod,
            remote_base_path=args.remote_base_path,
            timeout=args.timeout,
            forward_survivors_file=args.forward_survivors,
            reverse_survivors_file=args.reverse_survivors,
            **({'scorer_config_json': scorer_config_json} if scorer_config_json is not None else {})
        )
    except Exception as e:
        print(f"ERROR: Failed to generate jobs: {e}")
        sys.exit(1)

    # [item 4b] step2_apply on: bind each job to the sha256 of the chunk bytes just written
    # and to the pin digest (utils/step2_config.bind_jobs). [s81b] off: bind each job to its
    # chunk sha256 only (utils/step2_config.bind_off_chunks).
    if scorer_config_json is not None:
        from utils.step2_config import Step2ConfigError, bind_jobs
        try:
            bind_jobs(jobs, pinned.digest)
        except Step2ConfigError as e:
            print(f"ERROR: Step 2 job binding failed (--step2-apply on): {e}")
            sys.exit(1)
        print(f"  Step 2 binding: {len(jobs)} jobs bound to their chunk sha256 and pin digest "
              f"{pinned.digest}")
        # [item 4c] and to the sha256 of the train and holdout files named on the CLI
        from utils.step2_config import bind_history, on_history_subdir
        try:
            hs = bind_history(jobs, args.train_history, args.holdout_history)
        except Step2ConfigError as e:
            print(f"ERROR: Step 2 history binding failed (--step2-apply on): {e}")
            sys.exit(1)
        print(f"  Step 2 history binding: train {hs['train_history_sha256']}, "
              f"holdout {hs['holdout_history_sha256']}")
        # [item 4c fix 3] bind_history moved the jobs' history paths into the on-only dir
        _a0 = jobs[0]["args"]
        print(f"  Step 2 history dir (on only, {on_history_subdir(hs)}): "
              f"{Path(_a0[_a0.index('--train-history') + 1]).parent}/")
    else:
        # [s81b] off: bind each job to the sha256 of its chunk bytes (no pin — an off run has
        # no Step 2 pin), so a rig that scores an older chunk of the same name (a failed chunk
        # copy used to be hidden) is refused by the worker and the job retries on localhost.
        from utils.step2_config import Step2ConfigError, bind_off_chunks
        try:
            bind_off_chunks(jobs)
        except Step2ConfigError as e:
            print(f"ERROR: [s81b] off-mode chunk binding failed: {e}")
            sys.exit(1)
        print(f"  [s81b] off-mode binding: {len(jobs)} jobs bound to their chunk sha256 "
              f"(no Step 2 pin)")

    # Save jobs file
    save_json(jobs, args.output_file)
    
    # Calculate totals
    total_seeds = sum(j['seed_count'] for j in jobs)
    
    print()
    print("=" * 60)
    print("JOB GENERATION COMPLETE")
    print("=" * 60)
    print(f"  Total Jobs: {len(jobs)}")
    print(f"  Total Seeds: {total_seeds:,}")
    print(f"  Output File: {args.output_file}")
    print()
    print("Next steps:")
    print(f"  1. Copy chunk files to remote nodes")
    print(f"  2. Run: python3 coordinator.py --jobs-file {args.output_file}")
    print(f"  3. Aggregate results from full_scoring_results/")
    print("=" * 60)


if __name__ == "__main__":
    main()
