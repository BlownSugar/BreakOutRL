from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
from collections import defaultdict

import numpy as np

LOGS_DIR = Path(__file__).resolve().parent / "logs"
OUTPUT_TXT = LOGS_DIR / "training_logs_full_report.txt"
OUTPUT_MD = LOGS_DIR / "training_logs_full_report.md"

# Supported algorithm prefixes
SUPPORTED_ALGORITHMS = ["DQN_", "PPO_"]


def load_tensorboard_scalars(run_dir: Path) -> Optional[Dict[str, Dict[str, List]]]:
    """Load all scalar tags from a single TensorBoard run directory."""
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    except ImportError:
        print("Warning: tensorboard not installed. Run: pip install tensorboard")
        return None

    event_files = list(run_dir.glob("events.out.tfevents.*"))
    if not event_files:
        for subdir in run_dir.iterdir():
            if subdir.is_dir():
                event_files = list(subdir.glob("events.out.tfevents.*"))
                if event_files:
                    run_dir = subdir
                    break
    
    if not event_files:
        return None

    try:
        acc = EventAccumulator(str(run_dir))
        acc.Reload()
    except Exception as e:
        print(f"Warning: Could not load TensorBoard data from {run_dir}: {e}")
        return None

    tags = acc.Tags()
    if "scalars" not in tags or not tags["scalars"]:
        return None

    out = {}
    for tag in tags["scalars"]:
        try:
            events = acc.Scalars(tag)
            if events:
                steps = [e.step for e in events]
                values = [e.value for e in events]
                out[tag] = {"step": steps, "value": values}
        except Exception:
            continue
    
    return out if out else None


def detect_algorithm(run_name: str) -> str:
    """Detect the algorithm type from run directory name."""
    run_upper = run_name.upper()
    for prefix in SUPPORTED_ALGORITHMS:
        if run_upper.startswith(prefix):
            return prefix.rstrip("_")
    return "OTHER"


def collect_all_tb_runs() -> Dict[str, List[Tuple[str, Dict]]]:
    """
    Collect TensorBoard data from all algorithm folders.

    Returns:
        Dictionary mapping algorithm name to list of (run_name, data) tuples.
    """
    runs_by_algo: Dict[str, List[Tuple[str, Dict]]] = defaultdict(list)

    if not LOGS_DIR.exists():
        print(f"Warning: Logs directory not found: {LOGS_DIR}")
        return dict(runs_by_algo)

    for path in sorted(LOGS_DIR.iterdir()):
        if not path.is_dir():
            continue

        algo = detect_algorithm(path.name)
        
        # For unknown directories, checks if they contain TensorBoard events
        if algo == "OTHER":
            has_events = (
                list(path.glob("events.out.tfevents.*")) or
                any(list(sub.glob("events.out.tfevents.*")) for sub in path.iterdir() if sub.is_dir())
            )
            if not has_events:
                continue

        data = load_tensorboard_scalars(path)
        if data:
            runs_by_algo[algo].append((path.name, data))

    return dict(runs_by_algo)


def format_scalar_series(
    tag: str, 
    steps: List[int], 
    values: List[float], 
    max_rows: int = 50,
    indent: str = "  "
) -> str:
    """Format a single scalar as step -> value table, optionally truncated."""
    lines = [f"{indent}{tag}", f"{indent}" + "-" * 50]
    n = len(steps)
    
    if n == 0:
        return lines[0] + f"\n{indent}  (no data)\n"

    if n <= max_rows:
        for s, v in zip(steps, values):
            lines.append(f"{indent}  step {s:>10}  ->  {v:.6g}")
    else:
        half = max_rows // 2
        for i in range(half):
            lines.append(f"{indent}  step {steps[i]:>10}  ->  {values[i]:.6g}")
        lines.append(f"{indent}  ... ({n - max_rows} steps omitted) ...")
        for i in range(n - half, n):
            lines.append(f"{indent}  step {steps[i]:>10}  ->  {values[i]:.6g}")
    
    return "\n".join(lines) + "\n"


def categorize_tags(tags: set) -> Dict[str, List[str]]:
    """Categorize metric tags by their prefix."""
    categories = defaultdict(list)
    known_prefixes = ["eval", "train", "rollout", "time", "custom"]
    
    for tag in sorted(tags):
        categorized = False
        for prefix in known_prefixes:
            if tag.startswith(f"{prefix}/"):
                categories[prefix].append(tag)
                categorized = True
                break
        if not categorized:
            categories["other"].append(tag)
    
    return dict(categories)


def format_summary_stats(runs: List[Tuple[str, Dict]], algorithm: str) -> List[str]:
    """Generate summary statistics for a set of runs."""
    lines = []

    if not runs:
        lines.append(f"  No {algorithm} runs found.")
        return lines

    # Collect all unique tags
    all_tags = set()
    for _, data in runs:
        all_tags.update(data.keys())

    # Group tags by category
    tag_categories = categorize_tags(all_tags)
    
    # Define display order
    category_order = ["eval", "train", "rollout", "time", "custom", "other"]

    for category in category_order:
        tags = tag_categories.get(category, [])
        if not tags:
            continue

        lines.append(f"\n  [{category.upper()} metrics]")

        for tag in sorted(tags):
            last_values = []
            all_values = []
            
            for run_name, data in runs:
                if tag not in data:
                    continue
                vals = data[tag]["value"]
                if vals:
                    last_values.append((run_name, vals[-1], data[tag]["step"][-1]))
                    all_values.extend(vals)

            if last_values:
                lines.append(f"\n    {tag}:")
                for rn, v, s in last_values:
                    lines.append(f"      {rn}  last={v:.6g}  @step={s:,}")

                vs = [v for _, v, _ in last_values]
                if len(vs) > 1:
                    lines.append(
                        f"      → across runs: mean={np.mean(vs):.6g}, "
                        f"std={np.std(vs):.6g}, min={np.min(vs):.6g}, max={np.max(vs):.6g}"
                    )
                
                if len(all_values) > 10:
                    lines.append(
                        f"      → all values:  mean={np.mean(all_values):.6g}, "
                        f"max={np.max(all_values):.6g}"
                    )

    return lines


def load_evaluations_npz() -> Optional[Dict[str, np.ndarray]]:
    """Load evaluations.npz if it exists."""
    ev_path = LOGS_DIR / "evaluations.npz"
    if not ev_path.exists():
        return None

    try:
        data = np.load(ev_path)
        return {key: data[key] for key in data.files}
    except Exception as e:
        print(f"Warning: Could not load evaluations.npz: {e}")
        return None


def format_evaluations_section(eval_data: Optional[Dict[str, np.ndarray]]) -> List[str]:
    """Format the evaluations.npz section."""
    lines = []

    if eval_data is None:
        lines.append("  evaluations.npz not found.")
        return lines

    timesteps = eval_data.get("timesteps")
    results = eval_data.get("results")

    if timesteps is None or results is None:
        lines.append("  evaluations.npz found but missing expected data.")
        lines.append(f"  Available keys: {list(eval_data.keys())}")
        return lines

    if results.size == 0:
        lines.append("  (empty results)")
        return lines

    means = results.mean(axis=1)
    stds = results.std(axis=1)
    n_evals = len(timesteps)
    n_episodes = results.shape[1] if results.ndim > 1 else 1

    lines.append(f"  Evaluation checkpoints: {n_evals}")
    lines.append(f"  Episodes per eval:      {n_episodes}")
    lines.append("")
    lines.append("  timestep          mean_reward    std_reward")
    lines.append("  " + "-" * 50)

    # Show with truncation for large datasets
    max_display = 50
    if n_evals <= max_display:
        for i in range(n_evals):
            lines.append(f"  {timesteps[i]:>12,}    {means[i]:>12.4f}    {stds[i]:.4f}")
    else:
        show_each = max_display // 2
        for i in range(show_each):
            lines.append(f"  {timesteps[i]:>12,}    {means[i]:>12.4f}    {stds[i]:.4f}")
        lines.append(f"  ... ({n_evals - max_display} evaluations omitted) ...")
        for i in range(n_evals - show_each, n_evals):
            lines.append(f"  {timesteps[i]:>12,}    {means[i]:>12.4f}    {stds[i]:.4f}")

    lines.append("")
    lines.append(f"  Final eval:  mean_reward = {means[-1]:.4f} ± {stds[-1]:.4f}  @ step {timesteps[-1]:,}")

    if n_evals >= 2:
        best_idx = int(means.argmax())
        lines.append(f"  Best eval:   mean_reward = {means[best_idx]:.4f}  @ step {timesteps[best_idx]:,}")
        
        # Additional statistics
        lines.append("")
        lines.append(f"  Overall: mean={np.mean(means):.4f}, improvement={means[-1] - means[0]:.4f}")

    return lines


def generate_comparison_section(runs_by_algo: Dict[str, List]) -> List[str]:
    """Generate cross-algorithm comparison if multiple algorithms present."""
    lines = []
    
    # Get algorithms with actual runs
    algos_with_runs = [algo for algo, runs in runs_by_algo.items() if runs]
    
    if len(algos_with_runs) < 2:
        return lines
    
    lines.append("## ALGORITHM COMPARISON")
    lines.append("")
    lines.append("  Algorithm    Runs    Key Metrics (last values)")
    lines.append("  " + "-" * 60)
    
    for algo in algos_with_runs:
        runs = runs_by_algo[algo]
        n_runs = len(runs)
        
        # Find key metrics
        key_metrics = []
        for run_name, data in runs:

            for tag in ["eval/win_rate", "eval/mean_reward", "rollout/ep_rew_mean"]:
                if tag in data and data[tag]["value"]:
                    val = data[tag]["value"][-1]
                    metric_name = tag.split("/")[-1]
                    key_metrics.append(f"{metric_name}={val:.4g}")
                    break
        
        metrics_str = ", ".join(key_metrics[:3]) if key_metrics else "N/A"
        lines.append(f"  {algo:<12} {n_runs:<7} {metrics_str}")
    
    lines.append("")
    return lines


def main():
    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    lines = []
    lines.append("=" * 70)
    lines.append("BREAKOUT RL – FULL TRAINING LOGS REPORT")
    lines.append("(Consolidated from TensorBoard runs + evaluations)")
    lines.append(f"Generated from: {LOGS_DIR}")
    lines.append("Supported algorithms: DQN, PPO")
    lines.append("=" * 70)
    lines.append("")

    # Collect all TensorBoard runs
    print("Collecting TensorBoard runs...")
    runs_by_algo = collect_all_tb_runs()
    
    total_runs = sum(len(runs) for runs in runs_by_algo.values())
    print(f"Found {total_runs} total run(s) across {len(runs_by_algo)} algorithm(s)")

    section_num = 1

    # Algorithm comparison if there are multiple
    comparison_lines = generate_comparison_section(runs_by_algo)
    if comparison_lines:
        lines.append(f"## {section_num}. ALGORITHM COMPARISON")
        section_num += 1
        lines.extend(comparison_lines[2:])  # Skip redundant header
        lines.append("")

    # Process each algorithm
    algo_order = ["DQN", "PPO", "OTHER"]
    
    for algo in algo_order:
        runs = runs_by_algo.get(algo, [])
        
        if not runs and algo == "OTHER":
            continue

        lines.append(f"## {section_num}. {algo} TENSORBOARD RUNS")
        lines.append("")
        section_num += 1

        if not runs:
            lines.append(f"  No {algo}_* TensorBoard runs found under {LOGS_DIR}/")
            lines.append("")
            continue

        lines.append(f"  Found {len(runs)} run(s):")
        for run_name, data in runs:
            n_metrics = len(data)
            lines.append(f"    • {run_name} ({n_metrics} metrics)")
        lines.append("")

        # Detailed per-run data
        for run_name, data in runs:
            lines.append(f"  ━━━ Run: {run_name} ━━━")
            lines.append("")
            
            # Categorize and display
            tag_categories = categorize_tags(set(data.keys()))
            category_order = ["eval", "train", "rollout", "time", "custom", "other"]
            
            for category in category_order:
                tags = tag_categories.get(category, [])
                if not tags:
                    continue
                    
                lines.append(f"  [{category.upper()}]")
                for tag in sorted(tags):
                    steps = data[tag]["step"]
                    values = data[tag]["value"]
                    lines.append(format_scalar_series(tag, steps, values, max_rows=30, indent="  "))
            
            lines.append("")

    # Summary statistics
    lines.append(f"## {section_num}. SUMMARY STATISTICS")
    lines.append("(Last values per run, aggregated across runs)")
    lines.append("")
    section_num += 1

    for algo in algo_order:
        runs = runs_by_algo.get(algo, [])
        if not runs:
            continue

        lines.append(f"### {algo}")
        lines.extend(format_summary_stats(runs, algo))
        lines.append("")

    if not any(runs_by_algo.values()):
        lines.append("  No TensorBoard runs found.")
        lines.append("")

    # Evaluations
    lines.append(f"## {section_num}. EVALUATION CALLBACK DATA")
    lines.append("(evaluations.npz)")
    lines.append("")
    section_num += 1

    eval_data = load_evaluations_npz()
    lines.extend(format_evaluations_section(eval_data))
    lines.append("")

    report = "\n".join(lines)

    OUTPUT_TXT.write_text(report, encoding="utf-8")
    print(f"Written: {OUTPUT_TXT}")

    md_lines = []
    for line in lines:
        if line.startswith("## "):
            md_lines.append("")
            md_lines.append(line.replace("## ", "## "))
        elif line.startswith("### "):
            md_lines.append("")
            md_lines.append(line)
        elif line.startswith("  ━━━"):
            md_lines.append("")
            md_lines.append(line.replace("━━━", "**").replace(" ━━━", "**"))
        else:
            md_lines.append(line)
    
    md_content = "\n".join(md_lines)
    OUTPUT_MD.write_text(md_content, encoding="utf-8")
    print(f"Written: {OUTPUT_MD}")
    
    print("\n" + "=" * 50)
    print("EXPORT SUMMARY")
    print("=" * 50)
    for algo, runs in runs_by_algo.items():
        if runs:
            print(f"  {algo}: {len(runs)} run(s)")
    print(f"  Evaluations.npz: {'Found' if eval_data else 'Not found'}")
    print("=" * 50)


if __name__ == "__main__":
    main()