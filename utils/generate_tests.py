import os
import random
import itertools
import pandas as pd
from pathlib import Path

def load_alibaba_timeline(task_csv_path: str, machine_csv_path: str, max_rows: int = 10000000, cpu_scale: int = 100) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Loads Alibaba machines and sorts real tasks chronologically by start_time."""
    machine_cols = ["machine_id", "time_stamp", "fd1", "fd2", "cpu_num", "mem_size", "status"]
    machines_df = pd.read_csv(machine_csv_path, names = machine_cols, header = None)
    machines_df["cpu_num"] = pd.to_numeric(machines_df["cpu_num"], errors = "coerce")
    machines_df = machines_df[(machines_df["status"] == "USING") & (machines_df["cpu_num"] > 0)].drop_duplicates(subset = ["machine_id"]).copy()

    # Convert CPU capacities to abstract units
    machines_df["cpu_num"] = (machines_df["cpu_num"] * cpu_scale).astype(int)

    task_cols = ["task_name", "instance_num", "job_name", "task_type", "status", "start_time", "end_time", "plan_cpu", "plan_mem"]
    tasks_df = pd.read_csv(task_csv_path, names = task_cols, header = None, nrows = max_rows)

    tasks_df = tasks_df[(tasks_df["status"] == "Terminated") & (tasks_df["start_time"] > 0) & (tasks_df["end_time"] > tasks_df["start_time"])
                        & (tasks_df["plan_cpu"] > 0)].copy()

    tasks_df["duration"] = (tasks_df["end_time"] - tasks_df["start_time"]).astype(int)
    tasks_df["plan_cpu"] = tasks_df["plan_cpu"].astype(int)
    tasks_df = tasks_df.sort_values(by = "start_time").reset_index(drop = True)
    return tasks_df, machines_df


def generate_alibaba_tests(task_csv_path: str, machine_csv_path: str, output_dir: Path = Path("../tests/alibaba_dataset"), window_configs: list = None,
                           window_seconds: int = 600, step_seconds: int = 21600) -> None:
    """
    Extracts real chronological snapshots where tasks were actually arriving/running concurrently.
    window_configs: list of tuples (target_num_tasks, num_machines)
    """
    if window_configs is None:
        window_configs = [(50, 10), (100, 20), (200, 40), (500, 80)]

    os.makedirs(output_dir, exist_ok = True)
    tasks_df, machines_df = load_alibaba_timeline(task_csv_path, machine_csv_path)

    min_t = tasks_df["start_time"].min()
    max_t = tasks_df["start_time"].max()
    summary_records = []

    for scale_idx, (target_tasks, num_machines) in enumerate(window_configs):
        snapshots_found = 0
        current_t = min_t + (scale_idx * 3600)  # Offset start hour per scale

        # Slide through the real timeline to capture 5 distinct chronological windows per scale
        while current_t < max_t and snapshots_found < 5:
            # Find tasks starting within a 10-minute (600s) real-world arrival burst
            window_df = tasks_df[(tasks_df["start_time"] >= current_t) & (tasks_df["start_time"] <= current_t + window_seconds)]

            # Keep tasks belonging to multi-task jobs active in this window so conflicts exist
            job_counts = window_df["job_name"].value_counts()
            multi_jobs = job_counts[job_counts > 1].index
            conflict_window_df = window_df[window_df["job_name"].isin(multi_jobs)]

            if len(conflict_window_df) >= target_tasks:
                # Take the exact first `target_tasks` in chronological arrival order
                slice_df = conflict_window_df.iloc[:target_tasks].reset_index(drop = True)

                # Sample active cluster machines matching the scale
                sampled_machines = machines_df.sample(n = min(num_machines, len(machines_df)), random_state = snapshots_found + 100)
                cpu_capacities = (sampled_machines["cpu_num"].astype(int).tolist())

                task_times = slice_df["duration"].tolist()
                task_cpu_demands = slice_df["plan_cpu"].tolist()

                # Build 0-based anti-affinity pairs from tasks in the same job
                conflict_pairs = []
                for _, group in slice_df.groupby("job_name"):
                    if len(group) > 1:
                        for u, v in itertools.combinations(group.index.tolist(), 2):
                            conflict_pairs.append((u, v))

                # Basic feasibility guard: ensure total CPU demand fits total cluster CPU capacity
                # and largest clique doesn't exceed available processors
                max_clique = slice_df["job_name"].value_counts().max()
                if (sum(task_cpu_demands) <= sum(cpu_capacities) and max_clique <= num_machines):
                    snapshots_found += 1
                    day_num = int((current_t - min_t) // 86400) + 1
                    hour_num = int(((current_t - min_t) % 86400) // 3600)

                    filename = f"test{5 * scale_idx + snapshots_found}.txt" # f"alibaba_day{day_num}_h{hour_num:02d}_T{target_tasks}_M{num_machines}.txt"
                    filepath = os.path.join(output_dir, filename)

                    with open(filepath, "w") as f:
                        f.write(" ".join(map(str, task_times)) + "\n")
                        f.write(" ".join(map(str, task_cpu_demands)) + "\n")
                        f.write(" ".join(map(str, cpu_capacities)) + "\n")
                        for idx, (u, v) in enumerate(sorted(conflict_pairs)):
                            f.write(f"{u} {v}" + ("\n" if idx < len(conflict_pairs) - 1 else ""))

                    n = len(task_times)
                    density = len(conflict_pairs) / (n * (n - 1) / 2)

                    summary_records.append({
                        "instance": filename,
                        "trace_day": day_num,
                        "trace_hour": f"{hour_num:02d}:00",
                        "tasks": n,
                        "processors": len(cpu_capacities),
                        "conflicts": len(conflict_pairs),
                        "max_clique": max_clique,
                        "conflict_density": round(density, 4),
                        "cpu_load_ratio": round(sum(task_cpu_demands) / sum(cpu_capacities), 4)
                    })

            current_t += step_seconds

    summary_df = pd.DataFrame(summary_records)
    summary_df.to_csv(os.path.join(output_dir, "dataset_statistics.csv"), index = False)
    print(f"Generated {len(summary_records)} chronological instances in '{output_dir}/'")


def write_dimacs_instance(out_path: Path, task_times: list[int | float], task_cpus: list[int | float], cpu_capacities: list[int | float],
                          conflicts: list[tuple[int, int]]) -> None:
    assert len(task_times) == len(task_cpus), "task_times and task_cpus must have the same length"

    n_tasks = len(task_times)
    clean_conflicts: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()

    for u, v in conflicts:
        if u == v or not (0 <= u < n_tasks and 0 <= v < n_tasks):
            continue
        pair = (min(u, v), max(u, v))
        if pair not in seen:
            seen.add(pair)
            clean_conflicts.append(pair)

    with out_path.open("w", encoding = "utf-8") as f:
        f.write(" ".join(str(x) for x in task_times) + "\n")
        f.write(" ".join(str(x) for x in task_cpus) + "\n")
        f.write(" ".join(str(x) for x in cpu_capacities) + "\n")
        for idx, (u, v) in enumerate(clean_conflicts):
            f.write(f"{u} {v}" + ("\n" if idx < len(clean_conflicts) - 1 else ""))


def load_dimacs_col_to_instance(col_path: Path, num_cpus: int = 10, cpu_capacity: int = 200, seed: int = 42) -> tuple[list[int], list[int], list[int], list[tuple[int, int]]]:
    rng = random.Random(seed)
    n_vertices = 0
    conflicts: list[tuple[int, int]] = []

    with col_path.open("r", encoding = "utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue
            if parts[0] == "p" and len(parts) >= 3:
                n_vertices = int(parts[2])
            elif parts[0] == "e" and len(parts) >= 3:
                # Convert 1-based DIMACS IDs to 0-based indices
                u, v = int(parts[1]) - 1, int(parts[2]) - 1
                conflicts.append((u, v))

    task_times = [rng.randrange(5, 105, 5) for _ in range(n_vertices)]
    task_cpus = [rng.randrange(5, 155, 5) for _ in range(n_vertices)]
    cpu_capacities = [cpu_capacity for _ in range(num_cpus)]

    return task_times, task_cpus, cpu_capacities, conflicts


def get_alibaba_dataset(task_csv_path: Path, machine_csv_path: Path, output_dir: Path) -> None:
    generate_alibaba_tests(task_csv_path.name, machine_csv_path.name, output_dir, window_seconds = 3600, step_seconds = 1800)


def get_dimacs_dataset(col_path: Path, out_path: Path) -> None:
    out_path.mkdir(parents = True, exist_ok = True)
    col_files = sorted(col_path.glob("*.col"))
    df = pd.read_csv(os.path.join(col_path, "processor_requirements.csv"))

    summary_records = []
    for idx, f in enumerate(col_files):
        num_cpus = df.loc[df["test_name"] == f.name, "processors"].item()
        task_times, task_cpus, cpu_capacities, conflicts = load_dimacs_col_to_instance(f, num_cpus, seed = 42 + idx)
        write_dimacs_instance(Path(os.path.join(out_path, f"test{idx}.txt")), task_times, task_cpus, cpu_capacities, conflicts)

        n = len(cpu_capacities)
        m = len(conflicts)
        summary_records.append({
            "instance": f.name,
            "tasks": len(task_times),
            "processors": n,
            "conflicts": m,
            "conflict_density": round((2.0 * m) / (n * (n - 1)), 4),
            "cpu_load_ratio": round(sum(task_cpus) / sum(cpu_capacities), 4)
        })

    statistics_df = pd.DataFrame(summary_records)
    statistics_df.to_csv(os.path.join(out_path, "dataset_statistics.csv"), index = False)
    print(f"Generated the test instances for the DIMACS dataset.")


def write_chromatic_numbers(col_path : Path) -> None:
    """ For the graphs for which the chromatic number is not known (from the dataset description), an upper bound estimate is provided. """
    chromatic_numbers = [
        ("inithx.i.1.col", 54),
        ("fpsol2.i.1.col", 65),
        ("fpsol2.i.3.col", 30),
        ("inithx.i.3.col", 31),
        ("queen13_13.col", 13),
        ("inithx.i.2.col", 31),
        ("fpsol2.i.2.col", 30),
        ("queen5_5.col", 5),
        ("queen7_7.col", 7),
        ("zeroin.i.1.col", 49),
        ("queen9_9.col", 10),
        ("queen11_11.col", 11),
        ("zeroin.i.2.col", 30),
        ("zeroin.i.3.col", 30),
        ("mulsol.i.1.col", 49),
        ("mulsol.i.3.col", 31),
        ("mulsol.i.2.col", 31),
        ("queen15_15.col", 113), # chromatic number not known a priori
        ("queen8_8.col", 9),
        ("mulsol.i.5.col", 31),
        ("mulsol.i.4.col", 31),
        ("queen6_6.col", 7),
        ("queen12_12.col", 72), # chromatic number not known a priori
        ("queen10_10.col", 50), # chromatic number not known a priori
        ("latin_square_10.col", 87), # guaranteed upper bound (Brooks' theorem)
        ("queen16_16.col", 128), # chromatic number not known a priori
        ("queen14_14.col", 98) # chromatic number not known a priori
    ]

    stats = [{"test_name" : name, "processors" : P} for name, P in chromatic_numbers]
    df = pd.DataFrame(stats)
    df.to_csv(os.path.join(col_path, "processor_requirements.csv"), index = False)


def main() -> None:
    col_path = Path("../tests/dimacs_dataset_raw")
    out_path = Path("../tests/dimacs_dataset")
    
    get_alibaba_dataset(task_csv_path = Path("batch_task.csv"), machine_csv_path = Path("machine_meta.csv"), output_dir = Path("../tests/alibaba_dataset"))
    write_chromatic_numbers(col_path)
    get_dimacs_dataset(col_path, out_path)
    os.remove(os.path.join(col_path, "processor_requirements.csv"))

if __name__ == "__main__":
    main()