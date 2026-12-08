import os
import sys
import subprocess
import argparse

from itertools import product
from typing import Tuple
from concurrent.futures import ProcessPoolExecutor, as_completed

def run_single_test(i: int, dataset: str, algo: str) -> Tuple[int, str, int]:
    cmd = [
        sys.executable,
        "wrapper.py",
        "--input_path",
        f"../tests/{dataset}/test{i}.txt",
        algo
    ]
    res = subprocess.run(cmd)
    return i, dataset, res.returncode


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--algo", type = str, choices = ["aco", "ga"], required = True)
    args = parser.parse_args()

    match args.algo:
        case "aco":
            algo = "aco"
            num_tests = 20
        case "ga":
            algo = "ga"
            num_tests = 26
        case _:
            print("Invalid algorithm. Available options: aco, ga")
            return

    datasets = ["alibaba_dataset", "dimacs_dataset"]
    max_workers = min(os.cpu_count() or 1, num_tests)

    with ProcessPoolExecutor(max_workers = max_workers) as executor:
        futures = {executor.submit(run_single_test, i, dataset, algo): (i, dataset) for dataset, i in product(datasets, range(1, num_tests + 1))}

        for future in as_completed(futures):
            dataset_idx, dataset_name = futures[future]
            try:
                i, dataset, returncode = future.result()
                if returncode == 0:
                    print(f"[{dataset}] test{i}.txt finished successfully.")
                else:
                    print(f"[{dataset}] test{i}.txt failed with exit code {returncode}.")
            except Exception as exc:
                print(f"[{dataset_name}] test{dataset_idx}.txt raised an exception: {exc}")

if __name__ == "__main__":
    main()