import os
import sys
import subprocess
import argparse

from itertools import chain, product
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
        case "ga":
            algo = "ga"
        case _:
            print("Invalid algorithm. Available options: aco, ga")
            return

    dataset_characteristics = [("alibaba_dataset", 20), ("dimacs_dataset", 26)]
    max_workers = min(os.cpu_count() or 1, sum(x[1] for x in dataset_characteristics))
    iter = (product([dataset], range(1, num_tests + 1)) for (dataset, num_tests) in dataset_characteristics)
    gen = chain(iter)

    with ProcessPoolExecutor(max_workers = max_workers) as executor:
        futures = {executor.submit(run_single_test, i, dataset, algo): (i, dataset) for elem in gen for dataset, i in elem}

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