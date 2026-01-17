import os
import argparse
from functools import partial
from typing import List, Tuple

import networkx as nx

from ant_colony_optimisation import aco_wrapper
from genetic_algorithm import ga_wrapper

def get_input(file_path : str) -> Tuple[List[Tuple[int, int]], List[int], nx.Graph]:
    with open(file_path, "r") as f:
        time_per_task = [int(x) for x in f.readline().split(" ")] # the time required to complete each task
        cpu_per_task = [int(x) for x in f.readline().split(" ")]  # the CPU required to complete each task
        processors = [int(x) for x in f.readline().split(" ")]    # the CPU capacity of each processor

        assert len(time_per_task) == len(cpu_per_task), "The number of tasks in time_per_task and cpu_per_task must be the same."

        constraints = nx.Graph()
        constraints.add_nodes_from(range(len(time_per_task)))
        lines = f.readlines()
        constrained_tasks = list(map(lambda line: [int(x) for x in line.split()], lines))
        for line in constrained_tasks:
            constraints.add_edge(line[0], line[1])

        return list(zip(time_per_task, cpu_per_task)), processors, constraints

def main():
    parser = argparse.ArgumentParser(description = "Optimization Algorithm Selector")
    parser.add_argument("--input_path", type = str, default = "../tests/input.txt", help = "Input file with test data")
    subparsers = parser.add_subparsers(help = "Algorithm choice")
    parser_aco = subparsers.add_parser("aco", help = "Hyperparameter settings for running ACO")
    parser_aco.add_argument("--num_ants", type = int, default = 10)
    parser_aco.add_argument("--num_iterations", type = int, default = 10000)
    parser_aco.add_argument("--evaporation_rate", type = float, default = 0.5)
    parser_aco.set_defaults(func = aco_wrapper)
    parser_ga = subparsers.add_parser("ga", help = "Hyperparameter settings for running GA")
    parser_ga.add_argument("--num_iterations", type = int, default = 1000)
    parser_ga.add_argument("--selection", type = str, choices = ["eltist", "tournament"], default = "elitist")
    parser_ga.add_argument("--crossover", type = str, choices = ["single-point", "multi-point"], default = "single-point")
    parser_ga.set_defaults(func = ga_wrapper)

    args = parser.parse_args()
    input = get_input(args.input_path)
    match args.func.__name__:
        case "aco_wrapper":
            ant_colony_optimisation = partial(args.func, num_ants = args.num_ants, num_iterations = args.num_iterations, evap_rate = args.evaporation_rate)
            result = ant_colony_optimisation(input)
            log_subdir = "aco"
        case "ga_wrapper":
            genetic_algorithm = partial(args.func, num_iterations = args.num_iterations, selection = args.selection, crossover = args.crossover)
            result = genetic_algorithm(input)
            log_subdir = "ga"
        case _:
            print("Invalid algorithm")
            return

    output_path = os.path.join(os.pardir, "results/test_results", log_subdir, args.input_path.split("/")[2])
    with open(output_path, "w") as f:
        if result is not None:
            task_allocation, total_time = result
            f.write(f"The total time to run all the tasks is {total_time}." + "\n")
            f.write("Task allocation:" + "\n")
            for (t, p) in task_allocation:
                f.write(f"Task {t} --> Processor {p}" + "\n")
        else:
            f.write("The algorithm did not manage to find a valid task allocation.")

if __name__ == "__main__":
    main()