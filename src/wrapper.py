import os
import argparse
from functools import partial
from typing import List, Tuple
from timeit import default_timer as timer

import networkx as nx

from ant_colony_optimisation import aco_wrapper
from genetic_algorithm import ga_wrapper

def helper(duration : float) -> Tuple[int, int, float]:
    hours, remainder = divmod(duration, 3600)
    minutes, true_seconds = divmod(remainder, 60)
    return int(hours), int(minutes), true_seconds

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
    parser.add_argument("--input_path", type = str, default = "../tests/alibaba_dataset/test1.txt", help = "Input file with test data")
    subparsers = parser.add_subparsers(dest = "command", required = True, help = "Algorithm choice")
    parser_aco = subparsers.add_parser("aco", help = "Hyperparameter settings for running ACO")
    parser_aco.add_argument("--num_ants", type = int, default = 20)
    parser_aco.add_argument("--num_iterations", type = int, default = 5000)
    parser_aco.add_argument("--evaporation_rate", type = float, default = 0.2)
    parser_aco.set_defaults(func = aco_wrapper)
    parser_ga = subparsers.add_parser("ga", help = "Hyperparameter settings for running GA")
    parser_ga.add_argument("--num_iterations", type = int, default = 1000)
    parser_ga.add_argument("--selection", type = str, choices = ["elitist", "tournament"], default = "elitist")
    parser_ga.add_argument("--crossover", type = str, choices = ["single-point", "multi-point"], default = "single-point")
    parser_ga.set_defaults(func = ga_wrapper)

    args = parser.parse_args()
    input = get_input(args.input_path)
    dataset = args.input_path.split("/")[-2]
    num_runs = 10
    match args.func.__name__:
        case "aco_wrapper":
            log_subdir = "aco"
            output_path = os.path.join(os.pardir, "results", log_subdir, dataset, os.path.basename(args.input_path))
            os.makedirs(os.path.dirname(output_path), exist_ok = True)
            
            ant_colony_optimisation = partial(args.func, num_ants = args.num_ants, num_iterations = args.num_iterations, evap_rate = args.evaporation_rate,
                                              output_path = output_path)
            total_times = []
            running_times = []
            for _ in range(num_runs):
                start = timer()
                result = ant_colony_optimisation(input)
                end = timer()
                if result is not None:
                    _, total_time = result
                    total_times.append(total_time)
                    running_times.append(end - start)

            average_total_time = None if len(total_times) == 0 else sum(total_times) / len(total_times)
            average_running_time = None if len(running_times) == 0 else sum(running_times) / len(running_times)
        case "ga_wrapper":
            log_subdir = "ga"
            output_path = os.path.join(os.pardir, "results", log_subdir, dataset, os.path.basename(args.input_path))
            os.makedirs(os.path.dirname(output_path), exist_ok = True)
            
            genetic_algorithm = partial(args.func, num_iterations = args.num_iterations, selection = args.selection, crossover = args.crossover, output_path = output_path)
            total_times = []
            running_times = []
            for _ in range(num_runs):
                start = timer()
                result = genetic_algorithm(input)
                end = timer()
                if result is not None:
                    _, total_time = result
                    total_times.append(total_time)
                    running_times.append(end - start)

            average_total_time = None if len(total_times) == 0 else sum(total_times) / len(total_times)
            average_running_time = None if len(running_times) == 0 else sum(running_times) / len(running_times)
        case _:
            print("Invalid algorithm")
            return
    
    with open(output_path, "w") as f:
        if average_total_time is not None:
            f.write(f"The average time to run all the tasks is {average_total_time}.\n\n")
            hours, minutes, seconds = helper(average_running_time)
            f.write(f"The average running time of the algorithm is {hours} hours, {minutes} minutes and {seconds:.3f} seconds.")
        else:
            f.write("The algorithm did not manage to find a valid task allocation.")

if __name__ == "__main__":
    main()