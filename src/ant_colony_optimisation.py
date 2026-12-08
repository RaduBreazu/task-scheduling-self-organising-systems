from typing import List, Tuple
from itertools import product
from pathlib import Path

from tqdm import trange
 
import random
import heapq
import networkx as nx

def best_processor_for_task(pheromone_table : nx.Graph, task_index : int) -> int:
    best_processor = -1
    max_pheromone = -float("inf")
    for edge in pheromone_table.edges(data = True):
        t = int(edge[0][1:])
        p = int(edge[1][1:])
        if t == task_index and edge[2]["weight"] > max_pheromone:
            best_processor = p
            max_pheromone = edge[2]["weight"]
    
    return best_processor

def check_valid_allocation(processors_to_tasks : List[List[int]], constraints : nx.Graph) -> bool:
    N = constraints.number_of_nodes()
    P = len(processors_to_tasks)
    
    valid_allocation = True
    for t1 in range(N):
        assigned_processor = next((p for p in range(P) if t1 in processors_to_tasks[p]))
        tasks_for_associated_processor = processors_to_tasks[assigned_processor]
        for t2 in constraints[t1]: # `constraints[t1]` returns all the neighbours of t1 in the constraints graph
            if t1 in tasks_for_associated_processor and t2 in tasks_for_associated_processor:
                valid_allocation = False
                break
    
    return valid_allocation

def quality_function(processors_to_tasks : List[List[int]], tasks : List[Tuple[int, int]], processors : List[int]) -> int:
    processor_times = [0 for _ in processors]

    for p, task_queue in enumerate(processors_to_tasks):
        capacity = processors[p]
        used_cpu = 0
        current_time = 0
        idx = 0
        n_tasks = len(task_queue)

        running: List[Tuple[int, int]] = [] # list used as a min-heap of (end_time, cpu_used_by_task)

        while idx < n_tasks or len(running) > 0:
            # dispatch as many queued tasks as can fit right now
            while idx < n_tasks:
                t_id = task_queue[idx]
                duration, cpu = tasks[t_id]
                if used_cpu + cpu <= capacity:
                    used_cpu += cpu
                    heapq.heappush(running, (current_time + duration, cpu))
                    idx += 1
                else:
                    break

            # if nothing more fits right now (or queue is exhausted), advance time to the next task completion(s) to free CPU
            if len(running) > 0:
                next_end = running[0][0]
                current_time = next_end
                while len(running) > 0 and running[0][0] <= current_time:
                    _, freed_cpu = heapq.heappop(running)
                    used_cpu -= freed_cpu

        processor_times[p] = current_time

    total_time = max([0] + processor_times)
    return sum(t[0] for t in tasks) - total_time

def postprocess(pheromone_table : nx.Graph, tasks : List[Tuple[int, int]], processors : List[int], constraints : nx.Graph) -> Tuple[List[Tuple[int, int]], int] | None:
    # task_allocation = [(t, p) for (t, p) in pheromone_table.edges() if p == best_processor_for_task(pheromone_table, t)]
    task_allocation = [(t, p) for t in [int(t1[1:]) for t1, _ in pheromone_table.edges()] if (p := best_processor_for_task(pheromone_table, t)) > -1]
    processors_to_tasks = [[t for t in range(len(tasks)) if (t, p) in task_allocation] for p in range(len(processors))]
    if not check_valid_allocation(processors_to_tasks, constraints):
        return None
    
    quality = quality_function(processors_to_tasks, tasks, processors)
    return [(t + 1, p) for (t, p) in task_allocation], sum(t[0] for t in tasks) - quality

def aco_wrapper(input : Tuple[List[Tuple[int, int]], List[int], nx.Graph], num_ants : int, num_iterations : int, evap_rate : float, output_path : Path) -> Tuple[List[Tuple[int, int]], int] | None:
    tasks, processors, constraints = input
    N = len(tasks)
    P = len(processors)
    task_indices = range(N)
    processor_indices = range(P)
    pheromone_table = nx.DiGraph()
    pheromone_table.add_nodes_from([f"T{i}" for i in task_indices])
    pheromone_table.add_nodes_from([f"P{i}" for i in processor_indices])
    pheromone_table.add_weighted_edges_from([(f"T{t}", f"P{p}", 0.0) for t, p in product(task_indices,  processor_indices)]) 

    # Initialize a copy of the pheromone table (the ants directly update this copy)
    pheromone_table_copy = nx.DiGraph()
    pheromone_table_copy.add_nodes_from([f"T{i}" for i in task_indices])
    pheromone_table_copy.add_nodes_from([f"P{i}" for i in processor_indices])
    
    with open(output_path, "w") as f:
        node_ordering = sorted(task_indices, key = lambda t: constraints.degree(t), reverse = True)
        degrees = [1 + constraints.degree(t) for t in task_indices]
        
        for i in trange(num_iterations, file = f, mininterval = 2, miniters = 30):
            # (Re)set the weights in the copy pheromone table
            if i == 0:
                pheromone_table_copy.add_weighted_edges_from([(f"T{t}", f"P{p}", 0.0) for t, p in product(task_indices, processor_indices)])
            else:
                for (t, p) in product(task_indices, processor_indices):
                    pheromone_table_copy[f"T{t}"][f"P{p}"]["weight"] = 0.0
            
            for _ in range(num_ants):
                # Generate a task allocation
                task_allocation = [[] for _ in processor_indices]
                load = [0 for _ in processor_indices]
                for t in node_ordering:
                    prob_distribution = [pheromone_table[f"T{t}"][f"P{p1}"]["weight"] * (degrees[t] / (1.0 + load[p1])) for p1 in processor_indices]
                    dist = prob_distribution if any(x > 0 for x in prob_distribution) else [1 / P for _ in processor_indices]
                    proc = random.choices(processor_indices, weights = dist, k = 1)[0]
                    task_allocation[proc].append(t)
                    load[proc] += tasks[t][0]

                # Check if the allocation is valid and assign pheromone to each edge if it is the case
                if check_valid_allocation(task_allocation, constraints):
                    quality = quality_function(task_allocation, tasks, processors)
                    for j, tasks_for_processor in enumerate(task_allocation):
                        for i in tasks_for_processor:
                            pheromone_table_copy[f"T{i}"][f"P{j}"]["weight"] += quality

            # Update the pheromone table after all ants have explored the environment in the current iteration
            for t, p in product(task_indices, processor_indices):
                curr = pheromone_table[f"T{t}"][f"P{p}"]["weight"]
                delta = pheromone_table_copy[f"T{t}"][f"P{p}"]["weight"]
                pheromone_table[f"T{t}"][f"P{p}"]["weight"] = (1.0 - evap_rate) * curr + delta

    
    return postprocess(pheromone_table, tasks, processors, constraints)