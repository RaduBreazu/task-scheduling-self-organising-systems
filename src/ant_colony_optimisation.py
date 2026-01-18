from typing import List, Tuple, TypeVar
from itertools import product

from tqdm import trange
 
import numpy as np
import networkx as nx

T = TypeVar('T')

# Function that computes the maximum of a number of lists (the lists must be fully evaluated before using this function)
def get_max(lst : List[T], /, *, default_value, key = None):
    it = iter(lst)
    try:
        _ = next(it)
    except StopIteration:
        return default_value
    
    return max(lst, key = key)

def best_processor_for_task(pheromone_table : nx.Graph, task_index : int) -> int:
    best_processor = -1
    max_pheromone = -float("inf")
    for edge in pheromone_table.edges(data = True):
        if edge[0] == task_index and edge[2]["weight"] > max_pheromone:
            best_processor = edge[1]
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

def quality_function(processors_to_tasks : List[List[int]], tasks : List[Tuple[int, int]], processors : List[int]) -> float:
    processor_times = [0 for _ in processors]
    for p in range(len(processors_to_tasks)):
        total_cpu_usage = 0
        split_indices = [0]
        
        # we are tracking the indices (not the task IDs) where CPU capacity is exceeded, because of `processors_to_tasks[p][split_indices[i] : split_indices[i + 1]]`
        for i, t in enumerate(processors_to_tasks[p]):
            if total_cpu_usage + tasks[t][1] > processors[p]:
                # this task exceeds capacity, so we need start new batch
                split_indices.append(i)
                total_cpu_usage = tasks[t][1]
            else:
                total_cpu_usage += tasks[t][1]

        if len(processors_to_tasks[p]) > 0:
            split_indices.append(len(processors_to_tasks[p]))

        total_time_for_processor = sum(get_max([tasks[t][0] for t in processors_to_tasks[p][split_indices[i] : split_indices[i + 1]]], default_value = 0) for i in range(len(split_indices) - 1))
        processor_times[p] = total_time_for_processor
    
    total_time = max(processor_times)
    return sum(t[0] for t in tasks) - total_time

def postprocess(pheromone_table : nx.Graph, tasks : List[Tuple[int, int]], processors : List[int], constraints : nx.Graph) -> Tuple[List[Tuple[int, int]], int] | None:
    task_allocation = [(t, p) for (t, p) in pheromone_table.edges() if p == best_processor_for_task(pheromone_table, t)]
    processors_to_tasks = [[t for t in range(len(tasks)) if (t, p) in task_allocation] for p in range(len(processors))]
    if not check_valid_allocation(processors_to_tasks, constraints):
        return None
    
    quality = quality_function(processors_to_tasks, tasks, processors)
    return [(t + 1, p) for (t, p) in task_allocation], sum(t[0] for t in tasks) - quality

def aco_wrapper(input : Tuple[List[Tuple[int, int]], List[int], nx.Graph], num_ants : int, num_iterations : int, evap_rate : float) -> Tuple[List[Tuple[int, int]], int] | None:
    tasks, processors, constraints = input
    N = len(tasks)
    P = len(processors)
    pheromone_table = nx.DiGraph()
    pheromone_table.add_nodes_from(range(N))
    pheromone_table.add_nodes_from(range(P))
    pheromone_table.add_weighted_edges_from([(t, p, 0.0) for t, p in product(range(N), range(P))]) # 0.0 is the initial pheromone level

    # Initialize a copy of the pheromone table (the ants directly update this copy)
    pheromone_table_copy = nx.DiGraph()
    pheromone_table_copy.add_nodes_from(range(N))
    pheromone_table_copy.add_nodes_from(range(P))
    
    for i in trange(num_iterations):
        # (Re)set the weights in the copy pheromone table
        if i == 0:
            pheromone_table_copy.add_weighted_edges_from([(t, p, 0.0) for t, p in product(range(N), range(P))])
        else:
            for (t, p) in product(range(N), range(P)):
                pheromone_table_copy[t][p]["weight"] = 0.0
        
        for _ in range(num_ants):
            # Generate a task allocation
            task_allocation = [[] for _ in range(P)]
            for t in range(N):
                total_pheromones = sum(pheromone_table[t][p1]["weight"] for p1 in range(P))
                prob_distribution = [pheromone_table[t][p1]["weight"] / total_pheromones for p1 in range(P)] if total_pheromones > 0 else [1 / P for _ in range(P)]
                proc = np.random.choice(P, p = prob_distribution)
                task_allocation[proc].append(t)

            # Check if the allocation is valid and assign pheromone to each edge if it is the case
            if check_valid_allocation(task_allocation, constraints):
                quality = quality_function(task_allocation, tasks, processors)
                for j in range(P):
                    tasks_for_processor = task_allocation[j]
                    for i in range(N):
                        if i in tasks_for_processor:
                            pheromone_table_copy[i][j]["weight"] += quality

        # Update the pheromone table after all ants have explored the environment in the current iteration
        for j in range(P):
            tasks_for_processor = task_allocation[j]
            for i in range(N):
                if i in tasks_for_processor:
                    pheromone_table[i][j]["weight"] = (1 - evap_rate) * pheromone_table[i][j]["weight"] + pheromone_table_copy[i][j]["weight"]
                else:
                    pheromone_table[i][j]["weight"] = (1 - evap_rate) * pheromone_table[i][j]["weight"]

    
    return postprocess(pheromone_table, tasks, processors, constraints)