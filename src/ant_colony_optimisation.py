from typing import List, Tuple
from itertools import product

from tqdm import trange
 
import numpy as np
import networkx as nx

def best_processor_for_task(pheromone_table : nx.Graph, task_index : int) -> int:
    best_processor = -1
    max_pheromone = -float("inf")
    for edge in pheromone_table.edges(data = True):
        if edge[0] == "T" + str(task_index) and edge[2]["weight"] > max_pheromone:
            best_processor = int(edge[1][1:])
            max_pheromone = edge[2]["weight"]
    
    return best_processor

def check_valid_allocation(processors_to_tasks : List[List[int]], constraints : nx.Graph) -> bool:
    N = constraints.number_of_nodes()
    P = len(processors_to_tasks)
    
    valid_allocation = True
    for t1 in range(N):
        assigned_processor = next([p for p in range(P) if t1 in processors_to_tasks[p]])
        tasks_for_associated_processor = processors_to_tasks[assigned_processor]
        for t2 in constraints[t1]: # `constraints[t1]` returns all the neighbours of t1 in the constraints graph
            if t1 in tasks_for_associated_processor and t2 in tasks_for_associated_processor:
                valid_allocation = False
                break
    
    return valid_allocation

def quality_function(processors_to_tasks : List[List[int]], tasks : List[Tuple[int, int]], processors : List[int]) -> float:
    processor_times = [0 for _ in processors]
    for p in processors_to_tasks:
        total_cpu_usage = 0
        split_indices = [0]
        for t in processors_to_tasks[p]:
            total_cpu_usage += tasks[t][1]
            if (total_cpu_usage + tasks[t][1]) // processors[p] > total_cpu_usage // processors[p]:
                split_indices.append(t)

        if len(processors_to_tasks[p]) > 0:
            split_indices.append(len(processors_to_tasks[p]))

        total_time_for_processor = sum(max([tasks[t][0] for t in processors_to_tasks[p][split_indices[i] : split_indices[i + 1]]]) for i in range(len(split_indices) - 1))
        processor_times[p] = total_time_for_processor
    
    total_time = max(processor_times)
    return sum(t[1] for t in tasks) - total_time

def postprocess(pheromone_table : nx.Graph, tasks : List[Tuple[int, int]], processors : List[int], constraints : nx.Graph) -> Tuple[List[Tuple[int, int]], int] | None:
    task_allocation = [(int(t[1:]), int(p[1:])) for (t, p) in pheromone_table.edges() if int(p[1:]) == best_processor_for_task(pheromone_table, int(t[1:]))]
    processors_to_tasks = {p : [t for t in range(len(tasks)) if (t, p) in task_allocation] for p in range(len(processors))}
    if not check_valid_allocation(processors_to_tasks, constraints):
        return None
    
    quality = quality_function(processors_to_tasks, tasks, processors)
    return task_allocation, sum(t[1] for t in tasks) - quality

def aco_wrapper(input : Tuple[List[Tuple[int, int]], List[int], nx.Graph], num_ants : int, num_iterations : int, evap_rate : float) -> Tuple[List[Tuple[int, int]], int] | None:
    tasks, processors, constraints = input
    N = len(tasks)
    P = len(processors)
    pheromone_table = nx.Graph()
    pheromone_table.add_nodes_from(["T" + str(i) for i in range(N)])
    pheromone_table.add_nodes_from(["P" + str(i) for i in range(P)])
    pheromone_table.add_weighted_edges_from([("T" + str(t), "P" + str(p), 0.0) for t, p in product(range(N), range(P))]) # 0.0 is the initial pheromone level
    
    for _ in trange(num_iterations):
        for _ in range(num_ants):
            # Generate a task allocation
            task_allocation = [[] for _ in range(P)]
            for t in range(N):
                total_pheromones = sum(pheromone_table[t][p1]["weight"] for p1 in range(P))
                proc = np.random.choice(P, p = [pheromone_table[t][p1]["weight"] / total_pheromones for p1 in range(P)])
                task_allocation[proc].append(t)

            # Check if the allocation is valid and assign pheromone to each edge if it is the case
            if check_valid_allocation(task_allocation, constraints):
                quality = quality_function(task_allocation, tasks, processors)
                for j in range(P):
                    tasks_for_processor = task_allocation[j]
                    for i in range(N):
                        if i in tasks_for_processor:
                            pheromone_table[i][j]["weight"] = (1 - evap_rate) * pheromone_table[i][j]["weight"] + quality
                        else:
                            pheromone_table[i][j]["weight"] = (1 - evap_rate) * pheromone_table[i][j]["weight"]

    
    return postprocess(pheromone_table, tasks, processors, constraints)