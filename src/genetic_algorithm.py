from __future__ import annotations
from typing import List, Tuple, Dict, Optional, Generic, TypeVar
from functools import partial, reduce
from dataclasses import dataclass

from random import choice
from heapq import nlargest
from tqdm import tqdm

import numpy as np
import networkx as nx

import matplotlib.pyplot as plt

from ant_colony_optimisation import check_valid_allocation, quality_function

T = TypeVar('T')
Configuration = List[int]

# class used as a type hint to signal the functions that return random results
class Random(Generic[T]):
    def __init__(self, value : T):
        self.value = value

    # in order to be able to use Random as a subscriptable type hint
    def __getitem__(self, index : int) -> T:
        if index == 0:
            return self.value
        else:
            raise IndexError("Random supports only index 0")

    @staticmethod
    def fromRandom(random: Random[T]) -> T:
        return random.value
    
@dataclass
class Problem:
    tasks : List[Tuple[int, int]]
    processors : List[int]
    constraints : nx.Graph
    
def fitness_function(processors_to_tasks : List[List[int]], problem : Problem) -> float:
    if not check_valid_allocation(processors_to_tasks, problem.constraints):
        return -1.0
    else:
        return quality_function(processors_to_tasks, problem.tasks, problem.processors)
    
def list_of_lists(tasks_to_processors : Configuration, P : int) -> List[List[int]]:
    N = len(tasks_to_processors)
    processors_to_tasks = [[] for _ in range(P)]
    for t in range(N):
        processor = tasks_to_processors[t]
        processors_to_tasks[processor].append(t)

    return processors_to_tasks
    
def generate_population(population_size : int, problem : Problem) -> Random[List[Configuration]]:
    N = len(problem.tasks)
    P = len(problem.processors)
    population = [[np.random.choice(P) for _ in range(N)] for _ in range(population_size)]
    return Random(population)

def tournament_selection(tournament_size : int, percent : float, problem : Problem, population : List[Configuration]) -> Random[List[Configuration]]:
    P = len(problem.processors)
    criterion = lambda x: fitness_function(list_of_lists(x, P), problem)
    new_population = [max([choice(population) for _ in range(tournament_size)], key = criterion) for _ in range(int(percent * len(population)))]
    return Random(new_population)

def elitist_selection(percent : float, problem : Problem, population : List[Configuration]) -> Random[List[Configuration]]:
    P = len(problem.processors)
    criterion = lambda x: fitness_function(list_of_lists(x, P), problem)
    new_population = nlargest(int(percent * len(population)), population, key = criterion)
    return Random(new_population)

def do_crossover(parent1 : Configuration, parent2 : Configuration, type : str) -> Random[Tuple[Configuration, Configuration]]:
    assert len(parent1) == len(parent2), "The number of tasks is not consistent throughout individuals."
    if type == "single-point":
        index = np.random.choice(len(parent1))
        child1 = parent1[:index] + parent2[index:]
        child2 = parent2[:index] + parent1[index:]
    else:
        idx1, idx2 = np.random.choice(len(parent1), 2, replace = False).tolist() # we are going to test just two-point crossover
        child1 = parent1[:idx1] + parent2[idx1:idx2] + parent1[idx2:]
        child2 = parent2[:idx1] + parent1[idx1:idx2] + parent2[idx2:]
    
    return Random((child1, child2))

def perform_mutation(individual : Configuration, P : int) -> Random[Configuration]:
    index = np.random.choice(len(individual)) # we are performing just one mutation
    individual[index] = np.random.choice(P, p = [1 / (P - 1) if i != individual[index] else 0 for i in range(P)])
    return Random(individual)

def propagate(problem : Problem, population : List[Configuration], selection_type : str, crossover_type : str) -> Random[List[Configuration]]:
    if selection_type == "tournament":
        # select `tournament_percent` individuals from the population using the tournament algorithm
        tournament_size = len(population) // 10
        tournament_percent = 0.5
        new_population = Random.fromRandom(tournament_selection(tournament_size, tournament_percent, problem, population))
    else:
        # pick the top `elitist_percent` individuals from the population
        elitist_percent = 0.5
        new_population = Random.fromRandom(elitist_selection(elitist_percent, problem, population))

    # do crossover on the individuals using the provided crossover scheme
    offspring = []
    while len(offspring) + len(new_population) < len(population):
        parent1 = choice(new_population)
        parent2 = choice(new_population)
        if parent1 != parent2:
            child1, child2 = Random.fromRandom(do_crossover(parent1, parent2, crossover_type))
            offspring += [child1, child2]

    # mutate the offspring
    offspring = [Random.fromRandom(perform_mutation(individual, len(problem.processors))) for individual in offspring]

    return Random(new_population + offspring)

def ga_wrapper(input : Tuple[List[Tuple[int, int]], List[int], nx.Graph], num_iterations : int, selection : str, crossover : str) -> Tuple[List[Tuple[int, int]], int]:
    tasks, processors, constraints = input
    P = len(processors)
    problem = Problem(tasks, processors, constraints)
    population_size = 500
    step_size = 100
    
    convert_to_allocation = partial(list_of_lists, P = P)
    create_new_generation = partial(propagate, problem = problem, selection_type = selection, crossover_type = crossover)
    compute_fitness = lambda x: fitness_function(convert_to_allocation(x), problem)
    
    population = Random.fromRandom(generate_population(population_size, problem))
    x = np.arange(0, num_iterations + step_size, step_size)
    y = []

    def get_best(population : List[Configuration]) -> Tuple[Configuration, float]:
        best_individual = None
        best_fitness = -float('inf')
        for x in population:
            current_fitness = compute_fitness(x)
            if current_fitness > best_fitness:
                best_fitness = current_fitness
                best_individual = x

        return best_individual, best_fitness
    
    for i in tqdm(range(1, num_iterations + 1)):
        # determine the best fitness of an individual (for logging purposes)
        best_individual, best_fitness = get_best(population)
        if i == 1 or i % step_size == 0:
            y.append(best_fitness)

        # move on to the next generation
        if i < num_iterations:
            population = Random.fromRandom(create_new_generation(population = population))

    plt.figure(figsize = (15, 10))
    plt.xlabel('Generation')
    plt.ylabel('Fitness')
    plt.title('Evolution of the fitness over the course of the generations')

    plt.plot(x, y, color = 'red')
    plt.savefig("../results/Genetic algorithm convergence.svg")
    
    return list(enumerate(best_individual, start = 1)), sum(t[1] for t in tasks) - best_fitness