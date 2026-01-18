import os
import random

def main() -> None:
    random.seed(42)
    path = os.path.join(os.pardir, "tests")
    task_times = [int((1 + 0.5 * i) * 100) for i in range(19)] # generate task times from 100 to 1000 in increments of 50
    cpu_demands = list(range(5, 55, 5))
    for i in range(1, 11):
        num_tasks = 10 * i
        P = min(5 * i, random.choice(list(range(4, 20))))
        cpu_capacities = random.choices(list(range(20, 115, 5)), k = P)
        test_path = os.path.join(path, f"test{i}.txt")
        with open(test_path, "w") as f:
            times = " ".join([str(x) for x in random.choices(task_times, k = num_tasks)])
            cpu_usages = " ".join([str(x) for x in random.choices(cpu_demands, k = num_tasks)])
            cpu_capacities_string = " ".join([str(x) for x in cpu_capacities])
            f.write(times + "\n")
            f.write(cpu_usages + "\n")
            f.write(cpu_capacities_string + "\n")
            
            num_constraints = random.randint(0, int(0.2 * ((num_tasks * (num_tasks - 1)) / 2)))
            constraints = [random.choices(list(range(num_tasks)), k = 2) for _ in range(num_constraints)]
            # check if constraints can be satisfied (i.e. if there is a task that cannot be allocated on any processing unit)
            if any(all([i, j] in constraints or [j, i] in constraints for j in range(num_tasks)) for i in range(num_tasks)):
                continue
            
            constraints_string = "\n".join([" ".join([str(x) for x in c]) for c in constraints])
            f.write(constraints_string)

if __name__ == "__main__":
    main()