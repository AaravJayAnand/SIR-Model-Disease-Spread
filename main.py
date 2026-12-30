import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import rich.progress
from constants import *
from network_generation import *

class Simulation:
    def __init__(self, population, network:scipy.sparse.csr_matrix, removed=np.array([])):
        self.network = network
        self.removed = removed

        self.realized_population_size = population - self.removed.size

        self.tick = 1 # Day of Simulation

        ### initial data ###
        self.individuals = np.zeros(POPULATION) # State 0: Susceptible

        if self.removed.size > 0:
            self.individuals[self.removed] = -1 # set removed individuals to -1 to prevent being counted

        remaining = np.where(self.individuals >= 0)[0]
        self.individuals[remaining[0:INITIAL_INFECTED]] = 1 # State 1: Infected

        self.recovered = 0 # State 2: Recovered, 0 are recovered initially
        self.data = {"day": [0], "S": [self.realized_population_size - INITIAL_INFECTED], "I": [INITIAL_INFECTED], "R": [0]} # Data for the network

        self.results = None


        assert sum(self.individuals[self.individuals >= 0]) == INITIAL_INFECTED
        assert self.network.get_shape() == (POPULATION, POPULATION)

    def update(self):
        # For all the people that are susceptible: (self.individuals == 0)
        # Apply a mask using the network's infection probability of each individual from each individual and SI_rate (infection chance)
        if not self.data["I"][-1] == 0:
            infection_probability = self.network @ (self.individuals == 1)
            SI_mask = (self.individuals == 0) & (np.random.random(POPULATION) < infection_probability * SI_RATE)

            # For all the people that are infected: (self.individuals == 1)
            # Apply an IR_RATE chance of recovering
            IR_mask = (self.individuals == 1) & (np.random.random(POPULATION) < IR_RATE)

            # Individuals that need to be updated will be updated
            self.individuals[SI_mask] = 1
            self.individuals[IR_mask] = 2

            # Store the data as a 'table'
            self.recovered = int(np.sum(self.individuals == 2)) # self.individuals == 2 (recovered) returns an array of 1s and 0s (1 is recovered, 2 is not) and summing that gives number of people that are immune at any given moment
            self.data["day"].append(self.tick) # add the day to the data
            self.data["S"].append(int(np.sum(self.individuals == 0))) # similar logic to self.recovered, store data
            self.data["I"].append(int(np.sum(self.individuals == 1))) # similar logic to self.recovered, store data
            self.data["R"].append(self.recovered) # store recovered data
        else:
            self.return_output()

        self.tick += 1

    def return_output(self):
        data = pd.DataFrame(self.data)
        self.results = {
            "Last Day": data.last_valid_index(),
            "Last S": data["S"][data.last_valid_index()] / self.realized_population_size * 100,
            "Last R": data["R"][data.last_valid_index()] / self.realized_population_size * 100,
            "Max Infected": data["I"].max(),
            "Max Infected Day": data["I"].idxmax(),
            }

def run(population, network, removed=np.array([]), graph=False) -> tuple[dict, pd.DataFrame, int]: 
    simulation = Simulation(population, network, removed)
    while simulation.results is None:
        simulation.update()

    return simulation.results, pd.DataFrame(simulation.data), simulation.realized_population_size

def simulate_for_graph():
    # simulation preparations and definitions
    # NOTE: *_results has to mimic Simulation.return_output
    trials = 100
    p = 0.3
    base_results = {
            "Last Day": [], 
            "Last S": [],
            "Last R": [], 
            "Max Infected": [], 
            "Max Infected Day": [],
            }
    random_results = {
            "Last Day": [], 
            "Last S": [],
            "Last R": [], 
            "Max Infected": [], 
            "Max Infected Day": [],
            }
    target_results = {
            "Last Day": [], 
            "Last S": [],
            "Last R": [], 
            "Max Infected": [], 
            "Max Infected Day": [],
            }
    base_data: list[pd.DataFrame] = []
    random_data: list[pd.DataFrame] = []
    target_data: list[pd.DataFrame] = []

    base_pop_avg = []
    random_pop_avg = []
    target_pop_avg = []

    # running the actual simulation
    bar = rich.progress.Progress()
    with bar:
        task = bar.add_task("preparing data", total=trials)
        for i in range(trials):
            network, degrees = generate_network()
            base_test = run(POPULATION, network)

            random, random_removed = random_removal(network, p)
            random_test = run(POPULATION, random, random_removed)

            target, target_removed = targeted_removal(network, degrees, p)
            target_test = run(POPULATION, target, target_removed)

            for key in base_test[0].keys():
                base_results[key].append(base_test[0][key])
            for key in random_test[0].keys():
                random_results[key].append(random_test[0][key])
            for key in target_test[0].keys():
                target_results[key].append(target_test[0][key])

            base_data.append(base_test[1])
            random_data.append(random_test[1])
            target_data.append(target_test[1])

            base_pop_avg.append(base_test[2])
            random_pop_avg.append(random_test[2])
            target_pop_avg.append(target_test[2])

            bar.advance(task)

        ## averaging data ##
        # populations
        base_pop_avg = np.mean(base_pop_avg)
        random_pop_avg = np.mean(random_pop_avg)
        target_pop_avg = np.mean(target_pop_avg)

        # base data
        base_max_length = max(set(map(len, base_data)))
        for df in range(len(base_data)):
            while len(base_data[df]) < base_max_length:
                base_data[df].loc[len(base_data[df])] = base_data[df].loc[len(base_data[df]) - 1]
        base_final = sum(base_data) / len(base_data)
        base_final["day"] = range(0, len(base_final))
        # random data
        random_max_length = max(set(map(len, random_data)))
        for df in range(len(random_data)):
            while len(random_data[df]) < random_max_length:
                random_data[df].loc[len(random_data[df])] = random_data[df].loc[len(random_data[df]) - 1]
        random_final = sum(random_data) / len(random_data)
        random_final["day"] = range(0, len(random_final))
        # target data
        target_max_length = max(set(map(len, target_data)))
        for df in range(len(target_data)):
            while len(target_data[df]) < target_max_length:
                target_data[df].loc[len(target_data[df])] = target_data[df].loc[len(target_data[df]) - 1]
        target_final = sum(target_data) / len(target_data)
        target_final["day"] = range(0, len(target_final))


        data_sources = [base_final, random_final, target_final] 

        titles = ["No Removal", "Random Removal", "Targeted Removal", "Susceptible", "Infected", "Recovered"]
        plt.style.use("dark_background")

        # plt.title("Quantifying the Impact of High-Degree Node-Targeted Removal on Epidemic Dynamics\n\n")
        for i, data in enumerate(data_sources):
            ## distinguishing between networks ###
            plt.subplot(2, 3, i + 1)

            print(data)
            plt.plot(data["day"], data["S"], color=(0, 0, 1), label="Susceptible", lw=2)
            plt.plot(data["day"], data["I"], color=(1, 0, 0), label="Infected", lw=2)
            plt.plot(data["day"], data["R"], color=(0, 1, 0), label="Recovered", lw=2)
            plt.scatter(data["I"].idxmax(), data["I"].max(), label=f"Peak: {data["I"].max()} on day {data["I"].idxmax()}", color=(1, 1, 1), marker="o")

            plt.xlabel(f"Days ({data['day'][data.last_valid_index()]})")
            plt.ylabel(f"Number of Individuals")
            plt.title(titles[i])
            plt.legend()

        for i, key in enumerate(base_test[1]):
            if i == 0:
                continue
            ## s i and r for each ##
            plt.subplot(2, 3, i + 3)

            b = base_final[key]
            r = random_final[key]
            t = target_final[key]

            b_pct = b / base_pop_avg * 100
            r_pct = r / random_pop_avg * 100
            t_pct = t / target_pop_avg * 100

            plt.plot(base_final["day"], b_pct, color = (1, 1, 0), label="No Removal", lw=2)
            plt.plot(random_final["day"], r_pct, color = (0, 1, 1), label="Random Removal", lw=2)
            plt.plot(target_final["day"], t_pct, color = (1, 0, 1), label="Targeted Removal", lw=2)

            plt.xlabel("Days")
            plt.ylabel("Percent of Individuals")
            plt.title(titles[i + 2])
            plt.legend()

    plt.show(block=True)


def sweep():
    bar = rich.progress.Progress()
    trials = 500
    task = bar.add_task("running sweep", total=trials*99)

    base_stdevs = []
    random_stdevs = []
    target_stdevs = []
    
    template = {
            "Last Day": [], 
            "Last S": [],
            "Last R": [], 
            "Max Infected": [], 
            "Max Infected Day": [],
            }
    final = pd.DataFrame(columns=["p Value", "Removal Method", *template.keys(), "Number of Trials", *list(map("STDEV ".__add__, list(template.keys())))])

    with bar:
        for P in range(100):
            p = P / 100

            base_results = {
                    "Last Day": [], 
                    "Last S": [],
                    "Last R": [], 
                    "Max Infected": [], 
                    "Max Infected Day": [],
                    }
            random_results = {
                    "Last Day": [], 
                    "Last S": [],
                    "Last R": [], 
                    "Max Infected": [], 
                    "Max Infected Day": [],
                    }
            target_results = {
                    "Last Day": [], 
                    "Last S": [],
                    "Last R": [], 
                    "Max Infected": [], 
                    "Max Infected Day": [],
                    }
            base_data: list[pd.DataFrame] = []
            random_data: list[pd.DataFrame] = []
            target_data: list[pd.DataFrame] = []

            # running the actual simulation
            for i in range(trials):
                network, degrees = generate_network()
                if p == 0:
                    base_test = run(POPULATION, network)
                    for key in base_test[0].keys():
                        base_results[key].append(base_test[0][key])

                random, random_removed = random_removal(network, p)
                random_test = run(POPULATION, random, random_removed)

                target, target_removed = targeted_removal(network, degrees, p)
                target_test = run(POPULATION, target, target_removed)

                for key in random_test[0].keys():
                    random_results[key].append(random_test[0][key])
                for key in target_test[0].keys():
                    target_results[key].append(target_test[0][key])

                bar.advance(task)

            # data output, unpacking, and storing
            if p == 0:
                final.loc[len(final)] = list([p, "No Removal"] + list(map(lambda x: round(np.mean(x), 2), list(base_results.values()))) + [trials] + list(map(lambda x: round(np.std(x, ddof=1), 2), list(base_results.values())))) # ddof=1 -> sample stdev
            final.loc[len(final)] = list([p, "Random Removal"] + list(map(lambda x: round(np.mean(x), 2), list(random_results.values()))) + [trials] + list(map(lambda x: round(np.std(x, ddof=1), 2), list(random_results.values()))))
            final.loc[len(final)] = list([p, "Targeted Removal"] + list(map(lambda x: round(np.mean(x), 2), list(target_results.values()))) + [trials] +  list(map(lambda x: round(np.std(x, ddof=1), 2), list(target_results.values()))))

            final.to_csv("results.csv", index=False)

def threshold_graph():
    final = pd.read_csv("results.csv")

    # graph
    plt.style.use("dark_background")
    plt.title("Total Infection SDs Over Different p (Threshold Indicators)")

    base_stdevs = final.loc[final["Removal Method"]=="No Removal", "STDEV Last R"]
    random_stdevs = final.loc[final["Removal Method"]=="Random Removal", "STDEV Last R"]
    target_stdevs = final.loc[final["Removal Method"]=="Targeted Removal", "STDEV Last R"]

    while len(base_stdevs) < len(random_stdevs):
        base_stdevs.loc[len(base_stdevs)] = base_stdevs.loc[0]

    plt.plot(np.array(range(100)) / 100, base_stdevs, label="No Removal", color=(0, 1, 1))
    plt.plot(np.array(range(100)) / 100, random_stdevs, label="Random Removal", color=(1, 1, 0))
    plt.plot(np.array(range(100)) / 100, target_stdevs, label="Targeted Removal", color=(1, 0, 1))

    random_sweep = final.loc[random_stdevs.idxmax(), "p Value"]
    plt.axvline(random_sweep, label=f"Random Removal Sweep at p={random_sweep}", linestyle="--", color=(1, 1, 0.5))
    # print("Random Removal Sweep:", random_sweep)

    target_sweep = final.loc[target_stdevs.idxmax(), "p Value"]
    plt.axvline(target_sweep, label=f"Targeted Removal Sweep at p={target_sweep}", linestyle="--", color=(1, 0.5, 1))
    # print("Targeted Removal Sweep:", target_sweep)

    plt.xlabel("p Value - Fraction Removed From the Population")
    plt.ylabel("SDs of Total Infections (Final Recovered)")

    plt.legend()
    plt.show()

# simulate_for_graph()
sweep()
# threshold_graph()
