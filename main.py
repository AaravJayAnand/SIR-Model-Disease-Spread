import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import scipy.sparse
import rich.progress as progress
from constants import *
from network_generation import generate_network

trial_number = 1
class Simulation:
    def __init__(self):
        self.tick = 0 # Day of Simulation
        ### NORMAL DATA ###
        self.individuals = np.zeros(POPULATION) # State 0: Susceptible
        self.individuals[0:INITIAL_INFECTED] = 1 # State 1: Infected, set INITIAL_INFECTED people to state 1
        self.recovered = 0 # State 2: Recovered, 0 are recovered initially
        self.data = {"day": [], "S": [], "I": [], "R": []} # Data for the network
        self.stop = False

        ### SSL DATA ###
        self.ssl_individuals = np.zeros(POPULATION)
        self.ssl_individuals[0:INITIAL_INFECTED] = 1
        self.ssl_recovered = 0
        self.ssl_data = {"day": [], "S": [], "I": [], "R": []} # Data for the network without superspreaders
        self.ssl_stop = False

        ### NETWORKS ###
        generate_network(n_trial=trial_number)
        self.network = scipy.sparse.load_npz("./results/network.npz")
        self.ssl_network = scipy.sparse.load_npz("./results/network_test.npz") # SuperSpreader-Less because i suck at naming
            
    def update(self):
            ### NORMAL DATA ###
        # For all the people that are susceptible: (self.individuals == 0)
        # Apply a mask using the network's infection probability of each individual from each individual and SI_rate (infection chance)
        try:
            self.stop = self.data["I"][-1] == 0
        except:
            pass
        if not self.stop:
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

            ### SSL DATA ###
        # this is just the same thing again but with different data so its less formatted and commented
        try:
            self.ssl_stop = self.ssl_data["I"][-1] == 0
        except:
            pass
        if not self.ssl_stop:
            infection_probability = self.ssl_network @ (self.ssl_individuals == 1)
            SI_mask = (self.ssl_individuals == 0) & (np.random.random(POPULATION) < infection_probability * SI_RATE)
            IR_mask = (self.ssl_individuals == 1) & (np.random.random(POPULATION) < IR_RATE)
            self.ssl_individuals[SI_mask] = 1
            self.ssl_individuals[IR_mask] = 2
            self.ssl_recovered = int(np.sum(self.ssl_individuals == 2))
            self.ssl_data["day"].append(self.tick)
            self.ssl_data["S"].append(int(np.sum(self.ssl_individuals == 0)))
            self.ssl_data["I"].append(int(np.sum(self.ssl_individuals == 1)))
            self.ssl_data["R"].append(self.ssl_recovered)

        self.tick += 1

def run(graph=False): 
    simulation = Simulation()
    simulation.update()
    while simulation.data["I"][-1] > 0 or simulation.ssl_data["I"][-1] > 0:
        simulation.update()
    data = pd.DataFrame(simulation.data)
    ssl_data = pd.DataFrame(simulation.ssl_data)
    if graph:
        ## GRAPH ###
        plt.style.use("dark_background")
        # plt.subplot(121)
        # plt.plot(data["day"], data["S"], color=(1, 1, 0, 0.5), label="Susceptible (WITH)", lw=2)
        # plt.plot(data["day"], data["I"], color=(1, 0, 0, 0.5), label="Infected (WITH)", lw=2)
        # plt.plot(data["day"], data["R"], color=(0, 1, 0, 0.5), label="Recovered (WITH)", lw=2)
        # plt.scatter(data["I"].idxmax(), data["I"].max(), label=f"Peak (WITH): {data["I"].max()} on day {data["I"].idxmax()}", color=(0.7, 0, 0, 0.5), marker="o")
        plt.title(f"Targeted removal given a population of {POPULATION} with {INITIAL_INFECTED} initially infected")
        plt.xlabel(f"Days ({data['day'][data.last_valid_index()]})")
        plt.ylabel(f"Number of Individuals")
        # plt.subplot(122)
        # plt.title(f"SIR model of COVID-19 given a population of {POPULATION} with {INITIAL_INFECTED} initially infected (WITHOUT SUPERSPREADERS)")
        # plt.xlabel(f"Days ({ssl_data['day'][ssl_data.last_valid_index()]})")
        # plt.ylabel(f"Number of Individuals")
        plt.plot(ssl_data["day"], ssl_data["S"], color=(1, 1, 0, 0.5), label="Susceptible", lw=2)
        plt.plot(ssl_data["day"], ssl_data["I"], color=(1, 0, 0, 0.5), label="Infected", lw=2)
        plt.plot(ssl_data["day"], ssl_data["R"], color=(0, 1, 0, 0.5), label="Recovered", lw=2)
        plt.scatter(ssl_data["I"].idxmax(), ssl_data["I"].max(), label=f"Peak: {ssl_data["I"].max()} on day {ssl_data["I"].idxmax()}", color=(0.7, 0, 0, 0.5), marker="o")
        plt.legend()

    output = {"Last Day": data.last_valid_index(),
                "Last Day (SSL)": ssl_data.last_valid_index(),
                # "Last Day (RR)": ssl_data.last_valid_index(),
                "Last S": data["S"][data.last_valid_index()] / POPULATION * 100,
                "Last S (SSL)": ssl_data["S"][ssl_data.last_valid_index()] / POPULATION * 100,
                # "Last S (RR)": ssl_data["S"][ssl_data.last_valid_index()] / POPULATION * 100,
                "Last R": data["R"][data.last_valid_index()] / POPULATION * 100,
                "Last R (SSL)": ssl_data["R"][ssl_data.last_valid_index()] / POPULATION * 100,
                # "Last R (RR)": ssl_data["R"][ssl_data.last_valid_index()] / POPULATION * 100,
                "Max Infected": data["I"].max() / POPULATION * 100,
                "Max Infected (SSL)": ssl_data["I"].max() / POPULATION * 100,
                "Max Infected (RR)": ssl_data["I"].max() / POPULATION * 100,
                "Max Infected Day": data["I"].idxmax(),
                "Max Infected Day (SSL)": ssl_data["I"].idxmax(),
                # "Max Infected Day (RR)": ssl_data["I"].idxmax(),
                },
    return output

def simulate():
    global trial_number
    results = {
        "Population": POPULATION, 
        "Superspreader Definition": SUPERSPREADER_DEF, 
        "SI": SI_RATE, "IR": IR_RATE,
        "Initial Infected": INITIAL_INFECTED, 
        "Last Day": [], 
        "Last Day (SSL)": [],
        # "Last Day (RR)": [],
        "Last S": [],
        "Last S (SSL)": [], 
        # "Last S (RR)": [], 
        "Last R": [], 
        "Last R (SSL)": [], 
        # "Last R (RR)": [], 
        "Max Infected": [], 
        "Max Infected (SSL)": [], 
        # "Max Infected (RR)": [], 
        "Max Infected Day": [],
        "Max Infected Day (SSL)": [],
        # "Max Infected Day (RR)": [],
               }

    trials = 10

    # bar = progress.Progress()
    # task = bar.add_task(f"Simulation x {trials}...", total=trials)

    # with bar:
    for i in range(trials):
        trial_number = i + 1
        sim = run()
        for key in list(results.keys())[5:]:
            results[key].append(round(sim[0][key]))
            # bar.update(task, advance=1)

    try:
        final = pd.read_csv("./results/results.csv")
    except:
        final = pd.DataFrame(columns=results.keys())

    final.loc[-1] = list(map(np.mean, list(results.values())))

    pd.DataFrame(final).to_csv("./results/results.csv", index=False)

# simulate()
run(True)
plt.show()