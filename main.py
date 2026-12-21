import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import scipy.sparse
from constants import *
from network_generation import generate_network

trial_number = 1

class Simulation:
    def __init__(self, p):
        ### NETWORKS ###
        self.network, self.degrees = generate_network(n_trial=trial_number)
        self.targeted_network = None
            
        self.tick = 1 # Day of Simulation

        ### NORMAL DATA ###
        n = 0
        self.individuals = np.zeros(POPULATION) # State 0: Susceptible
        for i in range(len(self.individuals)):
            if i not in self.high_degrees:
                self.individuals[i] = 1
                n += 1
            if n >= INITIAL_INFECTED:
                break
        self.recovered = 0 # State 2: Recovered, 0 are recovered initially
        self.data = {"day": [0], "S": [POPULATION - INITIAL_INFECTED], "I": [INITIAL_INFECTED], "R": [0]} # Data for the network
        self.stop = False

        ### TARGETED REMOVAL DATA ###
        self.targeted_individuals = np.zeros(POPULATION)
        n = 0
        for i in range(len(self.targeted_individuals)):
            if i not in self.high_degrees:
                self.targeted_individuals[i] = 1
                n += 1
            if n >= INITIAL_INFECTED:
                break
        self.targeted_recovered = 0
        self.targeted_data = {"day": [0], "S": [POPULATION - len(self.high_degrees) - INITIAL_INFECTED], "I": [INITIAL_INFECTED], "R": [0]} # Data for the network without superspreaders
        self.targeted_stop = False

        assert sum(self.targeted_individuals) == INITIAL_INFECTED
        assert self.network.get_shape() == (POPULATION, POPULATION)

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

            ### TARGETED_REMOVAL DATA ###
        # this is just the same thing again but with different data so its less formatted and commented
        try:
            self.targeted_stop = self.targeted_data["I"][-1] == 0
        except:
            pass
        if not self.targeted_stop:
            infection_probability = self.targeted_network @ (self.targeted_individuals == 1)
            SI_mask = (self.targeted_individuals == 0) & (np.random.random(POPULATION) < infection_probability * SI_RATE)
            IR_mask = (self.targeted_individuals == 1) & (np.random.random(POPULATION) < IR_RATE)
            self.targeted_individuals[SI_mask] = 1
            self.targeted_individuals[IR_mask] = 2
            self.targeted_recovered = int(np.sum(self.targeted_individuals == 2))
            self.targeted_data["day"].append(self.tick)
            self.targeted_data["S"].append(int(np.sum(self.targeted_individuals == 0)) - len(self.high_degrees))
            self.targeted_data["I"].append(int(np.sum(self.targeted_individuals == 1)))
            self.targeted_data["R"].append(self.targeted_recovered)

        self.tick += 1

def run(p, graph=False): 
    simulation = Simulation(p)
    simulation.update()
    while simulation.data["I"][-1] > 0 or simulation.targeted_data["I"][-1] > 0:
        simulation.update()
    data = pd.DataFrame(simulation.data)
    targeted_data = pd.DataFrame(simulation.targeted_data)
    if graph:
        ## GRAPH ###
        plt.style.use("dark_background")
        plt.subplot(121)
        plt.plot(data["day"], data["S"], color=(1, 1, 0, 0.5), label="Susceptible", lw=2)
        plt.plot(data["day"], data["I"], color=(1, 0, 0, 0.5), label="Infected", lw=2)
        plt.plot(data["day"], data["R"], color=(0, 1, 0, 0.5), label="Recovered", lw=2)
        plt.scatter(data["I"].idxmax(), data["I"].max(), label=f"Peak: {data["I"].max()} on day {data["I"].idxmax()}", color=(0.7, 0, 0, 0.5), marker="o")
        plt.xlabel(f"Days ({data['day'][data.last_valid_index()]})")
        plt.ylabel(f"Number of Individuals")
        plt.title("Standard Network")
        plt.legend()

        plt.subplot(122)
        plt.title("Targeted Removal")
        plt.xlabel(f"Days ({targeted_data['day'][targeted_data.last_valid_index()]})")
        plt.ylabel(f"Number of Individuals")
        plt.plot(targeted_data["day"], targeted_data["S"], color=(1, 1, 0, 0.5), label="Susceptible", lw=2)
        plt.plot(targeted_data["day"], targeted_data["I"], color=(1, 0, 0, 0.5), label="Infected", lw=2)
        plt.plot(targeted_data["day"], targeted_data["R"], color=(0, 1, 0, 0.5), label="Recovered", lw=2)
        plt.scatter(targeted_data["I"].idxmax(), targeted_data["I"].max(), label=f"Peak: {targeted_data["I"].max()} on day {targeted_data["I"].idxmax()}", color=(0.7, 0, 0, 0.5), marker="o")
        plt.legend()

    output = {"Last Day": data.last_valid_index(),
                "Last Day (TARGETED)": targeted_data.last_valid_index(),
                # "Last Day (RR)": targeted_data.last_valid_index(),
                "Last S": data["S"][data.last_valid_index()] / POPULATION * 100,
                "Last S (TARGETED)": targeted_data["S"][targeted_data.last_valid_index()] / (POPULATION - len(simulation.high_degrees)) * 100,
                # "Last S (RR)": targeted_data["S"][targeted_data.last_valid_index()] / POPULATION * 100,
                "Last R": data["R"][data.last_valid_index()] / POPULATION * 100,
                "Last R (TARGETED)": targeted_data["R"][targeted_data.last_valid_index()] / (POPULATION - len(simulation.high_degrees)) * 100,
                # "Last R (RR)": targeted_data["R"][targeted_data.last_valid_index()] / POPULATION * 100,
                "Max Infected": data["I"].max() / POPULATION * 100,
                "Max Infected (TARGETED)": targeted_data["I"].max() / (POPULATION - len(simulation.high_degrees)) * 100,
                # "Max Infected (RR)": targeted_data["I"].max() / POPULATION * 100,
                "Max Infected Day": data["I"].idxmax(),
                "Max Infected Day (TARGETED)": targeted_data["I"].idxmax(),
                # "Max Infected Day (RR)": targeted_data["I"].idxmax(),
                },
    return output

def simulate():
    global trial_number
    results = {
        "Population": POPULATION, 
        "Removal Percent": REMOVAL_FRAC * 100, 
        "SI": SI_RATE, "IR": IR_RATE,
        "Initial Infected": INITIAL_INFECTED, 

        "Last Day (Control)": [], 
        "Last Day (Targeted)": [],
        "Last Day (Random)": [],

        "Last S (Control)": [],
        "Last S (Targeted)": [], 
        "Last S (Random)": [], 

        "Last R (Control)": [], 
        "Last R (Targeted)": [], 
        "Last R (Random)": [], 
        
        "Max Infected (Control)": [], 
        "Max Infected (Targeted)": [], 
        "Max Infected (Random)": [], 

        "Max Infected Day (Control)": [],
        "Max Infected Day (Targeted)": [],
        "Max Infected Day (Random)": [],
        }

    trials = 100

    for i in range(trials):
        REMOVAL_FRAC = 0.4
        trial_number = i + 1
        sim = run(REMOVAL_FRAC)
        for key in list(results.keys())[5:]:
            results[key].append(sim[0][key])

    
        
    try:
        final = pd.read_csv("results.csv")
    except:
        final = pd.DataFrame(columns=[*results.keys(), *list(map("STDEV ".__add__, list(results.keys())[5:]))])

    final.loc[-1] = list(map(lambda x: round(np.mean(x)), list(results.values()))) + list(map(lambda x: round(np.std(x, ddof=1), 2), list(results.values())[5:]))

    pd.DataFrame(final).to_csv("results.csv", index=False)

simulate()
# run(True)
# plt.show()