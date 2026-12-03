import numpy as np
from constants import *
import matplotlib.pyplot as plt
import networkx as nx
import json
import scipy.sparse
import rich.progress as progress


# plt.hist(np.random.lognormal(LOGN_MU, LOGN_STDEV, POPULATION), 400, color=(0.3, 0, 0.8, 0.8))
# plt.show()

# generate network
def generate_network(n_trial="MAIN"):
    degrees = list(map(int, np.random.lognormal(LOGN_MU, LOGN_STDEV, POPULATION)))
    if __name__ == "__main__":
        plt.hist(degrees, 25, color=(0.3, 0, 0.8))
        plt.title("Distribution of degrees according to lognormal")
        plt.xlabel("Degree")
        plt.ylabel(f"Number of individuals with degree in a population of {POPULATION}")
        plt.show(block=True)
    prep = []

    network = {}
    superspreaders = []

    for i in range(POPULATION):
        for _ in range(degrees[i]):
            prep.append(i)
        network[i] = [[]]

    np.random.shuffle(prep)

    bar = progress.Progress()
    ties = bar.add_task(f"[{str(n_trial)}] Generating ties...", total=POPULATION * 2)

    with bar:
        while len(prep) > 1:
            while prep[0] == prep[1]:
                np.random.shuffle(prep) 
            network[prep[0]][0].append(prep[1])
            network[prep[1]][0].append(prep[0])
            del prep[0:2]
            bar.advance(ties)
    bar.update(ties, completed=1)
    bar.stop_task(ties)
    bar.remove_task(ties)

    bar = progress.Progress()
    weights = bar.add_task(f"[{str(n_trial)}] Generating weights, finding superspreaders...", total=POPULATION)
    with bar:
        for n in network:
            try:
                weight = round(((2/len(network[n][0])) ** 0.6) / 2 * (np.random.random() / 2 + 1), 3)
                network[n].append(weight)
                if len(network[n][0]) > SUPERSPREADER_DEF:
                    superspreaders.append(n)
            except ZeroDivisionError:
                network[n].append(0)
            bar.advance(weights)
    bar.update(weights, completed=True)
    bar.stop_task(weights)
    bar.remove_task(weights)


    wss = {"rows": [], "cols": [], "data": []} # network data WITH superspreaders
    woss = {"rows": [], "cols": [], "data": []} # network data WITHOUT superspreaders

    bar = progress.Progress()
    translation = bar.add_task(f"[{str(n_trial)}] Creating matrix...", total=POPULATION)
    with bar:
        for individual in range(POPULATION):
            contacts = network[individual][0]
            weight = network[individual][1]
            for contact in contacts:
                wss["rows"].append(individual)
                wss["cols"].append(contact)
                wss["data"].append(weight)
                woss["rows"].append(individual)
                woss["cols"].append(contact)
                if len(contacts) < SUPERSPREADER_DEF:
                    woss["data"].append(weight)
                else:
                    woss["data"].append(0)
            bar.advance(translation)
    bar.update(translation, completed=True)
    bar.stop_task(translation)
    bar.remove_task(translation)

    matrix = scipy.sparse.csr_matrix((wss["data"], (wss["rows"], wss["cols"])))
    scipy.sparse.save_npz("./results/network.npz", matrix)

    ss_less_matrix = scipy.sparse.csr_matrix((woss["data"], (woss["rows"], woss["cols"])))
    scipy.sparse.save_npz("./results/network_test.npz", ss_less_matrix)

    json.dump(network, open("./results/network.json", "w"), indent=4)

    try:
        open("./results/superspreaders.txt", "x")
    except FileExistsError:
        pass
    with open("./results/superspreaders.txt", "w") as s:
        s.write("\n".join(list(map(str, superspreaders))))
        s.flush()
    if __name__ == "__main__":
        print(round(len(superspreaders)/POPULATION * 100), "%", "superspreaders")
        return network
if __name__ == "__main__":
    network = generate_network()
    graph = nx.Graph()
    graph.add_nodes_from(list(range(10)))
    edges = []
    for i in network.keys():
        for n in network[i][0]:
            # print(n)
            edges.append((n, i))
    graph.add_edges_from(edges)
    plt.figure()
    nx.draw(graph, with_labels=True, node_color="#00aaff", edge_color="#0000ff", node_size=4000, font_size=24, font_weight="bold", font_color="#0000ff", width=5, font_family="courier new")
    plt.show()
