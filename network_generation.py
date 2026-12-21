import numpy as np
from constants import *
import matplotlib.pyplot as plt
import networkx as nx
import json
import scipy.sparse

# plt.hist(np.random.lognormal(LOGN_MU, LOGN_STDEV, POPULATION), 400, color=(0.3, 0, 0.8, 0.8))
# plt.show()

# generate network
def generate_network(n_trial="MAIN") -> tuple[scipy.sparse.csr_matrix, np.array]:
    degrees = list(map(int, np.random.lognormal(LOGN_MU, LOGN_STDEV, POPULATION)))
    # if __name__ == "__main__":
    #     plt.hist(degrees, 25, color=(0.3, 0, 0.8))
    #     plt.title("Distribution of degrees according to lognormal")
    #     plt.xlabel("Degree")
    #     plt.ylabel(f"Number of individuals with degree in a population of {POPULATION}")
    #     plt.show(block=True)
    prep = []

    network = {}
    superspreaders = []

    for i in range(POPULATION):
        for _ in range(degrees[i]):
            prep.append(i)
        network[i] = [[]]

    np.random.shuffle(prep)


    while len(prep) > 1:
        if prep[0] != prep[1]:
            network[prep[0]][0].append(prep[1])
            network[prep[1]][0].append(prep[0])
        del prep[0:2]

    for n in network:
        try:
            weight = round(((2/len(network[n][0])) ** 0.6) / 2 * (np.random.random() / 2 + 1), 3)
            network[n].append(weight)
            if len(network[n][0]) > SUPERSPREADER_DEF:
                superspreaders.append(n)
        except ZeroDivisionError:
            network[n].append(0)


    wss = {"rows": [], "cols": [], "data": []} # network data WITH superspreaders
    # woss = {"rows": [], "cols": [], "data": []} # network data WITHOUT superspreaders

    for individual in range(POPULATION):
        contacts = network[individual][0]
        weight = network[individual][1]
        for contact in contacts:
            wss["rows"].append(individual)
            wss["cols"].append(contact)
            wss["data"].append(weight)
            # if len(contacts) <= SUPERSPREADER_DEF and len(network[contact][0]) <= SUPERSPREADER_DEF:
            #     woss["rows"].append(individual)
            #     woss["cols"].append(contact)
            #     woss["data"].append(weight)

    matrix = scipy.sparse.csr_matrix((wss["data"], (wss["rows"], wss["cols"])), shape=(POPULATION, POPULATION))
    # scipy.sparse.save_npz("./results/network.npz", matrix)

    # ss_less_matrix = scipy.sparse.csr_matrix((woss["data"], (woss["rows"], woss["cols"])), shape=(POPULATION, POPULATION))
    # scipy.sparse.save_npz("./results/network_test.npz", ss_less_matrix)

    # json.dump(network, open("./results/network.json", "w"), indent=4)

    # try:
    #     open("./results/superspreaders.txt", "x")
    # except FileExistsError:
    #     pass
    # with open("./results/superspreaders.txt", "w") as s:
    #     s.write("\n".join(list(map(str, superspreaders))))
    #     s.flush()

    true_degrees = np.array([len(network[i][0]) for i in range(POPULATION)]) # the degrees of each node

    assert matrix.shape == (POPULATION, POPULATION) # checks shape duh
    assert matrix.diagonal().sum() == 0 # makes sure individuals aren't tied with themselves
    assert len(degrees) == POPULATION # makes sure everyone is given degrees
    assert (true_degrees <= degrees).all() # makes sure no one got extra degrees from my awful code and logic that i forgot how to understand
    assert (sum(degrees) - sum(true_degrees)) < 10 # make ssure i didn't absolutely destroy logic in degree selection and get completely different degrees

    return matrix, true_degrees

if __name__ == "__main__":
    network = generate_network()
    print(network[0].nnz, network[1].mean(), len(network[1][network[1] == 0]))
    # graph = nx.Graph()
    # graph.add_nodes_from(list(range(10)))
    # edges = []
    # for i in network.keys():
    #     for n in network[i][0]:
    #         # print(n)
    #         edges.append((n, i))
    # graph.add_edges_from(edges)
    # plt.figure()
    # nx.draw(graph, with_labels=True, node_color="#00aaff", edge_color="#0000ff", node_size=4000, font_size=24, font_weight="bold", font_color="#0000ff", width=5, font_family="courier new")
    # plt.show()
