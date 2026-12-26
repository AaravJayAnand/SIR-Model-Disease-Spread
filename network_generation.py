import numpy as np
from constants import *
import scipy.sparse

# generate network
def generate_network():
    degrees = list(map(int, np.random.lognormal(LOGN_MU, LOGN_STDEV, POPULATION)))
    prep = []
    network = {}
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
        except ZeroDivisionError:
            network[n].append(0)

    out = {"rows": [], "cols": [], "data": []} # network data

    for individual in range(POPULATION):
        contacts = network[individual][0]
        weight = network[individual][1]
        for contact in contacts:
            out["rows"].append(individual)
            out["cols"].append(contact)
            out["data"].append(weight)

    matrix = scipy.sparse.csr_matrix((out["data"], (out["rows"], out["cols"])), shape=(POPULATION, POPULATION))
    true_degrees = np.array([len(network[i][0]) for i in range(POPULATION)]) # the degrees of each node

    assert matrix.shape == (POPULATION, POPULATION) # checks shape duh
    assert matrix.diagonal().sum() == 0 # makes sure individuals aren't tied with themselves
    assert len(degrees) == POPULATION # makes sure everyone is given degrees
    assert (true_degrees <= degrees).all() # makes sure no one got extra degrees from my awful code and logic that i forgot how to understand
    assert (sum(degrees) - sum(true_degrees)) < POPULATION * 0.005 # make sure i didn't absolutely destroy logic in degree selection and get completely different degrees

    return matrix, true_degrees

def random_removal(network, p):
    removal_num = round(p * POPULATION) # m to remove
    to_remove = np.random.choice(POPULATION, removal_num, replace=False) # generates people that are to have their degrees set to zero
    bool_remove = np.ones(POPULATION)
    bool_remove[to_remove] = 0
    diagonal_remove = scipy.sparse.diags(bool_remove) # matrix with only the above diagonal

    matrix = diagonal_remove @ network @ diagonal_remove # this is so complicated but the first product nullifies the rows of network except for the individuals with degrees and the second one does for the columns

    assert matrix[to_remove].nnz == 0

    return matrix, to_remove

def targeted_removal(network, degrees, p): # yes i copied and pasted because the logic *should* be the same except for to_remove being the sort top m
    removal_num = round(p * POPULATION) # m to remove
    to_remove = np.argsort(degrees)[::-1][0:removal_num] # argsorts to get ascending, ::-1 to reverse (get descending), 0:p to get first p

    bool_remove = np.ones(POPULATION)
    bool_remove[to_remove] = 0
    diagonal_remove = scipy.sparse.diags(bool_remove) # matrix with only the above diagonal

    matrix:scipy.sparse.csr_matrix = diagonal_remove @ network @ diagonal_remove # this is so complicated but the first product nullifies the rows of network except for the individuals with degrees and the second one does for the columns

    assert matrix[to_remove].nnz == 0

    return matrix,to_remove 


if __name__ == "__main__":
    network = generate_network()
    random = random_removal(network[0], 0.3)
    target = targeted_removal(network[0], network[1], 0.3)
    print(network[0].nnz, network[1].mean(), len(network[1][network[1] == 0])) # making sure stats are as expected
    print(network[0].count_nonzero(), random[0].count_nonzero(), target[0].count_nonzero()) # making sure stats are as expected
    
