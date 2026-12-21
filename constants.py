import numpy as np
### COVID ###
SI_RATE = 0.3 # Default 0.3 = 30% chance of infection when interacting with infected individual (holy alliteration)
IR_RATE = 0.071 # Default 0.071 = 14 days

### Variables ###
POPULATION = 10000
INITIAL_INFECTED = 40

### Network ###
LOGN_STDEV = 0.45
LOGN_MU = np.log(4) + LOGN_STDEV ** 2
SUPERSPREADER_DEF = 6
