### COVID ###
SI_RATE = 0.3 # Default 0.3 = 30% chance of infection when interacting with infected individual (holy alliteration)
IR_RATE = 0.071 # Default 0.071 = 14 days

### Variables ###
POPULATION = 8000
INITIAL_INFECTED = 100

### Network ###
LOGN_STDEV = 0.45
LOGN_MU = 1.386 + LOGN_STDEV ** 2 # 1.386 is ln(4) for 4 people, asked ai how this is derived

SUPERSPREADER_DEF = 6
