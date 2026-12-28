# Describing Disease Spread Using a Heterogeneous, Network-Based SIR Model

An SIR model created in Python using
- NumPy (for calculations)
- SciPy (for more network-tie calculations)
- Pandas (for handling data)
- Matplotlib (for a graphical visualization)
- Rich (for progress bars)

Runs a sweep over multiple removal percentages (*p*) over three methods of removal:
- No Removal
- Random Removal
- Targeted Removal

Resulting sweep plots the SDs over the course of the simulation, with the epidemic threshold being the *p*-value at the highest of SDs
