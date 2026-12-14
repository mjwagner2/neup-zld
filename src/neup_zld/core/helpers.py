"""
helpers.py

Contains various utility functions that are used multiple times in the neup-zld project code.
"""
from pyomo.opt import SolverStatus, TerminationCondition


# Check if the pyomo model hit an actual solver condition
def check_solve(results, label):
    print(f"{label} solver status: {results.solver.status}")
    print(f"{label} termination condition: {results.solver.termination_condition}")

    if results.solver.status != SolverStatus.ok:
        raise RuntimeError(
            f"{label} solve failed: solver status = {results.solver.status}"
        )

    if results.solver.termination_condition not in {
        TerminationCondition.optimal,
        TerminationCondition.locallyOptimal,
        TerminationCondition.feasible,
    }:
        raise RuntimeError(
            f"{label} solve did not return a usable solution: "
            f"{results.solver.termination_condition}"
        )

