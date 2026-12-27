from .ga import ga
from .ssa import ssa
from .pso import pso
from .de import de
from .gwo import gwo
from .agwo import agwo, make_agwo, agwo_run, population_diversity
from . import graph_baselines

ALGORITHMS = {
    "GA": ga,
    "SSA": ssa,
    "PSO": pso,
    "DE": de,
    "GWO": gwo,
    "AGWO": agwo,
}

ALG_ORDER = ["GA", "SSA", "PSO", "DE", "GWO", "AGWO"]


BASELINE_ALGORITHMS = {
    "Dijkstra": graph_baselines.dijkstra,
    "A*": graph_baselines.astar,
}
BASELINE_ORDER = ["Dijkstra", "A*"]
