"""
CityMind - Challenge 3: Ambulance Placement
Team: Amna Hassan, Areeba Akmal, Arooba Faisal

Technique: Genetic Algorithm (Evolutionary Search)
Why: Minimizing worst-case response time over all citizen locations is a
     minimax placement problem. With 64 nodes and 3 ambulances, the search
     space is C(64,3) = 41,664 — manageable by brute force, but GA also
     scales to larger grids and naturally handles the dynamic re-evaluation
     required when risk weights change during simulation.
Alternative considered: Brute force enumeration — works at 8x8 but impractical
     for larger cities. K-means seeding was considered but doesn't optimize
     worst-case (minimax) directly.
"""

from city_graph import CityGraph, RESIDENTIAL, AMBULANCE_DEPOT
from typing import List, Tuple, Dict, Optional
import random
import heapq

NUM_AMBULANCES    = 3
POP_SIZE          = 60
MAX_GENERATIONS   = 80
MUTATION_RATE     = 0.25
TOURNAMENT_SIZE   = 5


# ------------------------------------------------------------------ #
#  Dijkstra (reused in ambulance coverage evaluation)                 #
# ------------------------------------------------------------------ #

def dijkstra(graph: CityGraph, source: int) -> Dict[int, float]:
    """Single-source shortest path from source. Returns dist dict."""
    dist = {source: 0.0}
    heap = [(0.0, source)]
    while heap:
        d, cur = heapq.heappop(heap)
        if d > dist.get(cur, float('inf')):
            continue
        for nb in graph.neighbors(cur):
            cost = graph.get_cost(cur, nb)
            nd   = d + cost
            if nd < dist.get(nb, float('inf')):
                dist[nb] = nd
                heapq.heappush(heap, (nd, nb))
    return dist


# ------------------------------------------------------------------ #
#  Fitness Function                                                    #
# ------------------------------------------------------------------ #

def evaluate_placement(graph: CityGraph, placement: List[int]) -> float:
    """
    Fitness = worst-case distance from any Residential node to its nearest ambulance.
    Lower is better (we minimise this).
    """
    # Precompute distances from each ambulance position
    all_dists: List[Dict[int, float]] = [dijkstra(graph, p) for p in placement]

    worst = 0.0
    for nid, node in graph.nodes.items():
        if node.location_type == RESIDENTIAL and node.accessible:
            nearest = min(d.get(nid, float('inf')) for d in all_dists)
            if nearest > worst:
                worst = nearest
    return worst


# ------------------------------------------------------------------ #
#  Genetic Algorithm                                                   #
# ------------------------------------------------------------------ #

class AmbulancePlacementGA:
    def __init__(self, graph: CityGraph, n_ambulances: int = NUM_AMBULANCES):
        self.graph       = graph
        self.n           = n_ambulances
        self.candidates  = list(graph.nodes.keys())   # all valid positions

    def _random_individual(self) -> List[int]:
        return random.sample(self.candidates, self.n)

    def _tournament_select(self, population: List[List[int]],
                           fitnesses: List[float]) -> List[int]:
        """Tournament selection — pick best of TOURNAMENT_SIZE random individuals."""
        contenders = random.sample(range(len(population)), min(TOURNAMENT_SIZE, len(population)))
        best_idx   = min(contenders, key=lambda i: fitnesses[i])
        return list(population[best_idx])

    def _crossover(self, p1: List[int], p2: List[int]) -> List[int]:
        """Single-point crossover ensuring no duplicate positions."""
        combined = list(set(p1 + p2))
        random.shuffle(combined)
        return combined[:self.n]

    def _mutate(self, individual: List[int]) -> List[int]:
        """Replace one ambulance position with a random new one."""
        if random.random() < MUTATION_RATE:
            idx     = random.randint(0, self.n - 1)
            options = [c for c in self.candidates if c not in individual]
            if options:
                individual[idx] = random.choice(options)
        return individual

    def run(self) -> Tuple[List[int], float]:
        """Run GA and return best (placement, fitness)."""
        population = [self._random_individual() for _ in range(POP_SIZE)]
        best_ever  = None
        best_fit   = float('inf')

        for gen in range(MAX_GENERATIONS):
            fitnesses = [evaluate_placement(self.graph, ind) for ind in population]

            # Track best
            gen_best_idx = min(range(len(population)), key=lambda i: fitnesses[i])
            if fitnesses[gen_best_idx] < best_fit:
                best_fit  = fitnesses[gen_best_idx]
                best_ever = list(population[gen_best_idx])

            # Elitism: keep top 2
            sorted_pop = sorted(zip(fitnesses, population), key=lambda x: x[0])
            new_pop    = [list(ind) for _, ind in sorted_pop[:2]]

            while len(new_pop) < POP_SIZE:
                p1 = self._tournament_select(population, fitnesses)
                p2 = self._tournament_select(population, fitnesses)
                child = self._crossover(p1, p2)
                child = self._mutate(child)
                new_pop.append(child)

            population = new_pop

            if gen % 20 == 0:
                self.graph.log(f"GA Gen {gen}: best worst-case dist = {best_fit:.3f}")

        return best_ever, best_fit


# ------------------------------------------------------------------ #
#  Public entry point                                                  #
# ------------------------------------------------------------------ #

def run_ambulance_placement(graph: CityGraph) -> dict:
    """
    Run GA to find optimal ambulance positions.
    Updates the shared graph (node.ambulance_here).
    Returns result dict.
    """
    # Clear any previous placement
    for node in graph.nodes.values():
        node.ambulance_here = False

    graph.log("AmbulancePlacement: Running Genetic Algorithm...")
    ga = AmbulancePlacementGA(graph, NUM_AMBULANCES)
    placement, worst_dist = ga.run()

    for nid in placement:
        graph.nodes[nid].ambulance_here = True

    graph.log(f"AmbulancePlacement: Placed at {placement}, worst-case dist={worst_dist:.3f}")
    return {'placement': placement, 'worst_case_dist': worst_dist}


if __name__ == "__main__":
    from city_graph import CityGraph
    from challenge1_layout import run_layout_planning
    from challenge2_roads import run_road_optimization

    g = CityGraph(8, 8)
    run_layout_planning(g)
    run_road_optimization(g)
    result = run_ambulance_placement(g)
    print(f"\nAmbulances at: {result['placement']}")
    print(f"Worst-case response distance: {result['worst_case_dist']:.3f}")
