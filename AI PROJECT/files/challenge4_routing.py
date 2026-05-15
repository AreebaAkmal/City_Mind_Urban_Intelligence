"""
CityMind - Challenge 4: Emergency Routing Under Changing Conditions
Team: Amna Hassan, Areeba Akmal, Arooba Faisal

Technique: A* Search with Manhattan distance heuristic + dynamic re-routing
Why: A* guarantees the shortest path (it is admissible: h(n) never overestimates
     true cost since we use Manhattan distance on a grid where min edge cost >= 0.8).
     When a road is blocked mid-journey, we simply re-run A* from the current
     position with the updated graph — no special state needed.
Alternative considered: Dijkstra — also guarantees shortest path but explores
     more nodes (no heuristic guidance). BFS — only works for unweighted graphs.
"""

from city_graph import CityGraph, ROAD_COST_BLOCKED
from typing import List, Dict, Optional, Tuple
import heapq


# ------------------------------------------------------------------ #
#  Heuristic                                                           #
# ------------------------------------------------------------------ #

def manhattan_heuristic(graph: CityGraph, u: int, goal: int) -> float:
    """
    Admissible heuristic: Manhattan distance × min edge cost (0.8).
    Never overestimates true path cost.
    """
    r1, c1 = graph.nodes[u].row,    graph.nodes[u].col
    r2, c2 = graph.nodes[goal].row, graph.nodes[goal].col
    return (abs(r1 - r2) + abs(c1 - c2)) * 0.8


# ------------------------------------------------------------------ #
#  A* Search                                                           #
# ------------------------------------------------------------------ #

def astar(graph: CityGraph, start: int, goal: int) -> Optional[List[int]]:
    """
    A* search on the shared city graph.
    Returns list of node IDs (path from start to goal) or None if no path.
    Respects blocked roads and risk-adjusted travel costs.
    """
    if start == goal:
        return [start]

    # (f_score, g_score, node, path)
    heap   = [(manhattan_heuristic(graph, start, goal), 0.0, start, [start])]
    g_best = {start: 0.0}

    while heap:
        f, g, cur, path = heapq.heappop(heap)

        if cur == goal:
            return path

        # Skip if we have found a better path already
        if g > g_best.get(cur, float('inf')):
            continue

        for nb in graph.neighbors(cur):
            edge_cost = graph.get_cost(cur, nb)
            if edge_cost == ROAD_COST_BLOCKED:
                continue
            ng = g + edge_cost
            if ng < g_best.get(nb, float('inf')):
                g_best[nb] = ng
                h   = manhattan_heuristic(graph, nb, goal)
                heapq.heappush(heap, (ng + h, ng, nb, path + [nb]))

    return None   # No path found


# ------------------------------------------------------------------ #
#  Emergency Router                                                    #
# ------------------------------------------------------------------ #

class EmergencyRouter:
    """
    Manages the medical team navigating through a sequence of civilians.
    Supports real-time rerouting when roads are blocked.
    """

    def __init__(self, graph: CityGraph, start: int, civilians: List[int]):
        self.graph     = graph
        self.position  = start
        self.civilians = list(civilians)   # queue of targets
        self.rescued   = []
        self.full_path = []                # current planned path segment
        self._plan_next()

    def _plan_next(self):
        """Plan route to the next civilian in the queue."""
        if not self.civilians:
            self.full_path = []
            return
        target = self.civilians[0]
        path   = astar(self.graph, self.position, target)
        if path:
            self.full_path = path[1:]   # drop current position
            self.graph.log(f"Router: Planned route to civilian@{target}: {path}")
        else:
            self.full_path = []
            self.graph.log(f"Router: WARNING — no path to civilian@{target}!")

    def step(self) -> dict:
        """
        Move one step along the current path.
        Returns event dict with what happened this step.
        """
        if not self.civilians:
            return {'event': 'mission_complete', 'rescued': self.rescued}

        if not self.full_path:
            # Stuck — reroute
            self.graph.log("Router: No path available, attempting reroute...")
            self._plan_next()
            if not self.full_path:
                return {'event': 'stuck', 'at': self.position, 'target': self.civilians[0]}

        # Move to next node in path
        next_node = self.full_path[0]
        edge_cost = self.graph.get_cost(self.position, next_node)

        if edge_cost == ROAD_COST_BLOCKED:
            # Road blocked mid-journey — recalculate
            self.graph.log(f"Router: Road {self.position}->{next_node} is blocked! Rerouting...")
            self._plan_next()
            return {'event': 'rerouted', 'from': self.position, 'blocked_next': next_node}

        self.position   = next_node
        self.full_path  = self.full_path[1:]

        event = {'event': 'moved', 'to': self.position}

        # Check if reached civilian
        if self.position == self.civilians[0]:
            rescued = self.civilians.pop(0)
            self.rescued.append(rescued)
            self.graph.log(f"Router: Civilian rescued at node {rescued}!")
            event['event']   = 'rescued'
            event['rescued'] = rescued
            self._plan_next()

        return event

    def notify_road_change(self):
        """
        Call this whenever a road is blocked or unblocked in the shared graph.
        Forces immediate re-planning.
        """
        self.graph.log("Router: Road network changed — re-planning route...")
        self._plan_next()

    def is_done(self) -> bool:
        return len(self.civilians) == 0


# ------------------------------------------------------------------ #
#  Public entry point                                                  #
# ------------------------------------------------------------------ #

def run_emergency_routing(graph: CityGraph, start: int,
                          civilian_nodes: List[int]) -> EmergencyRouter:
    """
    Create and return an EmergencyRouter instance.
    The simulation loop in main.py calls router.step() each tick
    and router.notify_road_change() when a road event occurs.
    """
    graph.log(f"EmergencyRouting: Team starts at {start}, civilians at {civilian_nodes}")
    return EmergencyRouter(graph, start, civilian_nodes)


if __name__ == "__main__":
    from city_graph import CityGraph
    from challenge1_layout import run_layout_planning
    from challenge2_roads import run_road_optimization

    g = CityGraph(8, 8)
    run_layout_planning(g)
    run_road_optimization(g)

    # Pick start = node 0, civilians at some nodes
    civilians = [10, 25, 40, 55]
    router    = run_emergency_routing(g, 0, civilians)

    for step in range(50):
        if router.is_done():
            break
        result = router.step()
        if step == 5:
            # Simulate a road block mid-journey
            edges = list(g.edges.keys())
            if edges:
                u, v = edges[5]
                g.block_road(u, v, "test flood")
                router.notify_road_change()

    print(f"\nRescued: {router.rescued}")
    print(f"Remaining: {router.civilians}")
