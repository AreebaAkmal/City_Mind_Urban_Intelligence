"""
CityMind - Shared City Graph
Team: Amna Hassan, Areeba Akmal, Arooba Faisal
BS Cyber Security - AI Semester Project

This is the SINGLE SOURCE OF TRUTH for the entire system.
All modules import and use this shared graph object.
"""

import random
from typing import Dict, List, Optional, Tuple, Set

# Location types
RESIDENTIAL   = "Residential"
HOSPITAL      = "Hospital"
SCHOOL        = "School"
INDUSTRIAL    = "Industrial"
POWER_PLANT   = "PowerPlant"
AMBULANCE_DEPOT = "AmbulanceDepot"

LOCATION_TYPES = [RESIDENTIAL, HOSPITAL, SCHOOL, INDUSTRIAL, POWER_PLANT, AMBULANCE_DEPOT]

# Road costs
ROAD_COST_DEFAULT     = 1.0
ROAD_COST_RESIDENTIAL = 0.8
ROAD_COST_BLOCKED     = float('inf')

# Risk levels
RISK_HIGH   = "High"
RISK_MEDIUM = "Medium"
RISK_LOW    = "Low"

RISK_MULTIPLIER = {RISK_HIGH: 2.0, RISK_MEDIUM: 1.5, RISK_LOW: 1.0}


class Node:
    """Represents a city location (grid cell)."""
    def __init__(self, node_id: int, row: int, col: int, location_type: str = RESIDENTIAL):
        self.node_id       = node_id
        self.row           = row
        self.col           = col
        self.location_type = location_type
        self.population    = random.randint(100, 5000)
        self.risk_index    = random.uniform(0.1, 0.9)
        self.accessible    = True
        self.risk_level    = RISK_LOW     # Set by Challenge 5
        self.ambulance_here = False

    def __repr__(self):
        return f"Node({self.node_id}, {self.location_type}, ({self.row},{self.col}))"


class Edge:
    """Represents a road between two nodes."""
    def __init__(self, u: int, v: int, base_cost: float = ROAD_COST_DEFAULT):
        self.u         = u
        self.v         = v
        self.base_cost = base_cost
        self.blocked   = False

    def effective_cost(self, risk_level_u: str = RISK_LOW, risk_level_v: str = RISK_LOW) -> float:
        if self.blocked:
            return ROAD_COST_BLOCKED
        multiplier = max(RISK_MULTIPLIER[risk_level_u], RISK_MULTIPLIER[risk_level_v])
        return self.base_cost * multiplier

    def __repr__(self):
        status = "BLOCKED" if self.blocked else f"cost={self.base_cost}"
        return f"Edge({self.u}-{self.v}, {status})"


class CityGraph:
    """
    The shared city graph. One instance lives in main.py and is passed to all modules.
    Changes here (road blocked, risk updated) are immediately visible everywhere.
    """
    def __init__(self, rows: int = 8, cols: int = 8):
        self.rows     = rows
        self.cols     = cols
        self.nodes: Dict[int, Node] = {}
        self.edges: Dict[Tuple[int,int], Edge] = {}   # (u,v) -> Edge, always u<v
        self.adj: Dict[int, List[int]] = {}            # adjacency list
        self.event_log: List[str] = []
        self._init_nodes()

    # ------------------------------------------------------------------ #
    #  Helpers                                                             #
    # ------------------------------------------------------------------ #

    def _init_nodes(self):
        """Create grid nodes with default type Residential."""
        for r in range(self.rows):
            for c in range(self.cols):
                nid = r * self.cols + c
                self.nodes[nid] = Node(nid, r, c)
                self.adj[nid]   = []

    def node_id(self, row: int, col: int) -> int:
        return row * self.cols + col

    def node_at(self, row: int, col: int) -> Optional[Node]:
        nid = self.node_id(row, col)
        return self.nodes.get(nid)

    def neighbors(self, nid: int) -> List[int]:
        return self.adj.get(nid, [])

    def get_edge(self, u: int, v: int) -> Optional[Edge]:
        key = (min(u,v), max(u,v))
        return self.edges.get(key)

    def get_cost(self, u: int, v: int) -> float:
        e = self.get_edge(u, v)
        if e is None:
            return ROAD_COST_BLOCKED
        return e.effective_cost(self.nodes[u].risk_level, self.nodes[v].risk_level)

    def grid_neighbors_4(self, row: int, col: int) -> List[Tuple[int,int]]:
        """4-directional grid neighbours (up/down/left/right)."""
        result = []
        for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
            nr, nc = row+dr, col+dc
            if 0 <= nr < self.rows and 0 <= nc < self.cols:
                result.append((nr, nc))
        return result

    # ------------------------------------------------------------------ #
    #  Graph modification (used by Challenge 2 to build the road network) #
    # ------------------------------------------------------------------ #

    def add_edge(self, u: int, v: int, cost: Optional[float] = None):
        """Add/update a road between u and v."""
        if cost is None:
            nu, nv = self.nodes[u], self.nodes[v]
            cost = ROAD_COST_RESIDENTIAL if (nu.location_type == RESIDENTIAL or nv.location_type == RESIDENTIAL) else ROAD_COST_DEFAULT
        key = (min(u,v), max(u,v))
        self.edges[key] = Edge(min(u,v), max(u,v), cost)
        if v not in self.adj[u]: self.adj[u].append(v)
        if u not in self.adj[v]: self.adj[v].append(u)

    def remove_edge(self, u: int, v: int):
        key = (min(u,v), max(u,v))
        if key in self.edges:
            del self.edges[key]
        if v in self.adj[u]: self.adj[u].remove(v)
        if u in self.adj[v]: self.adj[v].remove(u)

    # ------------------------------------------------------------------ #
    #  Dynamic events (Challenge 4)                                        #
    # ------------------------------------------------------------------ #

    def block_road(self, u: int, v: int, reason: str = "flooding"):
        e = self.get_edge(u, v)
        if e:
            e.blocked = True
            self.log(f"ROAD BLOCKED ({reason}): {u} <-> {v}")

    def unblock_road(self, u: int, v: int):
        e = self.get_edge(u, v)
        if e:
            e.blocked = False
            self.log(f"ROAD RESTORED: {u} <-> {v}")

    def set_risk_level(self, nid: int, level: str):
        """Called by Challenge 5 to feed risk predictions back into the graph."""
        if nid in self.nodes:
            self.nodes[nid].risk_level = level

    # ------------------------------------------------------------------ #
    #  Queries                                                             #
    # ------------------------------------------------------------------ #

    def nodes_of_type(self, location_type: str) -> List[int]:
        return [nid for nid, n in self.nodes.items() if n.location_type == location_type]

    def primary_hospital(self) -> Optional[int]:
        hospitals = self.nodes_of_type(HOSPITAL)
        return hospitals[0] if hospitals else None

    def primary_depot(self) -> Optional[int]:
        depots = self.nodes_of_type(AMBULANCE_DEPOT)
        return depots[0] if depots else None

    def is_connected(self) -> bool:
        """BFS connectivity check (ignoring blocked roads)."""
        if not self.nodes:
            return True
        start = next(iter(self.nodes))
        visited = {start}
        queue  = [start]
        while queue:
            cur = queue.pop()
            for nb in self.adj[cur]:
                e = self.get_edge(cur, nb)
                if nb not in visited and e and not e.blocked:
                    visited.add(nb)
                    queue.append(nb)
        return len(visited) == len(self.nodes)

    # ------------------------------------------------------------------ #
    #  Event log                                                           #
    # ------------------------------------------------------------------ #

    def log(self, msg: str):
        self.event_log.append(msg)
        print(f"[CityMind] {msg}")

    def get_log(self) -> List[str]:
        return list(self.event_log)
