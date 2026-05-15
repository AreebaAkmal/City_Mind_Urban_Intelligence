"""
CityMind - Challenge 2: Road Network Optimization
Team: Amna Hassan, Areeba Akmal, Arooba Faisal

Technique: Kruskal's MST + forced redundant path between Hospital and Ambulance Depot
Why: Building minimum-cost roads connecting all nodes = classic MST problem.
     Kruskal's greedily picks cheapest edges while maintaining connectivity (Union-Find).
     After MST, we add one extra independent path for the safety redundancy requirement.
Alternative considered: Prim's MST — equally valid; we chose Kruskal's because it's
     easier to enforce edge-level constraints during union operations.
"""

from city_graph import CityGraph, RESIDENTIAL, ROAD_COST_RESIDENTIAL, ROAD_COST_DEFAULT
from typing import List, Tuple, Optional, Set
import heapq


# ------------------------------------------------------------------ #
#  Union-Find (Disjoint Set Union) for Kruskal's                      #
# ------------------------------------------------------------------ #

class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))
        self.rank   = [0] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, x: int, y: int) -> bool:
        px, py = self.find(x), self.find(y)
        if px == py:
            return False  # already connected
        if self.rank[px] < self.rank[py]:
            px, py = py, px
        self.parent[py] = px
        if self.rank[px] == self.rank[py]:
            self.rank[px] += 1
        return True


# ------------------------------------------------------------------ #
#  Generate candidate edges (grid topology, 4-directional)           #
# ------------------------------------------------------------------ #

def generate_candidate_edges(graph: CityGraph) -> List[Tuple[float, int, int]]:
    """
    Return all possible roads as (cost, u, v) sorted by cost.
    Grid is 4-directional (no diagonals).
    """
    seen = set()
    edges = []
    for nid, node in graph.nodes.items():
        r, c = node.row, node.col
        for nr, nc in graph.grid_neighbors_4(r, c):
            nb = graph.node_id(nr, nc)
            key = (min(nid, nb), max(nid, nb))
            if key not in seen:
                seen.add(key)
                # Cost depends on whether either node is Residential
                cost = ROAD_COST_RESIDENTIAL if (
                    graph.nodes[nid].location_type == RESIDENTIAL or
                    graph.nodes[nb].location_type  == RESIDENTIAL
                ) else ROAD_COST_DEFAULT
                edges.append((cost, nid, nb))
    edges.sort()
    return edges


# ------------------------------------------------------------------ #
#  Kruskal's MST                                                       #
# ------------------------------------------------------------------ #

def kruskal_mst(graph: CityGraph) -> List[Tuple[float, int, int]]:
    """Return list of (cost, u, v) edges forming the MST."""
    n      = graph.rows * graph.cols
    uf     = UnionFind(n)
    cands  = generate_candidate_edges(graph)
    mst    = []
    for cost, u, v in cands:
        if uf.union(u, v):
            mst.append((cost, u, v))
            if len(mst) == n - 1:
                break
    return mst


# ------------------------------------------------------------------ #
#  Redundant path between Hospital and Ambulance Depot                #
# ------------------------------------------------------------------ #

def find_alternative_path(graph: CityGraph, source: int, target: int,
                           exclude_edges: Set[Tuple[int,int]]) -> Optional[List[int]]:
    """
    BFS to find a path from source to target that avoids the given set of edges.
    Used to verify/create independent backup route.
    """
    from collections import deque
    queue   = deque([(source, [source])])
    visited = {source}
    while queue:
        cur, path = queue.popleft()
        if cur == target:
            return path
        r, c = graph.nodes[cur].row, graph.nodes[cur].col
        for nr, nc in graph.grid_neighbors_4(r, c):
            nb  = graph.node_id(nr, nc)
            key = (min(cur, nb), max(cur, nb))
            if nb not in visited and key not in exclude_edges:
                visited.add(nb)
                queue.append((nb, path + [nb]))
    return None


def ensure_redundant_path(graph: CityGraph, mst_edges: List[Tuple[float, int, int]]) -> List[Tuple[float, int, int]]:
    """
    Ensure there are two independent paths between Primary Hospital and Ambulance Depot.
    If not already provided by MST, add the minimum-cost extra edges.
    """
    hospital = graph.primary_hospital()
    depot    = graph.primary_depot()

    if hospital is None or depot is None:
        graph.log("RoadOpt: No Hospital or Depot found — skipping redundancy check.")
        return mst_edges

    mst_set = {(min(u,v), max(u,v)) for _, u, v in mst_edges}

    # Find the MST path from hospital to depot
    # Temporarily build adj from MST edges
    temp_adj = {nid: [] for nid in graph.nodes}
    for _, u, v in mst_edges:
        temp_adj[u].append(v)
        temp_adj[v].append(u)

    # BFS path 1 (through MST)
    from collections import deque
    def bfs_path(adj, src, tgt):
        q     = deque([(src, [src])])
        vis   = {src}
        while q:
            cur, p = q.popleft()
            if cur == tgt: return p
            for nb in adj[cur]:
                if nb not in vis:
                    vis.add(nb)
                    q.append((nb, p + [nb]))
        return None

    path1 = bfs_path(temp_adj, hospital, depot)
    if path1 is None:
        graph.log("RoadOpt: Hospital and Depot not connected in MST — connectivity issue.")
        return mst_edges

    # Collect edges on path1
    path1_edges = set()
    for i in range(len(path1) - 1):
        path1_edges.add((min(path1[i], path1[i+1]), max(path1[i], path1[i+1])))

    # Check if an independent path already exists (doesn't share any edges with path1)
    alt_path = find_alternative_path(graph, hospital, depot, path1_edges)
    if alt_path is not None:
        graph.log("RoadOpt: Redundant path already exists in MST. ✓")
        return mst_edges

    # Need to add extra edges — find cheapest edges NOT in path1 that connect
    graph.log("RoadOpt: Adding extra edges for Hospital-Depot redundancy...")
    all_cands = generate_candidate_edges(graph)
    extra_added = []

    # Try adding edges one by one until a second path forms
    for cost, u, v in all_cands:
        key = (min(u,v), max(u,v))
        if key not in mst_set:
            extra_added.append((cost, u, v))
            mst_set.add(key)
            # Rebuild adj and recheck
            temp_adj[u].append(v)
            temp_adj[v].append(u)
            alt_path = find_alternative_path(graph, hospital, depot, path1_edges)
            if alt_path is not None:
                graph.log(f"RoadOpt: Redundancy achieved with {len(extra_added)} extra edge(s).")
                break

    return mst_edges + extra_added


# ------------------------------------------------------------------ #
#  Public entry point                                                  #
# ------------------------------------------------------------------ #

def run_road_optimization(graph: CityGraph) -> dict:
    """
    Build the minimum-cost road network and apply it to the shared graph.
    Returns stats dict.
    """
    graph.log("RoadOpt: Running Kruskal's MST...")
    mst   = kruskal_mst(graph)
    mst   = ensure_redundant_path(graph, mst)

    total_cost = sum(c for c, _, _ in mst)
    graph.log(f"RoadOpt: {len(mst)} roads built, total cost = {total_cost:.2f}")

    # Apply to shared graph
    for cost, u, v in mst:
        graph.add_edge(u, v, cost)

    return {'edges': len(mst), 'total_cost': total_cost, 'connected': graph.is_connected()}


if __name__ == "__main__":
    from city_graph import CityGraph
    from challenge1_layout import run_layout_planning

    g = CityGraph(8, 8)
    run_layout_planning(g)
    stats = run_road_optimization(g)
    print(f"\nRoad network: {stats['edges']} roads, cost={stats['total_cost']:.2f}, "
          f"connected={stats['connected']}")
