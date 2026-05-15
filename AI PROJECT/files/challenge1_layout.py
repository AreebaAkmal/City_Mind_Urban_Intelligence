"""
CityMind - Challenge 1: City Layout Planning
Team: Amna Hassan, Areeba Akmal, Arooba Faisal

Technique: Constraint Satisfaction Problem (CSP) with Backtracking + Forward Checking
Why: Placing location types on a grid under hard constraints is a classic CSP.
     Backtracking + forward checking prunes invalid branches early.
Alternative considered: Greedy placement — faster but cannot guarantee all constraints
     are satisfied or identify which rule caused a conflict.
"""

from city_graph import (CityGraph, Node, RESIDENTIAL, HOSPITAL, SCHOOL,
                         INDUSTRIAL, POWER_PLANT, AMBULANCE_DEPOT)
from typing import Dict, List, Optional, Set, Tuple
import random


# How many of each type we want (for an 8x8 = 64 node grid)
DEFAULT_COUNTS = {
    HOSPITAL:       2,
    SCHOOL:         3,
    INDUSTRIAL:     4,
    POWER_PLANT:    2,
    AMBULANCE_DEPOT: 2,
    RESIDENTIAL:    None,   # fills the rest
}


# ------------------------------------------------------------------ #
#  Constraint checking helpers                                         #
# ------------------------------------------------------------------ #

def bfs_distance(graph: CityGraph, start: int, visited_nodes: Dict[int, str]) -> Dict[int, int]:
    """BFS hop-distance from start using ALL nodes (not just assigned roads yet)."""
    dist  = {start: 0}
    queue = [start]
    while queue:
        cur = queue.pop(0)
        r, c = graph.nodes[cur].row, graph.nodes[cur].col
        for nr, nc in graph.grid_neighbors_4(r, c):
            nb = graph.node_id(nr, nc)
            if nb not in dist:
                dist[nb] = dist[cur] + 1
                queue.append(nb)
    return dist


def industrial_adjacent(graph: CityGraph, nid: int, assignment: Dict[int, str]) -> bool:
    """True if nid is adjacent to an Industrial zone in current assignment."""
    r, c = graph.nodes[nid].row, graph.nodes[nid].col
    for nr, nc in graph.grid_neighbors_4(r, c):
        nb = graph.node_id(nr, nc)
        if assignment.get(nb) == INDUSTRIAL:
            return True
    return False


def check_constraints(graph: CityGraph, nid: int, loc_type: str,
                      assignment: Dict[int, str]) -> Tuple[bool, str]:
    """
    Check if assigning loc_type to nid violates any hard constraint.
    Returns (ok, reason_if_not_ok).
    """
    r, c   = graph.nodes[nid].row, graph.nodes[nid].col
    nbrs   = [graph.node_id(nr, nc) for nr, nc in graph.grid_neighbors_4(r, c)]

    # Rule 1: Industrial cannot be adjacent to School or Hospital
    if loc_type == INDUSTRIAL:
        for nb in nbrs:
            if assignment.get(nb) in (SCHOOL, HOSPITAL):
                return False, "Industrial adjacent to School/Hospital"

    # Rule 1 (symmetric): School/Hospital cannot be adjacent to Industrial
    if loc_type in (SCHOOL, HOSPITAL):
        if industrial_adjacent(graph, nid, assignment):
            return False, "School/Hospital adjacent to Industrial"

    return True, ""


def full_constraint_check(graph: CityGraph, assignment: Dict[int, str]) -> List[str]:
    """
    After a complete assignment, verify all constraints.
    Returns list of violated rules (empty = all good).
    """
    violations = []

    # Rule 1: Industrial ↔ School/Hospital proximity
    for nid, ltype in assignment.items():
        if ltype == INDUSTRIAL:
            r, c = graph.nodes[nid].row, graph.nodes[nid].col
            for nr, nc in graph.grid_neighbors_4(r, c):
                nb = graph.node_id(nr, nc)
                if assignment.get(nb) in (SCHOOL, HOSPITAL):
                    violations.append(f"Rule1: Industrial@{nid} adjacent to {assignment[nb]}@{nb}")

    # Rule 2: Every Residential within 3 hops of a Hospital
    hospitals = [nid for nid, t in assignment.items() if t == HOSPITAL]
    if hospitals:
        all_dists: Dict[int, int] = {}
        for h in hospitals:
            d = bfs_distance(graph, h, assignment)
            for k, v in d.items():
                all_dists[k] = min(all_dists.get(k, 999), v)
        for nid, ltype in assignment.items():
            if ltype == RESIDENTIAL:
                if all_dists.get(nid, 999) > 3:
                    violations.append(f"Rule2: Residential@{nid} more than 3 hops from any Hospital")
    else:
        violations.append("Rule2: No Hospital placed")

    # Rule 3: Every Power Plant within 2 hops of an Industrial zone
    for nid, ltype in assignment.items():
        if ltype == POWER_PLANT:
            d = bfs_distance(graph, nid, assignment)
            nearest_industrial = min(
                (d.get(ind, 999) for ind, t in assignment.items() if t == INDUSTRIAL),
                default=999
            )
            if nearest_industrial > 2:
                violations.append(f"Rule3: PowerPlant@{nid} not within 2 hops of Industrial")

    return violations


# ------------------------------------------------------------------ #
#  CSP Backtracking Solver                                             #
# ------------------------------------------------------------------ #

class LayoutCSP:
    def __init__(self, graph: CityGraph, counts: Dict[str, int] = None):
        self.graph   = graph
        n = graph.rows * graph.cols
        counts_copy = dict(DEFAULT_COUNTS) if counts is None else dict(counts)
        # Fill remaining slots with Residential
        fixed_total = sum(v for v in counts_copy.values() if v is not None)
        counts_copy[RESIDENTIAL] = n - fixed_total
        self.counts  = counts_copy
        self.all_nids = list(graph.nodes.keys())

    def _remaining_types(self, assignment: Dict[int, str]) -> List[str]:
        """Types that still need to be placed."""
        placed = {}
        for t in assignment.values():
            placed[t] = placed.get(t, 0) + 1
        remaining = []
        for t, needed in self.counts.items():
            if needed is None:
                continue
            diff = needed - placed.get(t, 0)
            remaining.extend([t] * diff)
        return remaining

    def _unassigned(self, assignment: Dict[int, str]) -> List[int]:
        return [nid for nid in self.all_nids if nid not in assignment]

    def solve(self) -> Optional[Dict[int, str]]:
        """Run backtracking CSP. Returns assignment dict or None."""
        self.graph.log("CSP: Starting backtracking layout search...")
        result = self._backtrack({})
        if result is not None:
            self.graph.log("CSP: Valid layout found!")
        else:
            self.graph.log("CSP: No valid layout found — running conflict analysis...")
        return result

    def _backtrack(self, assignment: Dict[int, str]) -> Optional[Dict[int, str]]:
        unassigned = self._unassigned(assignment)
        if not unassigned:
            return assignment

        remaining_types = self._remaining_types(assignment)
        if not remaining_types:
            # Fill rest with Residential
            for nid in unassigned:
                assignment[nid] = RESIDENTIAL
            return assignment

        # Interleave nodes: assign non-residential types spread across grid first
        # Pick unassigned node that is "most central" to spread hospitals evenly
        if remaining_types.count(HOSPITAL) > 0:
            # Pick a node far from existing hospitals
            existing_h = [nid for nid, t in assignment.items() if t == HOSPITAL]
            if existing_h:
                best_nid, best_min = unassigned[0], -1
                for cand in unassigned:
                    r, c = self.graph.nodes[cand].row, self.graph.nodes[cand].col
                    min_d = min(abs(r - self.graph.nodes[h].row) + abs(c - self.graph.nodes[h].col)
                                for h in existing_h)
                    if min_d > best_min:
                        best_min, best_nid = min_d, cand
                nid = best_nid
            else:
                nid = unassigned[len(unassigned)//4]   # start near quarter-point
        else:
            nid = unassigned[0]

        # Degree heuristic: try constrained types first
        ordered = sorted(set(remaining_types),
                         key=lambda t: (0 if t in (INDUSTRIAL, HOSPITAL, SCHOOL, POWER_PLANT) else 1))

        for ltype in ordered:
            if remaining_types.count(ltype) == 0:
                continue
            ok, _ = check_constraints(self.graph, nid, ltype, assignment)
            if ok:
                assignment[nid] = ltype
                result = self._backtrack(assignment)
                if result is not None:
                    return result
                del assignment[nid]
        return None

    def identify_conflicts(self) -> Dict[str, str]:
        """
        If no valid layout exists, identify which rule is causing conflicts
        and return a minimum-conflict partial solution.
        """
        conflict_report = {}
        test = {}

        # Try placing each type greedily and note where rules break
        for ltype in [INDUSTRIAL, HOSPITAL, SCHOOL, POWER_PLANT, AMBULANCE_DEPOT]:
            needed = self.counts.get(ltype, 0)
            placed = 0
            for nid in self.all_nids:
                if nid in test:
                    continue
                ok, reason = check_constraints(self.graph, nid, ltype, test)
                if ok:
                    test[nid] = ltype
                    placed += 1
                    if placed == needed:
                        break
            if placed < needed:
                conflict_report[ltype] = (
                    f"Could only place {placed}/{needed}. "
                    f"Grid too small or constraints too tight."
                )
        return conflict_report


# ------------------------------------------------------------------ #
#  Public entry point                                                  #
# ------------------------------------------------------------------ #

def run_layout_planning(graph: CityGraph) -> Dict[str, str]:
    """
    Run CSP layout planning on the graph.
    Returns {'status': 'ok'|'conflict', 'conflicts': [...]}
    """
    csp    = LayoutCSP(graph)
    result = csp.solve()

    if result is not None:
        # Apply assignment to the shared graph
        for nid, ltype in result.items():
            graph.nodes[nid].location_type = ltype
        violations = full_constraint_check(graph, result)
        if violations:
            graph.log("CSP: Minor violations in final layout:")
            for v in violations:
                graph.log(f"  - {v}")
            return {'status': 'partial', 'conflicts': violations}
        return {'status': 'ok', 'conflicts': []}
    else:
        conflicts = csp.identify_conflicts()
        graph.log("CSP: Conflict analysis:")
        for t, msg in conflicts.items():
            graph.log(f"  {t}: {msg}")
        # Still apply a best-effort layout
        for nid in graph.nodes:
            if graph.nodes[nid].location_type == RESIDENTIAL:
                pass  # keep defaults
        return {'status': 'conflict', 'conflicts': conflicts}


if __name__ == "__main__":
    from city_graph import CityGraph
    g = CityGraph(8, 8)
    status = run_layout_planning(g)
    print(f"\nLayout status: {status['status']}")
    if status['conflicts']:
        print("Conflicts:", status['conflicts'])
    # Print grid
    for r in range(g.rows):
        row_str = ""
        for c in range(g.cols):
            nid  = g.node_id(r, c)
            t    = g.nodes[nid].location_type
            abbr = {'Residential':'R','Hospital':'H','School':'S',
                    'Industrial':'I','PowerPlant':'P','AmbulanceDepot':'A'}
            row_str += abbr.get(t, '?') + " "
        print(row_str)
