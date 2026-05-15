"""
CityMind - Main Simulation + Visual Interface
Team: Amna Hassan, Areeba Akmal, Arooba Faisal

Run this file to launch the CityMind system.
  python main.py

Controls:
  [SPACE]  - Advance one simulation step
  [A]      - Toggle auto-run (steps every 0.8 s)
  [R]      - View: Road network
  [C]      - View: Crime risk heatmap
  [M]      - View: Ambulance coverage
  [L]      - View: Event log (prints to console)
  [Q]      - Quit
"""

import matplotlib
matplotlib.use('TkAgg')  # Use TkAgg; fallback handled below

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.animation as animation
import numpy as np
import random
import time

from city_graph import (CityGraph, RESIDENTIAL, HOSPITAL, SCHOOL, INDUSTRIAL,
                         POWER_PLANT, AMBULANCE_DEPOT, RISK_HIGH, RISK_MEDIUM, RISK_LOW)
from challenge1_layout  import run_layout_planning
from challenge2_roads   import run_road_optimization
from challenge3_ambulance import run_ambulance_placement
from challenge4_routing  import run_emergency_routing
from challenge5_crime    import run_crime_prediction


# ------------------------------------------------------------------ #
#  Color maps                                                          #
# ------------------------------------------------------------------ #

TYPE_COLORS = {
    RESIDENTIAL:    '#AED6F1',
    HOSPITAL:       '#ABEBC6',
    SCHOOL:         '#FAD7A0',
    INDUSTRIAL:     '#F1948A',
    POWER_PLANT:    '#D7BDE2',
    AMBULANCE_DEPOT:'#85C1E9',
}

RISK_COLORS = {
    RISK_LOW:    '#2ECC71',
    RISK_MEDIUM: '#F39C12',
    RISK_HIGH:   '#E74C3C',
}

TYPE_ABBR = {
    RESIDENTIAL:    'R',
    HOSPITAL:       'H',
    SCHOOL:         'S',
    INDUSTRIAL:     'I',
    POWER_PLANT:    'P',
    AMBULANCE_DEPOT:'D',
}


# ------------------------------------------------------------------ #
#  Simulation state                                                    #
# ------------------------------------------------------------------ #

GRID_SIZE     = 8
SIM_STEPS     = 20
FLOOD_PROB    = 0.08   # probability a road floods each step

class CityMindSim:
    def __init__(self):
        self.graph    = CityGraph(GRID_SIZE, GRID_SIZE)
        self.step_num = 0
        self.router   = None
        self.amb_result = None
        self.crime_result = None
        self.view_mode = 'layout'   # 'layout' | 'roads' | 'risk' | 'coverage'

    def setup(self):
        print("\n" + "="*55)
        print("   CityMind — Urban Intelligence System")
        print("   Team: Amna Hassan | Areeba Akmal | Arooba Faisal")
        print("="*55 + "\n")

        print("[1/5] Running Layout Planning (CSP)...")
        run_layout_planning(self.graph)

        print("\n[2/5] Running Road Optimization (Kruskal's MST)...")
        run_road_optimization(self.graph)

        print("\n[3/5] Running Crime Prediction (KMeans + DecisionTree)...")
        self.crime_result = run_crime_prediction(self.graph)

        print("\n[4/5] Running Ambulance Placement (Genetic Algorithm)...")
        self.amb_result = run_ambulance_placement(self.graph)

        print("\n[5/5] Setting up Emergency Router (A*)...")
        residential = self.graph.nodes_of_type(RESIDENTIAL)
        start = self.graph.primary_depot() or 0
        civilians = random.sample(residential, min(5, len(residential)))
        self.router = run_emergency_routing(self.graph, start, civilians)
        self.graph.log(f"Simulation ready. Civilians to rescue: {civilians}")
        print("\nSetup complete! Close this message or press any key in the plot to start.")

    def tick(self):
        """Advance simulation by one step."""
        if self.step_num >= SIM_STEPS:
            self.graph.log("Simulation complete.")
            return

        self.step_num += 1
        self.graph.log(f"\n--- Simulation Step {self.step_num}/{SIM_STEPS} ---")

        # Random road flooding event
        edges = [k for k, e in self.graph.edges.items() if not e.blocked]
        if edges and random.random() < FLOOD_PROB:
            u, v = random.choice(edges)
            self.graph.block_road(u, v, "random flood")
            if self.router:
                self.router.notify_road_change()

        # Random road recovery
        blocked = [k for k, e in self.graph.edges.items() if e.blocked]
        if blocked and random.random() < 0.3:
            u, v = random.choice(blocked)
            self.graph.unblock_road(u, v)
            if self.router:
                self.router.notify_road_change()

        # Emergency router step
        if self.router and not self.router.is_done():
            event = self.router.step()
            self.graph.log(f"Router event: {event}")

        # Re-evaluate ambulance placement every 5 steps (as risk weights shift)
        if self.step_num % 5 == 0:
            self.graph.log("Re-evaluating ambulance placement...")
            self.amb_result = run_ambulance_placement(self.graph)


# ------------------------------------------------------------------ #
#  Visualisation                                                       #
# ------------------------------------------------------------------ #

def draw_city(ax, sim: CityMindSim):
    ax.clear()
    g    = sim.graph
    rows = g.rows
    cols = g.cols

    mode = sim.view_mode

    # Draw grid cells
    for nid, node in g.nodes.items():
        r, c = node.row, node.col

        if mode == 'risk':
            color = RISK_COLORS.get(node.risk_level, '#CCCCCC')
        else:
            color = TYPE_COLORS.get(node.location_type, '#CCCCCC')

        # Dim inaccessible nodes
        if not node.accessible:
            color = '#AAAAAA'

        rect = mpatches.FancyBboxPatch((c - 0.45, rows - 1 - r - 0.45), 0.9, 0.9,
                                        boxstyle="round,pad=0.04",
                                        facecolor=color, edgecolor='#555555', linewidth=0.6)
        ax.add_patch(rect)

        # Label
        label = TYPE_ABBR.get(node.location_type, '?')
        ax.text(c, rows - 1 - r, label, ha='center', va='center',
                fontsize=7, fontweight='bold', color='#222222')

        # Ambulance marker
        if node.ambulance_here:
            ax.text(c + 0.3, rows - 1 - r + 0.3, '🚑', ha='center', va='center', fontsize=6)

        # Router position
        if sim.router and sim.router.position == nid:
            ax.text(c - 0.3, rows - 1 - r + 0.3, '🚨', ha='center', va='center', fontsize=6)

    # Draw roads
    if mode in ('roads', 'layout', 'coverage'):
        for (u, v), edge in g.edges.items():
            nu, nv = g.nodes[u], g.nodes[v]
            x1, y1 = nu.col, rows - 1 - nu.row
            x2, y2 = nv.col, rows - 1 - nv.row
            if edge.blocked:
                ax.plot([x1, x2], [y1, y2], 'r--', linewidth=1.2, alpha=0.7, zorder=1)
            else:
                ax.plot([x1, x2], [y1, y2], color='#7F8C8D', linewidth=1.0, alpha=0.5, zorder=1)

    ax.set_xlim(-0.6, cols - 0.4)
    ax.set_ylim(-0.6, rows - 0.4)
    ax.set_aspect('equal')
    ax.axis('off')

    mode_label = {'layout': 'Layout', 'roads': 'Road Network',
                  'risk': 'Crime Risk Heatmap', 'coverage': 'Ambulance Coverage'}
    ax.set_title(f"CityMind  |  Step {sim.step_num}/{SIM_STEPS}  |  View: {mode_label.get(mode, mode)}",
                 fontsize=11, fontweight='bold', pad=8)

    # Legend
    if mode == 'risk':
        patches = [mpatches.Patch(color=RISK_COLORS[l], label=l) for l in (RISK_HIGH, RISK_MEDIUM, RISK_LOW)]
    else:
        patches = [mpatches.Patch(color=c, label=t) for t, c in TYPE_COLORS.items()]
    ax.legend(handles=patches, loc='lower right', fontsize=6, framealpha=0.7)


def draw_log(ax, sim: CityMindSim):
    ax.clear()
    ax.axis('off')
    logs = sim.graph.get_log()[-20:]   # last 20 entries
    log_text = '\n'.join(f"• {l}" for l in logs)
    ax.text(0.01, 0.99, "Event Log", transform=ax.transAxes,
            fontsize=9, fontweight='bold', va='top')
    ax.text(0.01, 0.92, log_text, transform=ax.transAxes,
            fontsize=6.5, va='top', family='monospace',
            wrap=True, color='#2C3E50')


def launch_gui(sim: CityMindSim):
    try:
        fig = plt.figure(figsize=(14, 7))
        fig.patch.set_facecolor('#F0F3F4')
        fig.suptitle('CityMind — Urban Intelligence System  |  Team AAA',
                     fontsize=13, fontweight='bold', color='#1A252F', y=0.98)

        ax_city = fig.add_axes([0.01, 0.05, 0.60, 0.88])
        ax_log  = fig.add_axes([0.63, 0.05, 0.36, 0.88])
        ax_log.set_facecolor('#FDFEFE')
        ax_log.spines['top'].set_visible(False)
        ax_log.spines['right'].set_visible(False)

        auto_run   = [False]
        last_auto  = [0.0]
        AUTO_DELAY = 0.8   # seconds between auto steps

        def refresh(event=None):
            draw_city(ax_city, sim)
            draw_log(ax_log, sim)
            fig.canvas.draw_idle()

        def on_key(event):
            if event.key == ' ':
                sim.tick()
                refresh()
            elif event.key == 'a':
                auto_run[0] = not auto_run[0]
                print(f"Auto-run: {'ON' if auto_run[0] else 'OFF'}")
            elif event.key == 'r':
                sim.view_mode = 'roads'
                refresh()
            elif event.key == 'c':
                sim.view_mode = 'risk'
                refresh()
            elif event.key == 'm':
                sim.view_mode = 'coverage'
                refresh()
            elif event.key == 'l':
                sim.view_mode = 'layout'
                refresh()
            elif event.key == 'q':
                plt.close('all')

        def timer_callback(frame):
            if auto_run[0]:
                now = time.time()
                if now - last_auto[0] >= AUTO_DELAY:
                    last_auto[0] = now
                    if sim.step_num < SIM_STEPS:
                        sim.tick()
                        refresh()
                    else:
                        auto_run[0] = False

        fig.canvas.mpl_connect('key_press_event', on_key)

        # Timer-based animation for auto-run
        anim = animation.FuncAnimation(fig, timer_callback, interval=200, cache_frame_data=False)

        refresh()
        plt.show()

    except Exception as e:
        print(f"GUI error: {e}")
        print("Running headless simulation instead...")
        run_headless(sim)


def run_headless(sim: CityMindSim):
    """Run all 20 simulation steps without GUI (for environments without display)."""
    for _ in range(SIM_STEPS):
        sim.tick()
    print("\n--- Final Event Log ---")
    for entry in sim.graph.get_log()[-30:]:
        print(entry)
    print(f"\nSimulation complete. Steps run: {sim.step_num}")
    if sim.router:
        print(f"Civilians rescued: {sim.router.rescued}")
        print(f"Civilians remaining: {sim.router.civilians}")


# ------------------------------------------------------------------ #
#  Entry point                                                         #
# ------------------------------------------------------------------ #

if __name__ == "__main__":
    sim = CityMindSim()
    sim.setup()

    try:
        import tkinter
        launch_gui(sim)
    except Exception:
        run_headless(sim)
