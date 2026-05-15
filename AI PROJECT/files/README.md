# CityMind — Setup & Run Guide
**Team: Amna Hassan | Areeba Akmal | Arooba Faisal**  
BS Cyber Security — AI Semester Project

---

## File Structure

```
citymind/
├── city_graph.py          ← Shared city graph (single source of truth)
├── challenge1_layout.py   ← CSP backtracking layout planner
├── challenge2_roads.py    ← Kruskal's MST road optimizer
├── challenge3_ambulance.py← Genetic Algorithm ambulance placement
├── challenge4_routing.py  ← A* emergency router
├── challenge5_crime.py    ← K-Means + Decision Tree crime predictor
└── main.py                ← Simulation loop + matplotlib GUI
```

---

## Step 1: Install Python

Make sure you have **Python 3.9 or higher**.  
Check: `python --version`

---

## Step 2: Install Required Libraries

Open your terminal (or command prompt on Windows) and run:

```
pip install matplotlib numpy
```

That's it. No other packages needed — all AI algorithms are implemented from scratch.

---

## Step 3: Run the System

```
cd citymind
python main.py
```

The terminal will print setup logs:
```
[1/5] Running Layout Planning (CSP)...
[2/5] Running Road Optimization (Kruskal's MST)...
[3/5] Running Crime Prediction (KMeans + DecisionTree)...
[4/5] Running Ambulance Placement (Genetic Algorithm)...
[5/5] Setting up Emergency Router (A*)...
Setup complete!
```

A window will open showing the city grid.

---

## Step 4: Using the GUI

| Key     | Action                                      |
|---------|---------------------------------------------|
| SPACE   | Advance one simulation step                 |
| A       | Toggle auto-run (steps every 0.8 seconds)   |
| L       | Switch to Layout view (default)             |
| R       | Switch to Road Network view                 |
| C       | Switch to Crime Risk Heatmap                |
| M       | Switch to Ambulance Coverage view           |
| Q       | Quit                                        |

**Left panel:** City grid (8×8).  
**Right panel:** Live event log showing every decision the system makes.

Grid cell abbreviations:
- **R** = Residential  
- **H** = Hospital  
- **S** = School  
- **I** = Industrial  
- **P** = Power Plant  
- **D** = Ambulance Depot  
- 🚑 = Ambulance position  
- 🚨 = Emergency team position  

Blocked roads show as **red dashed lines**.

---

## Step 5: What Happens During Simulation

Each of the 20 steps:
1. An 8% random chance a road floods (turns red/dashed)
2. A 30% chance a blocked road recovers
3. The emergency team moves one step towards the next civilian
4. If a road was blocked, the router immediately recalculates using A*
5. Every 5 steps, ambulance positions are re-optimised with the GA

---

## Step 6: Running Individual Challenges (for testing)

Each challenge file can be run standalone:

```bash
python challenge1_layout.py   # Prints the grid layout
python challenge2_roads.py    # Shows road network stats
python challenge3_ambulance.py# Shows ambulance placement
python challenge4_routing.py  # Runs a routing demo with a flood event
python challenge5_crime.py    # Shows training accuracy and risk distribution
```

---

## Step 7: No GUI? (Headless mode)

If you're on a server or get a display error, the system automatically runs headless:
- All 20 steps execute
- Every event is printed to console
- Final rescue stats are printed at the end

---

## Viva Preparation Tips

**Challenge 1 (CSP):**  
- Explain: variable = grid node, domain = 6 types, constraint = 3 planning rules
- Backtracking = try, fail, undo, try next value
- Forward checking = prune domain of future variables after assignment

**Challenge 2 (Kruskal's MST):**  
- Sort all edges by cost, greedily add cheapest edge that doesn't form a cycle
- Union-Find detects cycles in near O(1) (amortized)
- MST has exactly n-1 edges for n nodes

**Challenge 3 (GA):**  
- Population of candidate placements → evaluate fitness → select → crossover → mutate
- Fitness = max(min Dijkstra distance from every residential to nearest ambulance)
- Elite preservation = keep best 2 to prevent regression

**Challenge 4 (A*):**  
- f(n) = g(n) + h(n), where g = cost so far, h = Manhattan × 0.8 (admissible)
- Admissible = h never overestimates → guarantees optimal path
- On road change: re-run A* from current position with updated graph

**Challenge 5 (ML):**  
- K-Means: unsupervised, no labels, find natural clusters in feature space
- Decision Tree: supervised, trained on synthetic labeled data, predicts risk class
- Integration: risk level → graph.set_risk_level() → edge cost multiplier changes

---

## Common Issues

| Problem | Fix |
|---------|-----|
| `ModuleNotFoundError: matplotlib` | Run `pip install matplotlib` |
| `No module named numpy` | Run `pip install numpy` |
| Window doesn't open on Windows | Try `pip install pyqt5` then rerun |
| Window doesn't open on Linux | Try `sudo apt install python3-tk` |
| Error about TkAgg | Change first line in main.py from `TkAgg` to `Agg` for headless |

---

*CityMind — Department of Cyber Security*
