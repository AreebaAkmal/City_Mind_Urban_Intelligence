"""
CityMind - Challenge 5: Crime Risk Prediction and Integration
Team: Amna Hassan, Areeba Akmal, Arooba Faisal

Technique Step 1: K-Means Clustering (Unsupervised Learning)
  Why: We group neighborhoods by population density and industrial proximity
  WITHOUT labels. K-Means is the standard unsupervised partitioning algorithm.
  Alternative: DBSCAN — handles arbitrary shapes but requires tuning eps/min_samples.

Technique Step 2: Decision Tree Classifier (Supervised Learning)
  Why: We generate synthetic labeled data from city properties and train a
  classifier to predict High/Medium/Low risk. Decision Trees are interpretable
  (we can explain exactly why a zone is High risk), which matters for
  a public-safety application.
  Alternative: Logistic Regression — good for linear boundaries, but city
  risk factors interact non-linearly (high density AND industrial = very high risk).

Why they're different:
  Step 1 is UNSUPERVISED — no labels, find structure in raw features.
  Step 2 is SUPERVISED   — we provide labeled examples and train a mapping.

Integration: Predicted risk level for each node → fed back into shared city graph
  as additional travel cost multiplier, affecting routing and ambulance placement.
"""

import numpy as np
import random
from city_graph import (CityGraph, RESIDENTIAL, HOSPITAL, SCHOOL,
                        INDUSTRIAL, POWER_PLANT, AMBULANCE_DEPOT,
                        RISK_HIGH, RISK_MEDIUM, RISK_LOW)
from typing import Dict, List, Tuple


# ------------------------------------------------------------------ #
#  Feature Extraction                                                  #
# ------------------------------------------------------------------ #

def extract_features(graph: CityGraph) -> Tuple[np.ndarray, List[int]]:
    """
    Extract (population_density, industrial_proximity, location_type_encoded)
    for every node. Returns (feature_matrix, node_ids).
    """
    # Precompute BFS distance to nearest Industrial for each node
    industrial_nodes = graph.nodes_of_type(INDUSTRIAL)

    def bfs_to_nearest_industrial(nid: int) -> int:
        if not industrial_nodes:
            return graph.rows + graph.cols  # max possible
        from collections import deque
        dist    = {nid: 0}
        queue   = deque([nid])
        while queue:
            cur = queue.popleft()
            if cur in industrial_nodes:
                return dist[cur]
            r, c = graph.nodes[cur].row, graph.nodes[cur].col
            for nr, nc in graph.grid_neighbors_4(r, c):
                nb = graph.node_id(nr, nc)
                if nb not in dist:
                    dist[nb] = dist[cur] + 1
                    queue.append(nb)
        return graph.rows + graph.cols

    type_encoding = {
        RESIDENTIAL:    0,
        HOSPITAL:       1,
        SCHOOL:         2,
        INDUSTRIAL:     3,
        POWER_PLANT:    4,
        AMBULANCE_DEPOT: 5,
    }

    node_ids = sorted(graph.nodes.keys())
    features = []
    for nid in node_ids:
        node         = graph.nodes[nid]
        pop_norm     = node.population / 5000.0
        ind_dist     = bfs_to_nearest_industrial(nid)
        ind_dist_norm = ind_dist / (graph.rows + graph.cols)
        type_enc     = type_encoding.get(node.location_type, 0) / 5.0
        features.append([pop_norm, ind_dist_norm, type_enc, node.risk_index])

    return np.array(features, dtype=np.float32), node_ids


# ------------------------------------------------------------------ #
#  Step 1: K-Means Clustering (from scratch, no sklearn)              #
# ------------------------------------------------------------------ #

class KMeans:
    """Simple K-Means implementation (no sklearn dependency)."""
    def __init__(self, k: int = 3, max_iter: int = 100):
        self.k        = k
        self.max_iter = max_iter
        self.centers  = None
        self.labels_  = None

    def fit(self, X: np.ndarray):
        n = len(X)
        # Initialize centroids using K-Means++ style (spread out)
        idx = [random.randint(0, n-1)]
        for _ in range(self.k - 1):
            dists = np.array([min(np.linalg.norm(X[i] - X[c]) for c in idx) for i in range(n)])
            probs = dists / dists.sum()
            idx.append(np.random.choice(n, p=probs))
        self.centers = X[idx].copy()

        for _ in range(self.max_iter):
            # Assign
            dists  = np.linalg.norm(X[:, None] - self.centers[None, :], axis=2)
            labels = np.argmin(dists, axis=1)
            # Update
            new_centers = np.array([X[labels == k].mean(axis=0) if (labels == k).any()
                                    else self.centers[k] for k in range(self.k)])
            if np.allclose(new_centers, self.centers, atol=1e-4):
                break
            self.centers = new_centers

        self.labels_ = labels
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        dists = np.linalg.norm(X[:, None] - self.centers[None, :], axis=2)
        return np.argmin(dists, axis=1)


# ------------------------------------------------------------------ #
#  Synthetic Crime Data Generation                                     #
# ------------------------------------------------------------------ #

def generate_crime_labels(graph: CityGraph, node_ids: List[int],
                          features: np.ndarray) -> np.ndarray:
    """
    Generate synthetic crime risk labels based on city logic:
      High risk: high population + close to industrial
      Medium risk: moderate population OR moderate industrial proximity
      Low risk: low population + far from industrial

    Returns array of labels (0=Low, 1=Medium, 2=High).
    """
    labels = []
    for i, nid in enumerate(node_ids):
        pop_norm, ind_dist_norm, type_enc, risk_idx = features[i]
        node = graph.nodes[nid]

        # Industrial zones themselves are high risk
        if node.location_type == INDUSTRIAL:
            labels.append(2)
            continue
        # Hospitals and schools are lower risk (protected)
        if node.location_type in (HOSPITAL, SCHOOL):
            labels.append(0)
            continue

        # Score: high population + close to industrial = higher risk
        score = pop_norm * 0.5 + (1 - ind_dist_norm) * 0.3 + risk_idx * 0.2

        if score > 0.60:
            labels.append(2)   # High
        elif score > 0.35:
            labels.append(1)   # Medium
        else:
            labels.append(0)   # Low

    return np.array(labels)


# ------------------------------------------------------------------ #
#  Step 2: Decision Tree Classifier (from scratch)                    #
# ------------------------------------------------------------------ #

class DecisionTree:
    """Simple CART Decision Tree for multi-class classification."""

    def __init__(self, max_depth: int = 6):
        self.max_depth = max_depth
        self.tree      = None

    def _gini(self, y: np.ndarray) -> float:
        n = len(y)
        if n == 0: return 0
        return 1.0 - sum((np.sum(y == c) / n) ** 2 for c in np.unique(y))

    def _best_split(self, X: np.ndarray, y: np.ndarray):
        best_gain, best_feat, best_thresh = -1, None, None
        base_gini = self._gini(y)
        for feat in range(X.shape[1]):
            thresholds = np.unique(X[:, feat])
            for t in thresholds:
                left  = y[X[:, feat] <= t]
                right = y[X[:, feat] > t]
                if len(left) == 0 or len(right) == 0:
                    continue
                gain = base_gini - (len(left)/len(y))*self._gini(left) - (len(right)/len(y))*self._gini(right)
                if gain > best_gain:
                    best_gain, best_feat, best_thresh = gain, feat, t
        return best_feat, best_thresh

    def _build(self, X, y, depth):
        if depth == 0 or len(np.unique(y)) == 1 or len(y) < 4:
            vals, counts = np.unique(y, return_counts=True)
            return {'leaf': True, 'label': vals[np.argmax(counts)]}
        feat, thresh = self._best_split(X, y)
        if feat is None:
            vals, counts = np.unique(y, return_counts=True)
            return {'leaf': True, 'label': vals[np.argmax(counts)]}
        mask_l = X[:, feat] <= thresh
        return {
            'leaf':   False,
            'feat':   feat,
            'thresh': thresh,
            'left':   self._build(X[mask_l],  y[mask_l],  depth-1),
            'right':  self._build(X[~mask_l], y[~mask_l], depth-1),
        }

    def fit(self, X: np.ndarray, y: np.ndarray):
        self.tree = self._build(X, y, self.max_depth)
        return self

    def _predict_one(self, node, x):
        if node['leaf']:
            return node['label']
        if x[node['feat']] <= node['thresh']:
            return self._predict_one(node['left'],  x)
        return self._predict_one(node['right'], x)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.array([self._predict_one(self.tree, x) for x in X])


# ------------------------------------------------------------------ #
#  Accuracy helper                                                     #
# ------------------------------------------------------------------ #

def accuracy(y_true, y_pred):
    return np.mean(y_true == y_pred)


# ------------------------------------------------------------------ #
#  Public entry point                                                  #
# ------------------------------------------------------------------ #

def run_crime_prediction(graph: CityGraph) -> dict:
    """
    Run full crime risk pipeline and feed results back into shared graph.
    Returns stats dict.
    """
    graph.log("CrimePrediction: Extracting features...")
    features, node_ids = extract_features(graph)

    # Step 1: K-Means clustering
    graph.log("CrimePrediction: Running K-Means clustering (k=3)...")
    km = KMeans(k=3)
    km.fit(features)
    cluster_labels = km.labels_
    graph.log(f"CrimePrediction: Cluster distribution: {np.bincount(cluster_labels).tolist()}")

    # Step 2: Generate synthetic crime labels
    graph.log("CrimePrediction: Generating synthetic crime dataset...")
    y = generate_crime_labels(graph, node_ids, features)

    # Add cluster assignment as an extra feature
    X_aug = np.column_stack([features, cluster_labels.reshape(-1, 1)])

    # Train/test split (80/20)
    n     = len(node_ids)
    idx   = list(range(n))
    random.shuffle(idx)
    split = int(0.8 * n)
    tr, te = idx[:split], idx[split:]

    X_train, y_train = X_aug[tr], y[tr]
    X_test,  y_test  = X_aug[te], y[te]

    # Train Decision Tree
    graph.log("CrimePrediction: Training Decision Tree classifier...")
    dt = DecisionTree(max_depth=6)
    dt.fit(X_train, y_train)

    train_acc = accuracy(y_train, dt.predict(X_train))
    test_acc  = accuracy(y_test,  dt.predict(X_test))
    graph.log(f"CrimePrediction: Train acc={train_acc:.2%}, Test acc={test_acc:.2%}")

    # Predict ALL nodes and feed into shared graph
    label_map = {0: RISK_LOW, 1: RISK_MEDIUM, 2: RISK_HIGH}
    predictions  = dt.predict(X_aug)
    risk_counts  = {RISK_LOW: 0, RISK_MEDIUM: 0, RISK_HIGH: 0}

    for i, nid in enumerate(node_ids):
        risk_level = label_map[predictions[i]]
        graph.set_risk_level(nid, risk_level)
        graph.nodes[nid].risk_index = predictions[i] / 2.0   # normalise to [0,1]
        risk_counts[risk_level] += 1

    graph.log(f"CrimePrediction: Risk distribution — {risk_counts}")
    graph.log("CrimePrediction: Risk levels fed back into city graph. ✓")

    return {
        'train_accuracy': train_acc,
        'test_accuracy':  test_acc,
        'risk_counts':    risk_counts,
        'predictions':    {node_ids[i]: label_map[predictions[i]] for i in range(n)},
    }


if __name__ == "__main__":
    from city_graph import CityGraph
    from challenge1_layout import run_layout_planning
    from challenge2_roads import run_road_optimization

    g = CityGraph(8, 8)
    run_layout_planning(g)
    run_road_optimization(g)
    result = run_crime_prediction(g)
    print(f"\nTrain acc: {result['train_accuracy']:.2%}")
    print(f"Test  acc: {result['test_accuracy']:.2%}")
    print(f"Risk counts: {result['risk_counts']}")
