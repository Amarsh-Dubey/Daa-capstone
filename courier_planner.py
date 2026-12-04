"""
Mini-Courier Planner: Intelligent Courier Routing & Packing System
Course: Design & Analysis of Algorithms (ETCCDA302)
Institution: K.R. Mangalam University, Gurugram
Student: Ishan Savarna (Roll No: 2501410052)
Faculty: Dr. Shweta Agarwal

Integrates:
  1. Merge Sort (O(n log n)) - Parcel Prioritization by Deadline & Priority
  2. 0/1 Knapsack Dynamic Programming (O(n * W)) - Optimal Box Filling
  3. Dijkstra's Shortest Path Algorithm (O((V + E) log V)) - Point-to-Point Distances
  4. Nearest-Neighbor TSP Approximation (O(k^2)) - Delivery Route Optimization
"""

import heapq
import json
import os
import random
import time
from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple, Optional


@dataclass
class Parcel:
    parcel_id: str
    destination: str
    weight: int          # kg (integer for 0/1 Knapsack DP state table)
    priority_value: int  # Utility / priority score
    deadline_hr: int     # Delivery deadline in hours from dispatch


# ==============================================================================
# PHASE 2A: PACKAGE PRIORITIZATION (MERGE SORT)
# ==============================================================================
def merge_sort_parcels(parcels: List[Parcel]) -> List[Parcel]:
    """
    Sorts parcels deterministically using Merge Sort:
      1. Earlier deadline first (ascending deadline_hr)
      2. Higher priority_value first (descending priority_value)
      3. Lighter weight first (ascending weight)
    Time Complexity: O(n log n) | Space Complexity: O(n)
    """
    if len(parcels) <= 1:
        return parcels[:]

    mid = len(parcels) // 2
    left = merge_sort_parcels(parcels[:mid])
    right = merge_sort_parcels(parcels[mid:])
    return _merge(left, right)


def _merge(left: List[Parcel], right: List[Parcel]) -> List[Parcel]:
    merged: List[Parcel] = []
    i = j = 0
    while i < len(left) and j < len(right):
        # Compare key: (deadline_hr, -priority_value, weight)
        key_l = (left[i].deadline_hr, -left[i].priority_value, left[i].weight)
        key_r = (right[j].deadline_hr, -right[j].priority_value, right[j].weight)
        if key_l <= key_r:
            merged.append(left[i])
            i += 1
        else:
            merged.append(right[j])
            j += 1
    merged.extend(left[i:])
    merged.extend(right[j:])
    return merged


# ==============================================================================
# PHASE 2B: OPTIMAL BOX FILLING (0/1 KNAPSACK DYNAMIC PROGRAMMING)
# ==============================================================================
def knapsack_dp_pack(
    parcels: List[Parcel], max_capacity: int
) -> Tuple[int, List[Parcel], List[List[int]]]:
    """
    Solves the 0/1 Knapsack problem using bottom-up Dynamic Programming
    to maximize total priority value without exceeding vehicle weight capacity.
    Time Complexity: O(n * W) | Space Complexity: O(n * W)
    """
    n = len(parcels)
    dp = [[0] * (max_capacity + 1) for _ in range(n + 1)]

    for i in range(1, n + 1):
        w_i = parcels[i - 1].weight
        v_i = parcels[i - 1].priority_value
        for w in range(max_capacity + 1):
            if w_i <= w:
                dp[i][w] = max(dp[i - 1][w], dp[i - 1][w - w_i] + v_i)
            else:
                dp[i][w] = dp[i - 1][w]

    # Backtrack through DP table to reconstruct selected parcels
    selected: List[Parcel] = []
    rem_w = max_capacity
    for i in range(n, 0, -1):
        if dp[i][rem_w] != dp[i - 1][rem_w]:
            chosen = parcels[i - 1]
            selected.append(chosen)
            rem_w -= chosen.weight

    selected.reverse()
    return dp[n][max_capacity], selected, dp


# ==============================================================================
# PHASE 3A: SHORTEST PATH COMPUTATION (DIJKSTRA'S ALGORITHM)
# ==============================================================================
def dijkstra_shortest_paths(
    graph: Dict[str, List[Tuple[str, float]]], source: str
) -> Tuple[Dict[str, float], Dict[str, Optional[str]]]:
    """
    Computes single-source shortest paths using Dijkstra's Algorithm with a
    binary min-heap priority queue.
    Time Complexity: O((V + E) log V) | Space Complexity: O(V + E)
    """
    distances: Dict[str, float] = {node: float("inf") for node in graph}
    previous: Dict[str, Optional[str]] = {node: None for node in graph}
    distances[source] = 0.0

    pq: List[Tuple[float, str]] = [(0.0, source)]
    visited = set()

    while pq:
        curr_dist, u = heapq.heappop(pq)
        if u in visited:
            continue
        visited.add(u)

        for v, weight in graph.get(u, []):
            if v in visited:
                continue
            new_dist = curr_dist + weight
            if new_dist < distances[v]:
                distances[v] = new_dist
                previous[v] = u
                heapq.heappush(pq, (new_dist, v))

    return distances, previous


def reconstruct_path(
    previous: Dict[str, Optional[str]], start: str, end: str
) -> List[str]:
    path = []
    curr: Optional[str] = end
    while curr is not None:
        path.append(curr)
        if curr == start:
            break
        curr = previous[curr]
    path.reverse()
    return path if path and path[0] == start else []


# ==============================================================================
# PHASE 3B: OVERALL DELIVERY ROUTE (NEAREST-NEIGHBOR TSP APPROXIMATION)
# ==============================================================================
def nearest_neighbor_tsp(
    graph: Dict[str, List[Tuple[str, float]]],
    depot: str,
    stops: List[str],
) -> Tuple[List[str], float, List[Dict[str, object]]]:
    """
    Constructs an approximate Traveling Salesperson tour starting and ending
    at the depot across all required delivery stops using All-Pairs Dijkstra
    distances and Nearest-Neighbor greedy selection.
    Time Complexity: O(k * (V + E) log V + k^2) where k = len(stops) + 1
    """
    unique_stops = list(dict.fromkeys(stops))
    required_nodes = [depot] + [s for s in unique_stops if s != depot]

    # Precompute shortest path trees from every required node
    all_dists: Dict[str, Dict[str, float]] = {}
    all_prevs: Dict[str, Dict[str, Optional[str]]] = {}
    for node in required_nodes:
        d, p = dijkstra_shortest_paths(graph, node)
        all_dists[node] = d
        all_prevs[node] = p

    unvisited = set(s for s in unique_stops if s != depot)
    current = depot
    tour_stops = [depot]
    leg_details: List[Dict[str, object]] = []
    total_distance = 0.0

    while unvisited:
        next_stop = min(
            unvisited,
            key=lambda candidate: (all_dists[current][candidate], candidate),
        )
        leg_dist = all_dists[current][next_stop]
        if leg_dist == float("inf"):
            raise ValueError(f"Destination {next_stop} is unreachable from {current}.")
        leg_path = reconstruct_path(all_prevs[current], current, next_stop)
        leg_details.append(
            {
                "from": current,
                "to": next_stop,
                "distance_km": round(leg_dist, 2),
                "road_path": leg_path,
            }
        )
        total_distance += leg_dist
        current = next_stop
        tour_stops.append(current)
        unvisited.remove(current)

    # Return leg to depot
    if current != depot:
        return_dist = all_dists[current][depot]
        return_path = reconstruct_path(all_prevs[current], current, depot)
        leg_details.append(
            {
                "from": current,
                "to": depot,
                "distance_km": round(return_dist, 2),
                "road_path": return_path,
            }
        )
        total_distance += return_dist
        tour_stops.append(depot)

    return tour_stops, round(total_distance, 2), leg_details


# ==============================================================================
# INTEGRATED COURIER PLANNER PIPELINE
# ==============================================================================
def run_courier_planner(
    depot: str,
    capacity_kg: int,
    parcels: List[Parcel],
    graph: Dict[str, List[Tuple[str, float]]],
) -> Dict[str, object]:
    timings_ms: Dict[str, float] = {}

    # Step 1: Merge Sort
    t0 = time.perf_counter()
    sorted_parcels = merge_sort_parcels(parcels)
    timings_ms["merge_sort_ms"] = (time.perf_counter() - t0) * 1000.0

    # Step 2: 0/1 Knapsack DP
    t0 = time.perf_counter()
    max_value, packed_parcels, dp_table = knapsack_dp_pack(
        sorted_parcels, capacity_kg
    )
    timings_ms["knapsack_dp_ms"] = (time.perf_counter() - t0) * 1000.0

    # Step 3: Dijkstra + Nearest-Neighbor TSP
    delivery_stops = [p.destination for p in packed_parcels]
    t0 = time.perf_counter()
    tour_stops, total_distance, leg_details = nearest_neighbor_tsp(
        graph, depot, delivery_stops
    )
    timings_ms["routing_dijkstra_tsp_ms"] = (time.perf_counter() - t0) * 1000.0
    timings_ms["total_pipeline_ms"] = sum(timings_ms.values())

    return {
        "depot": depot,
        "vehicle_capacity_kg": capacity_kg,
        "total_available_parcels": len(parcels),
        "sorted_parcels": [asdict(p) for p in sorted_parcels],
        "packed_parcels": [asdict(p) for p in packed_parcels],
        "packed_weight_kg": sum(p.weight for p in packed_parcels),
        "total_priority_value": max_value,
        "dp_table": dp_table,
        "delivery_tour": tour_stops,
        "total_route_distance_km": total_distance,
        "route_legs": leg_details,
        "timings_ms": {k: round(v, 4) for k, v in timings_ms.items()},
    }


def generate_synthetic_dataset(
    num_parcels: int, num_nodes: int, seed: int = 42
) -> Tuple[str, int, List[Parcel], Dict[str, List[Tuple[str, float]]]]:
    rng = random.Random(seed)
    nodes = ["Depot"] + [f"Hub_{i}" for i in range(1, num_nodes)]
    graph: Dict[str, List[Tuple[str, float]]] = {n: [] for n in nodes}

    # Ensure connected backbone tree first
    for i in range(1, num_nodes):
        parent = rng.randint(0, i - 1)
        dist = round(rng.uniform(2.0, 15.0), 1)
        u, v = nodes[parent], nodes[i]
        graph[u].append((v, dist))
        graph[v].append((u, dist))

    # Add extra cross-edges for realistic road network density
    extra_edges = num_nodes * 2
    existing = set()
    for u in graph:
        for v, _ in graph[u]:
            existing.add(tuple(sorted((u, v))))

    for _ in range(extra_edges):
        u, v = rng.sample(nodes, 2)
        pair = tuple(sorted((u, v)))
        if pair not in existing:
            dist = round(rng.uniform(3.0, 20.0), 1)
            graph[u].append((v, dist))
            graph[v].append((u, dist))
            existing.add(pair)

    parcels = []
    for idx in range(1, num_parcels + 1):
        parcels.append(
            Parcel(
                parcel_id=f"PKG-{idx:04d}",
                destination=rng.choice(nodes[1:]),
                weight=rng.randint(2, 18),
                priority_value=rng.randint(15, 100),
                deadline_hr=rng.choice([2, 4, 6, 8, 12, 24]),
            )
        )

    capacity_kg = max(25, int(num_parcels * 3.5))
    return "Depot", capacity_kg, parcels, graph


if __name__ == "__main__":
    # Sample Gurugram / Sohna Logistics Hub Dataset
    sample_graph = {
        "Depot": [("Sohna_Chowk", 4.5), ("Badshahpur", 9.0), ("Sector_48", 12.0)],
        "Sohna_Chowk": [("Depot", 4.5), ("Badshahpur", 5.5), ("Vatika_City", 7.0)],
        "Badshahpur": [("Depot", 9.0), ("Sohna_Chowk", 5.5), ("Sector_48", 4.0), ("Golf_Course_Ext", 6.5)],
        "Sector_48": [("Depot", 12.0), ("Badshahpur", 4.0), ("Cyber_Hub", 11.5), ("IFFCO_Chowk", 9.5)],
        "Vatika_City": [("Sohna_Chowk", 7.0), ("Golf_Course_Ext", 5.0)],
        "Golf_Course_Ext": [("Badshahpur", 6.5), ("Vatika_City", 5.0), ("Cyber_Hub", 8.0)],
        "IFFCO_Chowk": [("Sector_48", 9.5), ("Cyber_Hub", 3.5)],
        "Cyber_Hub": [("Sector_48", 11.5), ("Golf_Course_Ext", 8.0), ("IFFCO_Chowk", 3.5)],
    }

    sample_parcels = [
        Parcel("PKG-101", "Cyber_Hub", weight=6, priority_value=85, deadline_hr=2),
        Parcel("PKG-102", "Sohna_Chowk", weight=4, priority_value=50, deadline_hr=4),
        Parcel("PKG-103", "Golf_Course_Ext", weight=8, priority_value=95, deadline_hr=2),
        Parcel("PKG-104", "IFFCO_Chowk", weight=5, priority_value=70, deadline_hr=4),
        Parcel("PKG-105", "Vatika_City", weight=7, priority_value=60, deadline_hr=6),
        Parcel("PKG-106", "Badshahpur", weight=3, priority_value=45, deadline_hr=4),
        Parcel("PKG-107", "Sector_48", weight=9, priority_value=90, deadline_hr=2),
        Parcel("PKG-108", "Cyber_Hub", weight=4, priority_value=65, deadline_hr=6),
    ]

    result = run_courier_planner("Depot", 22, sample_parcels, sample_graph)
    print("=== MINI-COURIER PLANNER EXECUTION TRACE ===")
    print(f"Depot: {result['depot']} | Vehicle Capacity: {result['vehicle_capacity_kg']} kg")
    print(f"Packed Weight: {result['packed_weight_kg']} kg | Total Priority Score: {result['total_priority_value']}")
    print("Selected Parcels:")
    for p in result["packed_parcels"]:
        print(f"  - {p['parcel_id']} -> {p['destination']} (Wt: {p['weight']}kg, Val: {p['priority_value']}, Deadline: {p['deadline_hr']}h)")
    print(f"Optimal Delivery Tour: {' -> '.join(result['delivery_tour'])}")
    print(f"Total Route Distance: {result['total_route_distance_km']} km")
    print("Route Legs:")
    for leg in result["route_legs"]:
        print(f"  {leg['from']} -> {leg['to']} ({leg['distance_km']} km): {' -> '.join(leg['road_path'])}")
    print("Execution Timings (ms):", result["timings_ms"])
