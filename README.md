# Advanced Vehicle Routing with Time Windows — Streamlit Laboratory

Problem: A logistics company must deliver goods to hundreds of customers using a limited fleet. Each customer has a delivery time window, vehicles have capacity constraints, and demand is uncertain. This is substantially more challenging than the Travelling Salesperson Problem.

This is an interactive algorithm-engineering application for solving the above  **Capacitated Vehicle Routing Problem with Time Windows (CVRPTW)**, extended with stochastic-demand stress testing and comparative computational experiments.

## Application Preview

<p align="center">
  <img src="https://github.com/JaydipSen/Advanced_Vehicle_Routing_Optimization_Lab/raw/main/images/1_image.jpg"
       alt="Advanced Vehicle Routing Optimization Lab"
       width="900">
</p>

## Run locally

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

PuLP uses the CBC solver when available. If the CBC executable is unavailable in an environment, the exact MILP option may not run; the heuristic methods remain available.

## Problem

A depot serves geographically distributed customers. Every customer has:
- A demand quantity.
- A service duration.
- An earliest and latest service-start time.

Vehicles have a fixed capacity and must return to the depot within the planning horizon. The objective is to minimize total travel distance while satisfying capacity and time-window constraints.

The app generates reproducible synthetic instances with clustered or uniformly distributed customer locations.

## Implemented algorithms

| Method | Role | Implementation summary |
|---|---|---|
| Clarke–Wright Savings | Constructive heuristic | Computes pairwise savings and merges feasible route ends |
| Large Neighbourhood Search | Metaheuristic | Removes a subset of customers and repairs the partial solution |
| Adaptive Large Neighbourhood Search | Metaheuristic | Selects removal operators using adaptive reward scores |
| Tabu Search | Local search | Explores feasible relocate moves and uses tabu tenure |
| Genetic Algorithm | Population-based search | Evolves customer permutations and decodes them into routes |
| Exact MILP | Mathematical programming | Vehicle-indexed PuLP/CBC formulation, limited to small instances |

The heuristic implementations are transparent educational implementations rather than a claim to reproduce every detail of published state-of-the-art algorithms. In particular, the ALNS implementation uses adaptive removal-operator selection and greedy repair; the GA uses permutation encoding and a greedy route decoder.

## Application modules

### 1. Problem & data
- Configure customer count, fleet size, vehicle capacity and planning horizon.
- Select clustered or uniform customer geography.
- Set a random seed for reproducibility.
- Inspect generated coordinates, demands, service durations and time windows.
- Download the instance as CSV.

### 2. Solve & compare
- Select one or more algorithms.
- Run algorithms against the same instance.
- Compare total distance, fleet size, runtime, customers served and nominal violations.
- Inspect a selected solution through:
  - Route network plot.
  - Vehicle schedule / Gantt chart.
  - Vehicle capacity utilization.
  - Best-so-far convergence plot for iterative methods.
  - Detailed route schedule.
- Download comparison results.

### 3. Uncertainty analysis
- Perturb nominal customer demands using independent random multipliers.
- Run Monte Carlo stress tests on a fixed routing plan.
- Examine feasibility rate, overload distribution, time-window violations and scenario-level risk.
- Export scenario results.

**Interpretation:** this module tests the robustness of a fixed plan. It does not re-optimize routes in every scenario and does not constitute a two-stage stochastic optimization model.

### 4. Benchmarking
- Run selected heuristics on increasing customer counts.
- Compare runtime scaling, solution distance and quality/runtime trade-offs.
- Export benchmark results.

### 5. Methodology
- Describes the CVRPTW formulation, algorithms and modelling caveats.

## Visualizations

The application includes:
1. Customer/depot spatial distribution.
2. Route maps with vehicle-specific paths.
3. Time-window and vehicle schedule Gantt charts.
4. Vehicle capacity utilization.
5. Algorithm distance comparison.
6. Algorithm runtime comparison.
7. Search convergence.
8. Monte Carlo overload histogram.
9. Monte Carlo lateness histogram.
10. Joint operational-risk scatter plot.
11. Scenario-by-scenario overload.
12. Runtime scaling by instance size.
13. Solution-quality scaling by instance size.
14. Runtime-versus-quality trade-off.

## Modelling assumptions and limitations

- Coordinates are synthetic two-dimensional points.
- Distance is Euclidean; travel time is distance divided by a normalized speed.
- There are no road networks, traffic-dependent travel times, driver breaks, multiple depots, pickup-and-delivery pairs or heterogeneous vehicles.
- Time windows are hard service-start windows in route validation.
- The heuristic algorithms are designed for demonstration and experimentation. They do not guarantee global optimality.
- The exact MILP is restricted to at most 18 customers in this demonstration. NP-hardness makes exact solution times grow rapidly.
- The MILP is a compact educational vehicle-indexed formulation. For production use, independently validate the formulation, solver status, incumbent and all route constraints.
- Stochastic demand scenarios use independent customer-level perturbations. Correlated demand shocks and distributionally robust uncertainty sets are not included.
- Runtime comparisons depend on hardware, solver availability, software versions and parameter settings.

## Suggested extensions

- Road-network travel times using OpenStreetMap/OSRM.
- Heterogeneous fleet, multiple depots and driver shifts.
- Pickup-and-delivery and backhauls.
- Time-dependent congestion.
- Correlated demand and disruption scenarios.
- Scenario-based re-optimization and recourse.
- ALNS with adaptive destroy and repair operators, segment-based scoring and simulated-annealing acceptance.
- 2-opt*, swap, cross-exchange and ejection-chain neighbourhoods.
- Column generation / branch-and-price for larger instances.
- Benchmarking against Solomon VRPTW instances.
- Statistical comparisons over multiple random seeds.

## Repository layout

```text
Advanced_Vehicle_Routing_Lab/
├── app.py
├── requirements.txt
├── README.md
└── Advanced_VRPTW_App_Guide.docx
```

## Suggested GitHub description

Interactive Streamlit laboratory for capacitated vehicle routing with time windows, featuring Clarke–Wright, LNS/ALNS, Tabu Search, Genetic Algorithms, small-instance MILP, Monte Carlo demand stress testing and algorithm benchmarking.

## Educational / research use

This software is intended for teaching, algorithm experimentation and reproducible prototyping. It is not a certified fleet-dispatch or operational routing system. Validate feasibility and independently verify results before operational deployment.
