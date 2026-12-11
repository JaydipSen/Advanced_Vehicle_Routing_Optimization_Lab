"""
Advanced Vehicle Routing with Time Windows and Stochastic Demand
A self-contained Streamlit laboratory implementing constructive, local-search,
metaheuristic and small-instance exact approaches.

Run:
    pip install -r requirements.txt
    streamlit run app.py
"""
from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

try:
    import pulp
except Exception:
    pulp = None

st.set_page_config(page_title="Advanced VRPTW Laboratory", page_icon="🚚",
                   layout="wide", initial_sidebar_state="expanded")

# ----------------------------- Data model ---------------------------------
@dataclass
class Instance:
    xy: np.ndarray                 # rows: depot, then customers
    demand: np.ndarray             # depot demand is zero
    ready: np.ndarray              # earliest service time
    due: np.ndarray                # latest service start
    service: np.ndarray
    capacity: float
    speed: float
    vehicle_limit: int
    depot_due: float
    seed: int

    @property
    def n(self): return len(self.demand) - 1

    @property
    def dist(self):
        delta = self.xy[:, None, :] - self.xy[None, :, :]
        return np.sqrt((delta ** 2).sum(axis=2))

    @property
    def travel(self): return self.dist / max(self.speed, 1e-9)


def make_instance(n=35, seed=7, capacity=100, vehicles=8, horizon=480,
                  window_width=100, demand_cv=0.25, clustered=True):
    rng = np.random.default_rng(seed)
    depot = np.array([[50.0, 50.0]])
    if clustered:
        centers = np.array([[22, 25], [75, 25], [25, 76], [76, 76], [50, 50]])
        labels = rng.integers(0, len(centers), n)
        customers = centers[labels] + rng.normal(0, 8, (n, 2))
    else:
        customers = rng.uniform(5, 95, (n, 2))
    customers = np.clip(customers, 2, 98)
    xy = np.vstack([depot, customers])
    base_dem = rng.integers(4, 16, n).astype(float)
    demand = np.r_[0.0, base_dem]
    service = np.r_[0.0, rng.integers(5, 16, n).astype(float)]
    # Generate broad, feasible windows around a random preferred service time.
    ready = np.r_[0.0, rng.uniform(0, max(1, horizon-window_width), n)]
    due = np.r_[horizon, np.minimum(horizon, ready[1:] + window_width)]
    return Instance(xy, demand, ready, due, service, float(capacity),
                    1.0, int(vehicles), float(horizon), int(seed))


def validate_route(route, inst):
    """Return (feasible, distance, schedule, load, lateness)."""
    if not route: return True, 0.0, [], 0.0, 0.0
    t, load, dist, prev, lateness = 0.0, 0.0, 0.0, 0, 0.0
    schedule = []
    for node in route:
        t += inst.travel[prev, node]
        t = max(t, inst.ready[node])
        late = max(0.0, t - inst.due[node])
        lateness += late
        schedule.append((node, t, t + inst.service[node]))
        load += inst.demand[node]
        dist += inst.dist[prev, node]
        t += inst.service[node]
        prev = node
    dist += inst.dist[prev, 0]
    t += inst.travel[prev, 0]
    return load <= inst.capacity + 1e-7 and lateness < 1e-7 and t <= inst.depot_due + 1e-7, dist, schedule, load, lateness


def solution_metrics(routes, inst):
    total_dist = total_late = overload = 0.0
    used = 0
    for r in routes:
        if not r: continue
        used += 1
        _, d, _, load, late = validate_route(r, inst)
        total_dist += d
        total_late += late
        overload += max(0.0, load-inst.capacity)
    return {"distance": total_dist, "vehicles": used, "lateness": total_late,
            "overload": overload, "customers": sum(map(len, routes))}


def route_cost(route, inst, penalty=10000):
    ok, d, _, load, late = validate_route(route, inst)
    return d + penalty * (late + max(0, load-inst.capacity))


def solution_cost(routes, inst, vehicle_penalty=0.0):
    m = solution_metrics(routes, inst)
    return m["distance"] + vehicle_penalty*m["vehicles"] + 10000*(m["lateness"]+m["overload"])


def initial_singleton(inst):
    return [[i] for i in range(1, inst.n+1)]


def best_insertion(customer, routes, inst):
    best = None
    for ri, route in enumerate(routes):
        for pos in range(len(route)+1):
            candidate = route[:pos] + [customer] + route[pos:]
            ok, d, _, _, _ = validate_route(candidate, inst)
            if ok:
                old = validate_route(route, inst)[1]
                delta = d-old
                if best is None or delta < best[0]:
                    best = (delta, ri, pos)
    return best


def greedy_feasible_solution(inst, order=None):
    routes = []
    customers = list(order if order is not None else range(1, inst.n+1))
    for c in customers:
        ins = best_insertion(c, routes, inst)
        if ins:
            _, ri, pos = ins
            routes[ri].insert(pos, c)
        else:
            if validate_route([c], inst)[0]:
                routes.append([c])
            else:
                routes.append([c])  # retained with violation penalty if intrinsically infeasible
    return routes


def clarke_wright(inst):
    routes = [[i] for i in range(1, inst.n+1)]
    savings = []
    for i in range(1, inst.n+1):
        for j in range(i+1, inst.n+1):
            s = inst.dist[0,i] + inst.dist[0,j] - inst.dist[i,j]
            savings.append((s, i, j))
    savings.sort(reverse=True)
    for _, i, j in savings:
        ri = next((r for r in routes if i in r), None)
        rj = next((r for r in routes if j in r), None)
        if ri is None or rj is None or ri is rj: continue
        if ri[-1] == i and rj[0] == j:
            merged = ri + rj
        elif ri[0] == i and rj[-1] == j:
            merged = rj + ri
        elif ri[-1] == i and rj[-1] == j:
            merged = ri + list(reversed(rj))
        elif ri[0] == i and rj[0] == j:
            merged = list(reversed(ri)) + rj
        else:
            continue
        if validate_route(merged, inst)[0]:
            routes.remove(ri); routes.remove(rj); routes.append(merged)
    return routes


def relocate_improve(routes, inst, iterations=250, first_improvement=False):
    routes = [r[:] for r in routes]
    best_cost = solution_cost(routes, inst)
    for _ in range(iterations):
        improved = False
        for a in range(len(routes)):
            for p in range(len(routes[a])):
                node = routes[a][p]
                src = routes[a][:p] + routes[a][p+1:]
                for b in range(len(routes)):
                    target = src if a == b else routes[b]
                    for q in range(len(target)+1):
                        if a == b and q == p: continue
                        cand = [r[:] for r in routes]
                        cand[a] = src[:]
                        if a == b:
                            cand[a].insert(q, node)
                        else:
                            cand[b].insert(q, node)
                        if not validate_route(cand[a], inst)[0] or not validate_route(cand[b], inst)[0]:
                            continue
                        c = solution_cost(cand, inst)
                        if c < best_cost - 1e-7:
                            routes, best_cost, improved = cand, c, True
                            break
                    if improved: break
                if improved: break
            if improved: break
        if not improved: break
    return [r for r in routes if r]


def two_opt_route(route, inst):
    best = route[:]
    bestc = route_cost(best, inst)
    changed = True
    while changed:
        changed = False
        for i in range(len(best)-1):
            for j in range(i+1, len(best)):
                cand = best[:i] + list(reversed(best[i:j+1])) + best[j+1:]
                if validate_route(cand, inst)[0] and route_cost(cand, inst) < bestc-1e-8:
                    best, bestc, changed = cand, route_cost(cand, inst), True
                    break
            if changed: break
    return best


def lns(inst, iterations=300, seed=1, adaptive=True):
    rng = random.Random(seed)
    routes = clarke_wright(inst)
    routes = relocate_improve(routes, inst, 80)
    best = [r[:] for r in routes]
    current = [r[:] for r in routes]
    best_cost = solution_cost(best, inst)
    current_cost = best_cost
    history = []
    operators = ["random", "related", "worst"]
    weights = {o: 1.0 for o in operators}
    scores = {o: 0.0 for o in operators}
    uses = {o: 0 for o in operators}
    for it in range(iterations):
        op = rng.choices(operators, weights=[weights[o] for o in operators])[0] if adaptive else operators[it % 3]
        flat = [x for r in current for x in r]
        if not flat: break
        k = max(1, min(len(flat)-1, int(0.15*len(flat)))) if len(flat)>1 else 1
        if op == "random":
            removed = rng.sample(flat, min(k, len(flat)))
        elif op == "related":
            pivot = rng.choice(flat)
            removed = sorted(flat, key=lambda x: inst.dist[pivot,x])[:min(k,len(flat))]
        else:
            ranked = sorted(flat, key=lambda x: inst.dist[0,x], reverse=True)
            removed = ranked[:min(k,len(flat))]
        partial = [[x for x in r if x not in removed] for r in current]
        partial = [r for r in partial if r]
        # Regret-ish repair: insert difficult customers first.
        for c in sorted(removed, key=lambda x: inst.due[x]-inst.ready[x]):
            ins = best_insertion(c, partial, inst)
            if ins:
                _, ri, pos = ins
                partial[ri].insert(pos, c)
            else:
                partial.append([c])
        partial = [r for r in partial if r]
        cand_cost = solution_cost(partial, inst)
        accept = cand_cost < current_cost or rng.random() < 0.03
        uses[op] += 1
        if accept:
            current, current_cost = partial, cand_cost
        reward = 0
        if cand_cost < best_cost:
            best, best_cost = [r[:] for r in partial], cand_cost
            reward = 5
        elif accept:
            reward = 1
        scores[op] += reward
        if adaptive and (it+1) % 25 == 0:
            for o in operators:
                if uses[o]:
                    weights[o] = max(0.1, 0.7*weights[o] + 0.3*(scores[o]/uses[o] + 0.1))
                    scores[o], uses[o] = 0.0, 0
        history.append(best_cost)
    return best, history


def tabu_search(inst, iterations=250, seed=2, tenure=12):
    rng = random.Random(seed)
    routes = relocate_improve(clarke_wright(inst), inst, 60)
    best = [r[:] for r in routes]
    best_cost = solution_cost(best, inst)
    current = [r[:] for r in routes]
    tabu = {}
    history = []
    for it in range(iterations):
        flat = [(ri, p, x) for ri,r in enumerate(current) for p,x in enumerate(r)]
        candidates = []
        for a,p,node in flat:
            src = current[a][:p] + current[a][p+1:]
            for b in range(len(current)):
                target = src if a == b else current[b]
                for q in range(len(target)+1):
                    cand = [r[:] for r in current]
                    cand[a] = src[:]
                    if a == b: cand[a].insert(q,node)
                    else: cand[b].insert(q,node)
                    if not validate_route(cand[a],inst)[0] or not validate_route(cand[b],inst)[0]: continue
                    cost = solution_cost(cand,inst)
                    key = (node,a,b,q)
                    if tabu.get(key,-1) > it and cost >= best_cost: continue
                    candidates.append((cost,cand,key))
        if not candidates: break
        candidates.sort(key=lambda z:z[0])
        cost,current,key = candidates[0]
        tabu[key] = it + tenure + rng.randint(0,4)
        if cost < best_cost:
            best,best_cost = [r[:] for r in current],cost
        history.append(best_cost)
    return [r for r in best if r], history


def genetic_algorithm(inst, generations=120, population_size=30, seed=3):
    rng = random.Random(seed)
    customers = list(range(1,inst.n+1))
    def decode(order):
        return greedy_feasible_solution(inst,order)
    def fitness(order):
        return solution_cost(decode(order),inst)
    pop = [rng.sample(customers,len(customers)) for _ in range(population_size)]
    best_order = min(pop,key=fitness)
    best_cost = fitness(best_order)
    history=[]
    for _ in range(generations):
        ranked=sorted(pop,key=fitness)
        new=ranked[:max(2,population_size//5)]
        while len(new)<population_size:
            p1,p2=rng.sample(ranked[:max(2,population_size//2)],2)
            a,b=sorted(rng.sample(range(len(customers)),2))
            child=[None]*len(customers)
            child[a:b]=p1[a:b]
            rest=[x for x in p2 if x not in child]
            it=iter(rest)
            child=[next(it) if x is None else x for x in child]
            if rng.random()<0.25:
                i,j=rng.sample(range(len(child)),2); child[i],child[j]=child[j],child[i]
            new.append(child)
        pop=new
        candidate=min(pop,key=fitness)
        c=fitness(candidate)
        if c<best_cost: best_order,best_cost=candidate,c
        history.append(best_cost)
    return decode(best_order),history


def exact_milp(inst, time_limit=20):
    """Vehicle-indexed CVRPTW MILP for small instances. Returns routes, status."""
    if pulp is None: return None, "PuLP not installed"
    n=inst.n
    if n>18: return None, "Exact MILP is limited to 18 customers in this demonstration."
    K=min(inst.vehicle_limit,n)
    nodes=range(n+1); customers=range(1,n+1); vehicles=range(K)
    prob=pulp.LpProblem("VRPTW",pulp.LpMinimize)
    x=pulp.LpVariable.dicts("x",(vehicles,nodes,nodes),cat="Binary")
    y=pulp.LpVariable.dicts("visit",(vehicles,customers),cat="Binary")
    t=pulp.LpVariable.dicts("start",(vehicles,nodes),lowBound=0,upBound=inst.depot_due)
    u=pulp.LpVariable.dicts("load",(vehicles,nodes),lowBound=0,upBound=inst.capacity)
    prob += pulp.lpSum(inst.dist[i,j]*x[k][i][j] for k in vehicles for i in nodes for j in nodes if i!=j)
    for i in customers:
        prob += pulp.lpSum(y[k][i] for k in vehicles)==1
    for k in vehicles:
        prob += pulp.lpSum(x[k][0][j] for j in customers)<=1
        prob += pulp.lpSum(x[k][i][0] for i in customers)<=1
        for i in customers:
            prob += pulp.lpSum(x[k][j][i] for j in nodes if j!=i)==y[k][i]
            prob += pulp.lpSum(x[k][i][j] for j in nodes if j!=i)==y[k][i]
            prob += t[k][i]>=inst.ready[i]*y[k][i]
            prob += t[k][i]<=inst.due[i]+inst.depot_due*(1-y[k][i])
            prob += u[k][i]>=inst.demand[i]*y[k][i]
            prob += u[k][i]<=inst.capacity*y[k][i]
        for i in nodes:
            for j in customers:
                if i!=j:
                    prob += t[k][j] >= t[k][i] + inst.service[i] + inst.travel[i,j] - (inst.depot_due+100)*(1-x[k][i][j])
                    if i>0:
                        prob += u[k][j] >= u[k][i]+inst.demand[j]-(inst.capacity)*(1-x[k][i][j])
        for j in customers:
            prob += t[k][j] >= inst.travel[0,j] - (inst.depot_due+100)*(1-x[k][0][j])
        for i in customers:
            prob += t[k][0] >= t[k][i]+inst.service[i]+inst.travel[i,0]-(inst.depot_due+100)*(1-x[k][i][0])
    solver=pulp.PULP_CBC_CMD(msg=False,timeLimit=time_limit)
    prob.solve(solver)
    status=pulp.LpStatus[prob.status]
    if status not in ("Optimal","Not Solved","Integer Feasible"): return None,status
    routes=[]
    for k in vehicles:
        route=[]; current=0; seen=set()
        while True:
            nxt=next((j for j in customers if j not in seen and pulp.value(x[k][current][j]) is not None and pulp.value(x[k][current][j])>0.5),None)
            if nxt is None: break
            route.append(nxt); seen.add(nxt); current=nxt
        if route: routes.append(route)
    return routes,status


# ----------------------------- UI helpers ---------------------------------
def route_frame(routes, inst):
    rows=[]
    for v,r in enumerate(routes,1):
        t=0.0; prev=0; load=0
        for seq,node in enumerate(r,1):
            t=max(t+inst.travel[prev,node],inst.ready[node])
            rows.append({"Vehicle":f"V{v}","Stop":seq,"Customer":node,
                         "Arrival":t,"Window start":inst.ready[node],"Window end":inst.due[node],
                         "Demand":inst.demand[node],"Cumulative load":load+inst.demand[node]})
            load+=inst.demand[node]; t+=inst.service[node]; prev=node
    return pd.DataFrame(rows)


def plot_routes(routes, inst, title="Vehicle routes"):
    fig=go.Figure()
    fig.add_trace(go.Scatter(x=inst.xy[1:,0],y=inst.xy[1:,1],mode="markers+text",
        text=[str(i) for i in range(1,inst.n+1)],textposition="top center",
        marker=dict(size=9,color="#2E86AB"),name="Customers"))
    fig.add_trace(go.Scatter(x=[inst.xy[0,0]],y=[inst.xy[0,1]],mode="markers+text",
        text=["DEPOT"],textposition="bottom center",marker=dict(size=17,color="black",symbol="star"),name="Depot"))
    palette=px.colors.qualitative.Plotly
    for ri,r in enumerate(routes):
        if not r: continue
        seq=[0]+r+[0]
        fig.add_trace(go.Scatter(x=inst.xy[seq,0],y=inst.xy[seq,1],mode="lines+markers",
            line=dict(width=2,color=palette[ri%len(palette)]),marker=dict(size=5),
            name=f"Vehicle {ri+1}: {len(r)} stops"))
    fig.update_layout(title=title,xaxis_title="X coordinate",yaxis_title="Y coordinate",
        yaxis=dict(scaleanchor="x",scaleratio=1),height=560,legend=dict(orientation="h"))
    return fig


def plot_gantt(routes, inst):
    df=route_frame(routes,inst)
    if df.empty: return go.Figure()
    df["Task"]=df.apply(lambda r:f"C{int(r.Customer)}",axis=1)
    fig=px.timeline(df,x_start="Arrival",x_end=df.apply(lambda r:r.Arrival+inst.service[int(r.Customer)],axis=1),
                    y="Vehicle",color="Vehicle",hover_data=["Customer","Window start","Window end","Demand"])
    for _,r in df.iterrows():
        fig.add_vrect(x0=r["Window start"],x1=r["Window end"],fillcolor="green",opacity=.07,line_width=0)
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(title="Vehicle schedules and customer time windows",xaxis_title="Time",height=420)
    return fig


def scenario_evaluation(routes, inst, scenarios=200, cv=0.25, seed=99):
    rng=np.random.default_rng(seed)
    records=[]
    base=inst.demand.copy()
    for s in range(scenarios):
        mult=np.maximum(0.05,rng.normal(1,cv,inst.n))
        d=base.copy(); d[1:]=np.maximum(1,np.round(base[1:]*mult))
        over=0; late=0; distance=0; failed=0
        for r in routes:
            if not r: continue
            load=0;t=0;prev=0
            for node in r:
                load+=d[node]
                t=max(t+inst.travel[prev,node],inst.ready[node])
                late+=max(0,t-inst.due[node])
                t+=inst.service[node]; distance+=inst.dist[prev,node];prev=node
            distance+=inst.dist[prev,0]
            over+=max(0,load-inst.capacity)
        records.append({"Scenario":s+1,"Distance":distance,"Over-capacity":over,
                        "Late minutes":late,"Feasible":int(over==0 and late==0)})
    return pd.DataFrame(records)


def show_solution(name,routes,inst,history=None):
    m=solution_metrics(routes,inst)
    st.subheader(name)
    a,b,c,d=st.columns(4)
    a.metric("Total distance",f"{m['distance']:.1f}")
    b.metric("Vehicles used",m["vehicles"])
    c.metric("Customers served",m["customers"])
    d.metric("Nominal violations",f"{m['lateness']+m['overload']:.1f}")
    st.plotly_chart(plot_routes(routes,inst,name),use_container_width=True)
    left,right=st.columns(2)
    with left: st.plotly_chart(plot_gantt(routes,inst),use_container_width=True)
    with right:
        df=route_frame(routes,inst)
        if not df.empty:
            load=df.groupby("Vehicle")["Demand"].sum().reset_index()
            load["Utilization (%)"]=100*load["Demand"]/inst.capacity
            st.plotly_chart(px.bar(load,x="Vehicle",y="Utilization (%)",title="Vehicle capacity utilization",
                                   range_y=[0, max(110,float(load["Utilization (%)"].max()+10))]),use_container_width=True)
    if history:
        st.plotly_chart(px.line(y=history,x=np.arange(1,len(history)+1),labels={"x":"Iteration","y":"Best objective"},
                                title="Best-so-far convergence"),use_container_width=True)
    with st.expander("Detailed route schedule"):
        st.dataframe(route_frame(routes,inst),use_container_width=True)


# ----------------------------- Main app -----------------------------------
st.title("🚚 Advanced Vehicle Routing with Time Windows")
st.caption("An interactive algorithm engineering laboratory for capacitated routing, time windows, metaheuristics and uncertain demand.")
with st.sidebar:
    st.header("Instance configuration")
    n=st.slider("Number of customers",8,100,35,step=1)
    capacity=st.slider("Vehicle capacity",30,250,100,step=5)
    vehicles=st.slider("Available vehicles",2,25,8)
    horizon=st.slider("Planning horizon (minutes)",180,900,480,30)
    width=st.slider("Time-window width",30,240,120,10)
    seed=st.number_input("Random seed",0,99999,7)
    clustered=st.checkbox("Clustered customer geography",True)
    st.divider()
    st.header("Algorithm controls")
    iterations=st.slider("Search iterations / generations",50,1000,250,50)
    popsize=st.slider("Genetic population size",10,80,30,5)
    scenario_count=st.slider("Demand scenarios",50,1000,200,50)
    demand_cv=st.slider("Demand coefficient of variation",0.0,0.8,0.25,0.05)
    st.caption("Coordinates and travel times are synthetic. Distances are Euclidean; speed is normalized.")

inst=make_instance(n,seed,capacity,vehicles,horizon,width,demand_cv,clustered)
tab1,tab2,tab3,tab4,tab5=st.tabs(["Problem & data","Solve & compare","Uncertainty analysis","Benchmarking","Methodology"])

with tab1:
    st.subheader("Problem instance")
    st.markdown("A depot serves geographically distributed customers. Each customer has a demand, service duration and hard service-start time window. Vehicles have finite capacity and must return within the planning horizon.")
    c1,c2=st.columns([1.4,1])
    with c1:
        st.plotly_chart(plot_routes([],inst,"Customer geography (unrouted)"),use_container_width=True)
    with c2:
        st.metric("Customers",inst.n); st.metric("Total nominal demand",f"{inst.demand.sum():.0f}")
        st.metric("Fleet capacity",f"{inst.capacity*inst.vehicle_limit:.0f}")
        st.metric("Aggregate demand / fleet capacity",f"{100*inst.demand.sum()/(inst.capacity*inst.vehicle_limit):.1f}%")
        st.info("Feasibility depends on both capacity and time windows; aggregate fleet capacity alone is not sufficient.")
    data=pd.DataFrame({"Customer":range(1,n+1),"X":inst.xy[1:,0],"Y":inst.xy[1:,1],
        "Demand":inst.demand[1:],"Ready":inst.ready[1:],"Due":inst.due[1:],"Service":inst.service[1:]})
    st.dataframe(data,use_container_width=True,height=300)
    st.download_button("Download customer data CSV",data.to_csv(index=False),"vrptw_instance.csv","text/csv")

with tab2:
    st.subheader("Algorithm execution")
    selected=st.multiselect("Select algorithms",["Clarke-Wright Savings","Large Neighbourhood Search (LNS)",
        "Adaptive Large Neighbourhood Search (ALNS)","Tabu Search","Genetic Algorithm","Exact MILP"],
        default=["Clarke-Wright Savings","Adaptive Large Neighbourhood Search (ALNS)","Tabu Search"])
    if st.button("Run selected algorithms",type="primary",use_container_width=True):
        results={}
        progress=st.progress(0)
        status=st.empty()
        for idx,name in enumerate(selected):
            status.write(f"Running {name} ...")
            start=time.perf_counter()
            if name=="Clarke-Wright Savings":
                routes=clarke_wright(inst); hist=None; detail="Constructive heuristic"
            elif name=="Large Neighbourhood Search (LNS)":
                routes,hist=lns(inst,iterations,seed,False); detail="Destroy-and-repair search"
            elif name=="Adaptive Large Neighbourhood Search (ALNS)":
                routes,hist=lns(inst,iterations,seed,True); detail="Adaptive operator selection"
            elif name=="Tabu Search":
                routes,hist=tabu_search(inst,iterations,seed); detail="Relocation neighbourhood with tabu tenure"
            elif name=="Genetic Algorithm":
                routes,hist=genetic_algorithm(inst,iterations,popsize,seed); detail="Permutation encoding with order crossover and route decoder"
            else:
                routes,detail=exact_milp(inst)
                hist=None
                if routes is None:
                    st.warning(f"Exact MILP: {detail}")
                    progress.progress((idx+1)/max(1,len(selected))); continue
            elapsed=time.perf_counter()-start
            results[name]={"routes":routes,"history":hist,"time":elapsed,"detail":detail,
                           **solution_metrics(routes,inst)}
            progress.progress((idx+1)/max(1,len(selected)))
        status.success("Execution completed.")
        if results:
            st.session_state["results"]=results
    if "results" in st.session_state and st.session_state["results"]:
        results=st.session_state["results"]
        comp=pd.DataFrame([{"Algorithm":k,"Distance":v["distance"],"Vehicles":v["vehicles"],
            "Runtime (s)":v["time"],"Customers":v["customers"],"Nominal violations":v["lateness"]+v["overload"]}
            for k,v in results.items()])
        st.subheader("Comparative results")
        st.dataframe(comp.style.format({"Distance":"{:.2f}","Runtime (s)":"{:.3f}"}),use_container_width=True)
        c1,c2=st.columns(2)
        with c1: st.plotly_chart(px.bar(comp,x="Algorithm",y="Distance",color="Algorithm",title="Total route distance"),use_container_width=True)
        with c2: st.plotly_chart(px.bar(comp,x="Algorithm",y="Runtime (s)",color="Algorithm",title="Runtime"),use_container_width=True)
        chosen=st.selectbox("Inspect solution",list(results.keys()))
        v=results[chosen]
        show_solution(chosen,v["routes"],inst,v["history"])
        st.download_button("Download comparison CSV",comp.to_csv(index=False),"algorithm_comparison.csv","text/csv")
    else:
        st.info("Choose one or more algorithms and run them to populate the comparison dashboard.")

with tab3:
    st.subheader("Stochastic demand stress testing")
    st.markdown("Nominal routes are held fixed while customer demands are perturbed independently. This isolates demand uncertainty; it does not re-optimize routes in each scenario.")
    if "results" not in st.session_state or not st.session_state["results"]:
        st.info("Run at least one algorithm in the Solve & compare tab first.")
    else:
        chosen=st.selectbox("Solution to stress-test",list(st.session_state["results"].keys()),key="scenario_solution")
        if st.button("Run Monte Carlo demand simulation",type="primary"):
            sim=scenario_evaluation(st.session_state["results"][chosen]["routes"],inst,scenario_count,demand_cv,seed+100)
            st.session_state["simulation"]=sim
        if "simulation" in st.session_state:
            sim=st.session_state["simulation"]
            a,b,c=st.columns(3)
            a.metric("Scenario feasibility",f"{100*sim.Feasible.mean():.1f}%")
            b.metric("Mean overload",f"{sim['Over-capacity'].mean():.2f}")
            c.metric("95th percentile overload",f"{sim['Over-capacity'].quantile(.95):.2f}")
            c1,c2=st.columns(2)
            with c1: st.plotly_chart(px.histogram(sim,x="Over-capacity",nbins=30,title="Distribution of capacity violations"),use_container_width=True)
            with c2: st.plotly_chart(px.histogram(sim,x="Late minutes",nbins=30,title="Distribution of time-window violations"),use_container_width=True)
            st.plotly_chart(px.scatter(sim,x="Over-capacity",y="Late minutes",color="Feasible",
                title="Joint operational risk across scenarios"),use_container_width=True)
            st.plotly_chart(px.line(sim,x="Scenario",y="Over-capacity",title="Scenario-by-scenario overload"),use_container_width=True)
            st.download_button("Download scenario results",sim.to_csv(index=False),"demand_stress_test.csv","text/csv")

with tab4:
    st.subheader("Controlled computational experiments")
    st.markdown("Run a small benchmark suite over increasing customer counts. Results are instance- and hardware-dependent.")
    sizes=st.multiselect("Customer counts", [10,15,20,25,30,40,50],default=[10,20,30])
    methods=st.multiselect("Benchmark methods",["Clarke-Wright Savings","ALNS","Tabu Search","Genetic Algorithm"],
                           default=["Clarke-Wright Savings","ALNS","Tabu Search"])
    if st.button("Run benchmark suite"):
        rows=[]; bar=st.progress(0); total=max(1,len(sizes)*len(methods)); z=0
        for sz in sizes:
            bi=make_instance(sz,seed,capacity,vehicles,horizon,width,demand_cv,clustered)
            for method in methods:
                t0=time.perf_counter()
                if method=="Clarke-Wright Savings": rr=clarke_wright(bi)
                elif method=="ALNS": rr,_=lns(bi,min(iterations,250),seed,True)
                elif method=="Tabu Search": rr,_=tabu_search(bi,min(iterations,150),seed)
                else: rr,_=genetic_algorithm(bi,min(iterations,80),popsize,seed)
                elapsed=time.perf_counter()-t0; mm=solution_metrics(rr,bi)
                rows.append({"Customers":sz,"Algorithm":method,"Distance":mm["distance"],
                    "Vehicles":mm["vehicles"],"Runtime (s)":elapsed})
                z+=1;bar.progress(z/total)
        st.session_state["benchmark"]=pd.DataFrame(rows)
    if "benchmark" in st.session_state:
        bench=st.session_state["benchmark"]
        st.dataframe(bench,use_container_width=True)
        c1,c2=st.columns(2)
        with c1: st.plotly_chart(px.line(bench,x="Customers",y="Runtime (s)",color="Algorithm",markers=True,title="Runtime scaling"),use_container_width=True)
        with c2: st.plotly_chart(px.line(bench,x="Customers",y="Distance",color="Algorithm",markers=True,title="Solution distance by instance size"),use_container_width=True)
        st.plotly_chart(px.scatter(bench,x="Runtime (s)",y="Distance",color="Algorithm",size="Customers",
            hover_data=["Customers"],title="Quality-runtime trade-off"),use_container_width=True)
        st.download_button("Download benchmark CSV",bench.to_csv(index=False),"vrptw_benchmark.csv","text/csv")

with tab5:
    st.subheader("Problem formulation and algorithm notes")
    st.markdown(r"""
**Capacitated Vehicle Routing Problem with Time Windows (CVRPTW)**

Let 0 denote the depot and \(i=1,\ldots,n\) customers. Each customer has demand \(q_i\), service duration \(s_i\), and a service-start interval \([a_i,b_i]\). Vehicle capacity is \(Q\). Travel time from \(i\) to \(j\) is \(\tau_{ij}\).

The principal objective is to minimize total distance:

\[
\min \sum_{k}\sum_i\sum_j d_{ij}x_{ijk}
\]

subject to each customer being visited exactly once, flow conservation, vehicle capacity, time-window feasibility and depot return constraints. The exact MILP module is intentionally restricted to small instances because the problem is NP-hard.

**Implemented methods**
- **Clarke-Wright:** merges route ends using distance savings, accepting only merges that preserve capacity and time-window feasibility.
- **LNS:** repeatedly removes customers and reinserts them.
- **ALNS:** selects among removal operators using adaptive reward-weighted operator scores.
- **Tabu Search:** explores feasible relocate moves and temporarily forbids recently used moves.
- **Genetic Algorithm:** evolves customer permutations; a greedy feasible decoder converts each permutation into routes.
- **Exact MILP:** a vehicle-indexed PuLP/CBC formulation for small instances.

**Important modelling caveats**
- The synthetic geography uses Euclidean distance, not road-network distance.
- Time windows are hard constraints for the heuristic insertion and route validation.
- The stochastic experiment perturbs demand while keeping the nominal routes fixed; it is a stress test, not a two-stage stochastic optimizer.
- The educational MILP is intended for small instances and may return no incumbent before its time limit.
- Runtime comparisons are meaningful only on the same machine and software environment.
""")
    st.warning("This application is an algorithmic experimentation platform. Validate formulations, feasibility and solver status before using results in operational decisions.")
