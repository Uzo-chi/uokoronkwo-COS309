import heapq
from collections import deque

# --- Graph and Heuristic Definitions ---
graph = {
    'A': {'B': 2, 'C': 5, 'D': 1},
    'B': {'A': 2, 'D': 2, 'E': 3},
    'C': {'A': 5, 'D': 2, 'F': 3},
    'D': {'A': 1, 'B': 2, 'C': 2, 'E': 1, 'F': 4},
    'E': {'B': 3, 'D': 1, 'G': 2},
    'F': {'C': 3, 'D': 1, 'G': 2},
    'G': {'E': 2, 'F': 1, 'H': 3},
    'H': {'G': 3}
}

heuristic = {
    'A': 7, 'B': 6, 'C': 6, 'D': 4,
    'E': 2, 'F': 2, 'G': 1, 'H': 0
}

start_node = 'A'
goal_node = 'H'

# --- Algorithm Implementations ---

def dfs(graph, start, goal):
    """Depth-First Search (No edge costs)"""
    stack = [(start, [start])]
    explored = set()
    nodes_expanded = 0

    while stack:
        current, path = stack.pop()

        if current not in explored:
            nodes_expanded += 1
            explored.add(current)

            if current == goal:
                return path, len(path) - 1, nodes_expanded

            for neighbor in sorted(graph[current].keys(), reverse=True):
                if neighbor not in explored:
                    stack.append((neighbor, path + [neighbor]))
    return None, 0, nodes_expanded

def bfs(graph, start, goal):
    """Breadth-First Search (No edge costs:)"""
    queue = deque([(start, [start])])
    explored = set([start])
    nodes_expanded = 0

    while queue:
        current, path = queue.popleft()
        nodes_expanded += 1

        if current == goal:
            return path, len(path) - 1, nodes_expanded

        for neighbor in sorted(graph[current].keys()):
            if neighbor not in explored:
                explored.add(neighbor)
                queue.append((neighbor, path + [neighbor]))
    return None, 0, nodes_expanded

def ucs(graph, start, goal, max_battery=None):
    """Uniform Cost Search (Accounts for edge costs)"""
    # Priority Queue elements: (cost, current_node, path)
    pq = [(0, start, [start])]
    explored = {}
    nodes_expanded = 0

    while pq:
        cost, current, path = heapq.heappop(pq)

        if max_battery is not None and cost > max_battery:
            continue
        if current in explored and explored[current] <= cost:
            continue

        explored[current] = cost
        nodes_expanded += 1

        if current == goal:
            return path, cost, nodes_expanded

        for neighbor, weight in graph[current].items():
            new_cost = cost + weight
            if neighbor not in explored or new_cost < explored[neighbor]:
                heapq.heappush(pq, (new_cost, neighbor, path + [neighbor]))
    return None, float('inf'), nodes_expanded

def a_star(graph, heuristic, start, goal, max_battery=None):
    """A* Search (Accounts for edge costs + heuristic)"""
    # Priority Queue elements: (f_score, g_cost, current_node, path)
    pq = [(heuristic[start], 0, start, [start])]
    explored = {}
    nodes_expanded = 0

    while pq:
        f_score, g_cost, current, path = heapq.heappop(pq)

        if max_battery is not None and g_cost > max_battery:
            continue

        if current in explored and explored[current] <= g_cost:
            continue

        explored[current] = g_cost
        nodes_expanded += 1

        if current == goal:
            return path, g_cost, nodes_expanded

        for neighbor, weight in graph[current].items():
            new_g_cost = g_cost + weight
            new_f_score = new_g_cost + heuristic[neighbor]

            if neighbor not in explored or new_g_cost < explored[neighbor]:
                heapq.heappush(pq, (new_f_score, new_g_cost, neighbor, path + [neighbor]))
    return None, float('inf'), nodes_expanded

# --- Execution and Output ---
if __name__ == "__main__":
    print("-" * 50)
    print("ALGORITHM COMPARISON")
    print("-" * 50)

    # 1. DFS
    dfs_path, dfs_steps, dfs_expanded = dfs(graph, start_node, goal_node)
    print(f"DFS Path: {' -> '.join(dfs_path)}")
    print(f"DFS Steps: {dfs_steps} | Nodes Expanded: {dfs_expanded}\n")

    # 2. BFS
    bfs_path, bfs_steps, bfs_expanded = bfs(graph, start_node, goal_node)
    print(f"BFS Path: {' -> '.join(bfs_path)}")
    print(f"BFS Steps: {bfs_steps} | Nodes Expanded: {bfs_expanded}\n")

    # 3. UCS
    ucs_path, ucs_cost, ucs_expanded = ucs(graph, start_node, goal_node)
    print(f"UCS Path: {' -> '.join(ucs_path)}")
    print(f"UCS Cost: {ucs_cost} mins | Nodes Expanded: {ucs_expanded}\n")

    # 4. A*
    astar_path, astar_cost, astar_expanded = a_star(graph, heuristic, start_node, goal_node)
    print(f"A* Path: {' -> '.join(astar_path)}")
    print(f"A* Cost: {astar_cost} mins | Nodes Expanded: {astar_expanded}\n")

    # 5. Optional: Battery Constraint (Max 5 mins)
    print("-" * 50)
    print("BATTERY CONSTRAINT TEST (Max Cost: 5)")
    print("-" * 50)
    batt_path, batt_cost, batt_exp = a_star(graph, heuristic, start_node, goal_node, max_battery=5)
    if batt_path:
        print(f"A* Path within battery: {' -> '.join(batt_path)} (Cost: {batt_cost})")
    else:
        print("A* Path within battery: No valid path found before battery dies.")
