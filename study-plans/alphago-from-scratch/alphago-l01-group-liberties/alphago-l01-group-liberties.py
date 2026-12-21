import numpy as np

def go_group_liberties(board: list, row: int, col: int) -> tuple:
    arr = np.asarray(board)
    rows, cols = arr.shape
    color = arr[row, col]

    stack = [(row, col)]
    group = {(row, col)}
    liberties = set()

    while stack:
        r, c = stack.pop()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols:
                val = arr[nr, nc]
                if val == color and (nr, nc) not in group:
                    group.add((nr, nc))
                    stack.append((nr, nc))
                elif val == 0:
                    liberties.add((nr, nc))

    return (sorted([list(p) for p in group]), sorted([list(p) for p in liberties]))
