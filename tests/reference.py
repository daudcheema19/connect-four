"""Slow, obvious Connect Four on a 2-D list, to check the bitboard engine against."""


class Board:
    def __init__(self):
        self.g = [[0] * 7 for _ in range(6)]   # g[row][col], row 0 at the bottom
        self.turn = 1

    def legal(self):
        return [c for c in range(7) if self.g[5][c] == 0]

    def play(self, col):
        for r in range(6):
            if self.g[r][col] == 0:
                self.g[r][col] = self.turn
                break
        self.turn = 3 - self.turn

    def winner(self):
        for r in range(6):
            for c in range(7):
                p = self.g[r][c]
                if p == 0:
                    continue
                for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                    cells = [(r + i * dr, c + i * dc) for i in range(4)]
                    if all(0 <= a < 6 and 0 <= b < 7 and self.g[a][b] == p for a, b in cells):
                        return p
        return 0

    def result_by_search(self):
        """Plain minimax score in the solver's convention (for nearly full boards)."""
        n = sum(x != 0 for row in self.g for x in row)
        if self.winner():
            return -((44 - n) // 2)
        if n == 42:
            return 0
        best = -99
        for c in self.legal():
            child = Board()
            child.g = [row[:] for row in self.g]
            child.turn = self.turn
            child.play(c)
            best = max(best, -child.result_by_search())
        return best
