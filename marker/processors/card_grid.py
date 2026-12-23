"""Rebuild a table whose cells are cards: short stacks of lines, set on a grid.

Colour charts, catalogues and contact sheets put a few caption lines under each
item. The PDF holds every caption apart from its neighbours, so reading each
text line as a table row, as `table_recon` does, scatters one item's values over
several rows. Here a card stays whole and becomes one cell.

Lines have the shape `table_recon` uses: ``(spans, y0, y1)`` with
``spans = [(text, x0, x1), ...]``, in PDF points.
"""

from collections import Counter
from dataclasses import dataclass
from html import escape
from itertools import pairwise
from statistics import median

MIN_COLUMNS = 2
MIN_ROWS = 2
MIN_CARDS = 6
MIN_CARD_LINES = 2
# Cards are cut where the space between two lines exceeds this many line heights.
# That is room for the captioned item itself; the space between groups of rows in
# an ordinary table is smaller.
MIN_CARD_GAP = 4
# Positions closer than this many line heights are the same row or column.
ALIGNMENT_TOLERANCE = 0.5
# Share of the cards that must have the usual number of lines.
MIN_UNIFORM_SHARE = 0.9
# Share of the cards that must open with words. A stack of figures is a column of
# an ordinary table, not a caption.
MIN_WORDED_SHARE = 0.9
# Share of the grid that must be filled.
MIN_FILL = 0.6


@dataclass(frozen=True)
class Card:
    lines: tuple[str, ...]
    x0: float
    y0: float
    x1: float


def _cluster(values, tolerance: float) -> list[float]:
    """The starting value of each group of nearby values, in ascending order."""
    starts, previous = [], None
    for value in sorted(values):
        if previous is None or value - previous > tolerance:
            starts.append(value)
        previous = value
    return starts


def _index(starts: list[float], value: float) -> int:
    return sum(1 for start in starts if start <= value) - 1


def _make_card(lines) -> Card:
    return Card(
        lines=tuple(" ".join(text for text, _, _ in spans) for spans, _, _ in lines),
        x0=min(spans[0][1] for spans, _, _ in lines),
        y0=lines[0][1],
        x1=max(spans[-1][2] for spans, _, _ in lines),
    )


def _split_cards(column_lines, line_height: float) -> list[Card]:
    ordered = sorted(column_lines, key=lambda line: line[1])
    breaks = [
        i + 1
        for i, (above, below) in enumerate(pairwise(ordered))
        if below[1] - above[2] > MIN_CARD_GAP * line_height
    ]
    return [
        _make_card(ordered[start:end])
        for start, end in pairwise([0, *breaks, len(ordered)])
    ]


def _is_card_grid(columns: list[list[Card]], row_count: int) -> bool:
    cards = [card for column in columns for card in column]
    if (
        len(columns) < MIN_COLUMNS
        or row_count < MIN_ROWS
        or len(cards) < MIN_CARDS
        or len(cards) < MIN_FILL * len(columns) * row_count
    ):
        return False
    usual, count = Counter(len(card.lines) for card in cards).most_common(1)[0]
    if usual < MIN_CARD_LINES or count < MIN_UNIFORM_SHARE * len(cards):
        return False
    worded = sum(any(c.isalpha() for c in card.lines[0]) for card in cards)
    if worded < MIN_WORDED_SHARE * len(cards):
        return False
    # Shorter cells along the top are a header row.
    top = min(card.y0 for card in cards)
    if any(card.y0 == top and len(card.lines) < usual for card in cards):
        return False
    # A line running into the next column is a row of an ordinary table.
    return all(
        max(card.x1 for card in left) <= min(card.x0 for card in right)
        for left, right in pairwise(columns)
    )


def reconstruct_card_grid(lines) -> str | None:
    """The table's HTML with one cell per card, or None if it is not such a grid."""
    if not lines:
        return None
    line_height = median(y1 - y0 for _, y0, y1 in lines)
    tolerance = ALIGNMENT_TOLERANCE * line_height

    lefts = _cluster((spans[0][1] for spans, _, _ in lines), tolerance)
    by_column = [[] for _ in lefts]
    for line in lines:
        by_column[_index(lefts, line[0][0][1])].append(line)
    columns = [_split_cards(column, line_height) for column in by_column]

    tops = _cluster((card.y0 for column in columns for card in column), tolerance)
    if not _is_card_grid(columns, len(tops)):
        return None

    grid = [["" for _ in columns] for _ in tops]
    for x, column in enumerate(columns):
        for card in column:
            y = _index(tops, card.y0)
            if grid[y][x]:
                return None  # two cards in one place: not a clean grid
            grid[y][x] = "<br>".join(escape(line) for line in card.lines)

    rows = ("".join(f"<td>{cell}</td>" for cell in row) for row in grid)
    body = "".join(f"<tr>{row}</tr>" for row in rows)
    return f"<table><tbody>{body}</tbody></table>"
