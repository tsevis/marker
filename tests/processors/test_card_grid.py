"""A grid of captioned items must keep each caption's lines together."""

import pytest
from bs4 import BeautifulSoup

from marker.processors.card_grid import reconstruct_card_grid
from marker.processors.table_recon import reconstruct_table_html

pytestmark = pytest.mark.cpu

LINE = 5.5  # height of a caption line, in points
COLUMN, ROW = 64, 74  # distance between neighbouring items


def caption(name, inks, column, row):
    """The lines of one item, as pdftext gives them: apart from its neighbours."""
    x, y = 54 + column * COLUMN, 270 + row * ROW
    texts = [["PANTONE"], [name], inks]
    return [
        (
            [(t, x + 14 * i, x + 14 * i + 10) for i, t in enumerate(tokens)],
            y + 6.3 * n,
            y + 6.3 * n + LINE,
        )
        for n, tokens in enumerate(texts)
    ]


def cells(html):
    rows = BeautifulSoup(html, "html.parser").find_all("tr")
    return [
        [c.get_text(" ", strip=True) for c in row.find_all(["td", "th"])]
        for row in rows
    ]


def test_each_colour_keeps_its_own_ink_values():
    """Catches the CMYK values landing in rows away from the colour's name."""
    lines = [
        line
        for column in range(3)
        for row in range(4)
        if (column, row) != (1, 3)  # charts have holes
        for line in caption(
            f"{column}{row} C", [f"C:{column}", f"M:{row}", "Y:0", "K:0"], column, row
        )
    ]

    html, _score = reconstruct_table_html(lines)

    assert cells(html) == [
        [
            ""
            if (column, row) == (1, 3)
            else f"PANTONE {column}{row} C C:{column} M:{row} Y:0 K:0"
            for column in range(3)
        ]
        for row in range(4)
    ]


def stacks(columns, gap):
    """Columns of stacked one-token lines; `gap` separates one stack from the next."""
    lines = []
    for x, column in enumerate(columns):
        y = 100
        for stack in column:
            for text in stack:
                lines.append(([(text, 50 + 100 * x, 90 + 100 * x)], y, y + LINE))
                y += LINE + 1
            y += gap
    return lines


@pytest.mark.parametrize(
    "columns, gap",
    [
        (
            [[["Revenue", "Costs", "Profit"]] * 3, [["Rome", "Oslo", "Bonn"]] * 3],
            2 * LINE,
        ),
        ([[["Revenue", "Costs", "Profit"]] * 3, [["10", "20", "30"]] * 3], 8 * LINE),
        (
            [[["Name"], *[["Ann Lee", "Editor"]] * 10], [["Place"], *[["Rome", "IT"]] * 10]],
            8 * LINE,
        ),
    ],
    ids=["groups of rows", "a column of figures", "a header row"],
)
def test_an_ordinary_table_is_not_read_as_cards(columns, gap):
    """Its rows run across the columns; joining them by column destroys them."""
    assert reconstruct_card_grid(stacks(columns, gap)) is None
