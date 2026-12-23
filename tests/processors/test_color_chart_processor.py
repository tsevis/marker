"""A colour chart that layout calls a table must also reach the output as a picture."""

import colorsys

import numpy as np
import pytest
from PIL import Image, ImageDraw

from marker.processors.color_chart import ColorChartProcessor
from marker.schema import BlockTypes
from marker.schema.document import Document
from marker.schema.groups.page import PageGroup
from marker.schema.polygon import PolygonBox
from marker.schema.registry import get_block_class

pytestmark = pytest.mark.cpu

PAGE_SIZE = (400, 400)
TABLE_BOX = (40, 40, 360, 360)
GRID = 4
CELL = 80


def hues(count):
    return [
        tuple(int(255 * v) for v in colorsys.hsv_to_rgb(i / count, 0.8, 0.9))
        for i in range(count)
    ]


def grid_page(colors):
    """A 4 x 4 grid filling TABLE_BOX, its cells painted with `colors` in turn."""
    image = Image.new("RGB", PAGE_SIZE, "white")
    for i in range(GRID * GRID):
        x = TABLE_BOX[0] + (i % GRID) * CELL
        y = TABLE_BOX[1] + (i // GRID) * CELL
        image.paste(colors[i % len(colors)], (x, y, x + CELL - 10, y + CELL - 20))
    return image


def table_document(image, *extra):
    """A one-page document holding a Table, plus any (type, bbox) blocks."""
    page = PageGroup(
        page_id=0,
        lowres_image=image,
        polygon=PolygonBox.from_bbox([0, 0, *PAGE_SIZE]),
        children=[],
        structure=[],
    )
    for block_type, bbox in ((BlockTypes.Table, TABLE_BOX), *extra):
        page.add_structure(
            page.add_block(
                get_block_class(block_type), PolygonBox.from_bbox(list(bbox))
            )
        )
    return Document(filepath="chart.pdf", pages=[page])


def structure(document):
    return document.pages[0].structure_blocks(document)


def types(document):
    return [block.block_type for block in structure(document)]


def test_a_chart_labelled_as_a_table_also_gets_a_picture():
    """Catches the swatches vanishing, with only their captions left as a table."""
    document = table_document(
        grid_page(hues(16)), (BlockTypes.Text, (40, 380, 200, 395))
    )

    ColorChartProcessor()(document)

    assert types(document) == [BlockTypes.Picture, BlockTypes.Table, BlockTypes.Text]
    x0, y0, x1, y1 = structure(document)[0].polygon.bbox
    assert x0 < TABLE_BOX[0] and y0 < TABLE_BOX[1]
    assert x1 > TABLE_BOX[2] and y1 > TABLE_BOX[3]


@pytest.mark.parametrize(
    "colors",
    [
        [(v, v, v) for v in range(20, 250, 14)],
        [(200, 220, 255), (255, 255, 255), (30, 60, 160)],
    ],
    ids=["grey shading", "a house style of two blues"],
)
def test_an_ordinary_shaded_table_gets_no_picture(colors):
    document = table_document(grid_page(colors))

    ColorChartProcessor()(document)

    assert types(document) == [BlockTypes.Table]


def scanned_tint():
    """One shaded colour, with the pixel noise of a scan or a JPEG."""
    pixels = np.asarray(grid_page([(180, 205, 235)])).astype(float)
    noise = np.random.default_rng(0).normal(0, 6, pixels.shape)
    return Image.fromarray((pixels + noise).clip(0, 255).astype("uint8"))


def blue_text():
    """No fill at all: smoothed letter edges span every shade of one ink."""
    image = Image.new("RGB", PAGE_SIZE, "white")
    draw = ImageDraw.Draw(image)
    for y in range(TABLE_BOX[1], TABLE_BOX[3], 9):
        draw.text((TABLE_BOX[0], y), "MW 0123456789 " * 5, fill=(20, 60, 170))
    smooth = image.resize((300, 300), Image.Resampling.BILINEAR)
    return smooth.resize(PAGE_SIZE, Image.Resampling.BILINEAR)


@pytest.mark.parametrize("page_image", [scanned_tint, blue_text])
def test_shades_of_one_colour_are_not_counted_as_many(page_image):
    document = table_document(page_image())

    ColorChartProcessor()(document)

    assert types(document) == [BlockTypes.Table]


def test_a_figure_already_on_the_chart_is_widened_not_duplicated():
    """Layout sometimes emits both labels on one box, and the crop was clipped."""
    document = table_document(grid_page(hues(16)), (BlockTypes.Figure, TABLE_BOX))

    ColorChartProcessor()(document)

    assert types(document) == [BlockTypes.Table, BlockTypes.Figure]
    assert structure(document)[1].polygon.bbox[2] > TABLE_BOX[2]


def test_a_chart_inside_a_table_group_keeps_its_caption_with_it():
    """A captioned table sits in a group, so its own id is not in the page structure."""
    document = table_document(grid_page(hues(16)))
    page = document.pages[0]
    group = page.add_block(
        get_block_class(BlockTypes.TableGroup), PolygonBox.from_bbox(list(TABLE_BOX))
    )
    group.structure = page.structure
    page.structure = [group.id]

    ColorChartProcessor()(document)

    assert types(document) == [BlockTypes.Picture, BlockTypes.TableGroup]
