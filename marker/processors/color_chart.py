from typing import Annotated, List, Sequence, Tuple

import numpy as np

from marker.processors import BaseProcessor
from marker.schema import BlockTypes
from marker.schema.blocks import Block
from marker.schema.document import Document
from marker.schema.groups.page import PageGroup
from marker.schema.polygon import PolygonBox
from marker.schema.registry import get_block_class

# Side, in low-resolution pixels, of the tiles whose average colour is compared.
TILE_SIZE = 6


class ColorChartProcessor(BaseProcessor):
    """
    Keeps a picture of tables whose content is colour (swatch charts, heatmaps).

    Layout labels a grid of captioned swatches as a table, and a table reaches
    the output as text only, so the colours themselves would be lost.
    """

    block_types = (BlockTypes.Table,)
    keep_color_charts: Annotated[
        bool, "Export a picture of each table that is a colour chart, above its text."
    ] = True
    color_chart_min_colors: Annotated[
        int,
        "Fewest distinct colours, greys excluded, that make a table a colour chart.",
        "Ordinary tables are shaded with one or two.",
    ] = 6
    color_chart_min_coverage: Annotated[
        float, "Smallest share of the table's area those colours must cover."
    ] = 0.1
    color_chart_min_chroma: Annotated[
        int,
        "Difference between the strongest and weakest RGB channel (0-255) below",
        "which a pixel counts as grey.",
    ] = 16
    color_chart_min_color_share: Annotated[
        float,
        "Share of the table's area a colour must cover to be counted.",
    ] = 0.003
    color_chart_max_tile_spread: Annotated[
        float,
        "Largest standard deviation (0-255) within a tile of solid colour. Text",
        "and its smoothed edges vary more than this; scan noise varies less.",
    ] = 10
    color_chart_color_distance: Annotated[
        int,
        "Two solid colours are different when a channel differs by at least this",
        "much (0-255).",
    ] = 16
    color_chart_margin: Annotated[
        float,
        "Margin in points around the exported picture. Layout boxes run slightly",
        "tight and clip the outer swatches.",
    ] = 5
    color_chart_picture_overlap: Annotated[
        float,
        "Share of the table an existing picture must cover to be used as the",
        "chart's picture instead of adding another.",
    ] = 0.8
    picture_block_types: Annotated[
        Tuple[BlockTypes, ...], "Block types that are already exported as pictures."
    ] = (BlockTypes.Picture, BlockTypes.Figure, BlockTypes.Diagram)

    def __call__(self, document: Document):
        if not self.keep_color_charts:
            return
        for page in document.pages:
            for table in page.contained_blocks(document, self.block_types):
                if self.is_color_chart(page, table):
                    self.keep_picture(document, page, table)

    def is_color_chart(self, page: PageGroup, table: Block) -> bool:
        image = page.get_image(highres=False)
        box = table.polygon.rescale(page.polygon.size, image.size).bbox
        pixels = np.asarray(image.crop([round(v) for v in box]))
        if pixels.size == 0:
            return False

        shares = self.solid_color_shares(pixels)
        return (
            len(shares) >= self.color_chart_min_colors
            and sum(shares) >= self.color_chart_min_coverage
        )

    def solid_color_shares(self, pixels: np.ndarray) -> List[float]:
        """Share of the area each distinct solid colour covers, greys excluded.

        Averaging over tiles removes scan noise, and dropping uneven tiles
        removes text, so shades of one colour do not count as several.
        """
        rows, cols = (side // TILE_SIZE for side in pixels.shape[:2])
        if not rows or not cols:
            return []
        tiles = pixels[: rows * TILE_SIZE, : cols * TILE_SIZE].reshape(
            rows, TILE_SIZE, cols, TILE_SIZE, 3
        )
        colors = tiles.mean(axis=(1, 3)).reshape(-1, 3)
        spread = tiles.std(axis=(1, 3)).reshape(-1, 3).max(axis=1)
        chroma = colors.max(axis=1) - colors.min(axis=1)
        remaining = colors[
            (spread <= self.color_chart_max_tile_spread)
            & (chroma >= self.color_chart_min_chroma)
        ]

        shares = []
        while len(remaining):
            distance = np.abs(remaining - remaining[0]).max(axis=1)
            same = distance < self.color_chart_color_distance
            shares.append(same.sum() / len(colors))
            remaining = remaining[~same]
        return [s for s in shares if s >= self.color_chart_min_color_share]

    def keep_picture(self, document: Document, page: PageGroup, table: Block):
        polygon = self.with_margin(page, table.polygon)
        pictures = page.contained_blocks(document, self.picture_block_types)
        for picture in pictures:
            overlap = table.polygon.intersection_pct(picture.polygon)
            if overlap >= self.color_chart_picture_overlap:
                picture.polygon = picture.polygon.merge([polygon])
                return

        picture = page.add_block(get_block_class(BlockTypes.Picture), polygon)
        position = self.structure_position(document, page.structure, table)
        page.structure = [
            *page.structure[:position],
            picture.id,
            *page.structure[position:],
        ]

    def with_margin(self, page: PageGroup, polygon: PolygonBox) -> PolygonBox:
        x0, y0, x1, y1 = polygon.bbox
        margin = self.color_chart_margin
        return PolygonBox.from_bbox(
            [x0 - margin, y0 - margin, x1 + margin, y1 + margin]
        ).fit_to_bounds((0, 0, *page.polygon.size))

    def structure_position(
        self, document: Document, structure: Sequence, table: Block
    ) -> int:
        """Index of the top-level block that is, or contains, the table."""
        for index, block_id in enumerate(structure):
            if block_id == table.id:
                return index
            block = document.get_block(block_id)
            if table in block.contained_blocks(document, self.block_types):
                return index
        return len(structure)
