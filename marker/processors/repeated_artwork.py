from dataclasses import dataclass, field
from typing import Annotated, List, Tuple

import numpy as np

from marker.processors import BaseProcessor
from marker.schema import BlockTypes
from marker.schema.blocks import Block
from marker.schema.document import Document
from marker.schema.groups.page import PageGroup
from marker.schema.polygon import PolygonBox
from marker.schema.registry import get_block_class

Box = Tuple[float, float, float, float]

# Pictures remembered at a time. A logo recurs often enough to keep its place; the
# limit keeps a book of thousands of different photos from comparing them all.
MAX_TRACKED_ARTWORKS = 50


def overlap_of_smaller(a: Box, b: Box) -> float:
    """Shared area as a fraction of the smaller box."""
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    smaller = min(area(a), area(b))
    return width * height / smaller if width > 0 and height > 0 and smaller else 0.0


def area(box: Box) -> float:
    return (box[2] - box[0]) * (box[3] - box[1])


def union(a: Box, b: Box) -> Box:
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))


@dataclass
class Artwork:
    """One picture seen in one place, and the pages where layout found it."""

    box: Box
    example: PageGroup
    page_ids: List[int] = field(default_factory=list)


class RepeatedArtworkProcessor(BaseProcessor):
    """
    Exports a logo that layout finds on some pages on all pages that carry it.

    Layout decides page by page, so the same logo may be a picture on one page,
    a page header (left out of the output) on the next and nothing on a third,
    and its box may cover the whole logo or part of it. Where the page images
    show the same pixels in the same place, the logo is the same.
    """

    block_types = (BlockTypes.Picture, BlockTypes.Figure, BlockTypes.Diagram)
    complete_repeated_artwork: Annotated[
        bool, "Export a repeated logo on every page that carries it."
    ] = True
    repeated_artwork_min_share: Annotated[
        float,
        "Smallest share of the pages on which layout must have found the logo as a",
        "picture. Below it the detections are strays, and a running header stays out.",
    ] = 0.1
    repeated_artwork_max_area: Annotated[
        float, "Largest share of the page a repeated logo may cover."
    ] = 0.1
    repeated_artwork_max_difference: Annotated[
        float, "Largest mean pixel difference (0-255) between two copies of a logo."
    ] = 2
    repeated_artwork_max_relative_difference: Annotated[
        float,
        "The same difference as a share of how much the logo stands out from its",
        "background, so that a faint logo does not match bare paper.",
    ] = 0.1
    repeated_artwork_min_contrast: Annotated[
        float,
        "Smallest standard deviation (0-255) of a logo's pixels. A nearly blank",
        "area matches every blank page.",
    ] = 8
    repeated_artwork_min_overlap: Annotated[
        float, "Overlap, as a share of the smaller box, of two boxes on one logo."
    ] = 0.7
    repeated_artwork_margin: Annotated[
        float,
        "Margin in points around an exported logo, as layout boxes run slightly tight.",
    ] = 3
    # Boxes that may show the full extent of a logo another page has in part.
    margin_block_types: Annotated[
        Tuple[BlockTypes, ...], "Block types layout gives to a logo in the margin."
    ] = (BlockTypes.PageHeader, BlockTypes.PageFooter)

    def __call__(self, document: Document):
        if not self.complete_repeated_artwork or len(document.pages) < 2:
            return
        needed = max(2, self.repeated_artwork_min_share * len(document.pages))
        for artwork in self.find_artworks(document):
            if len(artwork.page_ids) < needed:
                continue
            carriers = [
                page
                for page in document.pages
                if self.same_pixels(artwork.example, page, artwork.box)
            ]
            box = self.full_extent(document, artwork, carriers)
            for page in carriers:
                self.export_on_page(document, page, box)

    def is_small(self, page: PageGroup, box: Box) -> bool:
        return 0 < area(box) <= self.repeated_artwork_max_area * page.polygon.area

    def find_artworks(self, document: Document) -> List[Artwork]:
        """Group the small pictures that show the same thing in the same place."""
        artworks = []
        for page in document.pages:
            for picture in page.contained_blocks(document, self.block_types):
                box = tuple(picture.polygon.bbox)
                if not self.is_small(page, box):
                    continue
                known = next((a for a in artworks if self.shows(page, box, a)), None)
                if known is None:
                    if self.has_content(page, box):
                        if len(artworks) >= MAX_TRACKED_ARTWORKS:
                            artworks.remove(self.least_seen(artworks))
                        artworks.append(Artwork(box, page, [page.page_id]))
                elif page.page_id not in known.page_ids:
                    known.page_ids.append(page.page_id)
        return artworks

    @staticmethod
    def least_seen(artworks: List[Artwork]) -> Artwork:
        """The artwork on the fewest pages; of those, the one seen longest ago."""
        return min(artworks, key=lambda a: (len(a.page_ids), a.page_ids[-1]))

    def shows(self, page: PageGroup, box: Box, artwork: Artwork) -> bool:
        return overlap_of_smaller(
            box, artwork.box
        ) >= self.repeated_artwork_min_overlap and self.same_pixels(
            artwork.example, page, artwork.box
        )

    def full_extent(
        self, document: Document, artwork: Artwork, carriers: List[PageGroup]
    ) -> Box:
        """The largest box layout gave the logo, if every page agrees on it.

        A header box may also hold a title: with text in it, or with content that
        changes from page to page, it says nothing about the logo's extent.
        """
        box = artwork.box
        for page in carriers:
            for block in page.contained_blocks(
                document, (*self.block_types, *self.margin_block_types)
            ):
                found = tuple(block.polygon.bbox)
                wider = union(box, found)
                if (
                    wider != box
                    and self.is_small(page, wider)
                    and overlap_of_smaller(found, artwork.box)
                    >= self.repeated_artwork_min_overlap
                    and not block.raw_text(document).strip()
                    and all(self.same_pixels(artwork.example, p, wider) for p in carriers)
                ):
                    box = wider
        return box

    def export_on_page(self, document: Document, page: PageGroup, box: Box):
        shown = [
            picture
            for picture in page.contained_blocks(document, self.block_types)
            if overlap_of_smaller(tuple(picture.polygon.bbox), box)
            >= self.repeated_artwork_min_overlap
        ]
        if any(not self.is_small(page, tuple(p.polygon.bbox)) for p in shown):
            return  # a larger picture already shows the logo

        margin = self.repeated_artwork_margin
        polygon = PolygonBox.from_bbox(
            [box[0] - margin, box[1] - margin, box[2] + margin, box[3] + margin]
        ).fit_to_bounds((0, 0, *page.polygon.size))
        if shown:
            shown[0].polygon = polygon
            self.remove(page, shown[1:])
            return

        picture = page.add_block(get_block_class(BlockTypes.Picture), polygon)
        position = self.reading_position(document, page, box)
        page.structure = [
            *page.structure[:position],
            picture.id,
            *page.structure[position:],
        ]

    @staticmethod
    def remove(page: PageGroup, blocks: List[Block]):
        """Take blocks out of the page, or out of the group that holds them."""
        ids = [block.id for block in blocks]
        for block in blocks:
            block.removed = True
        for parent in (page, *page.children):
            parent.remove_structure_items(ids)

    @staticmethod
    def reading_position(document: Document, page: PageGroup, box: Box) -> int:
        """Before the first block that starts below the logo."""
        blocks: List[Block] = page.structure_blocks(document)
        for index, block in enumerate(blocks):
            if block.polygon.bbox[1] >= box[3]:
                return index
        return len(blocks)

    @staticmethod
    def pixels(page: PageGroup, box: Box) -> np.ndarray:
        image = page.get_image(highres=False)
        scaled = PolygonBox.from_bbox(list(box)).rescale(page.polygon.size, image.size)
        crop = image.crop([round(v) for v in scaled.bbox])
        return np.asarray(crop, dtype=float)

    def has_content(self, page: PageGroup, box: Box) -> bool:
        pixels = self.pixels(page, box)
        return pixels.size > 0 and pixels.std() >= self.repeated_artwork_min_contrast

    def same_pixels(self, one: PageGroup, other: PageGroup, box: Box) -> bool:
        if one is other:
            return True
        if one.polygon.size != other.polygon.size:
            return False
        a, b = self.pixels(one, box), self.pixels(other, box)
        if a.shape != b.shape or not a.size:
            return False
        background = np.median(a, axis=(0, 1))
        allowed = min(
            self.repeated_artwork_max_difference,
            self.repeated_artwork_max_relative_difference
            * np.abs(a - background).mean(),
        )
        return bool(np.abs(a - b).mean() <= allowed)
