"""A logo layout finds on some pages only must be exported whole on all of them."""

import pytest
from PIL import Image, ImageDraw

from marker.processors.repeated_artwork import RepeatedArtworkProcessor
from marker.renderers.markdown import MarkdownRenderer
from marker.schema import BlockTypes
from marker.schema.document import Document
from marker.schema.groups.page import PageGroup
from marker.schema.polygon import PolygonBox
from marker.schema.registry import get_block_class

pytestmark = pytest.mark.cpu

PAGE_SIZE = (300, 400)
LOGO = (220, 20, 280, 70)
LOGO_WITH_MARGIN = (217, 17, 283, 73)  # layout boxes run tight
PART_OF_LOGO = (222, 20, 260, 50)
BODY = (20, 120, 280, 300)


def page_image(color="navy", logo=True):
    image = Image.new("RGB", PAGE_SIZE, "white")
    if logo:
        draw = ImageDraw.Draw(image)
        draw.ellipse(LOGO, fill=color)
        draw.line(LOGO, fill="white", width=4)
    return image


def build(*pages):
    """A document from (image, [(block type, bbox), ...]) pairs, each with a body."""
    built = []
    for page_id, (image, blocks) in enumerate(pages):
        page = PageGroup(
            page_id=page_id,
            lowres_image=image,
            polygon=PolygonBox.from_bbox([0, 0, *PAGE_SIZE]),
            children=[],
            structure=[],
        )
        for block_type, bbox in (*blocks, (BlockTypes.Text, BODY)):
            block = page.add_block(
                get_block_class(block_type), PolygonBox.from_bbox(list(bbox))
            )
            page.add_structure(block)
        built.append(page)
    return Document(filepath="logos.pdf", pages=built)


def pictures(document):
    return [
        [
            tuple(block.polygon.bbox)
            for block in page.contained_blocks(document, (BlockTypes.Picture,))
        ]
        for page in document.pages
    ]


def test_a_logo_found_on_some_pages_is_exported_whole_on_every_page():
    document = build(
        (page_image(), [(BlockTypes.Picture, PART_OF_LOGO)]),
        (page_image(), [(BlockTypes.PageHeader, LOGO)]),
        (page_image(), []),
        (page_image(), [(BlockTypes.Picture, PART_OF_LOGO)]),
        (page_image(logo=False), []),
    )

    RepeatedArtworkProcessor()(document)

    assert pictures(document) == [[LOGO_WITH_MARGIN]] * 4 + [[]]
    for page in document.pages[:4]:
        order = [block.block_type for block in page.structure_blocks(document)]
        assert order.index(BlockTypes.Picture) < order.index(BlockTypes.Text)


def test_one_stray_detection_does_not_put_a_logo_on_every_page_of_a_book():
    """Running headers are left out on purpose; one mislabelled page is no reason
    to add hundreds of pictures."""
    document = build(
        *[(page_image(), [(BlockTypes.Picture, LOGO)])] * 2,
        *[(page_image(), [])] * 28,
    )

    RepeatedArtworkProcessor()(document)

    assert [len(page) for page in pictures(document)] == [1, 1] + [0] * 28


def test_a_faint_logo_is_not_added_to_a_page_without_it():
    """A thin mark is mostly paper, so on average it differs little from paper."""
    thin = page_image(logo=False)
    ImageDraw.Draw(thin).line((222, 40, 278, 40), fill=(170, 170, 170), width=1)
    document = build(
        *[(thin, [(BlockTypes.Picture, LOGO)])] * 2,
        (page_image(logo=False), []),
    )

    RepeatedArtworkProcessor()(document)

    assert [len(page) for page in pictures(document)] == [1, 1, 0]


def test_different_pictures_in_the_same_place_are_not_mixed_up():
    """A photo book sets a new picture in the same frame on every page."""
    document = build(
        *[(page_image(c), [(BlockTypes.Picture, PART_OF_LOGO)]) for c in ("red", "blue")],
        (page_image("green"), []),
    )

    RepeatedArtworkProcessor()(document)

    assert pictures(document) == [[PART_OF_LOGO], [PART_OF_LOGO], []]


STRIP = (150, 20, 280, 70)  # the logo and the title printed beside it


def page_with_title(length):
    image = page_image()
    image.paste("black", (155, 40, 155 + length, 50))
    return image


def test_a_changing_title_beside_the_logo_stays_out_of_the_picture():
    """A header box may hold both; widened to it, the logo matched one page only."""
    document = build(
        (
            page_with_title(50),
            [(BlockTypes.Picture, LOGO), (BlockTypes.PageHeader, STRIP)],
        ),
        *[(page_with_title(n), [(BlockTypes.Picture, LOGO)]) for n in (20, 35)],
        (page_with_title(5), []),
    )

    RepeatedArtworkProcessor()(document)

    assert pictures(document) == [[LOGO_WITH_MARGIN]] * 4


def test_a_running_title_beside_the_logo_stays_out_of_the_picture():
    """Text in the header is dropped on purpose; it must not return as a picture."""
    document = build(
        *[
            (
                page_with_title(50),
                [(BlockTypes.Picture, LOGO), (BlockTypes.PageHeader, STRIP)],
            )
        ]
        * 3
    )
    for page in document.pages:
        header = page.contained_blocks(document, (BlockTypes.PageHeader,))[0]
        header.html = "<p>Running title</p>"

    RepeatedArtworkProcessor()(document)

    assert pictures(document) == [[LOGO_WITH_MARGIN]] * 3


def test_two_fragments_of_one_logo_become_one_picture():
    fragments = [
        (BlockTypes.Picture, LOGO),
        (BlockTypes.Picture, (222, 45, 278, 69)),
    ]
    document = build(*[(page_image(), fragments)] * 3)

    RepeatedArtworkProcessor()(document)

    assert pictures(document) == [[LOGO_WITH_MARGIN]] * 3


def test_exporting_logos_does_not_keep_every_page_image_in_memory():
    """A logo on each page of a long book would hold a large image per page."""
    document = build(*[(page_image(), [(BlockTypes.Picture, LOGO)])] * 3)
    for page in document.pages:
        page._highres_loader = lambda page_id: page_image()

    renderer = MarkdownRenderer()
    for page in document.pages:
        picture = page.contained_blocks(document, (BlockTypes.Picture,))[0]
        assert renderer.extract_image(document, picture.id).size == (60, 50)

    held = [page.highres_image is not None for page in document.pages]
    assert held == [False, False, True]
