"""CAD-exported drawing PDFs (they have a text layer) are ingested as IMAGES
(2026-12-08 fix): before, only scanned pages were, so a single-line diagram
lost its wiring and layout and became a bag of labels."""

import pytest

pytest.importorskip("pypdfium2")
pytest.importorskip("PIL")
from PIL import Image  # noqa: E402

from envfactory.acquisition import images, parsers  # noqa: E402
from envfactory.acquisition.ingest import ingest  # noqa: E402
from envfactory import imaging as gv  # noqa: E402


def make_pdf(pages) -> bytes:
    """A small valid PDF: pages = [(width_pt, height_pt, text_lines, n_line_paths)]."""
    objs = ["<< /Type /Catalog /Pages 2 0 R >>", None,
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    kids = []
    for w, h, lines, n_paths in pages:
        content = f"BT /F1 9 Tf 20 {h - 30} Td 11 TL\n" + "".join(f"({t}) '\n" for t in lines) + "ET\n"
        content += "".join(f"{10 + i % 50 * 5} {10 + i // 50 * 5} m {14 + i % 50 * 5} {10 + i // 50 * 5} l S\n"
                           for i in range(n_paths))
        objs.append(f"<< /Length {len(content)} >>\nstream\n{content}endstream")
        objs.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {w} {h}] /Contents {len(objs)} 0 R "
                    f"/Resources << /Font << /F1 3 0 R >> >> >>")
        kids.append(f"{len(objs)} 0 R")
    objs[1] = f"<< /Type /Pages /Kids [{' '.join(kids)}] /Count {len(kids)} >>"
    out, offs = "%PDF-1.4\n", []
    for i, o in enumerate(objs, 1):
        offs.append(len(out))
        out += f"{i} 0 obj\n{o}\nendobj\n"
    x = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n" + "".join(f"{o:010d} 00000 n \n" for o in offs)
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{x}\n%%EOF\n"
    return out.encode()


PROSE = [f"Section {i}: employees travelling abroad receive the international rate." for i in range(60)]
LABELS = [f"CB-{i} 20A/1P RP-{i}" for i in range(40)]


@pytest.fixture(autouse=True)
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("ENVFACTORY_IMAGES", str(tmp_path / "store"))


def test_pages_are_classified():
    pdf = make_pdf([(612, 792, PROSE, 5),            # a report page
                    (612, 792, LABELS, 900),         # a letter-size schematic
                    (2448, 1584, PROSE, 10),         # a 34 x 22 in drawing sheet
                    (612, 792, [], 0)])              # a scan (no text layer)
    got = [(p["image"], p["why"]) for p in images.pdf_pages(pdf)]
    assert got == [(False, ""), (True, "vector drawing"), (True, "large-format sheet"), (True, "scanned")]


def test_a_cad_sheet_becomes_a_full_resolution_image_seed_with_its_text(tmp_path):
    f = tmp_path / "SLD.pdf"
    f.write_bytes(make_pdf([(2448, 1584, LABELS, 50)]))
    seeds = ingest([str(f)])
    assert [s.modality for s in seeds] == ["image"]              # no duplicate text seed
    assert "CB-3 20A/1P" in seeds[0].content                     # the text layer rides along
    assert Image.open(seeds[0].images[0]).size == (int(2448 * gv.PDF_SCALE), int(1584 * gv.PDF_SCALE))


def test_a_mixed_pdf_splits_into_text_and_drawing_seeds(tmp_path):
    f = tmp_path / "spec.pdf"
    f.write_bytes(make_pdf([(612, 792, PROSE, 5), (2448, 1584, LABELS, 50)]))
    assert images.pdf_text_pages(f) == [1]
    (text, _, _), = parsers.parse_file(f)
    assert "international rate" in text and "CB-3" not in text   # the sheet's labels stay with its image
    kinds = sorted(s.modality for s in ingest([str(f)], min_tokens=1))
    assert "image" in kinds and "text" in kinds


def test_new_run_page_counts_drawing_pages(tmp_path):
    f = tmp_path / "set.pdf"
    f.write_bytes(make_pdf([(2448, 1584, LABELS, 50), (2448, 1584, LABELS, 50), (612, 792, PROSE, 5)]))
    assert images.image_sources([str(f)])["pdf_pages"] == {"set.pdf": 2}
