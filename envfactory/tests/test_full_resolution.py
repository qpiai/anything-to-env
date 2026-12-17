"""Images are kept at full resolution (2026-12-08 fix): the agent gets the
overview with the instruction and zooms into the original in /app/images; Env
Factory's models get the overview plus labelled detail tiles."""

import io
import json

import pytest

pytest.importorskip("PIL")
from PIL import Image  # noqa: E402

from envfactory import vision  # noqa: E402
from envfactory.acquisition import images as ef_images  # noqa: E402
from envfactory.llm.client import user_content  # noqa: E402
from envfactory.registry.export_harbor import write_task_dir  # noqa: E402
from envfactory.schemas import TaskSpec, VerifierSpec  # noqa: E402
from envfactory import imaging as gv  # noqa: E402


def png(size, color=(30, 30, 200)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, "PNG")
    return buf.getvalue()


@pytest.fixture(autouse=True)
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("ENVFACTORY_IMAGES", str(tmp_path / "store"))
    vision._views.cache_clear()
    vision._tileable.cache_clear()


def size_of(path) -> tuple[int, int]:
    return Image.open(path).size


def test_an_ingested_drawing_keeps_its_full_resolution(tmp_path):
    f = tmp_path / "sheet.png"
    f.write_bytes(png((4000, 3000)))
    docs = ef_images.image_docs(f)
    assert size_of(docs[0]["image"]) == (4000, 3000)            # not the 1 MP overview


def test_a_pdf_page_is_stored_as_gym_renders_it(tmp_path):
    pdfium = pytest.importorskip("pypdfium2")
    doc = pdfium.PdfDocument.new()
    doc.new_page(1728, 1296)                                    # a 24 x 18 in sheet, no text
    f = tmp_path / "sld.pdf"
    doc.save(str(f))
    docs = ef_images.image_docs(f)
    assert size_of(docs[0]["image"]) == (int(1728 * gv.PDF_SCALE), int(1296 * gv.PDF_SCALE))


def test_originals_are_capped(tmp_path, monkeypatch):
    monkeypatch.setattr(ef_images, "ORIGINAL_MAX_PIXELS", 2_000_000)
    w, h = Image.open(io.BytesIO(ef_images.original_png(png((4000, 3000))))).size
    assert w * h <= 2_000_000 and abs(w / h - 4 / 3) < 0.01


def test_a_large_image_is_shown_as_overview_plus_tiles(tmp_path):
    p = ef_images.keep_original(png((4000, 3000)))
    (shown,) = vision.views([str(p)])
    assert shown[0][0] == "overview"
    tiles = shown[1:]
    assert 2 <= len(tiles) <= vision.MAX_IMAGES_PER_CALL - 1
    for label, data in shown:
        w, h = Image.open(io.BytesIO(data)).size
        assert w * h <= gv.MAX_PIXELS * 1.01 and max(w, h) <= gv.MAX_LONG_SIDE
    assert "detail 1/" in tiles[0][0] and "left 0.00" in tiles[0][0] and "full resolution" in tiles[0][0]


def test_small_images_and_overview_only_calls_get_no_tiles(tmp_path):
    small = ef_images.keep_original(png((800, 600)))
    big = ef_images.keep_original(png((4000, 3000)))
    assert [len(v) for v in vision.views([str(small)])] == [1]
    assert [len(v) for v in vision.views([str(big)], detail=False)] == [1]
    # tiles go to the image that needs them; the per-call budget holds
    out = vision.views([str(big), str(small)])
    assert len(out[1]) == 1 and sum(map(len, out)) <= vision.MAX_IMAGES_PER_CALL


def test_model_calls_label_each_tile(tmp_path):
    big = ef_images.keep_original(png((4000, 3000)))
    parts = user_content("Q?", [str(big)])
    imgs = [p for p in parts if p["type"] == "image_url"]
    labels = [p["text"] for p in parts[1:] if p["type"] == "text"]
    assert len(imgs) == len(labels) > 1 and labels[0] == "[Image 1, overview]"
    assert len(user_content("Q?", [str(big)], detail=False)) == 2   # text + overview


def test_export_puts_the_original_in_the_world_and_tiles_in_tests(tmp_path):
    big = ef_images.keep_original(png((4000, 3000)))
    t = TaskSpec(id="vtask00000000009", seed_ids=["s"], verifier_type="exact_answer",
                 instruction="Read /app/images/image_1.png. End with `Answer: <n>`.",
                 verifier=VerifierSpec(type="exact_answer", gold_answer="42", answer_format="number"),
                 images=[str(big)], reference_solution="Answer: 42")
    d = write_task_dir(t, tmp_path / "out", run_id="r1", goal="g", fmt="gym")
    assert size_of(d / "environment/workspace/images/image_1.png") == (4000, 3000)   # `view` zooms here
    assert size_of(d / "images/image_1.png") == (4000, 3000)    # Gym shrinks it when showing it
    cfg = json.loads((d / "tests/config.json").read_text())
    views = cfg["image_views"]
    assert views[0]["path"] == "images/image_1.png" and len(views) > 2
    for v in views:
        w, h = size_of(d / "tests" / v["path"])
        assert w * h <= gv.MAX_PIXELS * 1.01                    # the stdlib grader sends these as-is


def test_grader_interleaves_tile_labels(monkeypatch):
    from envfactory.compiler.verifiers import grader_template as G

    bodies = []

    class Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps({"choices": [{"message": {"content": "{}"}}]}).encode()

    def urlopen(req, timeout=0):
        bodies.append(json.loads(req.data))
        return Resp()

    monkeypatch.setattr(G.urllib.request, "urlopen", urlopen)
    G.call_judge("p", "m", "http://x", "k", images=[("Image 1, overview", "data:a"),
                                                    ("Image 1, detail 1/4", "data:b")])
    content = bodies[0]["messages"][1]["content"]
    kinds = [c["type"] for c in content]
    assert kinds == ["text", "text", "image_url", "text", "image_url"]
    assert content[1]["text"] == "[Image 1, overview]"
