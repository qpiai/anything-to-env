"""Env Factory image tasks: image sources -> image seeds -> tasks whose images
every model sees -> Harbor task dirs Gym shows the agent and the judge."""

import base64
import io
import json
import tomllib

import pytest

PIL = pytest.importorskip("PIL")
from PIL import Image  # noqa: E402

from envfactory.acquisition import images as ef_images  # noqa: E402
from envfactory.acquisition.ingest import ingest  # noqa: E402
from envfactory.compiler.env_builder import build_environment  # noqa: E402
from envfactory.llm.client import LLMClient, user_content  # noqa: E402
from envfactory.refinery.normalize import heuristic_problem  # noqa: E402
from envfactory.refinery.quality import seed_rows  # noqa: E402
from envfactory.registry.export_harbor import write_task_dir  # noqa: E402
from envfactory.schemas import (EnvironmentSpec, Provenance, SeedRecord,  # noqa: E402
                                       TaskSpec, VerifierSpec)
from envfactory import vision  # noqa: E402


def png(color=(200, 30, 30), size=(64, 48)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, "PNG")
    return buf.getvalue()


@pytest.fixture(autouse=True)
def image_store(tmp_path, monkeypatch):
    monkeypatch.setenv("ENVFACTORY_IMAGES", str(tmp_path / "store"))
    return tmp_path / "store"


def image_seed(path, sid="img00001"):
    return SeedRecord(id=sid, content="[image: chart.png]", modality="image", images=[str(path)],
                      provenance=Provenance(source_type="file", uri="/x/chart.png", title="chart.png"),
                      status="kept", tags=["charts"])


def image_task(path, vtype="exact_answer"):
    v = (VerifierSpec(type="exact_answer", gold_answer="42", answer_format="number")
         if vtype == "exact_answer" else
         VerifierSpec(type="rubric", criteria=[{"id": "c0", "text": "names the colour", "weight": 1}]))
    return TaskSpec(id="vtask00000000001", seed_ids=["img00001"], verifier_type=vtype,
                    instruction="Look at /app/images/image_1.png. What number is shown?\n"
                                "End with `Answer: <n>`.",
                    verifier=v, images=[str(path)], reference_solution="Answer: 42")


# ── ingest ───────────────────────────────────────────────────────────────

def test_an_image_file_becomes_one_image_seed(tmp_path, image_store):
    src = tmp_path / "src"
    src.mkdir()
    (src / "chart.png").write_bytes(png())
    (src / "notes.md").write_text("word " * 400)
    seeds = ingest([str(src)])
    imgs = [s for s in seeds if s.modality == "image"]
    texts = [s for s in seeds if s.modality == "text"]
    assert len(imgs) == 1 and texts
    s = imgs[0]
    assert s.images and s.images[0].startswith(str(image_store))
    assert "chart.png" in s.content and s.provenance.title == "chart.png"
    stored = Image.open(s.images[0])
    assert stored.format == "PNG" and stored.size == (64, 48)


def test_the_same_picture_twice_is_one_seed(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    (src / "a.png").write_bytes(png())
    (src / "b.png").write_bytes(png())          # same pixels, other name
    (src / "c.png").write_bytes(png((0, 0, 255)))
    seeds = ingest([str(src)])
    assert len({tuple(s.images) for s in seeds}) == 2
    assert len({s.id for s in seeds}) == 2      # id comes from the image hash


def test_a_scanned_pdf_page_becomes_an_image_seed(tmp_path):
    pytest.importorskip("pypdfium2")
    pdf = tmp_path / "scan.pdf"
    Image.new("RGB", (300, 400), (240, 240, 240)).save(pdf, "PDF")
    docs = ef_images.image_docs(pdf)
    assert len(docs) == 1 and docs[0]["page"] == 1 and docs[0]["title"] == "scan.pdf page 1"
    seeds = ingest([str(pdf)])
    assert [s.modality for s in seeds] == ["image"] and seeds[0].provenance.chunk_idx == 1


def test_a_broken_image_does_not_stop_ingest(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    (src / "bad.png").write_bytes(b"not an image")
    (src / "notes.md").write_text("word " * 400)
    seeds = ingest([str(src)])
    assert seeds and all(s.modality == "text" for s in seeds)


def test_image_seeds_skip_the_prose_filters():
    assert heuristic_problem("[image: x.png]", "image", min_words=50, max_words=2000,
                             min_alpha=0.6, max_rep=0.3, languages=["en"]) is None
    assert heuristic_problem("[image: x.png]", "text", min_words=50, max_words=2000,
                             min_alpha=0.6, max_rep=0.3, languages=["en"])


# ── the models see the images ────────────────────────────────────────────

def test_user_content_attaches_images_and_text_stays_a_string(tmp_path):
    p = tmp_path / "a.png"
    p.write_bytes(png())
    assert user_content("hi", None) == "hi" and user_content("hi", []) == "hi"
    parts = user_content("hi", [str(p)])
    assert parts[0] == {"type": "text", "text": "hi"}
    url = parts[1]["image_url"]["url"]
    assert url.startswith("data:image/png;base64,")
    assert base64.b64decode(url.split(",", 1)[1]) == p.read_bytes()


def test_the_real_client_sends_images_in_the_user_message(tmp_path, monkeypatch):
    p = tmp_path / "a.png"
    p.write_bytes(png())
    client = LLMClient.__new__(LLMClient)
    sent = []
    monkeypatch.setattr(client, "chat", lambda role, msgs, **kw: sent.append(msgs) or '{"ok": true}',
                        raising=False)
    from pydantic import BaseModel

    class Ok(BaseModel):
        ok: bool

    assert client.chat_json("judge", "quick_judge", Ok, task_view="t", images=[str(p)]).ok
    client.ask("generator", "redteam", verifier_type="exact_answer", grader_description="g",
               instruction="i", files=[], images=[str(p)])
    for msgs in sent:
        user = msgs[-1]["content"]
        assert isinstance(user, list) and user[1]["type"] == "image_url"
    sent.clear()
    client.ask("generator", "redteam", verifier_type="exact_answer", grader_description="g",
               instruction="i", files=[])
    assert isinstance(sent[0][-1]["content"], str)      # text tasks: unchanged (same cache keys)


def test_batched_seed_judges_are_told_which_image_is_which(tmp_path):
    a, b = tmp_path / "a.png", tmp_path / "b.png"
    a.write_bytes(png())
    b.write_bytes(png((0, 0, 255)))
    text = SeedRecord(id="t1", content="some text", provenance=Provenance(source_type="file", uri="/t"))
    rows, imgs = seed_rows([image_seed(a, "i1"), text, image_seed(b, "i2")])
    assert imgs == [str(a), str(b)]
    assert "image #1" in rows[0]["text"] and "image #2" in rows[2]["text"]
    assert "attached image" not in rows[1]["text"]


def test_task_drafting_and_qa_calls_carry_the_images(tmp_path, make):
    from envfactory.compiler import solver
    from envfactory.compiler.designer import Proposal, design
    from envfactory.compiler.verifier_author import author
    from envfactory.qa.judge_panel import run_panel

    p = tmp_path / "a.png"
    p.write_bytes(png())
    seed = image_seed(p)
    verdict = {"clear_and_self_contained": True, "solvable": True, "verifier_accepts_all_valid": True,
               "factually_correct": True, "verdict": "accept", "problems": []}
    ctx = make({"designer": {"proposals": [{"verifier_type": "exact_answer", "brief": "read the bar"}]},
                "author": {"instruction": "What is in /app/images/image_1.png?", "gold_answer": "42",
                           "answer_format": "number"},
                "attempt": "Answer: 42", "judge_panel": verdict})
    props = design(ctx.llm, "read charts", seed, 1, ["exact_answer"])
    author(ctx.llm, "read charts", props[0], seed)
    task = image_task(p)
    solver.attempt(ctx.llm, "solver_strong", task)
    run_panel(ctx, task)
    calls = {tpl: v for _, tpl, v in ctx.llm.calls}
    for tpl in ("designer", "author", "attempt", "judge_panel"):
        assert calls[tpl]["images"] == [str(p)], tpl
    assert "[IMAGE TASK]" in calls["designer"]["seed"] and "/app/images/image_1.png" in calls["author"]["seed"]
    assert "[IMAGE TASK]" in calls["attempt"]["instruction"]
    assert Proposal  # imported for the schema


def test_an_image_seed_has_no_text_source_file():
    seed = SeedRecord(id="i", content="[image: x]", modality="image", images=["/x.png"],
                      provenance=Provenance(source_type="file", uri="/x.png", title="x.png"))
    assert build_environment("source_document", seed, {}).files == {}


# ── export: agent, world and judge get the same image ───────────────────

def test_gym_export_shows_the_image_with_the_instruction_and_in_the_world(tmp_path):
    p = tmp_path / "a.png"
    p.write_bytes(png())
    d = write_task_dir(image_task(p), tmp_path / "out", run_id="r1", goal="g", fmt="gym")
    meta = tomllib.loads((d / "task.toml").read_text())["metadata"]
    assert meta["gym"]["images"] == ["images/image_1.png"]
    assert "agent" not in meta["gym"]                      # a world, so `view` can zoom
    for rel in ("images/image_1.png", "environment/workspace/images/image_1.png",
                "tests/images/image_1.png"):
        assert (d / rel).read_bytes() == p.read_bytes(), rel
    assert "COPY workspace/ /app/" in (d / "environment" / "Dockerfile").read_text()
    cfg = json.loads((d / "tests" / "config.json").read_text())
    assert cfg["images"] == ["images/image_1.png"]
    assert cfg["image_views"] == [{"path": "images/image_1.png", "label": ""}]


def test_harbor_export_points_the_agent_at_the_image(tmp_path):
    p = tmp_path / "a.png"
    p.write_bytes(png())
    d = write_task_dir(image_task(p), tmp_path / "out", run_id="r1", goal="g", fmt="harbor")
    assert (d / "environment/workspace/images/image_1.png").read_bytes() == p.read_bytes()
    assert (d / "tests/images/image_1.png").exists()
    assert not (d / "images").exists()                     # Harbor attaches nothing
    assert "/app/images/image_1.png" in (d / "instruction.md").read_text()
    assert "images" not in tomllib.loads((d / "task.toml").read_text())["metadata"].get("gym", {})


def test_a_text_task_exports_as_before(tmp_path, exact_task):
    d = write_task_dir(exact_task, tmp_path, run_id="r1", goal="g")
    assert not (d / "images").exists()
    assert "images" not in json.loads((d / "tests" / "config.json").read_text())


def test_the_rubric_judge_is_shown_the_task_images(tmp_path, monkeypatch):
    from envfactory.compiler.verifiers import grader_template as G

    p = tmp_path / "a.png"
    p.write_bytes(png())
    d = write_task_dir(image_task(p, "rubric"), tmp_path / "out", run_id="r1", goal="g")
    cfg = json.loads((d / "tests" / "config.json").read_text())
    assert "images are attached" in cfg["reference_context"]
    monkeypatch.setattr(G, "TESTS", str(d / "tests"))
    (tmp_path / "agent").mkdir()
    (tmp_path / "agent" / "response.txt").write_text("The image is entirely a deep red colour.")
    monkeypatch.setattr(G, "RESPONSE", str(tmp_path / "agent" / "response.txt"))
    monkeypatch.setattr(G, "REWARD", str(tmp_path / "verifier" / "reward.json"))
    monkeypatch.setenv("OPENROUTER_API_KEY", "test")
    seen = {}

    def judge(prompt, model, base, key, timeout=180, images=None):
        seen["images"] = images
        return {"criteria": [{"id": "c0", "met": True}], "auto_fail": []}

    monkeypatch.setattr(G, "call_judge", judge)
    G.grade_rubric(cfg)
    assert len(seen["images"]) == 1
    label, uri = seen["images"][0]
    assert label == ""                      # a small image: no tiles, so no label
    sent = Image.open(io.BytesIO(base64.b64decode(uri.split(",", 1)[1]))).convert("RGB")
    assert sent.tobytes() == Image.open(p).convert("RGB").tobytes()   # the same pixels
    assert json.loads((tmp_path / "verifier" / "reward.json").read_text())["reward"] == 1.0


def test_call_judge_sends_image_parts(monkeypatch):
    from envfactory.compiler.verifiers import grader_template as G

    bodies = []

    class Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps({"choices": [{"message": {"content": '{"criteria": []}'}}]}).encode()

    monkeypatch.setattr(G.urllib.request, "urlopen",
                        lambda req, timeout=0: bodies.append(json.loads(req.data)) or Resp())
    G.call_judge("p", "m", "http://x", "k", images=["data:image/png;base64,AAAA"])
    G.call_judge("p", "m", "http://x", "k")
    assert bodies[0]["messages"][1]["content"][1]["image_url"]["url"].startswith("data:image/png")
    assert bodies[1]["messages"][1]["content"] == "p"


def test_world_names_and_note():
    assert vision.world_names(["a", "b"]) == ["images/image_1.png", "images/image_2.png"]
    assert vision.note([]) == ""
    assert "/app/images/image_2.png" in vision.note(["a", "b"])


# ── reference examples: how the tasks should look ────────────────────────

def test_reference_examples_are_read_once_as_text_and_images(tmp_path):
    from envfactory import references

    img = tmp_path / "receipt.png"
    img.write_bytes(png())
    ex = tmp_path / "example.json"
    ex.write_text(json.dumps({"question": "What is the total?", "answer": "12.40"}))
    bad = tmp_path / "broken.png"
    bad.write_bytes(b"nope")
    refs = references.load([str(img), str(ex), str(bad)], "one receipt photo per task")
    assert len(refs.images) == 1 and "What is the total?" in refs.text
    assert refs.names == ["receipt.png", "example.json"]            # broken one skipped
    block = refs.block(n_task_images=2)
    assert "one receipt photo per task" in block and "Do NOT copy" in block
    assert "#3 are reference examples" in block                    # after the task's 2 images
    assert not references.load([], "") and references.References().block() == ""


def test_reference_examples_reach_the_analyst_designer_and_author(tmp_path, make):
    from envfactory import references
    from envfactory.compiler.designer import design
    from envfactory.compiler.verifier_author import author
    from envfactory.orchestrator.goal_analyst import analyze

    task_img, ref_img = tmp_path / "a.png", tmp_path / "ref.png"
    task_img.write_bytes(png())
    ref_img.write_bytes(png((0, 255, 0)))
    refs = references.load([str(ref_img)], "short arithmetic questions")
    ctx = make({"designer": {"proposals": [{"verifier_type": "exact_answer", "brief": "b"}]},
                "author": {"instruction": "What is shown?", "gold_answer": "1", "answer_format": "number"},
                "goal_analyst": {"taxonomy": [{"id": "a", "name": "A", "description": "d",
                                               "target_share": 1.0}],
                                 "allowed_verifier_types": ["exact_answer"]}})
    seed = image_seed(task_img)
    props = design(ctx.llm, "goal", seed, 1, ["exact_answer"], refs=refs)
    author(ctx.llm, "goal", props[0], seed, refs=refs)
    analyze(ctx.llm, "goal", [], ["exact_answer"], refs=refs)
    calls = {tpl: v for _, tpl, v in ctx.llm.calls}
    for tpl in ("designer", "author"):
        assert calls[tpl]["images"] == [str(task_img)] + refs.images, tpl   # task's first
        assert "short arithmetic questions" in calls[tpl]["goal"]
        assert "#2 are reference examples" in calls[tpl]["goal"]
    assert calls["goal_analyst"]["images"] == refs.images
    assert "REFERENCE EXAMPLES" in calls["goal_analyst"]["goal"]
    # no examples: prompts exactly as before
    ctx2 = make({"designer": {"proposals": [{"verifier_type": "exact_answer", "brief": "b"}]}})
    design(ctx2.llm, "goal", seed, 1, ["exact_answer"], refs=references.References())
    assert ctx2.llm.calls[0][2]["goal"] == "goal"


def test_saved_references_follow_later_batches_and_the_test_set(tmp_path):
    from envfactory import references

    ex = tmp_path / "ex.md"
    ex.write_text("Q: 2+2? A: 4")
    tasks = tmp_path / "tasks" / "run1"
    assert references.save(tasks, [], "") is None
    references.save(tasks, [str(ex)], "like this")
    assert references.saved_for(tasks) == ([str(ex.resolve())], "like this")
    assert references.saved_for(tmp_path / "tasks" / "run1_test") == ([str(ex.resolve())], "like this")
    assert references.saved_for(tmp_path / "elsewhere") == ([], "")
