"""Image tasks in Env Factory: where a task's images live and what the models
drafting, solving and judging it are told about them.

A task made from an image seed carries the seed's images. The agent is shown
every one of them with the instruction (Gym's [metadata.gym] images) and they
are also in its world at /app/images/image_<n>.png, so it can zoom in with its
`view` tool. Every Env Factory model that reads the task is shown the same
images, attached after its prompt.
"""

from __future__ import annotations

import functools
import io
import math
import os

WORLD_DIR = "images"

#: Images one model call may carry in all (overviews + detail tiles), the same
#: as the Gym trainer's vLLM allows per prompt.
MAX_IMAGES_PER_CALL = int(os.environ.get("ENVFACTORY_MAX_IMAGES", "16"))
#: Tiles are only worth it when the overview shows less than this share of the
#: original's width (a 1 MP photo needs none; a 36 MP drawing sheet does).
TILE_BELOW_SCALE = 0.75
#: Neighbouring tiles overlap by this share, so no label is cut in two.
TILE_OVERLAP = 0.06


@functools.lru_cache(maxsize=64)
def _views(path: str, max_tiles: int) -> tuple[tuple[str, bytes], ...]:
    """(label, png) for one stored image: the overview the agent is shown, then
    up to `max_tiles` detail tiles cut from the full-resolution original, each
    within the size of one shown image. Labels say which region a tile is."""
    from envfactory import imaging as gv

    data = open(path, "rb").read()
    overview = gv.prepare(data, name=os.path.basename(path))
    w, h = overview.original
    out = [("overview" if (overview.width, overview.height) != (w, h) else "", overview.png)]
    if max_tiles < 2 or overview.width / w >= TILE_BELOW_SCALE:
        return tuple(out)
    need = math.ceil(w * h / gv.MAX_PIXELS)            # tiles to see it at full resolution
    n = max(2, min(need, max_tiles))
    cols = max(1, min(n, round(math.sqrt(n * w / h))))
    rows = max(1, n // cols)
    Image, _ = gv._pil()
    img = gv._rgb(Image.open(io.BytesIO(data)))
    for r in range(rows):
        for c in range(cols):
            x0, x1 = max(0.0, c / cols - TILE_OVERLAP / 2), min(1.0, (c + 1) / cols + TILE_OVERLAP / 2)
            y0, y1 = max(0.0, r / rows - TILE_OVERLAP / 2), min(1.0, (r + 1) / rows + TILE_OVERLAP / 2)
            tile = img.crop((int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h)))
            tw, th = gv.fit(*tile.size)
            scale = tw / tile.size[0]
            if (tw, th) != tile.size:
                tile = tile.resize((tw, th), Image.LANCZOS)
            buf = io.BytesIO()
            tile.save(buf, format="PNG")
            out.append((f"detail {r * cols + c + 1}/{rows * cols}: row {r + 1} of {rows}, column "
                        f"{c + 1} of {cols} (left {x0:.2f}-{x1:.2f}, top {y0:.2f}-{y1:.2f} of the "
                        f"image, at {scale * 100:.0f}% of full resolution)", buf.getvalue()))
    return tuple(out)


def views(images: list[str], *, detail: bool = True) -> list[list[tuple[str, bytes]]]:
    """For each image path: [(label, png), ...] -- the overview, then detail
    tiles from the full-resolution original when the overview is much smaller
    than it and the call has room (MAX_IMAGES_PER_CALL in all). `detail=False`:
    overviews only (bulk steps that judge many seeds in one call)."""
    base = [_views(str(p), 0) for p in images]
    large = [i for i, v in enumerate(base) if v[0][0] == "overview" and _tileable(str(images[i]))]
    spare = max(0, MAX_IMAGES_PER_CALL - len(images)) if detail else 0
    per = spare // len(large) if large else 0
    return [list(_views(str(p), per)) if i in large and per >= 2 else list(base[i])
            for i, p in enumerate(images)]


@functools.lru_cache(maxsize=256)
def _tileable(path: str) -> bool:
    """Is the overview of this image much smaller than the original?"""
    from envfactory import imaging as gv

    shown = gv.prepare(open(path, "rb").read(), name=os.path.basename(path))
    return shown.width / shown.original[0] < TILE_BELOW_SCALE


def world_names(images: list[str]) -> list[str]:
    """Paths (relative to /app, and to the task dir's images/) of a task's images."""
    return [f"{WORLD_DIR}/image_{i}.png" for i in range(1, len(images) + 1)]


def note(images: list[str]) -> str:
    """What a drafting/solving/judging model is told about attached images."""
    if not images:
        return ""
    where = ", ".join(f"/app/{p}" for p in world_names(images))
    return ("\n\n[IMAGE TASK] The image(s) attached after this prompt are part of the task: "
            "the agent is shown them with the instruction, and they are in its workspace at "
            f"{where} (in that order). The task must need what is IN the image(s) -- read the "
            "values, labels and details from the image itself -- and the instruction may refer "
            "to them by those paths. Never describe the answer in the instruction.")


def judge_files(images: list[str]) -> list[tuple[str, str, bytes]]:
    """(path under tests/, label, png) of what a task's in-world rubric judge is
    shown: each image's overview, then its detail tiles (the grader is stdlib
    only and cannot cut them itself). The overview keeps the world name."""
    out = []
    for i, shown in enumerate(views(images), start=1):
        for k, (label, png) in enumerate(shown):
            rel = f"{WORLD_DIR}/image_{i}.png" if k == 0 else f"{WORLD_DIR}/image_{i}_detail_{k}.png"
            out.append((rel, f"Image {i}, {label}" if len(shown) > 1 else "", png))
    return out


def with_pointers(instruction: str, images: list[str]) -> str:
    """The instruction, plus where its images are when it does not say. For
    harnesses that do not attach task images to the prompt (Harbor, OpenEnv):
    the agent must be told where to find the material (never what is in it)."""
    names = world_names(images)
    unnamed = [rel for rel in names if f"/app/{rel}" not in instruction]
    if not unnamed:
        return instruction
    where = ", ".join(f"/app/{rel}" for rel in unnamed)
    return (instruction.rstrip() + f"\n\nThe source image{'s' * (len(unnamed) > 1)} "
            f"for this task {'are' if len(unnamed) > 1 else 'is'} in your workspace: {where}.\n")


def seed_text(seed) -> str:
    """A seed's text for a prompt, with the image note when it is an image seed."""
    return seed.content + note(seed.images)


def with_refs(goal: str, task_images: list[str], refs) -> tuple[str, list[str] | None]:
    """(goal + the reference-examples block, images to attach): the task's own
    images first (image_1..n), then the reference examples."""
    if not refs:
        return goal, (list(task_images) or None)
    return goal + refs.block(len(task_images)), (list(task_images) + refs.images) or None


def task_instruction_view(task) -> str:
    """A task's instruction for a model that reads it, with the image note."""
    return task.instruction + note(task.images)
