"""Images for vision tasks: what an agent is shown, and how (vendored from the
Gym trainer's envs/vision.py so Env Factory runs without gym-rl installed).

    prepare(data, name=..., crop=..., page=...)   bytes of an image (or a PDF)
                                                   -> Shown: a normalised PNG
    parse_view(block)                             the agent's ```view block
                                                   -> ViewRequest, or VisionError
    is_vision_model(model)                        can this model see images?

Every image the policy sees goes through `prepare`, so all of them are:

  * upright (EXIF rotation applied) and RGB (transparency flattened on white);
  * no larger than MAX_PIXELS and MAX_LONG_SIDE, so one photo costs a known,
    bounded number of image tokens and can never fill the context by itself;
  * re-encoded as PNG -- lossless, so the pixels the sampler decodes and the
    pixels the trainer decodes from the recorded bytes are the same pixels.

A crop is taken from the ORIGINAL at full resolution before any shrinking:
that is what makes zooming useful -- a receipt's small print that is
unreadable in the shrunk whole page is legible in a crop of its bottom third.
"""

from __future__ import annotations

import base64
import functools
import io
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

#: One image the agent may open, before anything else is done with it.
MAX_IMAGE_BYTES = 20 * 1024 * 1024
#: What one shown image may be at most (about 1,280 image tokens on Qwen-VL,
#: whose vision encoder turns each 28x28 patch into one token).
MAX_PIXELS = 1280 * 28 * 28
MAX_LONG_SIDE = 1600
#: Below this a vision encoder has nothing to work with (one Qwen patch).
MIN_SIDE = 28
#: Images the agent may open with `view` in one rollout. Task images are extra.
DEFAULT_MAX_VIEWS = 8
#: PDF pages are rendered at this many pixels per PDF point (72 dpi * 2).
PDF_SCALE = 2.0
PATCH = 28

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tif", ".tiff", ".pdf"}


class VisionError(ValueError):
    """An image cannot be shown, with the reason in words the agent can act on."""


def _pil():
    try:
        from PIL import Image, ImageOps
    except ImportError:                                     # pragma: no cover
        raise VisionError("images need Pillow: pip install 'envfactory[vision]'") from None
    return Image, ImageOps


@dataclass
class Shown:
    """An image as the policy sees it."""

    png: bytes
    width: int
    height: int
    original: tuple[int, int]
    name: str = ""
    crop: tuple[float, float, float, float] | None = None
    page: int | None = None
    pages: int | None = None

    @property
    def tokens(self) -> int:
        """About how many image tokens it costs (Qwen-VL: one per 28x28 patch)."""
        return max(1, round(self.width / PATCH)) * max(1, round(self.height / PATCH))

    def data_uri(self) -> str:
        return "data:image/png;base64," + base64.b64encode(self.png).decode()

    def part(self) -> dict:
        """The OpenAI chat content part that carries it."""
        return {"type": "image_url", "image_url": {"url": self.data_uri()}}

    def header(self) -> str:
        w0, h0 = self.original
        what = self.name or "image"
        if self.page is not None:
            what += f" page {self.page}" + (f" of {self.pages}" if self.pages else "")
        region = ""
        if self.crop is not None:
            region = " region " + " ".join(f"{v:g}" for v in self.crop)
        scaled = (f"shown at {self.width}x{self.height}"
                  if (self.width, self.height) != (w0, h0) or self.crop else "shown in full")
        hint = ("" if self.crop else
                ' To read small details, look again with a "crop:" line.')
        return f"{what}: {w0}x{h0}{region}, {scaled} (~{self.tokens:,} image tokens).{hint}"


def _open(data: bytes, name: str, page: int | None):
    """(PIL image, page shown or None, page count or None)."""
    Image, ImageOps = _pil()
    if data[:5] == b"%PDF-" or name.lower().endswith(".pdf"):
        try:
            import pypdfium2 as pdfium
        except ImportError:                                 # pragma: no cover
            raise VisionError("PDF pages need pypdfium2: pip install 'envfactory[vision]'") from None
        try:
            doc = pdfium.PdfDocument(data)
        except Exception as e:                              # noqa: BLE001
            raise VisionError(f"{name} is not a readable PDF ({e})") from None
        n = len(doc)
        if n == 0:
            raise VisionError(f"{name} has no pages")
        p = page or 1
        if not 1 <= p <= n:
            raise VisionError(f"{name} has {n} page(s); there is no page {p}")
        img = doc[p - 1].render(scale=PDF_SCALE).to_pil()
        return img, p, n
    if page is not None:
        raise VisionError(f"'page:' is only for PDF files, and {name} is an image")
    try:
        img = Image.open(io.BytesIO(data))
        img.seek(0)                                  # an animated GIF: its first frame
        img.load()
    except Exception:                                       # noqa: BLE001
        raise VisionError(f"{name} is not an image that can be opened (PNG, JPEG, WebP, GIF, "
                          f"BMP, TIFF, or a PDF)") from None
    return ImageOps.exif_transpose(img), None, None


def _rgb(img):
    Image, _ = _pil()
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.split()[-1])
        return bg
    return img.convert("RGB") if img.mode != "RGB" else img


def _crop_box(crop, w: int, h: int) -> tuple[int, int, int, int]:
    """Fractions (all <= 1) or pixels -> a pixel box inside the image."""
    left, top, right, bottom = crop
    if max(crop) <= 1.0:
        box = (left * w, top * h, right * w, bottom * h)
    else:
        box = (left, top, right, bottom)
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w, x1), min(h, y1)
    if x1 - x0 < 1 or y1 - y0 < 1:
        raise VisionError(f"the crop {' '.join(f'{v:g}' for v in crop)} is empty or "
                          f"outside the {w}x{h} image; give left top right bottom, "
                          f"e.g. 'crop: 0 0.5 1 1' for the bottom half")
    return x0, y0, x1, y1


def fit(w: int, h: int, *, max_pixels: int = MAX_PIXELS,
        max_long_side: int = MAX_LONG_SIDE) -> tuple[int, int]:
    """The size an image of w x h is shown at: never larger than it is, within
    both limits, and at least MIN_SIDE on each side."""
    scale = min(1.0, max_long_side / max(w, h), math.sqrt(max_pixels / (w * h)))
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    if min(nw, nh) < MIN_SIDE:                      # a sliver: grow the short side
        up = MIN_SIDE / min(nw, nh)
        nw, nh = max(MIN_SIDE, round(nw * up)), max(MIN_SIDE, round(nh * up))
    return nw, nh


def prepare(data: bytes, *, name: str = "image", crop=None, page: int | None = None,
            max_pixels: int = MAX_PIXELS, max_long_side: int = MAX_LONG_SIDE) -> Shown:
    """Bytes of an image or PDF -> the image the policy is shown."""
    Image, _ = _pil()
    if len(data) > MAX_IMAGE_BYTES:
        raise VisionError(f"{name} is {len(data) / 1e6:.1f} MB; images up to "
                          f"{MAX_IMAGE_BYTES // (1024 * 1024)} MB can be opened")
    if not data:
        raise VisionError(f"{name} is empty")
    img, shown_page, pages = _open(data, name, page)
    img = _rgb(img)
    w0, h0 = img.size
    if crop is not None:
        img = img.crop(_crop_box(crop, w0, h0))
    w, h = img.size
    nw, nh = fit(w, h, max_pixels=max_pixels, max_long_side=max_long_side)
    if (nw, nh) != (w, h):
        img = img.resize((nw, nh), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=False)
    return Shown(png=buf.getvalue(), width=nw, height=nh, original=(w0, h0), name=name,
                 crop=tuple(float(v) for v in crop) if crop is not None else None,
                 page=shown_page, pages=pages)


# ── the agent's ```view block ────────────────────────────────────────────────

@dataclass
class ViewRequest:
    path: str
    crop: tuple[float, float, float, float] | None = None
    page: int | None = None


VIEW_BLOCK = re.compile(r"```view[ \t]*\n(.*?)```", re.S)


def parse_view(body: str) -> ViewRequest:
    """The body of a ```view block: the path on the first line (or `path:`),
    then optional `crop: left top right bottom` and `page: N`."""
    path, crop, page = "", None, None
    for raw in body.strip().splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        key, sep, value = line.partition(":")
        k = key.strip().lower()
        if sep and k in ("crop", "zoom", "region"):
            nums = re.findall(r"-?\d+(?:\.\d+)?", value)
            if len(nums) != 4:
                raise VisionError("crop takes four numbers: left top right bottom "
                                  "(fractions 0-1 of the image, e.g. 'crop: 0 0.5 1 1')")
            crop = tuple(float(n) for n in nums)
            if any(v < 0 for v in crop):
                raise VisionError("crop values cannot be negative")
            if crop[2] <= crop[0] or crop[3] <= crop[1]:
                raise VisionError("crop is left top right bottom: right must be more "
                                  "than left, and bottom more than top")
        elif sep and k == "page":
            if not value.strip().isdigit() or int(value) < 1:
                raise VisionError("page takes a page number: 'page: 1' is the first")
            page = int(value)
        elif sep and k in ("path", "file", "image"):
            path = value.strip()
        elif not path:
            path = line
        else:
            raise VisionError(f"unknown line in the view block: {line!r} (use the path, "
                              f"then optional 'crop:' and 'page:' lines)")
    path = path.strip().strip("'\"")
    if not path:
        raise VisionError("the view block names no file: put the image's path on its "
                          "first line")
    return ViewRequest(path=path, crop=crop, page=page)


# ── which models can see ─────────────────────────────────────────────────────

_VISION_KEYS = ("vision_config", "visual", "vision_tower", "mm_vision_tower",
                "image_token_id", "image_token_index")


def config_has_vision(config: dict) -> bool:
    if any(k in config for k in _VISION_KEYS):
        return True
    arch = " ".join(config.get("architectures") or [])
    return bool(re.search(r"VL|Vision|Llava|ImageText|Pixtral|Idefics|InternVL", arch))


@functools.lru_cache(maxsize=32)
def is_vision_model(model: str) -> bool:
    """True when `model` (a Hub id or a local directory) takes images. Read from
    its config.json; a model whose config cannot be read is treated as text-only."""
    if not model:
        return False
    local = Path(model).expanduser() / "config.json"
    try:
        if local.is_file():
            return config_has_vision(json.loads(local.read_text()))
        import os

        from huggingface_hub import hf_hub_download

        path = hf_hub_download(model, "config.json", token=os.environ.get("HF_TOKEN") or None)
        return config_has_vision(json.loads(Path(path).read_text()))
    except Exception:                                       # noqa: BLE001
        return False


def task_image(path: Path) -> Shown:
    """A task's own image (task.toml [metadata.gym] images), as shown with it."""
    try:
        data = Path(path).read_bytes()
    except OSError as e:
        raise VisionError(f"task image {path}: {e}") from None
    return prepare(data, name=Path(path).name)
