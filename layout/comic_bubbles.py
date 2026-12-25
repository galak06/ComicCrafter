"""Draw comic bubbles (speech, thought, shout, ...) with tails, and narration captions."""

import math
from typing import Callable, List, Optional, Sequence, Tuple

from PIL import Image, ImageChops, ImageDraw

from layout import bubble_shapes as shapes
from layout.bubble_planner import BubblePlan
from layout.captions import caption_corner, draw_caption, place_caption  # noqa: F401  (draw_caption re-exported)
from layout.lettering import (  # noqa: F401  (re-exported for existing callers)
    CAPTION_FILL, FONT_CANDIDATES, HEBREW_CHARS, HEBREW_FONT_CANDIDATES, INK, PAPER, Bounds, Rect, _font, _hits, _wrap,
    is_rtl, overlap_area, polygon_hits_rect,
)
from utils import get_logger

logger = get_logger(__name__)

_ellipse_edge = shapes.ellipse_edge


def _tail(cx: float, cy: float, rx: float, ry: float, target: Tuple[float, float], max_len: float) -> List[Tuple[float, float]]:
    """Triangle from inside the ellipse toward the speaker, stopping short of them."""
    ex, ey, angle = _ellipse_edge(cx, cy, rx, ry, *target)
    dx, dy = target[0] - ex, target[1] - ey
    dist = math.hypot(dx, dy) or 1.0
    length = min(dist * 0.7, max_len)
    tip = (ex + dx / dist * length, ey + dy / dist * length)

    half = 0.22  # radians either side of the edge point for the tail base
    base = [
        (cx + rx * 0.8 * math.cos(angle + s * half), cy + ry * 0.8 * math.sin(angle + s * half))
        for s in (-1, 1)
    ]
    return [base[0], tip, base[1]]


def _tail_area(kind: str, cx: float, cy: float, rx: float, ry: float, target: Tuple[float, float],
               max_len: float, line_width: int) -> List[Tuple[float, float]]:
    """Convex outline of everything the bubble's tail inks, for keeping it off the caption."""
    if kind == "thought":
        reach = shapes.REACH["thought"]
        return shapes.tail_band(cx, cy, rx * reach, ry * reach, target, 0.8, math.inf, ry * reach * 0.16 + line_width)
    if kind == "broadcast":
        return shapes.tail_band(cx, cy, rx, ry, target, 0.7, max_len, max(6.0, ry * 0.22) + line_width)
    return _tail(cx, cy, rx, ry, target, max_len)


def _shrink(points: List[Tuple[float, float]], amount: float) -> List[Tuple[float, float]]:
    cx = sum(p[0] for p in points) / len(points)
    cy = sum(p[1] for p in points) / len(points)
    out = []
    for x, y in points:
        d = math.hypot(x - cx, y - cy) or 1.0
        out.append((x - (x - cx) / d * amount, y - (y - cy) / d * amount))
    return out


def head_box(speaker: Tuple[float, float], size: Tuple[int, int]) -> Rect:
    """Rough rectangle around a speaker's head, from their mouth position."""
    w, h = size
    sx, sy = speaker[0] * w, speaker[1] * h
    return (int(sx - 0.07 * w), int(sy - 0.16 * h), int(0.14 * w), int(0.26 * h))


def body_box(mouth: Tuple[float, float], size: Tuple[int, int]) -> Rect:
    """Rough rectangle of a person's body: from below their mouth to the panel's bottom edge."""
    w, h = size
    top = int((mouth[1] + 0.1) * h)
    return (int((mouth[0] - 0.08) * w), top, int(0.16 * w), max(0, h - top))


def _reads_as_another(center: Tuple[float, float], speaker: Tuple[float, float], others: Sequence[Tuple[float, float]]) -> bool:
    """Whether a bubble here belongs to someone else in the reader's eye: another mouth is as near as the speaker's."""
    return any(math.dist(center, other) <= math.dist(center, speaker) for other in others)


def _choose_position(
    size: Tuple[int, int],
    bubble: Tuple[int, int],
    desired: Tuple[float, float],
    speaker: Optional[Tuple[float, float]],
    obstacles: List[Rect],
    blocked: Optional[Callable[[int, int], bool]] = None,
    safe: Optional[Bounds] = None,
    pad: Tuple[int, int] = (0, 0),
    bodies: Sequence[Rect] = (),
) -> Tuple[int, int]:
    """Top-left corner for a bubble: free of obstacles, near the desired spot, preferably above the speaker.

    blocked(x0, y0) rules a spot out for another reason (its tail would cross the caption or leave the safe box, or
    the bubble would read as another person's).
    bodies: areas to avoid while there is room elsewhere (the people below their faces).
    safe: (left, top, right, bottom) the bubble's box, grown by pad (x, y) for the ink past it (outline, notes),
    must stay inside: the print-safe box in the panel's px. None searches the whole panel, 5 px in from its edge."""
    w, h = size
    bw, bh = bubble
    gap = max(6, h // 80)
    sl, st, sr, sb = safe or (0, 0, w, h)
    x_lo, y_lo = max(5, sl + pad[0]), max(5, st + pad[1])
    x_hi, y_hi = min(w - bw - 5, sr - bw - pad[0]), min(h - bh - 5, sb - bh - pad[1])  # inclusive when safe is set
    if safe is None:  # the search grid as it always was
        x_hi, y_hi = max(6, w - bw - 5) - 1, max(6, h - bh - 5) - 1
    best, best_score = None, float("inf")
    for y0 in range(y_lo, y_hi + 1, max(4, h // 40)):
        for x0 in range(x_lo, x_hi + 1, max(4, w // 60)):
            if any(_hits((x0, y0, bw, bh), o, gap) for o in obstacles) or (blocked and blocked(x0, y0)):
                continue
            cx, cy = x0 + bw / 2, y0 + bh / 2
            score = math.hypot(cx - desired[0], cy - desired[1])
            if speaker:
                score += 0.5 * math.hypot(cx - speaker[0], cy - speaker[1])
                score += 0.3 * h if cy > speaker[1] else 0  # bubbles read best above the speaker
            score += h * sum(overlap_area((x0, y0, bw, bh), body) for body in bodies) / (bw * bh)
            if score < best_score:
                best, best_score = (x0, y0), score
    if best is None or bw > w - 10 or bh > h - 10 or x_hi < x_lo or y_hi < y_lo:
        raise ValueError("comic_lettering_no_space")
    return best


def _ink_box(before: Image.Image, after: Image.Image) -> Optional[Rect]:
    """(x, y, w, h) of every pixel that changed, or None."""
    box = ImageChops.difference(before, after).getbbox()
    return (box[0], box[1], box[2] - box[0], box[3] - box[1]) if box else None


def _outside(box: Tuple[float, float, float, float], safe: Bounds, pad: float = 0) -> bool:
    """Whether (left, top, right, bottom), grown by pad, leaves safe."""
    return box[0] - pad < safe[0] or box[1] - pad < safe[1] or box[2] + pad > safe[2] or box[3] + pad > safe[3]


def draw_speech_bubble(
    image: Image.Image,
    text: str,
    center: Tuple[float, float],
    speaker: Optional[Tuple[float, float]],
    placed: List[Tuple[int, int, int, int]],
    kind: str = "speech",
    font_path: Optional[str] = None,
    wrap_share: Optional[float] = None,
    type_height: Optional[int] = None,
    tail_clear: Sequence[Rect] = (),
    safe: Optional[Bounds] = None,
    report: Optional[List] = None,
    others: Sequence[Tuple[float, float]] = (),
    keep_side: bool = False,
) -> None:
    """Draw a bubble of the given kind near center with a tail toward the speaker.

    Args:
        image: Panel image, drawn on in place
        text: Dialogue text
        center: Desired bubble center, normalized 0-1
        speaker: Speaker's mouth, normalized 0-1 (None draws no tail)
        placed: Areas to keep clear (heads, caption, earlier bubbles); updated in place
        kind: One of bubble_shapes.BUBBLE_KINDS; anything else is drawn as "speech"
        font_path: Lettering font file (defaults to the bundled/system fonts)
        type_height: Panel height the type and lines are sized for (default: the image's own height)
        tail_clear: Boxes no tail may cross (the caption): the bubble goes where its tail misses them,
            and loses the tail when no such spot exists
        safe: (left, top, right, bottom) in the panel's px that every inked pixel (outline, tail, notes) stays
            inside: the print-safe box (print_safe.PrintSafe.panel_bounds). A tail that would leave it is treated
            like one crossing the caption. No spot raises comic_lettering_no_space; ink found outside it after
            drawing raises comic_lettering_overflow (the caller tries another shape, then the page is redrawn)
        report: When given, gets ("balloon", the box of every pixel the bubble changed)
        others: Mouths of the other people in the picture, normalized 0-1: the bubble goes nearer to the speaker's
            mouth than to any of these, and off everyone's body while there is room
        keep_side: With no spot on the speaker's side, raise comic_lettering_no_space (the caller tries another
            shape) instead of settling for one nearer to someone else
    """
    kind = shapes.bubble_kind(kind)
    w, h = image.size
    type_h = type_height or h
    draw = ImageDraw.Draw(image)
    font = _font(max(16, int(type_h * 0.05 * shapes.TEXT_SCALE.get(kind, 1))), text, font_path)
    line_width = max(2, type_h // 220) + (1 if kind == "shout" else 0)

    # Wrap to a roughly 3:1 text block so the oval stays round rather than flat
    line_height = draw.textbbox((0, 0), "Ag", font=font)[3]
    balanced = int(math.sqrt(draw.textlength(text, font=font) * line_height * 3))
    wrap_width = int(w * wrap_share) if wrap_share else min(int(w * 0.32), max(balanced, int(w * 0.08)))
    wrapped = _wrap(draw, text, font, wrap_width)
    left, top, right, bottom = draw.multiline_textbbox((0, 0), wrapped, font=font, align="center")
    tw, th = right - left, bottom - top
    rx, ry = tw * 0.72 + 14, th * 0.78 + 12  # ellipse radii that enclose the text block
    reach = shapes.REACH.get(kind, 1.0)
    bw, bh = int(2 * rx * reach), int(2 * ry * reach)

    # An unseen mouth gives no direction: never invent a tail toward a random panel edge.
    target = (speaker[0] * w, speaker[1] * h) if speaker else None
    gap = max(6, h // 80)
    # Ink past the bubble's box: the outline ring, and a song's notes beside it.
    pad_x = line_width + 2 + (math.ceil(0.26 * ry) if kind == "song" else 0)
    pad = (pad_x, line_width + 2)

    def tail_crosses(x0: int, y0: int) -> bool:
        area = _tail_area(kind, x0 + bw / 2, y0 + bh / 2, rx, ry, target, h * 0.14, line_width)
        if safe is not None:
            xs, ys = [p[0] for p in area], [p[1] for p in area]
            if _outside((min(xs), min(ys), max(xs), max(ys)), safe, line_width + 2):
                return True
        return any(polygon_hits_rect(area, box, gap) for box in tail_clear)

    other_mouths = [(x * w, y * h) for x, y in others]

    def misleads(x0: int, y0: int) -> bool:
        return _reads_as_another((x0 + bw / 2, y0 + bh / 2), target, other_mouths) or tail_crosses(x0, y0)

    desired = (center[0] * w, center[1] * h)
    if target and _reads_as_another(desired, target, other_mouths):
        desired = target  # the planned spot is on someone else's side: look around the speaker instead

    # Each rule is given up only when no spot satisfies it: first whose side the bubble is on, then the tail itself
    # (the caption keeps its corner). Each attempt is (what rules a spot out, whether the bubble keeps its tail).
    constrained = bool(target and (tail_clear or safe is not None))
    attempts = [(misleads, True)] if target and other_mouths else []
    attempts += [(tail_crosses, True), (None, False)] if constrained else [(None, True)]
    # Only once the planner knows who is who; without that a bubble goes where it always did.
    bodies = [body_box(mouth, image.size) for mouth in (speaker, *others) if mouth] if others else []
    for blocked, keeps_tail in attempts:
        try:
            x0, y0 = _choose_position((w, h), (bw, bh), desired, target, placed, blocked, safe, pad, bodies)
        except ValueError:
            if blocked is None or (keep_side and blocked is misleads):
                raise
        else:
            target = target if keeps_tail else None
            break
    before = image.copy() if (report is not None or safe is not None) else None
    placed.append((x0, y0, bw, bh))
    cx, cy = x0 + bw / 2, y0 + bh / 2
    tail = None
    if target is not None:
        if kind == "thought":
            shapes.thought_tail(draw, cx, cy, rx * reach, ry * reach, target, line_width)
        elif kind == "broadcast":
            shapes.lightning_tail(draw, cx, cy, rx, ry, target, h * 0.14, line_width)
        else:
            tail = _tail(cx, cy, rx, ry, target, max_len=h * 0.14)
            draw.polygon(tail, fill=INK)
            draw.polygon(_shrink(tail, line_width * 1.6), fill=PAPER)

    if kind == "speech":
        box = [cx - rx, cy - ry, cx + rx, cy + ry]
        draw.ellipse([box[0] - line_width, box[1] - line_width, box[2] + line_width, box[3] + line_width], fill=INK)
        if tail is not None:
            draw.polygon(_shrink(tail, line_width * 1.6), fill=PAPER)
        draw.ellipse(box, fill=PAPER)
    else:
        shapes.draw_outline(draw, kind, shapes.outline(kind, cx, cy, rx, ry), line_width)
    if kind == "song":
        shapes.notes(draw, cx, cy, rx, ry)

    colour = shapes.WHISPER_INK if kind == "whisper" else INK
    origin = (cx - tw / 2 - left, cy - th / 2 - top)
    if kind == "shout":  # bolder: the text drawn twice, a pixel apart
        draw.multiline_text((origin[0] + 1, origin[1]), wrapped, font=font, fill=colour, align="center")
    draw.multiline_text(origin, wrapped, font=font, fill=colour, align="center")
    if before is not None:
        ink = _ink_box(before, image) or (x0, y0, bw, bh)
        if safe is not None and _outside((ink[0], ink[1], ink[0] + ink[2], ink[1] + ink[3]), safe):
            raise ValueError("comic_lettering_overflow")  # never left unsafe: the caller letters a fresh copy
        if report is not None:
            report.append(("balloon", ink))


def _subjects(plan: BubblePlan, size: Tuple[int, int]) -> List[Rect]:
    """Every known person's head and every protected subject: kept clear of all lettering."""
    w, h = size
    mouths = dict.fromkeys([s for s in plan.speakers if s] + [mouth for line in plan.others for mouth in line])
    return [head_box(mouth, size) for mouth in mouths] + [
        (int(x * w), int(y * h), int(bw * w), int(bh * h)) for x, y, bw, bh in plan.protected]


def _render_dialogue_once(
    image: Image.Image,
    dialogue: List[str],
    caption: str,
    plan: BubblePlan,
    kinds: Optional[Sequence[str]] = None,
    rtl: Optional[bool] = None,
    font_path: Optional[str] = None,
    reserved: Sequence[Rect] = (),
    wrap_share: Optional[float] = None,
    caption_width: float = 0.46,
    type_height: Optional[int] = None,
    safe: Optional[Bounds] = None,
    report: Optional[List] = None,
    keep_side: bool = False,
) -> Image.Image:
    """Return a copy of the panel with its caption and bubbles drawn.

    Args:
        image: Panel art
        dialogue: Text of each line, in reading order
        caption: Narration caption ("" for none)
        plan: Speaker and bubble positions, and the preferred caption corner
        kinds: Bubble kind per line (default all "speech")
        rtl: Reading direction; None detects it from the text
        font_path: Lettering font file (defaults to the bundled/system fonts)
    """
    panel = image.convert("RGB").copy()
    rtl = any(is_rtl(t) for t in list(dialogue) + [caption]) if rtl is None else rtl
    heads = _subjects(plan, panel.size)
    placed = list(heads) + list(reserved)

    captions: List[Rect] = []
    if caption:
        # Narration is read first and always sits in a top corner: the reading-first one (top-right for
        # Hebrew), or the other top corner when that covers less of a protected subject.
        captions.append(place_caption(panel, caption, heads, placed, rtl, font_path, width_share=caption_width,
                                      type_height=type_height, safe=safe))
        if report is not None:
            x, y, bw, bh = captions[-1]
            report.append(("caption", (x, y, bw + 1, bh + 1)))  # the outline is inked on both edges
    kinds = list(kinds or []) + ["speech"] * (len(dialogue) - len(kinds or []))
    for i, (text, center, speaker, kind) in enumerate(zip(dialogue, plan.bubbles, plan.speakers, kinds)):
        draw_speech_bubble(panel, text, center, speaker, placed, kind, font_path, wrap_share, type_height,
                           captions, safe, report, plan.others_for(i), keep_side)

    logger.debug(f"Drew {len(dialogue)} bubbles{' and a caption' if caption else ''}")
    return panel


def _caption_cover(image, caption, heads, rtl, font_path, width, type_height, safe) -> float:
    """How much of the subjects the caption covers in this shape; a shape whose caption does not fit sorts last."""
    try:
        return caption_corner(image, caption, heads, rtl, font_path, width, type_height, safe)[1]
    except ValueError:
        return math.inf


SHAPES = ((None, 0.46), (0.45, 0.65), (0.62, 0.88), (0.24, 0.34))  # bubble wrap share, caption width share


def render_dialogue(image, dialogue, caption, plan, kinds=None, rtl=None, font_path=None, reserved=(), type_height=None,
                    safe=None, report=None):
    """Try alternative readable text shapes on fresh copies; never shrink or crop artwork.

    The caption is always in a top corner of the image and no bubble or tail touches it (every lettered
    image: strip panels and full-page splashes). Shapes whose caption covers no protected subject come
    first; when no shape manages that, the one whose caption covers least still keeps its top corner.

    type_height sizes the type as for a panel of that height, so a full-page splash letters like a strip panel.
    Wider shapes suit a calm band; the last, narrow shape (same font size, more lines) suits one calm side
    beside a close-up's face (book_comic/lettering_space.py).

    safe: (left, top, right, bottom) in the panel's px that every caption and bubble pixel stays inside (the page's
    print-safe box, print_safe.PrintSafe.panel_bounds); None is the whole panel. A shape that cannot keep inside it
    is never drawn: the next is tried, and with none left comic_lettering_no_space is raised (the page is redrawn).
    report: when given, gets (kind, (x, y, w, h)) for the caption and each bubble of the shape that was drawn.
    """
    shapes = preferred = SHAPES
    if caption:
        direction = any(is_rtl(t) for t in list(dialogue) + [caption]) if rtl is None else rtl
        heads = _subjects(plan, image.size)
        cover = {shape: _caption_cover(image, caption, heads, direction, font_path, shape[1], type_height, safe)
                 for shape in SHAPES}
        shapes = sorted(SHAPES, key=cover.get)  # stable: equal cover keeps the order above
        preferred = [shape for shape in shapes if cover[shape] == cover[shapes[0]]]
    # Every bubble on its own speaker's side, in any shape that costs the caption nothing; then the best that fits.
    attempts = [(shape, True) for shape in preferred if any(plan.others)] + [(shape, False) for shape in shapes]
    for (wrap_share, caption_width), keep_side in attempts:
        drawn = [] if report is not None else None
        try:
            lettered = _render_dialogue_once(image, dialogue, caption, plan, kinds, rtl, font_path,
                                             reserved, wrap_share, caption_width, type_height, safe, drawn, keep_side)
            if report is not None:
                report.extend(drawn)
            return lettered
        except ValueError as error:
            if str(error) not in ('comic_lettering_no_space', 'comic_lettering_overflow'):
                raise
    raise ValueError('comic_lettering_no_space')
