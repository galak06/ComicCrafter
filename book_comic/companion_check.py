"""A close look at the supporting character: their cut-out of a drawn panel against their own sheet.

The whole-panel check let a companion through with another face (production comic 2026-12-24, panel 3): they are a small
part of the picture, and their faults competed with the hero's for three corrections. Here they are cut out, enlarged
and compared alone, part by part, and the code, not the model, decides what fails.
"""

import math
from typing import Callable, Dict, NamedTuple, Optional, Sequence

from PIL import Image

PARTS = {"face": "face and apparent age", "build": "build", "hair": "hair and facial hair", "clothes": "clothes"}
REJECTING = ("face", "hair", "clothes")  # build is a note only: pose and camera distance change how it reads
VERDICTS = ("match", "different", "unclear")
CROP_PX = 1200  # long side of the cut-out sent to the checker
CROP_MARGIN = 0.03  # of the panel, on each side: a box drawn tight must not cut the hair or chin
OBSERVED_CHARS = 120

COMPARE_PROMPT = (
    "Both pictures come from an automatically drawn comic. The FIRST picture is the reference sheet of one character. "
    "The SECOND picture is cut out of a new panel and shows that character; ignore anyone else at its edges. Compare the "
    "character in the second picture with the reference. Ignore pose, expression, lighting, camera distance, background "
    "and lettering. Judge each part separately: " + "; ".join(f"{part} ({what})" for part, what in PARTS.items()) + ". "
    "Clothes are different only for another garment, a missing or added one, or another colour; never for sleeve length, "
    "rolled sleeves, fit, folds, pockets, trim or shade. "
    "Use unclear if the picture does not show enough to tell. Return JSON with exactly these fields: " + ", ".join(PARTS)
    + ', each {"verdict": "match", "different" or "unclear", "observed": one short reason}.'
)


class CompanionSheet(NamedTuple):
    """The supporting character as the panel's brief names them, and the reference URL of their sheet."""
    name: str
    url: str


def valid_box(box: object) -> Optional[list]:
    """[top, left, bottom, right] in thousandths of the picture, or None when the answer is not such a box."""
    if not isinstance(box, list) or len(box) != 4:
        return None
    if not all(isinstance(n, (int, float)) and not isinstance(n, bool) and math.isfinite(n) and 0 <= n <= 1000 for n in box):
        return None
    top, left, bottom, right = box
    return box if top < bottom and left < right else None


def cut_out(art: Image.Image, box: Sequence[float]) -> Image.Image:
    """The box with a small margin, enlarged so its long side is CROP_PX."""
    top, left, bottom, right = (n / 1000 for n in box)
    crop = art.crop((
        int(max(0, left - CROP_MARGIN) * art.width), int(max(0, top - CROP_MARGIN) * art.height),
        math.ceil(min(1, right + CROP_MARGIN) * art.width), math.ceil(min(1, bottom + CROP_MARGIN) * art.height)))
    scale = CROP_PX / max(crop.size)
    return crop.resize((max(1, round(crop.width * scale)), max(1, round(crop.height * scale))), Image.Resampling.LANCZOS)


def check_companion(art: Image.Image, box: Optional[Sequence[float]], sheet: CompanionSheet, ask: Callable) -> Dict:
    """What the comparison adds to the art check's findings: {} when there is nothing to compare or no usable answer.

    A clear difference in a REJECTING part is a (soft) design mismatch with its own correction, outside the general
    check's three. An unclear part never fails. ask(prompt, images) returns the checker's JSON, or None."""
    if box is None:
        return {}
    answer = ask(COMPARE_PROMPT, [sheet.url, cut_out(art, box)])
    checks = {part: row for part in PARTS if (row := _valid_row(answer, part))}
    if not checks:
        return {}
    wrong = [part for part in REJECTING if checks.get(part, {}).get("verdict") == "different"]
    if not wrong:
        return {"companion_checks": checks}
    return {"companion_checks": checks, "design_mismatch": True, "companion_correction": _correction(sheet.name, wrong, checks)}


def _valid_row(answer: object, part: str) -> Optional[Dict]:
    row = answer.get(part) if isinstance(answer, dict) else None
    if not isinstance(row, dict) or row.get("verdict") not in VERDICTS:
        return None
    return {"verdict": row["verdict"], "observed": " ".join(str(row.get("observed") or "").split())[:OBSERVED_CHARS]}


def _correction(name: str, wrong: Sequence[str], checks: Dict) -> str:
    parts = " and ".join(PARTS[part] for part in wrong)
    seen = "; ".join(checks[part]["observed"] for part in wrong if checks[part]["observed"])
    return f"Draw {name} with exactly the {parts} of the supporting character sheet." + (f" Wrong last time: {seen}" if seen else "")
