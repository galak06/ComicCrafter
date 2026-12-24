"""Draw comic pages from page scripts using ComicCrafter's image, layout and lettering code."""

import base64
import logging
import math
import json
from io import BytesIO
from pathlib import Path
from typing import Dict, List, Optional

from PIL import Image, ImageOps, ImageDraw
from PIL.PngImagePlugin import PngInfo

from book_comic.comic_rules import companion, establishing_shot, with_clean_names
from book_comic.scene_requirements import scene_requirements
from book_comic.sfx import letter_sfx, sfx_text
from book_comic.art_check import ArtCheckError, draw_checked, request_art
from book_comic.rejected_art import RejectedArtSaver
from book_comic.companion_check import CompanionSheet
from book_comic.framing import framing_block
from book_comic.print_safe import as_print_safe, check_page, lettering_box
from book_comic.image_prompts import NO_TEXT, panel_prompt, sheet_prompt  # noqa: F401  (NO_TEXT re-exported)
from book_comic.revise import data_url
from book_comic.render_options import RenderOptions, palette_reference  # noqa: F401  (RenderOptions re-exported)
from generation.openrouter_image_client import OpenRouterImageClient, closest_aspect_ratio
from generation.vision_client import VisionClient
from layout.bubble_planner import plan_bubbles
from layout.captions import NOTE_SIZE, draw_note, note_corner, text_box
from layout.comic_bubbles import head_box, is_rtl, render_dialogue
from layout.lettering import overlap_area
from layout.panel_layout import LayoutManager, LayoutType

logger = logging.getLogger(__name__)

# Print comic page: 6.625 x 10.25 in trim plus 0.125 in bleed per edge = 6.875 x 10.5 in, at 300 DPI
PRINT_DPI = 300
PRINT_PAGE_SIZE = (math.ceil(6.875 * PRINT_DPI), math.ceil(10.5 * PRINT_DPI))  # (2063, 3150)
RTL_LANGUAGES = {"he", "ar", "fa", "ur", "yi"}
# A page is one full-page splash panel or a three-panel vertical strip
PAGE_LAYOUTS = {1: LayoutType.FULL_PAGE, 3: LayoutType.VERTICAL_STRIP}


def image_url(image: Image.Image) -> str:
    """PNG data URL for a reference image."""
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def print_layouts() -> LayoutManager:
    """Layout manager for the print comic page size."""
    return LayoutManager(page_width=PRINT_PAGE_SIZE[0], page_height=PRINT_PAGE_SIZE[1])


class PageRenderer:
    """Renders one page per script and tracks image and vision spend."""

    def __init__(
        self,
        cast: Dict,
        images: Optional[OpenRouterImageClient] = None,
        vision: Optional[VisionClient] = None,
        layouts: Optional[LayoutManager] = None,
        options: Optional[RenderOptions] = None,
    ):
        self.cast = with_clean_names(cast)  # a bad cast fails here, before any image call
        self.looks = {c["name_en"].lower(): c for c in self.cast["characters"] if c["name_en"]}
        self.images = images or OpenRouterImageClient()
        self.vision = vision or VisionClient()
        self.layouts = layouts or LayoutManager()
        self.options = options or RenderOptions()
        self._sheet: Optional[str] = None
        self._supporting: Optional[str] = None
        self._supporting_tried = False
        self._previous: Optional[Image.Image] = None
        self.prop_anchors = {}
        self.audit = []
        self.current_stage = "unknown"
        self.current_panel = None
        self._diagnostic_start = 0
        self.lettering_checks = set()
        self.print_safe = as_print_safe(self.options.print_safe)  # a bad override fails here, before any image call
        # Every lettered element of the last page drawn: {"kind", "page", "box_px": [x, y, w, h]} in page px.
        self.lettering_boxes: List[Dict] = []
        # Only the characters' own (private) names are kept out of saved reasons. The role names ("Hero") and the
        # story's prop names are in almost every observation; blocking them left most rejections without a reason.
        names = [c["name"] for c in cast.get("characters", []) if isinstance(c.get("name"), str) and c.get("name") != c.get("name_en")]
        self.rejected = RejectedArtSaver(self.options.rejected_dir, names)

    def failure_diagnostic(self, cover=False):
        """Only fixed identifiers and scalar fields may leave private attempt diagnostics."""
        flags = ("has_text", "bad_anatomy", "identity_mismatch", "design_mismatch", "scene_mismatch",
                 "requirement_mismatch", "prop_mismatch", "prop_shape_mismatch")
        stage = "cover" if cover else self.current_stage
        report = self.audit[-1] if len(self.audit) > self._diagnostic_start else {}
        if cover and report.get("kind") != "cover":
            report = {}
        checks = report.get("checks", {}) if stage in ("sheet", "panel", "cover") else {}
        failed = [key for key in flags if checks.get(key) is True]
        unchecked = [key for key in flags if key in checks and checks[key] is None]
        if stage == 'lettering':
            failed += [key for key in ('lettering_space', 'lettering_overflow') if key in self.lettering_checks]
            unchecked += ['lettering_plan'] if 'lettering_plan' in self.lettering_checks else []
        return {"stage": stage, "panel": self.current_panel if stage in ("panel", "lettering") else None,
                "failedChecks": failed, "uncheckedChecks": unchecked}

    @property
    def total_cost(self) -> float:
        return self.images.total_cost + self.vision.total_cost

    def _character(self, name: str) -> Dict:
        return self.looks.get(name.strip().lower(), {"name_en": name, "look": ""})

    def _rtl(self, texts: List[str]) -> bool:
        """Reading direction: cast["language"] when set, else detected from the text."""
        language = (self.cast.get("language") or "").lower()
        return language in RTL_LANGUAGES if language else any(is_rtl(t) for t in texts)

    def _art(self, prompt: str, references: List[str], aspect_ratio: str, size=None, requirements=(), framing="", palette=(),
             companion_sheet: Optional[CompanionSheet] = None) -> Image.Image:
        """palette: the palette reference, drawn from (after the other references) but never checked against.
        companion_sheet: the supporting character's sheet when this panel lists them, for their own check."""
        if self.options.check_art:
            return draw_checked(self.images, self.vision, prompt, references, aspect_ratio, size=size, framing=framing, draw_only=palette,
                                requirements=requirements, props=self.cast.get("props", []), anchors=self.prop_anchors, audit=self.audit,
                                on_reject=self.rejected.hook("panel", self.current_panel or 0), fallback=True,
                                on_select=self.rejected.select_hook("panel", self.current_panel or 0),
                                companion=companion_sheet)
        return request_art(self.images, prompt, [*references, *palette], aspect_ratio)

    def _draw_sheet(self, character: Dict, references: List[str], stage: str = "sheet") -> Image.Image:
        """One character's sheet; references: the photo for the main character, none for anyone else.
        stage names its rejected draws, so two sheets in one panel keep separate files."""
        prompt = sheet_prompt(self.cast, character, ["photo"] if references else [])
        if self.options.check_art:
            # strict_text: glyphs baked into the sheet would be copied into every panel, so even faint ones redraw.
            return draw_checked(self.images, self.vision, prompt, references, "2:3", audit=self.audit,
                                on_reject=self.rejected.hook(stage), strict_text=True)
        return request_art(self.images, prompt, references, "2:3")

    def _ensure_sheet_file(self, path, character: Dict, references: List[str], stage: str) -> None:
        """Draw and save a character's sheet at path, unless the file is already there. A failed draw raises."""
        if Path(path).exists():
            return
        self.current_stage = "sheet"
        self._diagnostic_start = len(self.audit)
        self._draw_sheet(character, references, stage).save(path, format="PNG")

    def character_sheet(self) -> Optional[str]:
        """Data URL of the main character's sheet, drawn on first use when options.sheet_path is set."""
        path = self.options.sheet_path
        if self._sheet or not path:
            return self._sheet
        references = [self.options.photo] if self.options.photo else []
        try:
            self._ensure_sheet_file(path, self.cast["characters"][0], references, "sheet")
        except Exception as e:
            if self.options.fail_on_image_error or isinstance(e, ArtCheckError):
                raise
            logger.warning(f"Character sheet failed; drawing panels without it: {e}")
            return None
        with Image.open(path) as sheet:
            try:
                stored = json.loads(sheet.info.get("comic_prop_anchors", "{}"))
                names = {p["name"] for p in self.cast.get("props", [])}
                if isinstance(stored, dict):
                    self.prop_anchors.update({k: v for k, v in stored.items() if k in names and isinstance(v, str) and len(v) <= 600})
            except (ValueError, TypeError):
                pass
            self._sheet = image_url(sheet.convert("RGB"))
        return self._sheet

    def supporting_sheet(self, panel: Dict) -> Optional[str]:
        """Reference URL of the supporting character's sheet, for a panel that lists them. None: the panel does
        without it (no path, no companion name, or they are not in the panel)."""
        name = ((companion(self.cast) or {}).get("name_en") or "").strip().lower()
        listed = [n.strip().lower() for n in panel.get("characters") or []]
        if not self.options.supporting_sheet_path or not name or name not in listed:
            return None
        return self._companion_sheet_url()

    def _companion_sheet_url(self) -> Optional[str]:
        """The companion's sheet, drawn or read once per renderer. Never raises: a comic is not lost over this sheet,
        and a failed one is not tried again; the panels then draw the companion from the written look."""
        if not self._supporting_tried:
            self._supporting_tried = True
            try:
                self._supporting = self._read_companion_sheet()
            except Exception as e:
                logger.warning(f"Supporting character sheet failed; drawing them from the written look: {type(e).__name__}")
        return self._supporting

    def _read_companion_sheet(self) -> str:
        path = self.options.supporting_sheet_path
        self._ensure_sheet_file(path, companion(self.cast), [], "supporting_sheet")
        with Image.open(path) as sheet:
            # JPEG at reference size, not the main sheet's PNG: this sheet is one more image in every panel that
            # lists the companion, so it stays small.
            return data_url(sheet)

    def _image_prompt(self, panel: Dict, roles: tuple = (), splash: bool = False, size: Optional[tuple] = None) -> str:
        people = "; ".join(
            f"{c['name_en']}: {c['look']}" for c in map(self._character, panel.get("characters", []))
        )
        return panel_prompt({**self.cast, "prop_anchors": self.prop_anchors}, panel, people, roles, splash=splash, size=size)

    def _draw_panel(self, panel: Dict, size: tuple, splash: bool = False) -> Image.Image:
        roles, references = [], []
        supporting = self.supporting_sheet(panel)
        for role, url in (("photo", self.options.photo), ("sheet", self.character_sheet()),
                          ("supporting", supporting)):
            if url:
                roles.append(role)
                references.append(url)
        if self.options.chain_panels and self._previous is not None:
            roles.append("previous")
            references.append(image_url(self._previous))
        # Last, so the other references keep their numbers; kept apart because the check must not compare against it.
        palette = [url for url in [palette_reference(self.options.style_ref)] if url]
        roles += ["palette"] * len(palette)
        requirements = scene_requirements(panel["scene"], panel.get("requirements", []), panel.get("characters") or ())
        self.current_stage = "panel"
        self._diagnostic_start = len(self.audit)
        try:
            framing = framing_block(self.cast, panel, requirements)
            art = self._art(self._image_prompt(panel, tuple(roles), splash, size), references, closest_aspect_ratio(*size), size=size,
                            requirements=requirements, framing=framing, palette=palette,
                            companion_sheet=CompanionSheet(companion(self.cast)["name_en"], supporting) if supporting else None)
            for prop in art.info.get("comic_verification", {}).get("prop_checks", []):
                if prop["visible"]:
                    self.prop_anchors.setdefault(prop["name"], prop["observed"])
            return ImageOps.fit(art, size, Image.Resampling.LANCZOS)
        except Exception as e:
            if self.options.fail_on_image_error or isinstance(e, ArtCheckError):
                raise
            logger.warning(f"Panel image failed, using a gray placeholder: {e}")
            return Image.new("RGB", size, (200, 200, 200))

    def _letter(self, image: Image.Image, panel: Dict, type_height: Optional[int] = None, safe=None,
                report: Optional[List] = None) -> Image.Image:
        """Caption, bubbles, note and sound effect; type_height sizes the type as for a panel that tall (default: the art's).

        safe: (left, top, right, bottom) in the art's px every lettered pixel stays inside (render_page passes the
        print-safe box mapped into the panel); None is the whole panel. report, when given, gets (kind, (x, y, w, h))
        for every element drawn."""
        self.lettering_checks = set()
        found: List = []
        dialogue = [d for d in panel.get("dialogue", []) if d.get("text")]
        caption = panel.get("caption", "")
        note = panel.get("note", "")
        sfx = sfx_text(panel.get("sfx"))
        if not dialogue and not caption and not note:  # a sound effect alone: one planning call, never a failure
            if not sfx:
                return image
            lettered = letter_sfx(self, image, image, sfx, self._rtl([sfx]), type_height, None, safe, found)
            if report is not None:
                report.extend(found)
            return lettered

        texts = [d["text"] for d in dialogue]
        kinds = [d.get("bubble") or "speech" for d in dialogue]
        rtl = self._rtl(texts + [caption, note, sfx])
        # Telling the vision model what each speaker looks like keeps tails on the right character
        speakers = [
            f"{c['name_en']} ({c['look'][:160]})" for c in (self._character(d.get("speaker") or "") for d in dialogue)
        ]
        # With two people in the picture, name who is not speaking too: in a wide shot the planner put the tail of a
        # companion's line on the hero (2026-11-26 two-character run, panel 1).
        visible = [self._character(n) for n in panel.get("characters") or []]
        if len(visible) > 1:
            speakers = [
                s + "".join(f", not {o['name_en']} ({o['look'][:60]})" for o in visible
                            if o["name_en"].lower() != (d.get("speaker") or "").strip().lower())
                for s, d in zip(speakers, dialogue)
            ]
        reserved = [note_corner(rtl)] if note else []
        font = self.options.font_path
        for precise in (False, True):
            plan = plan_bubbles(image, list(zip(speakers, texts)), bool(caption), rtl,
                                vision=self.vision, reserved_corners=reserved, precise=precise, **({"sfx": sfx} if sfx else {}))
            if plan is None or not plan.protected_checked:
                self.lettering_checks.add('lettering_plan')
                continue
            found = []
            try:
                reserved_boxes = []
                if note:
                    note_size = max(14, int((type_height or image.height) * NOTE_SIZE))
                    box = text_box(ImageDraw.Draw(image), image.size, note, note_size, note_corner(rtl), font, dry=True, safe=safe)
                    subjects = [(int(x * image.width), int(y * image.height), int(w * image.width), int(h * image.height))
                                for x, y, w, h in plan.protected]
                    subjects += [head_box(p, image.size) for p in plan.speakers if p]
                    if any(overlap_area(box, subject) for subject in subjects):
                        raise ValueError("comic_lettering_no_space")
                    reserved_boxes.append(box)
                lettered = render_dialogue(image, texts, caption, plan, kinds=kinds, rtl=rtl, font_path=font,
                                           reserved=reserved_boxes, type_height=type_height, safe=safe, report=found)
                lettered = draw_note(lettered, note, rtl=rtl, font_path=font, type_height=type_height, safe=safe, report=found)
                if sfx:
                    lettered = letter_sfx(self, image, lettered, sfx, rtl, type_height, plan, safe, found)
                if report is not None:
                    report.extend(found)
                return lettered
            except ValueError as error:
                if str(error) not in ("comic_lettering_no_space", "comic_lettering_overflow"):
                    raise
                self.lettering_checks.add('lettering_overflow' if str(error) == 'comic_lettering_overflow' else 'lettering_space')
        raise ValueError("comic_lettering_no_space")

    def render_page(self, panels: List[Dict], path: Path, page: Optional[int] = None) -> Path:
        """Draw, letter and compose one page. Unlettered art is kept as art_<page>_<n>.png beside it.

        Three panels make a vertical strip. One panel is a full-page splash: one portrait image filling the
        strip's outer frame, lettered with at most one caption and one bubble at a strip panel's type size.

        Every lettered pixel stays inside the print-safe box (options.print_safe). Afterwards self.lettering_boxes
        holds each lettered element as {"kind": caption|balloon|note|sfx, "page": page, "box_px": [x, y, w, h]}
        in page px (README, Lettering boxes). A box found outside the safe box raises comic_lettering_overflow.
        """
        self.lettering_boxes = []
        if len(panels) not in PAGE_LAYOUTS:
            raise ValueError(f"comic_page_panel_count: a page has 1 (full-page splash) or 3 panels, got {len(panels)}")
        splash = len(panels) == 1
        if splash and len([d for d in panels[0].get("dialogue", []) if d.get("text")]) > 1:
            raise ValueError("comic_splash_lettering: a full-page splash takes at most one caption and one bubble")
        layout = self.layouts.create_layout(PAGE_LAYOUTS[len(panels)], num_panels=len(panels))
        # A splash is lettered at the size of a strip panel so its type matches the other pages
        type_height = self.layouts.create_layout(LayoutType.VERTICAL_STRIP, num_panels=3)[0].get_content_area()[3] \
            if splash else None
        images = []
        self._previous = None
        for number, (panel, slot) in enumerate(zip(panels, layout), 1):
            panel = {**panel, "scene": establishing_shot(panel["scene"])}
            self.current_panel = number
            size = tuple(slot.get_content_area()[2:])
            art = self._draw_panel(panel, size, splash)
            art.save(path.parent / f"art_{path.stem}_{number}.png", format="PNG")
            self._previous = art
            self.current_stage = "lettering"
            cx, cy = slot.get_content_area()[:2]
            safe = self.print_safe.panel_bounds((self.layouts.page_width, self.layouts.page_height), (cx, cy), size)
            found: List = []
            images.append(self._letter(art, panel, type_height, safe, found))
            self.lettering_boxes += [lettering_box(kind, page, (x + cx, y + cy, w, h)) for kind, (x, y, w, h) in found]

        if self.options.sheet_path and Path(self.options.sheet_path).exists() and self.prop_anchors:
            with Image.open(self.options.sheet_path) as sheet:
                metadata = PngInfo()
                metadata.add_text("comic_prop_anchors", json.dumps(self.prop_anchors))
                saved = sheet.convert("RGB")
            saved.save(self.options.sheet_path, format="PNG", pnginfo=metadata)
        bounds = self.print_safe.page_bounds((self.layouts.page_width, self.layouts.page_height))
        if check_page(self.lettering_boxes, bounds) is not None:  # never printed unsafe: the page is drawn again
            raise ValueError("comic_lettering_overflow")
        composed = self.layouts.compose_page(panels=images, layout=layout)
        dpi = {"dpi": (self.options.dpi, self.options.dpi)} if self.options.dpi else {}
        composed.save(path, format="PNG", optimize=True, **dpi)
        logger.info(f"Saved page {path}")
        return path


def save_pdf(pages: List[Path], path: Path) -> Path:
    """Bundle page images into one PDF, in the given order."""
    images = [Image.open(p).convert("RGB") for p in pages]
    images[0].save(path, save_all=True, append_images=images[1:], resolution=300)
    return path
