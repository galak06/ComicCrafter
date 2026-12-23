"""RenderOptions.supporting_sheet_path: the companion's own sheet, drawn once and sent only where they appear. Fake clients."""
import pytest
from PIL import Image

from book_comic.art_check import SUPPORTING_SHEET_NOTE
from book_comic.comic_rules import SUPPORTING_SHEET_MARK
from book_comic.render import PageRenderer, RenderOptions
from conftest import FakeImages, FakeVision
from layout.panel_layout import LayoutManager

CAST = {'style': 'clay', 'characters': [
    {'name': 'נועה', 'name_en': 'Hero', 'look': 'teal blazer, short black hair'},
    {'name': 'מאיה', 'name_en': 'Maya', 'look': 'red raincoat, curly grey hair'}]}
SMALL = LayoutManager(page_width=400, page_height=600, margin=10, gutter=10)
ALONE = {'scene': 'Medium shot: Hero reads.', 'characters': ['Hero']}
BOTH = {'scene': 'Medium shot: Hero and Maya talk.', 'characters': ['Hero', 'Maya']}
CLEAN = {'has_text': False, 'bad_anatomy': False, 'identity_mismatch': False, 'design_mismatch': False, 'scene_mismatch': False, 'head_top': 400}


def is_sheet(call):
    return 'three-quarter pose' in call['prompt']


def render(tmp_path, panels, answer=lambda p, i: dict(CLEAN), images=None, cast=CAST, **options):
    images = images or FakeImages([Image.new('RGB', (64, 64), 'white')])
    vision = FakeVision(answer)
    Image.new('RGB', (64, 96), 'green').save(tmp_path / 'character.png')
    base = dict(photo='data:photo', sheet_path=tmp_path / 'character.png', chain_panels=True, check_art=True, fail_on_image_error=True)
    PageRenderer(cast, images, vision, SMALL, RenderOptions(**{**base, **options})).render_page(panels, tmp_path / 'page_01.png')
    return images.calls, vision


def test_the_sheet_is_drawn_once_without_the_photo_and_sent_only_where_the_character_appears(tmp_path):
    path = tmp_path / 'supporting.png'
    calls, vision = render(tmp_path, [ALONE, BOTH, BOTH], supporting_sheet_path=path)
    assert [is_sheet(c) for c in calls] == [False, True, False, False] and path.exists()
    alone, sheet, second, third = calls
    assert sheet['references'] == [] and 'red raincoat' in sheet['prompt'] and 'teal blazer' not in sheet['prompt']
    assert 'no facial hair, bag' in sheet['prompt']  # an invented detail would fight the written look in every panel
    assert [len(c['references']) for c in (alone, second, third)] == [2, 4, 4]  # photo, sheet (+ supporting, previous)
    assert SUPPORTING_SHEET_MARK not in alone['prompt']
    for call in (second, third):
        assert 'The photo and character sheet show Hero only.' in call['prompt']
        assert f'Reference image 3 {SUPPORTING_SHEET_MARK} Maya, who is not Hero' in call['prompt']
        assert 'only from the written description' not in call['prompt']
        assert call['references'][2].startswith('data:image/jpeg')
    assert [SUPPORTING_SHEET_NOTE in p for p in vision.prompts if 'FIRST attached image' in p] == [False, False, True, True]
    again, _ = render(tmp_path, [BOTH] * 3, supporting_sheet_path=path)  # the next page reuses the file
    assert not any(is_sheet(c) for c in again) and len(again[0]['references']) == 3


@pytest.mark.parametrize('panels', [[ALONE] * 3, [ALONE]])
def test_a_page_without_the_character_draws_no_sheet_and_is_unchanged(tmp_path, panels):
    path = tmp_path / 'supporting.png'
    with_option, _ = render(tmp_path, panels, supporting_sheet_path=path)
    assert not path.exists()
    assert with_option == render(tmp_path, panels)[0]


def test_a_cast_of_one_never_draws_a_sheet(tmp_path):
    path = tmp_path / 'supporting.png'
    calls, _ = render(tmp_path, [BOTH] * 3, cast={**CAST, 'characters': CAST['characters'][:1]}, supporting_sheet_path=path)
    assert len(calls) == 3 and not path.exists()


class SheetFails(FakeImages):
    def generate_image(self, prompt, **kwargs):
        if 'three-quarter pose' in prompt:
            self.calls.append({'prompt': prompt, 'sheet': True})
            raise RuntimeError('provider down')
        return super().generate_image(prompt, **kwargs)


def test_a_failed_sheet_is_tried_once_and_the_page_is_drawn_from_the_written_look(tmp_path):
    path = tmp_path / 'supporting.png'
    calls, _ = render(tmp_path, [BOTH] * 3, images=SheetFails([Image.new('RGB', (64, 64), 'white')]), supporting_sheet_path=path)
    assert [bool(c.get('sheet')) for c in calls] == [True, False, False, False] and not path.exists()
    assert calls[1:] == render(tmp_path, [BOTH] * 3)[0]  # word for word today's requests


def test_a_rejected_sheet_falls_back_and_never_fails_the_page(tmp_path):
    path = tmp_path / 'supporting.png'
    bad_sheet = lambda p, i: {**CLEAN, 'has_text': 'three-quarter pose' in p, 'text_prominent': True}
    calls, _ = render(tmp_path, [BOTH] * 3, answer=bad_sheet, supporting_sheet_path=path)
    assert len(calls) == 6 and not path.exists()  # three sheet draws, three panels
    assert all(SUPPORTING_SHEET_MARK not in c['prompt'] for c in calls)


def test_an_unreadable_sheet_file_falls_back(tmp_path):
    path = tmp_path / 'supporting.png'
    path.write_bytes(b'not a png')
    assert render(tmp_path, [BOTH] * 3, supporting_sheet_path=path)[0] == render(tmp_path, [BOTH] * 3)[0]
