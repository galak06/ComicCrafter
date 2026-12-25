"""RenderOptions.supporting_sheet_path: the companion's own sheet, drawn once and sent only where they appear. Fake clients."""
import pytest
from PIL import Image

from book_comic.art_check import SUPPORTING_SHEET_NOTE
from book_comic.comic_rules import ANATOMY_RULE, SUPPORTING_SHEET_MARK, other_people_rule
from book_comic.image_prompts import describe_references, sheet_prompt
from book_comic.render import PageRenderer, RenderOptions
from book_comic.revise import revision_prompt
from conftest import FakeImages, FakeVision
from layout.panel_layout import LayoutManager

CAST = {'style': 'clay', 'characters': [
    {'name': 'נועה', 'name_en': 'Hero', 'look': 'teal blazer, short black hair'},
    {'name': 'מאיה', 'name_en': 'Maya', 'look': 'red raincoat, curly grey hair'}]}
SMALL = LayoutManager(page_width=400, page_height=600, margin=10, gutter=10)
ALONE = {'scene': 'Medium shot: Hero reads.', 'characters': ['Hero']}
BOTH = {'scene': 'Medium shot: Hero and Maya talk.', 'characters': ['Hero', 'Maya']}
CLEAN = {'has_text': False, 'bad_anatomy': False, 'identity_mismatch': False, 'design_mismatch': False, 'scene_mismatch': False, 'head_top': 400}
BUBBLE = {'lines': [{'mouth': [500, 300], 'bubble': [300, 60]}], 'protected': []}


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


def test_the_two_sheets_keep_separate_rejected_files(tmp_path):
    rejected, seen = tmp_path / 'rejected', {}

    def first_draw_of_each_sheet_has_text(p, i):
        if 'three-quarter pose' not in p:
            return dict(CLEAN)
        who = 'Maya' if 'Character: Maya' in p else 'Hero'
        seen[who] = seen.get(who, 0) + 1
        return {**CLEAN, 'has_text': seen[who] == 1, 'text_prominent': seen[who] == 1}

    render(tmp_path, [BOTH], answer=first_draw_of_each_sheet_has_text, sheet_path=tmp_path / 'hero.png',
           supporting_sheet_path=tmp_path / 'supporting.png', rejected_dir=rejected)
    assert {'sheet_p0_d1.png', 'supporting_sheet_p0_d1.png'} <= {f.name for f in rejected.glob('*.png')}


def test_a_stray_space_in_the_companion_name_still_matches(tmp_path):
    cast = {**CAST, 'characters': [CAST['characters'][0], {**CAST['characters'][1], 'name_en': 'Maya '}]}
    path = tmp_path / 'supporting.png'
    render(tmp_path, [BOTH], cast=cast, supporting_sheet_path=path)
    assert path.exists()


def test_no_sheet_describes_every_other_character():
    rule = other_people_rule('Hero', ['Maya'])
    assert 'Draw Maya only from the written description' in rule and 'Reference image' not in rule


def test_the_supporting_sheet_is_bound_to_its_image_and_only_the_others_are_described():
    rule = other_people_rule('Hero', ['Maya', 'Omer'], ('Maya', 3))
    assert 'Reference image 3 is the supporting character sheet of Maya' in rule
    assert 'Draw Omer only from the written description' in rule and 'Draw Maya only' not in rule


def test_the_sheet_line_needs_the_companion_in_the_panel():
    rule = other_people_rule('Hero', ['Omer'], ('Maya', 3))
    assert 'Reference image' not in rule and 'Draw Omer only' in rule


def test_no_other_characters_means_no_rule():
    assert other_people_rule('Hero', [], ('Maya', 3)) == ''


def test_a_companion_without_an_english_name_does_not_fail_the_page(tmp_path):
    cast = {**CAST, 'characters': [CAST['characters'][0], {'name': 'מאיה', 'look': 'red raincoat'}]}
    path = tmp_path / 'supporting.png'
    render(tmp_path, [BOTH], cast=cast, supporting_sheet_path=path)
    assert not path.exists()


def test_a_stray_space_in_the_companion_name_keeps_the_written_look_in_the_panel(tmp_path):
    cast = {**CAST, 'characters': [CAST['characters'][0], {**CAST['characters'][1], 'name_en': 'Maya '}]}
    calls, _ = render(tmp_path, [BOTH], cast=cast)
    assert any('red raincoat, curly grey hair' in c['prompt'] for c in calls)


def test_the_prompt_names_the_main_sheet_only_when_a_companion_sheet_is_attached():
    assert 'the character sheet fixes' in describe_references(['photo', 'sheet'])
    assert "the main character's sheet fixes" in describe_references(['photo', 'sheet', 'supporting'])


@pytest.mark.parametrize('panel', [
    {**ALONE, 'dialogue': [{'text': 'שלום'}]},
    {**ALONE, 'characters': ['Hero', ' ']},
], ids=['no speaker', 'blank character'])
def test_a_companion_without_an_english_name_is_never_looked_up_by_a_blank_name(tmp_path, panel):
    cast = {**CAST, 'characters': [CAST['characters'][0], {'name': 'מאיה', 'look': 'red raincoat'}]}
    calls, _ = render(tmp_path, [panel], answer=lambda p, i: {**CLEAN, **BUBBLE}, cast=cast)
    assert all('red raincoat' not in c['prompt'] for c in calls)


def test_the_prompt_does_not_name_a_main_sheet_that_is_not_attached():
    assert "the main character's sheet" not in describe_references(['photo', 'supporting'])


def named(hero, companion):
    """CAST with these two English names."""
    return {**CAST, 'characters': [{**c, 'name_en': n} for c, n in zip(CAST['characters'], (hero, companion))]}


def test_stray_spaces_in_the_cast_names_never_set_a_character_against_themselves(tmp_path):
    cast = named('Hero ', 'Maya ')
    panel = {**BOTH, 'dialogue': [{'speaker': 'Maya', 'text': 'שלום'}]}
    calls, vision = render(tmp_path, [panel], answer=lambda p, i: {**CLEAN, **BUBBLE}, cast=cast)
    planner = next(p for p in vision.prompts if '1. Maya: ' in p)
    assert planner.count('\n- Maya: ') == 1 and planner.count('\n- Hero: ') == 1  # one entry each, spaces or not
    assert 'Draw Maya only from the written description' in calls[0]['prompt']  # never "Draw Hero and Maya"
    assert cast == named('Hero ', 'Maya ')  # the caller's cast is not changed


@pytest.mark.parametrize('name', [None, '', ' '])
def test_a_main_character_without_an_english_name_is_refused_before_any_image_call(tmp_path, name):
    images = FakeImages([Image.new('RGB', (64, 64), 'white')])
    with pytest.raises(ValueError, match='comic_cast_invalid'):
        render(tmp_path, [ALONE], images=images, cast=named(name, 'Maya'))
    assert images.calls == []


def test_a_null_speaker_is_a_line_with_no_speaker(tmp_path):
    def planner_prompts(line):
        return render(tmp_path, [{**BOTH, 'dialogue': [line]}], answer=lambda p, i: {**CLEAN, **BUBBLE})[1].prompts
    assert planner_prompts({'speaker': None, 'text': 'שלום'}) == planner_prompts({'text': 'שלום'})


@pytest.mark.parametrize('flag', ['identity_mismatch', 'design_mismatch'])
def test_a_revision_matches_each_character_to_their_own_references(flag):
    request = revision_prompt('brief', {**CLEAN, flag: True}).split('The original brief')[0]
    assert 'their own references or written description' in request
    assert 'leave characters that are already right unchanged' in request
    assert 'the character sheet' not in request and "the character's" not in request  # would read as the main character's


def test_the_companion_sheet_applies_the_human_rules_only_to_a_person():
    hero, maya = CAST['characters']
    prompt = sheet_prompt(CAST, maya)
    human, animal = prompt.index('If the description is of a person'), prompt.index('If it is of an animal')
    for rule in ('footwear is visible', 'Hands: bare skin', ANATOMY_RULE):
        assert prompt.count(rule) == 1 and human < prompt.index(rule) < animal
    assert 'natural anatomy' in prompt[animal:]
    assert 'If the description is of a person' not in sheet_prompt(CAST, hero)
