"""A page with the hero and one listed supporting character (a story-invented companion, text-described only)."""
import json

from PIL import Image

from book_comic.art_check import OTHER_PEOPLE_NOTE, inspect_art
from book_comic.comic_rules import establishing_shot
from book_comic.image_prompts import panel_prompt
from book_comic.preflight import HERO_ONLY_RULE, review_page
from conftest import FakeVision

CAST = {'style': 'clay', 'characters': [
    {'name': 'נועה', 'name_en': 'Hero', 'look': 'teal blazer, short black hair'},
    {'name': 'מאיה', 'name_en': 'Maya', 'look': 'red raincoat, curly grey hair, leather gloves'}]}


def _passing(panels):
    return {'action_continuity': True, 'text_agreement': True, 'design_continuity': True,
            'panels': [{'requirements': r} for r in panels], 'cover_requirements': []}


def test_preflight_names_the_companion_and_masks_only_the_hero():
    script = {'language': 'he', 'cast': CAST, 'cover': {'scene': 'Hero runs.'},
              'panels': [{'scene': 'Hero and Maya kneel by the map.', 'caption': 'נועה ומאיה מחפשות.',
                          'dialogue': [{'speaker': 'Maya', 'text': 'נועה, תראי!'}]}]}
    seen = {}

    def answer(prompt, image):
        seen['prompt'] = prompt
        seen['data'] = json.loads(prompt.split('Storyboard data:\n')[1])
        return _passing([[{'subject': 'Maya', 'attribute': 'pose', 'expected': 'kneeling'}]])

    reviewed = review_page(script, FakeVision(answer), include_cover=False)
    assert HERO_ONLY_RULE not in seen['prompt']
    assert 'The humans shown are Hero and Maya' in seen['prompt']
    assert seen['data']['panels'][0]['caption'] == 'Hero וMaya מחפשות.'  # the companion is never turned into Hero
    assert seen['data']['panels'][0]['dialogue'] == ['Hero, תראי!']
    assert [r['subject'] for r in reviewed['panels'][0]['requirements'] if r['attribute'] == 'pose'] == ['Maya']


def test_preflight_keeps_the_hero_only_rule_for_a_single_character():
    script = {'cast': {'characters': CAST['characters'][:1]}, 'cover': {'scene': ''},
              'panels': [{'scene': 'Hero waits.', 'caption': '', 'dialogue': []}]}
    prompts = []
    review_page(script, FakeVision(lambda p, i: prompts.append(p) or _passing([[]])), include_cover=False)
    assert HERO_ONLY_RULE in prompts[0]


def test_panel_prompt_binds_photo_and_sheet_to_the_hero_only():
    panel = {'scene': 'Medium shot: Hero hands Maya the lantern.', 'characters': ['Hero', 'Maya']}
    prompt = panel_prompt(CAST, panel, 'Hero: teal blazer; Maya: red raincoat, leather gloves', roles=('photo', 'sheet'))
    assert 'The photo and character sheet show Hero only. Draw Maya only from the written description' in prompt
    # Maya's gloves do not drop the hero's bare-hands line, and the line is the hero's alone.
    assert "Hero's hands: bare skin" in prompt


def test_panel_prompt_is_unchanged_for_the_hero_alone():
    panel = {'scene': 'Medium shot: Hero lifts the lantern.', 'characters': ['Hero']}
    prompt = panel_prompt(CAST, panel, 'Hero: teal blazer', roles=('photo', 'sheet'))
    assert 'The photo and character sheet show' not in prompt
    assert 'Hands: bare skin' in prompt


def test_art_check_judges_likeness_on_the_hero_only_when_a_companion_is_listed():
    prompts = []

    def answer(prompt, image):
        prompts.append(prompt)
        return {}

    brief = panel_prompt(CAST, {'scene': 'Medium shot: Hero and Maya talk.', 'characters': ['Hero', 'Maya']},
                         'Hero: teal blazer; Maya: red raincoat', roles=('photo', 'sheet'))
    for context in (brief, 'Characters (draw exactly as described): Hero: teal blazer'):
        try:
            inspect_art(Image.new('RGB', (64, 64)), FakeVision(answer), context=context)
        except Exception:
            pass  # only the question asked matters here
    assert OTHER_PEOPLE_NOTE in prompts[0]
    assert OTHER_PEOPLE_NOTE not in prompts[1]


def test_bubble_planner_is_told_who_is_not_speaking(tmp_path):
    from book_comic.render import PageRenderer, RenderOptions
    from conftest import FakeImages
    from layout.panel_layout import LayoutManager
    panel = {'scene': 'Wide shot: Hero walks to Maya.', 'characters': ['Hero', 'Maya'], 'caption': '',
             'dialogue': [{'speaker': 'Maya', 'text': 'Hi'}]}
    vision = FakeVision(lambda p, i: {'lines': [{'mouth': [500, 500], 'bubble': [500, 200]}], 'protected': []})
    renderer = PageRenderer(CAST, FakeImages([Image.new('RGB', (64, 64), 'white')]), vision,
                            LayoutManager(page_width=400, page_height=600, margin=10, gutter=10), RenderOptions())
    renderer.render_page([panel] * 3, tmp_path / 'page_02.png')
    assert '1. Maya: "Hi"' in vision.prompts[0]
    assert '- Maya: red raincoat' in vision.prompts[0] and '- Hero: teal blazer' in vision.prompts[0]


def test_establishing_shot_ignores_the_two_person_direction():
    scene = 'Extreme long shot: a vast cavern lit by torches. Two people only: Hero and Maya, inside the room.'
    assert establishing_shot(scene) == scene  # "room" sits after the appended direction, so the cavern stays outdoors-scale


def test_a_two_person_panel_still_rejects_unasked_gloves():
    from book_comic.best_draw import unasked_gloves
    panel = {'scene': 'Medium shot: Hero hands Maya the lantern.', 'characters': ['Hero', 'Maya']}
    prompt = panel_prompt(CAST, panel, 'Hero: teal blazer; Maya: red raincoat, leather gloves', roles=('photo', 'sheet'))
    gloved = {'design_mismatch': True, 'corrections': ['Remove the black gloves from Hero\'s hands.']}
    assert unasked_gloves(gloved, prompt)  # the "Hero's hands:" label still marks a bare-hands brief
    # Maya's requested gloves missing, or Maya's own gloves: never the hero's unasked gloves (review 2026-11-28)
    assert not unasked_gloves({'design_mismatch': True, 'corrections': ['Maya is missing her requested leather gloves.']}, prompt)
    assert not unasked_gloves({'design_mismatch': True, 'corrections': ["Make Maya's gloves brown leather, not black."]}, prompt)
    # A correction asking to remove the hero's gloves still counts, however it is phrased.
    for text in ["Draw Hero's hands without gloves.", 'Hero should have bare hands, no gloves.', "Hero needs bare hands: remove the gloves."]:
        assert unasked_gloves({'design_mismatch': True, 'corrections': [text]}, prompt), text


def test_a_companion_hand_is_required_of_the_companion():
    from book_comic.scene_requirements import scene_requirements
    hand = lambda scene: [r for r in scene_requirements(scene, [], ['Hero', 'Maya']) if r['attribute'] == 'hand']
    assert hand('Medium shot: Maya uses her right hand to steady the frame.') == [{'subject': 'Maya', 'attribute': 'hand', 'expected': 'right'}]
    assert hand('Medium shot: Maya watches as Hero lifts the lid with his left hand.') == [{'subject': 'Hero', 'attribute': 'hand', 'expected': 'left'}]
    assert hand('Close-up: Hero turns the key with his right hand.') == [{'subject': 'Hero', 'attribute': 'hand', 'expected': 'right'}]
    # the subject of the clause, not the last name before the hand (review 2026-11-28)
    assert hand('Medium shot: Hero hands Maya the lantern with his right hand.') == []  # two names in the clause: ambiguous
    kept = [{'subject': 'Hero', 'attribute': 'hand', 'expected': 'right'}]  # preflight's own, owner and all
    assert scene_requirements('Medium shot: Hero hands Maya the lantern with his right hand.', kept, ['Hero', 'Maya']) == kept
    assert hand("Close-up: Hero watches Maya's left hand on the rope.") == [{'subject': 'Maya', 'attribute': 'hand', 'expected': 'left'}]
    assert hand('Close-up: a right hand turns the brass key.') == []  # two people listed, no owner named: nothing inferred
    assert [r['subject'] for r in scene_requirements('Close-up: a right hand turns the brass key.', [], ['Hero']) if r['attribute'] == 'hand'] == ['Hero']
    panel = {'scene': 'Medium shot: Maya uses her right hand to steady the frame while Hero watches.', 'characters': ['Hero', 'Maya']}
    prompt = panel_prompt(CAST, panel, 'Hero: teal blazer; Maya: red raincoat', roles=('photo', 'sheet'))
    assert "Use Maya's anatomical right hand" in prompt and "Use Hero's anatomical right hand" not in prompt
