"""book_comic.companion_check: the supporting character, cut out of a panel and compared with their sheet. Fake clients."""
import pytest
from PIL import Image

from book_comic.art_check import CHECK_CALLS, draw_checked
from book_comic.comic_rules import other_people_rule
from book_comic.companion_check import COMPARE_PROMPT, CROP_PX, CompanionSheet, check_companion, cut_out, valid_box
from book_comic.rejected_art import failed_checks, failure_reasons
from book_comic.revise import REVISE_MARK
from conftest import FakeImages, FakeVision
from test_supporting_sheet import ALONE, BOTH, CLEAN, render

SHEET = CompanionSheet('Maya', 'data:sheet')
BOX = [100, 500, 900, 700]
BRIEF = 'A bakery. ' + other_people_rule('Hero', ['Maya'], ('Maya', 3))
REFERENCES = ['data:photo', 'data:hero', SHEET.url]


def verdicts(**parts):
    """The comparison's answer: every part matches except the ones given."""
    return {part: {'verdict': parts.get(part, 'match'), 'observed': f'{part} seen'} for part in ('face', 'build', 'hair', 'clothes')}


def draw(comparisons, checks=None, box=BOX):
    """draw_checked over fake clients; comparisons answers each close check in turn, checks each whole-panel check."""
    comparisons, checks, rejected = iter(comparisons), iter(checks or [{}] * 3), []

    def answer(prompt, image):
        if prompt == COMPARE_PROMPT:
            return next(comparisons)
        return {**CLEAN, 'companion_box': box, 'corrections': [], **next(checks)}

    images, vision, audit = FakeImages([Image.new('RGB', (200, 300), 'white')]), FakeVision(answer), []
    art = draw_checked(images, vision, BRIEF, REFERENCES, '2:3', companion=SHEET, fallback=True, audit=audit,
                       on_reject=lambda draw, art, found, *rest: rejected.append(found))
    return art, images.calls, vision.prompts, rejected, audit


@pytest.mark.parametrize('part', ['face', 'hair', 'clothes'])
def test_a_clear_difference_fails_the_draw_and_a_match_passes_the_next(part):
    _, calls, prompts, rejected, audit = draw([verdicts(**{part: 'different'}), verdicts()])
    assert len(calls) == 2 and prompts.count(COMPARE_PROMPT) == 2
    assert failed_checks(rejected[0]) == ['design_mismatch'] and f'{part} seen' in rejected[0]['companion_correction']
    assert [r['accepted'] for r in audit] == [False, True]


@pytest.mark.parametrize('answer', [verdicts(build='different'), verdicts(face='unclear', hair='unclear', clothes='unclear')])
def test_build_is_only_a_note_and_an_unclear_part_never_fails(answer):
    art, calls, _, rejected, _ = draw([answer])
    assert len(calls) == 1 and not rejected
    assert art.info['comic_verification']['companion_checks'] == answer


def test_the_redraw_starts_from_the_sheet_without_the_rejected_picture():
    _, calls, *_ = draw([verdicts(face='different'), verdicts()])
    assert calls[1]['references'] == REFERENCES and REVISE_MARK not in calls[1]['prompt']
    assert 'Draw Maya with exactly the face and apparent age of the supporting character sheet' in calls[1]['prompt']


def test_the_correction_is_added_to_the_general_checks_three():
    hero = {'scene_mismatch': True, 'corrections': ['Open the door.', 'Raise the key.', 'Turn the lamp on.']}
    _, calls, *_ = draw([verdicts(face='different'), verdicts()], checks=[hero, {}])
    assert all(c in calls[1]['prompt'] for c in (*hero['corrections'], 'Draw Maya with exactly the face'))


def test_a_character_still_wrong_after_three_draws_keeps_a_picture():
    art, calls, *_ = draw([verdicts(face='different')] * 3)
    assert len(calls) == 3 and art.info['comic_verification']['fallback'] is True


def test_a_comparison_that_cannot_run_never_fails_the_draw():
    def answer(prompt, image):
        if prompt == COMPARE_PROMPT:
            raise RuntimeError('provider down')
        return {**CLEAN, 'companion_box': BOX}
    images, vision = FakeImages([Image.new('RGB', (200, 300), 'white')]), FakeVision(answer)
    draw_checked(images, vision, BRIEF, REFERENCES, '2:3', companion=SHEET)
    assert len(images.calls) == 1 and vision.prompts.count(COMPARE_PROMPT) == CHECK_CALLS


@pytest.mark.parametrize('answer', [None, [], 'no', {}, {'face': 'different'}, {'face': {'verdict': 'maybe'}}])
def test_an_unusable_answer_adds_nothing(answer):
    assert check_companion(Image.new('RGB', (200, 300)), BOX, SHEET, lambda prompt, images: answer) == {}


@pytest.mark.parametrize('box', [None, 'left', [1, 2, 3], [0, 0, 0, 500], [0, 700, 500, 600], [0, 0, 1200, 500], [0, 0, True, 500], [0, 0, float('nan'), 5]])
def test_a_missing_or_impossible_box_means_no_comparison(box):
    assert valid_box(box) is None
    _, calls, prompts, *_ = draw([], box=box)
    assert len(calls) == 1 and COMPARE_PROMPT not in prompts


def test_the_character_is_cut_out_and_enlarged():
    art = Image.new('RGB', (1000, 1000), 'white')
    art.paste('red', (500, 100, 700, 900))  # the box
    crop = cut_out(art, BOX)
    assert max(crop.size) == CROP_PX
    assert crop.getpixel((crop.width // 2, crop.height // 2)) == (255, 0, 0)
    assert crop.getpixel((2, 2)) == (255, 255, 255)  # a margin all round


def test_the_sheet_comes_first_and_the_cut_out_second():
    sent = []
    check_companion(Image.new('RGB', (200, 300)), BOX, SHEET, lambda prompt, images: sent.append(images))
    assert sent[0][0] == SHEET.url and isinstance(sent[0][1], Image.Image)


def test_the_reason_reaches_the_rejected_art_record():
    *_, rejected, _ = draw([verdicts(face='different'), verdicts()])
    assert any('face seen' in reason for reason in failure_reasons(rejected[0], BRIEF))


def test_a_page_compares_the_companion_only_in_the_panels_that_list_them(tmp_path):
    def answer(prompt, image):
        return verdicts() if prompt == COMPARE_PROMPT else {**CLEAN, 'companion_box': BOX}
    _, vision = render(tmp_path, [ALONE, BOTH, BOTH], answer=answer, supporting_sheet_path=tmp_path / 'supporting.png')
    assert vision.prompts.count(COMPARE_PROMPT) == 2
