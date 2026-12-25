"""A bubble belongs to its speaker: who the planner is told about, and whose side the bubble is drawn on.

The layouts are measured from the comic page of 2026-12-24: the baker's warning drawn over the hero (panel 2, two
draws) and the hero's shout drawn for the baker (panel 3), once live and twice in a test.
"""

import math

import pytest
from PIL import Image

from book_comic.render import PageRenderer, RenderOptions
from conftest import FakeImages, FakeVision
from layout.bubble_planner import BubblePlan, plan_bubbles
from layout.comic_bubbles import body_box, head_box, render_dialogue
from layout.lettering import overlap_area

SIZE = (1837, 944)
SAFE = (58, 24, 1779, 920)
ART = Image.new("RGB", SIZE, (120, 120, 120))
WARNING, SHOUT = "סקרנות יתרה עלולה להוביל לצרות.", "הזמן נעצר! חייבים לפעול עכשיו."
ENTERS, STOPS = "השכן האופה מגיע עם אזהרה.", "השעון העתיק עוצר את הזמן והתושבים זועקים לעזרה."

# (text, kind, caption, speaker's mouth, the other person's mouth, planned bubble centre, protected boxes)
PANELS = {
    "panel 2, first draw": (WARNING, "speech", ENTERS, (.69, .265), (.455, .385), (.22, .22),
                            [(.37, .17, .13, .3), (.65, .03, .13, .32), (.11, .3, .26, .6)]),
    "panel 2, second draw": (WARNING, "speech", ENTERS, (.655, .25), (.325, .335), (.25, .71),
                             [(.22, .14, .14, .3), (.6, .02, .13, .3), (.38, .25, .19, .7)]),
    "panel 3, first draw": (SHOUT, "shout", STOPS, (.318, .245), (.705, .165), (.73, .46),
                            [(.26, .13, .09, .17), (.68, .04, .08, .17), (.4, .2, .15, .42)]),
    "panel 3, second draw": (SHOUT, "shout", STOPS, (.3, .205), (.7, .1), (.8, .45),
                             [(.25, .1, .08, .17), (.67, .0, .07, .14), (.42, .15, .12, .46)]),
    "panel 3, live": (SHOUT, "shout", STOPS, (.623, .375), (.7, .26), (.41, .31),
                      [(.56, .27, .09, .2), (.67, .09, .08, .23), (.76, .39, .16, .3)]),
}


def px(point):
    return point[0] * SIZE[0], point[1] * SIZE[1]


def lettered_boxes(text, kind, caption, speaker, others, center, protected):
    """{"caption": box, "balloon": box} of the panel as it is lettered."""
    plan = BubblePlan(speakers=[speaker], bubbles=[center], protected=protected, protected_checked=True, others=[others])
    report = []
    render_dialogue(ART, [text], caption, plan, kinds=[kind], rtl=True, safe=SAFE, report=report)
    return dict(report)


def distance(box, mouth):
    return math.dist((box[0] + box[2] / 2, box[1] + box[3] / 2), px(mouth))


@pytest.mark.parametrize("panel", PANELS.values(), ids=PANELS)
def test_the_bubble_is_on_its_speakers_side(panel):
    text, kind, caption, speaker, other, center, protected = panel
    balloon = lettered_boxes(text, kind, caption, speaker, [other], center, protected)["balloon"]
    assert distance(balloon, speaker) < distance(balloon, other)


def test_the_measured_panels_put_the_bubble_beside_the_wrong_person_without_that_rule():
    text, kind, caption, speaker, other, center, protected = PANELS["panel 2, second draw"]
    balloon = lettered_boxes(text, kind, caption, speaker, [], center, protected)["balloon"]
    assert distance(balloon, other) < distance(balloon, speaker)


def test_a_bubble_moves_off_a_body_when_there_is_room_beside_it():
    speaker = (.5, .25)
    balloon = lettered_boxes("Hello there", "speech", "", speaker, [(.05, .25)], (.5, .6), [])["balloon"]
    assert overlap_area(balloon, body_box(speaker, SIZE)) == 0


def test_the_caption_keeps_off_the_face_of_someone_who_does_not_speak():
    # Known only from "people": the planner left the face out of its protected boxes.
    silent = (.9, .15)
    caption = lettered_boxes(WARNING, "speech", ENTERS, (.4, .4), [silent], (.4, .1), [])["caption"]
    assert overlap_area(caption, head_box(silent, SIZE)) == 0


def test_with_no_room_on_the_speakers_side_the_panel_is_still_lettered():
    # A bubble nearer to the neighbour is worse than one beside the speaker, but never a lost page.
    balloon = lettered_boxes(WARNING, "speech", "", (.95, .5), [(.6, .5)], (.8, .5), [(.6, 0, .4, 1)])["balloon"]
    assert distance(balloon, (.6, .5)) < distance(balloon, (.95, .5))


PEOPLE = {"Hero": "round glasses, mustard shirt", "Eliyahu": "ginger hair, blue apron"}


def plan(answer, lines=(("Hero", "Hi"),)):
    vision = FakeVision(lambda prompt, image: {"protected": [], **answer})
    return plan_bubbles(ART, list(lines), False, vision=vision, people=PEOPLE)


def test_each_line_points_at_the_person_found_under_its_speakers_name():
    people = [{"name": "eliyahu ", "mouth": [700, 260]}, {"name": "Hero", "mouth": [620, 370]}]
    line = {"mouth": [700, 260], "bubble": [400, 300]}  # the companion's mouth, given for the hero's line
    found = plan({"people": people, "lines": [line, line]}, [("Hero", "Run!"), ("Eliyahu", "Wait")])
    assert found.speakers == [(.62, .37), (.7, .26)]
    assert found.others == [[(.7, .26)], [(.62, .37)]]


def test_a_mouth_on_someone_elses_face_is_dropped_when_the_speaker_was_not_found():
    people = [{"name": "Eliyahu", "mouth": [700, 260]}]
    assert plan({"people": people, "lines": [{"mouth": [710, 255], "bubble": [400, 300]}]}).speakers == [None]
    assert plan({"people": people, "lines": [{"mouth": [300, 255], "bubble": [400, 300]}]}).speakers == [(.3, .255)]


@pytest.mark.parametrize("people", [None, "Hero", [
    None, 3, {"name": "Hero"}, {"name": "Hero", "mouth": [2000, 1]}, {"name": "A cat", "mouth": [1, 1]}]])
def test_an_unusable_list_of_people_leaves_the_lines_own_answer(people):
    found = plan({"people": people, "lines": [{"mouth": [620, 370], "bubble": [400, 300]}]})
    assert found.speakers == [(.62, .37)] and found.others == [[]] and found.others_for(5) == []


def test_the_planner_gets_the_details_at_the_end_of_a_long_look(tmp_path):
    # The hero of a photo book: the look opens with 600 characters of instructions to the artist.
    details = "round glasses, mustard shirt, brown braces"
    cast = {"style": "comic", "characters": [
        {"name_en": "Hero", "look": "Use the attached reference photograph for Hero's face. " * 12 + "Signature details: " + details},
        {"name_en": "Eliyahu", "look": "a tall adult man with light skin, an angular face, a prominent jaw and short ginger hair, in a blue apron"}]}
    vision = FakeVision(lambda prompt, image: {"lines": [{"mouth": [500, 500], "bubble": [500, 200]}], "protected": []})
    renderer = PageRenderer(cast, FakeImages([ART]), vision, options=RenderOptions())
    renderer._letter(ART, {"scene": "s", "characters": ["Hero", "Eliyahu"], "dialogue": [{"speaker": "Hero", "text": "Run!"}]})
    assert details in vision.prompts[0] and "short ginger hair, in a blue apron" in vision.prompts[0]
    assert '1. Hero: "Run!"' in vision.prompts[0]
