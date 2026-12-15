import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from assemble import plan_cuts  # noqa: E402
from ltx_a2v import frames_for  # noqa: E402


def test_plan_cuts_follows_parts_and_ends_at_track_end():
    beats = [i * 0.5 for i in range(1, 41)]
    scenes = [{"id": 1, "part": "intro"}, {"id": 2, "part": "verse"}, {"id": 3, "part": "chorus"}]
    plan = plan_cuts(scenes, beats, {"first": 4, "default": 8, "chorus": 4}, total=20.0)
    assert [(s["id"], t, e) for s, t, e in plan] == [(1, 0.0, 2.5), (2, 2.5, 6.5), (3, 6.5, 20.0)]


def test_plan_cuts_stops_when_track_is_shorter_than_scenes():
    beats = [1.0, 2.0]
    scenes = [{"id": i, "part": "verse"} for i in range(1, 5)]
    plan = plan_cuts(scenes, beats, {"first": 1, "default": 1}, total=2.5)
    assert plan[-1][2] == 2.5
    assert all(e > t for _, t, e in plan)


def test_frames_for_is_8k_plus_1():
    assert frames_for(4.0) == 97
    assert frames_for(10.4) == 249
    assert all((frames_for(s) - 1) % 8 == 0 for s in (0.1, 1, 3.3, 9.9))
