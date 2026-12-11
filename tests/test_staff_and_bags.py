import numpy as np

from shoplift.rules import L_HIP, L_SHOULDER, L_WRIST, R_HIP, R_SHOULDER, R_WRIST, RuleConfig, RuleEngine, Zone
from shoplift.staff import StaffConfig, staff_score

from .test_rules import BOX, HV, NEUTRAL, POCKET, REACH, pose, run

# ---------------------------------------------------------------- staff colour
RED, BLACK, BLUE, SKIN = (30, 30, 200), (15, 15, 15), (200, 80, 30), (120, 160, 210)  # BGR


def person_image(shirt, collar):
    img = np.full((800, 1000, 3), 180, np.uint8)            # grey background
    img[240:300, 470:530] = SKIN                             # neck/face
    img[285:520, 440:560] = shirt                            # shirt torso
    img[278:318, 482:518] = collar                           # collar band at the shoulder line
    return img


KP, KC = pose(NEUTRAL)  # shoulders y=300 (x 450/550), hips y=500


def test_uniform_is_staff():
    assert staff_score(person_image(RED, BLACK), KP, KC, StaffConfig()) == 1.0


def test_red_shirt_without_black_collar_is_customer():
    assert staff_score(person_image(RED, RED), KP, KC, StaffConfig()) == 0.0


def test_red_shirt_counts_when_collar_not_required():
    assert staff_score(person_image(RED, RED), KP, KC, StaffConfig(require_collar=False)) == 1.0


def test_blue_shirt_is_customer():
    assert staff_score(person_image(BLUE, BLACK), KP, KC, StaffConfig()) == 0.0


def test_low_confidence_returns_unknown():
    assert staff_score(person_image(RED, BLACK), KP, [0.1] * 17, StaffConfig()) is None


# ---------------------------------------------------------------- staff in rules
TROLLEY = (510, 520)   # hand in front of the belly, at trolley height
AT_POCKET = (462, 505)  # hand right at the hip pocket


def staff_run(e, seq, bags=None, dt=0.25):
    alerts = []
    for i, wl in enumerate(seq):
        k, c = pose(wl)
        alerts += e.update(1, BOX, k, c, i * dt, staff_score=1.0, bags=bags)
    return alerts


def test_staff_restocking_from_trolley_does_not_alert():
    e = RuleEngine("cam", [HV], RuleConfig(staff_alpha=0.5))
    seq = [NEUTRAL, NEUTRAL] + [TROLLEY, REACH] * 20 + [NEUTRAL] * 200  # 20 items + 50 s in the zone
    assert staff_run(e, seq) == []
    assert e.is_staff(1)


def test_same_trolley_motion_is_concealment_for_a_customer():
    e = RuleEngine("cam", [HV], RuleConfig(concealment_min_events=2))
    assert [a.rule for a in run(e, [REACH, TROLLEY, NEUTRAL, REACH, TROLLEY])] == ["concealment"]


def test_staff_shelf_to_own_bag_is_high_alert():
    e = RuleEngine("cam", [HV], RuleConfig(staff_alpha=0.5))
    alerts = staff_run(e, [NEUTRAL, NEUTRAL, REACH, INTO_BAG], bags=[BAG])
    assert [(a.rule, a.severity) for a in alerts] == [("staff_bag_concealment", "high")]


def test_staff_pocketing_three_times_is_medium_alert():
    e = RuleEngine("cam", [HV], RuleConfig(staff_alpha=0.5))
    two = staff_run(e, [NEUTRAL, NEUTRAL, REACH, AT_POCKET, NEUTRAL, REACH, AT_POCKET])
    assert two == []                                   # two is not enough for staff
    e = RuleEngine("cam", [HV], RuleConfig(staff_alpha=0.5))
    three = staff_run(e, [NEUTRAL, NEUTRAL] + [REACH, AT_POCKET, NEUTRAL] * 3)
    assert [(a.rule, a.severity) for a in three] == [("staff_concealment", "medium")]


def test_staff_alerts_can_be_switched_off():
    e = RuleEngine("cam", [HV], RuleConfig(staff_alpha=0.5, staff_bag_alerts=False, staff_pocket_alerts=False))
    assert staff_run(e, [NEUTRAL, NEUTRAL, REACH, INTO_BAG] + [REACH, AT_POCKET, NEUTRAL] * 3, bags=[BAG]) == []


def test_staff_never_trigger_dwell_or_exit():
    floor = Zone("floor", "floor", [(0, 0), (1000, 0), (1000, 600), (0, 600)])
    till = Zone("till1", "till", [(0, 600), (300, 600), (300, 1000), (0, 1000)])
    exit_ = Zone("door", "exit", [(700, 600), (1000, 600), (1000, 1000), (700, 1000)])
    e = RuleEngine("cam", [floor, till, exit_], RuleConfig(staff_alpha=1.0))
    k, c = pose(NEUTRAL)
    assert e.update(1, (400, 0, 600, 500), k, c, 0, staff_score=1.0) == []
    assert e.update(1, (750, 300, 950, 900), k, c, 1, staff_score=1.0) == []


def test_one_staff_like_frame_does_not_hide_customer():
    e = RuleEngine("cam", [HV], RuleConfig(concealment_min_events=2))
    scores = [0.0, 0.0, 1.0, 0.0, 0.0]  # one misread frame
    alerts = []
    for i, (wl, sc) in enumerate(zip([REACH, POCKET, NEUTRAL, REACH, POCKET], scores)):
        k, c = pose(wl)
        alerts += e.update(1, BOX, k, c, i * 0.25, staff_score=sc)
    assert [a.rule for a in alerts] == ["concealment"]


# ---------------------------------------------------------------- bag concealment
BAG = (420, 520, 520, 640)    # handbag hanging at the left side
INTO_BAG = (470, 580)         # wrist inside the bag


def test_reach_then_hand_into_own_bag_alerts_once():
    e = RuleEngine("cam", [HV], RuleConfig())
    alerts = []
    for i, wl in enumerate([NEUTRAL, REACH, INTO_BAG]):
        k, c = pose(wl)
        alerts += e.update(1, BOX, k, c, i * 0.25, bags=[BAG])
    assert [a.rule for a in alerts] == ["bag_concealment"]
    assert alerts[0].severity == "high"


def test_bag_far_from_person_is_ignored():
    e = RuleEngine("cam", [HV], RuleConfig(concealment_min_events=5))
    far_bag = (800, 520, 900, 640)  # someone else's bag
    alerts = []
    for i, wl in enumerate([NEUTRAL, REACH, INTO_BAG]):
        k, c = pose(wl)
        alerts += e.update(1, BOX, k, c, i * 0.25, bags=[far_bag])
    assert alerts == []


def test_hand_into_bag_without_reach_is_ignored():
    e = RuleEngine("cam", [HV], RuleConfig())
    alerts = []
    for i, wl in enumerate([NEUTRAL, INTO_BAG, NEUTRAL, INTO_BAG]):  # e.g. getting a phone out
        k, c = pose(wl)
        alerts += e.update(1, BOX, k, c, i * 0.25, bags=[BAG])
    assert alerts == []


# ---------------------------------------------------------------- capacity estimate
from shoplift.models import estimate_cameras


def test_estimate_cameras():
    # 4 ms pose + 3 ms bags every 2nd frame at 8 fps = 8 * 5.5 = 44 ms per camera-second
    assert estimate_cameras(4.0, 3.0, 8, bag_every=2) == 18      # 800 // 44
    assert estimate_cameras(4.0, 0.0, 8) == 25                    # bags disabled
    assert estimate_cameras(4.0, 3.0, 6, bag_every=2) == 24       # slower fps -> more cameras
    assert estimate_cameras(0, 0, 8) == 0
