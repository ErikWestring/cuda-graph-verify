import itertools

from hypothesis import given
from hypothesis import strategies as st

from cgeval.core.ports import BackendName, Role
from cgeval.core.verdicts import (
    GLOBAL_STAGES,
    STAGES_BY_ROLE,
    LaneAction,
    Stage,
    StageVerdict,
    Verdict,
    lane_rule,
)


def _v(stage: Stage, verdict: Verdict) -> StageVerdict:
    return StageVerdict(
        stage=stage,
        backend=BackendName.CUDAGRAPH,
        verdict=verdict,
        measured={},
        thresholds={},
        reason="",
        duration_s=0.0,
    )


_history = st.lists(
    st.builds(_v, st.sampled_from(list(Stage)), st.sampled_from(list(Verdict))), max_size=6
)


def test_global_stages_always_run() -> None:
    for role, stage in itertools.product(Role, GLOBAL_STAGES):
        assert lane_rule(stage, role, [_v(Stage.S2_PER_OP, Verdict.FAIL)], []) is LaneAction.RUN


def test_a_tf32_arm_runs_no_lane_stage_and_every_role_is_listed() -> None:
    assert STAGES_BY_ROLE[Role.CHARACTERISED] == frozenset()
    assert set(STAGES_BY_ROLE) == set(Role)


def test_comparators_run_only_their_stages() -> None:
    lane = {s for s in Stage if s not in GLOBAL_STAGES}
    for stage in lane:
        action = lane_rule(stage, Role.COMPARATOR, [], [])
        assert (action is LaneAction.RUN) == (stage in STAGES_BY_ROLE[Role.COMPARATOR])
        assert action in (LaneAction.RUN, LaneAction.NOT_APPLICABLE)


def test_red_reference_stops_other_lanes_but_not_its_own_later_pass() -> None:
    red_ref = [_v(Stage.S2_PER_OP, Verdict.FAIL)]
    assert (
        lane_rule(Stage.S4_ONE_STEP_FP64, Role.UNDER_TEST, [], red_ref)
        is LaneAction.SKIP_UPSTREAM_RED
    )
    assert lane_rule(Stage.S4_ONE_STEP_FP64, Role.UNDER_TEST, [], []) is LaneAction.RUN


@given(_history, _history, st.sampled_from(list(Role)), st.sampled_from(list(Stage)))
def test_a_run_means_nothing_upstream_was_red(
    own: list[StageVerdict], reference: list[StageVerdict], role: Role, stage: Stage
) -> None:
    if lane_rule(stage, role, own, reference) is not LaneAction.RUN or stage in GLOBAL_STAGES:
        return
    upstream = own if role is Role.REFERENCE else [*own, *reference]
    gating = (v for v in upstream if v.stage < stage)
    assert all(v.verdict.keeps_lane_open for v in gating)


def test_keeps_lane_open_is_pass_and_not_applicable_only() -> None:
    open_verdicts = {v for v in Verdict if v.keeps_lane_open}
    assert open_verdicts == {Verdict.PASS, Verdict.NOT_APPLICABLE}
