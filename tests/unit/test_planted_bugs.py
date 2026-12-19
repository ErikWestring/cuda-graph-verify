from cgeval.core.planted_bugs import ArithmeticFault, FaultPlan, PlantedBug, RuntimeFault, VecFault
from cgeval.core.verdicts import Stage


def test_every_bug_has_an_expected_stage_entry() -> None:
    for bug in PlantedBug:
        assert isinstance(bug.expected_first_red, Stage)


def test_thirty_one_faults_are_catalogued() -> None:
    assert len(PlantedBug) == 31


def test_none_plan_has_no_faults() -> None:
    assert FaultPlan(None, None) == FaultPlan.NONE


def test_backend_bugs_map_to_exactly_one_fault() -> None:
    for bug in PlantedBug:
        plan = bug.fault_plan
        assert (plan.arithmetic is not None) + (plan.runtime is not None) <= 1


def test_every_fault_is_planted_by_some_bug() -> None:
    plans = [b.fault_plan for b in PlantedBug]
    assert {p.arithmetic for p in plans if p.arithmetic} == set(ArithmeticFault)
    assert {p.runtime for p in plans if p.runtime} == set(RuntimeFault)


def test_runtime_bugs_expect_s3_and_the_two_optimiser_bugs_s2() -> None:
    assert PlantedBug.STALE_INPUT_POINTER.expected_first_red is Stage.S3_BIT_EXACT
    assert PlantedBug.SINGLE_ASYNC_BUFFER.expected_first_red is Stage.S3_BIT_EXACT
    assert PlantedBug.CAPTURE_TIME_CONSTANT_LR.expected_first_red is Stage.S3_BIT_EXACT
    assert PlantedBug.ITEM_IN_WINDOW.expected_first_red is Stage.S3_BIT_EXACT
    assert PlantedBug.WD_OFF_AFTER_5K.expected_first_red is Stage.S2_PER_OP
    assert PlantedBug.ADAMW_EPS_1E7.expected_first_red is Stage.S2_PER_OP


def test_each_vec_fault_belongs_to_one_vec_bug_and_other_bugs_have_none() -> None:
    planted = {b.vec_fault for b in PlantedBug if b.vec_fault is not None}
    faults = {f for f in VecFault if not f.name.endswith("_CONTROL")}
    assert planted == faults  # the *_CONTROL members are correct counterparts, never planted
    assert PlantedBug.NO_WEIGHT_DECAY.vec_fault is None
