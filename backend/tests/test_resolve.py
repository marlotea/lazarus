"""Dataset resolution and keys: pure, no database."""

import uuid
from datetime import date

import pytest
from pydantic import ValidationError

from app.data.ops import OPERATION, Assignment, OpNotApplicable
from app.data.resolve import Node, pool_root, resolve, resolve_tree
from app.data.spec import Source, canonical_json, model_key, training_problem
from app.pipeline.splits import make_split
from app.schemas.binning import PHASES, Binning
from app.schemas.cebra import PARAMS_BY_MODE

E1, E2, E3 = (uuid.UUID(int=i) for i in (1, 2, 3))


def src(eid, region, subject, trials=range(10), units=10, lab="lab") -> Source:
    return Source(
        eid=eid,
        region=region,
        pids=[uuid.UUID(int=100 + eid.int)],
        trial_ids=list(trials),
        subject=subject,
        lab=lab,
        session_date=date(2026, 1, eid.int),
        n_units=units,
    )


ROOT = pool_root(
    Binning(),
    [
        src(E2, "CA1", "M2", trials=range(20), units=20, lab="other"),
        src(E1, "DG", "M1", units=5),
        src(E1, "CA1", "M1"),
        src(E3, "CA1", "M3", units=5),
    ],
)


def op(**fields):
    return OPERATION.validate_python(fields)


def pairs(r):
    return [(s.eid, s.region) for s in r.sources]


def trials(r):
    return {s.eid: s.trial_ids for s in r.sources}


def test_pool_root_orders_by_subject_date_and_region():
    assert pairs(ROOT) == [(E1, "CA1"), (E1, "DG"), (E2, "CA1"), (E3, "CA1")]


def test_subset_keeps_sources_passing_every_filter():
    def subset(**filters):
        return pairs(resolve(ROOT, [Node(None, op(kind="subset", **filters))]))

    assert subset() == pairs(ROOT)
    assert subset(regions=["CA1"], subjects=["M1", "M2"]) == [(E1, "CA1"), (E2, "CA1")]
    assert subset(min_units=10) == [(E1, "CA1"), (E2, "CA1")]
    assert subset(labs=["other"]) == [(E2, "CA1")]
    assert subset(sessions=[str(E1)]) == [(E1, "CA1"), (E1, "DG")]
    assert subset(items=[{"eid": str(E3), "region": "CA1"}]) == [(E3, "CA1")]
    assert subset(items=[]) == []


def test_trial_split_divides_each_session_and_keeps_every_source():
    split = op(kind="split", by="trials", seed=7, ratio=0.5)
    a = resolve(ROOT, [Node(None, split, "A")])
    b = resolve(ROOT, [Node(None, split, "B")])
    assert pairs(a) == pairs(b) == pairs(ROOT)
    for eid, parent in trials(ROOT).items():
        ta, tb = trials(a)[eid], trials(b)[eid]
        assert not set(ta) & set(tb) and sorted(ta + tb) == parent
        assert len(ta) == round(len(parent) / 2)
    # The regions of one session share its halves.
    assert a.sources[0].trial_ids == a.sources[1].trial_ids
    assert trials(resolve(ROOT, [Node(None, split, "A")])) == trials(a)
    other = op(kind="split", by="trials", seed=8, ratio=0.5)
    assert trials(resolve(ROOT, [Node(None, other, "A")])) != trials(a)


def test_trial_split_uses_a_stored_assignment_only_while_it_fits():
    split = op(kind="split", by="trials", seed=7, ratio=0.5)
    pin = Assignment(seed=1, ratio=0.5, group_a=[0, 1, 2, 3, 4], group_b=[5, 6, 7, 8, 9])
    a = trials(resolve(ROOT, [Node(None, split, "A", {E1: pin})]))
    assert a[E1] == [0, 1, 2, 3, 4]
    assert a[E2] == make_split(list(range(20)), 7, 0.5)[0].tolist()

    fresh = make_split(list(range(10)), 7, 0.5)[0].tolist()
    stale = Assignment(seed=1, ratio=0.5, group_a=[0, 1], group_b=[2])  # parent has 10 trials
    other_ratio = pin.model_copy(update={"ratio": 0.3})
    for bad in (stale, other_ratio):
        assert trials(resolve(ROOT, [Node(None, split, "A", {E1: bad})]))[E1] == fresh


def test_attribute_split_by_subject_and_session():
    by_subject = op(kind="split", by="attribute", field="subject", a=["M1"], b=["M2", "M3"])
    assert pairs(resolve(ROOT, [Node(None, by_subject, "A")])) == [(E1, "CA1"), (E1, "DG")]
    assert pairs(resolve(ROOT, [Node(None, by_subject, "B")])) == [(E2, "CA1"), (E3, "CA1")]
    by_session = op(kind="split", by="attribute", field="session", a=[str(E2)], b=[str(E3)])
    assert pairs(resolve(ROOT, [Node(None, by_session, "B")])) == [(E3, "CA1")]
    with pytest.raises(ValidationError):
        op(kind="split", by="attribute", field="subject", a=["M1"], b=["M1"])
    with pytest.raises(ValidationError):
        op(kind="split", by="attribute", field="subject", a=["M1"], b=[])
    with pytest.raises(ValidationError):
        op(kind="merge")


def test_phase_rebins_the_same_trials_in_its_window_only():
    ca1 = op(kind="subset", regions=["CA1"])
    by_phase = {
        p: resolve(ROOT, [Node(None, ca1), Node(None, op(kind="phase", phase=p))]) for p in PHASES
    }
    for p, r in by_phase.items():
        assert r.window == PHASES[p]
        assert r.sources == resolve(ROOT, [Node(None, ca1)]).sources
        assert r.bin_size_ms == ROOT.bin_size_ms
    assert len({r.key for r in by_phase.values()}) == len(PHASES)
    assert by_phase["move"].window.align_event == "firstMovement_times"
    with pytest.raises(ValidationError):
        op(kind="phase", phase="iti")


def test_phase_window_must_hold_one_bin():
    op(kind="phase", phase="stim").check(ROOT)
    coarse = ROOT.model_copy(update={"bin_size_ms": 500})
    with pytest.raises(OpNotApplicable, match="shorter than one 500 ms bin"):
        op(kind="phase", phase="stim").check(coarse)


def test_tree_applies_ancestors_in_order():
    ca1, split_id, a_id, aa = (uuid.UUID(int=i) for i in (11, 12, 13, 14))
    nodes = {
        ca1: Node(None, op(kind="subset", regions=["CA1"])),
        split_id: Node(ca1, op(kind="split", by="trials", seed=3, ratio=0.5), "B"),
        a_id: Node(ca1, op(kind="split", by="trials", seed=3, ratio=0.5), "A"),
        aa: Node(a_id, op(kind="split", by="attribute", field="subject", a=["M2"], b=["M1"]), "A"),
    }
    tree = resolve_tree(ROOT, nodes)
    assert pairs(tree[ca1]) == [(E1, "CA1"), (E2, "CA1"), (E3, "CA1")]
    assert pairs(tree[aa]) == [(E2, "CA1")]
    assert trials(tree[aa])[E2] == trials(tree[a_id])[E2]
    assert sorted(trials(tree[a_id])[E2] + trials(tree[split_id])[E2]) == list(range(20))


PSEUDO = {"kind": "merge", "method": "pseudo_population", "seed": 5}
MULTI = {"kind": "merge", "method": "multi_session"}


def test_merge_operations_need_their_own_fields():
    assert op(**PSEUDO).seed == 5
    assert op(**MULTI).method == "multi_session"
    for bad in (
        {"kind": "merge"},
        {"kind": "merge", "method": "both"},
        {"kind": "merge", "method": "multi_session", "seed": 5},  # no seed to join with
        {"kind": "merge", "method": "pseudo_population"},  # the seed is required
        {"kind": "merge", "method": "pseudo_population", "seed": -1},
    ):
        with pytest.raises(ValidationError):
            op(**bad)


def test_merge_makes_every_source_one_training_unit():
    merged = resolve(ROOT, [Node(None, op(**PSEUDO))])
    assert pairs(merged) == pairs(ROOT)
    assert merged.merge.method == "pseudo_population" and merged.merge.seed == 5
    [unit] = merged.training_units()
    assert unit == merged
    # E1 and E3 have 10 trials, E2 has 20: the join keeps 10 of each and drops E2's extras.
    s = merged.summary()
    assert (s.sessions, s.units, s.trials, s.trials_dropped, s.models) == (3, 40, 10, 10, 1)

    multi = resolve(ROOT, [Node(None, op(**MULTI))])
    m = multi.summary()
    assert (m.trials, m.trials_dropped, m.models) == (40, 0, 1)
    assert len(multi.training_units()) == 1
    assert len({merged.key, multi.key, ROOT.key}) == 3
    other_seed = resolve(ROOT, [Node(None, op(**(PSEUDO | {"seed": 6})))])
    assert other_seed.key != merged.key

    empty = resolve(ROOT, [Node(None, op(kind="subset", items=[])), Node(None, op(**PSEUDO))])
    assert empty.training_units() == []  # nothing to train


def test_a_merge_of_a_merge_is_rejected_but_subsets_and_splits_keep_it():
    merged = resolve(ROOT, [Node(None, op(**PSEUDO))])
    for again in (PSEUDO, MULTI):
        with pytest.raises(OpNotApplicable):
            op(**again).check(merged)
    op(**PSEUDO).check(ROOT)  # under an unmerged parent it is fine

    ca1 = resolve(merged, [Node(None, op(kind="subset", regions=["CA1"]))])
    assert ca1.merge == merged.merge and pairs(ca1) == [(E1, "CA1"), (E2, "CA1"), (E3, "CA1")]
    split = op(kind="split", by="trials", seed=7, ratio=0.5)
    halves = [resolve(merged, [Node(None, split, g)]) for g in ("A", "B")]
    assert all(h.merge == merged.merge for h in halves)
    # Split before join: each session still splits its own trials (E1 and E3 keep 5 of 10,
    # E2 10 of 20), then the join keeps 5 of each.
    for half in halves:
        assert {e: len(t) for e, t in trials(half).items()} == {E1: 5, E2: 10, E3: 5}
    assert [h.summary().trials for h in halves] == [5, 5]
    assert [h.summary().trials_dropped for h in halves] == [5, 5]
    by_subject = op(kind="split", by="attribute", field="subject", a=["M1"], b=["M2", "M3"])
    group_a = resolve(merged, [Node(None, by_subject, "A")])
    assert group_a.merge == merged.merge and group_a.summary().models == 1


def params(mode, **fields):
    return PARAMS_BY_MODE[mode].model_validate(fields)


def test_only_some_configs_can_train_a_merged_dataset():
    merged = resolve(ROOT, [Node(None, op(**PSEUDO))])
    multi = resolve(ROOT, [Node(None, op(**MULTI))])
    one_session = resolve(
        ROOT, [Node(None, op(kind="subset", sessions=[str(E1)])), Node(None, op(**PSEUDO))]
    )

    def problem(dataset, mode, **fields):
        p = training_problem(dataset, mode, params(mode, **fields))
        return None if p is None else (p.field, p.in_params)

    assert problem(ROOT, "time") is None
    assert problem(ROOT, "behaviour", continuous_labels=["wheel_velocity"]) is None
    assert problem(merged, "time") is None
    assert problem(merged, "behaviour", continuous_labels=["time_in_trial"]) is None
    # Joined rows mix the sessions' behaviour, so only time_in_trial survives.
    assert problem(merged, "behaviour", continuous_labels=["wheel_velocity"]) == (
        "continuous_labels",
        True,
    )
    assert problem(merged, "hybrid", continuous_labels=["signed_contrast"]) == (
        "continuous_labels",
        True,
    )
    assert problem(merged, "behaviour", continuous_labels=[], discrete_label="choice") == (
        "discrete_label",
        True,
    )
    # One session joins nothing, so its own behaviour is still per row.
    assert problem(one_session, "behaviour", continuous_labels=["wheel_velocity"]) is None

    assert problem(multi, "behaviour", continuous_labels=["time_in_trial"]) is None
    assert problem(multi, "behaviour", continuous_labels=[], discrete_label="choice") is None
    assert problem(multi, "time") == ("mode", False)
    assert problem(multi, "hybrid", continuous_labels=["time_in_trial"]) == ("mode", False)
    assert problem(
        multi, "behaviour", continuous_labels=["time_in_trial"], discrete_label="choice"
    ) == ("discrete_label", True)
    alone = resolve(
        ROOT, [Node(None, op(kind="subset", sessions=[str(E1)])), Node(None, op(**MULTI))]
    )
    assert problem(alone, "behaviour", continuous_labels=["time_in_trial"]) == (
        "dataset_ids",
        False,
    )


def test_dataset_key_covers_the_data_not_the_catalog_info_or_order():
    key = ROOT.key
    # Pinned: an unmerged dataset must keep the key it had before merging existed, so every
    # model trained until now stays a cache hit.
    assert key == "07d6ad840ff086a3d6990cb47905cd63d6ec8ec8d058eb736a37d2c7dd9a2fe7"
    assert ROOT.merge == "none"
    shuffled = ROOT.model_copy(update={"sources": ROOT.sources[::-1]})
    relabelled = ROOT.model_copy(
        update={
            "sources": [s.model_copy(update={"subject": "X", "n_units": 1}) for s in ROOT.sources]
        }
    )
    assert shuffled.key == relabelled.key == key

    one_trial_less = [ROOT.sources[0].model_copy(update={"trial_ids": list(range(9))})]
    changed = [
        ROOT.model_copy(update={"sources": one_trial_less + ROOT.sources[1:]}),
        ROOT.model_copy(update={"bin_size_ms": 10}),
        ROOT.model_copy(update={"window": ROOT.window.model_copy(update={"pre_s": 0.2})}),
        ROOT.model_copy(update={"sources": ROOT.sources[1:]}),
    ]
    assert len({key, *(r.key for r in changed)}) == 5


def test_each_source_trains_its_own_model_keyed_by_mode_and_params():
    units = ROOT.training_units()
    assert [pairs(u) for u in units] == [[p] for p in pairs(ROOT)]
    assert all(u.window == ROOT.window and u.bin_size_ms == ROOT.bin_size_ms for u in units)
    unit = units[0]
    keys = {
        model_key(unit, "time", {"seed": 0}),
        model_key(unit, "time", {"seed": 1}),
        model_key(unit, "behaviour", {"seed": 0}),
        model_key(units[1], "time", {"seed": 0}),
    }
    assert len(keys) == 4
    assert model_key(unit, "time", {"seed": 0}) == model_key(unit, "time", {"seed": 0})


def test_canonical_json_sorts_keys_without_spaces():
    assert canonical_json({"b": 1, "a": [1.0, "x", None]}) == '{"a":[1.0,"x",null],"b":1}'


def test_summary_counts_each_session_trials_once():
    s = ROOT.summary()
    assert (s.sessions, s.regions, s.units, s.trials, s.models) == (3, 2, 40, 40, 4)
