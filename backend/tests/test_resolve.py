"""Dataset resolution and keys: pure, no database."""

import uuid
from datetime import date

import pytest
from pydantic import ValidationError

from app.data.ops import OPERATION, Assignment
from app.data.resolve import Node, pool_root, resolve, resolve_tree
from app.data.spec import Source, canonical_json, model_key
from app.pipeline.splits import make_split
from app.schemas.binning import Binning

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


def test_dataset_key_covers_the_data_not_the_catalog_info_or_order():
    key = ROOT.key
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
