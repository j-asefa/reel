"""scripts/independent_probe: task generator, faults and packing assertions, lesion ordering, packets, scoring.

No GPU, no rental. The tokenizer-dependent test is skipped when the Qwen3 tokenizer cannot be loaded.
"""
import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "independent_probe"))

import faults  # noqa: E402
import judge  # noqa: E402
import packets  # noqa: E402
import probes  # noqa: E402
import score  # noqa: E402
import smoke  # noqa: E402
import spec  # noqa: E402
import suite  # noqa: E402
import task  # noqa: E402

transformers = pytest.importorskip("transformers")


def test_every_main_seed_passes_the_duplicate_and_disjointness_audit():
    shas = set()
    for seed in (spec.DEV_SEED, *spec.MAIN_SEEDS):
        a = task.audit(seed)
        assert a["train_rows"] == spec.N_TRAIN and a["heldout"] == spec.N_HELDOUT
        shas.add(a["train_sha256"])
    assert len(shas) == 11                                   # each seed has its own training set
    assert len({task.audit(s)["heldout_sha256"] for s in (100, 101)}) == 1       # held-out set is fixed


def test_parser_and_scoring_are_exact():
    ok = '{"city":"Oslo","priority":"urgent"}<|im_end|>'
    assert task.score(" " + ok, "Oslo", "urgent") == {"valid": True, "city": True, "priority": True, "exact": True, "stopped": True}
    assert not task.score('{"city":"Oslo","priority":"urgent"}\nRequest: x', "Oslo", "urgent")["stopped"]
    assert not task.score('{"city":"Oslo","priority":"urgent","x":1}<|im_end|>', "Oslo", "urgent")["valid"]
    assert not task.score('{"city":"Oslo","priority":"high"}<|im_end|>', "Oslo", "urgent")["valid"]
    assert task.score('{"city":"Oslo","priority":"normal"}<|im_end|>', "Oslo", "urgent") == {
        "valid": True, "city": True, "priority": False, "exact": False, "stopped": True}


def test_the_two_task_roles_use_different_templates_and_combinations():
    train, held = task.training_set(100), task.heldout_set()
    assert {r["family"] for r in train}.isdisjoint({r["family"] for r in held})
    kinds = {r["kind"] for r in train}
    assert kinds == {"plain", "distractor", "negation"}
    assert all(r["distractor"] for r in train if r["kind"] == "distractor")
    dev = task.dev_set()
    assert {r["family"] for r in dev["heldout"]} == set(task.FAMILY_ROLE["dev"])


def test_probe_files_have_the_specified_shape():
    rows = probes.task_probe_rows()
    assert [sum(r["group"] == g for r in rows) for g in ("task", "chatml", "stop")] == [24, 24, 24]
    reqs = probes.select_requests()
    for kind in probes.TYPES:
        assert sum(r["kind"] == kind for r in reqs) == 8
        assert sum(r["kind"] == kind and r["priority"] == "urgent" for r in reqs) == 4
    assert all(r["prompt"].endswith("JSON:") and r["target"].startswith(" {") for r in rows if r["group"] == "task")
    assert all(r["prompt"].endswith("<|im_start|>assistant\n") for r in rows if r["group"] == "chatml")
    assert all(r["target"] == "<|im_end|>" for r in rows if r["group"] == "stop")
    trained = {r["request"] for r in task.training_set(100)}
    assert not any(r["request"] in trained for r in reqs)


@pytest.fixture(scope="module")
def tok():
    try:
        return transformers.AutoTokenizer.from_pretrained(spec.MODEL, revision=spec.MODEL_REVISION)
    except Exception as e:                                   # noqa: BLE001
        pytest.skip(f"tokenizer unavailable: {e}")


def test_packing_assertions_hold_for_every_condition_and_reject_the_wrong_fault(tok):
    res = smoke.packing_smoke(tok)
    assert res["total_examples_checked"] == 6 * 2 * 2 * spec.BATCH
    assert len(res["negative_controls"]) == 3


def test_a_collator_that_does_not_mask_the_end_token_is_caught(tok):
    enc = lambda s: tok.encode(s, add_special_tokens=False)
    marker = enc(faults.ANSWER_MARKER)
    feats = [{"input_ids": enc(faults.text("answer_not_trained", r, tok.eos_token))} for r in faults.rows("clean", 100)[:16]]

    class LeaksEnd:                                           # masks the JSON but not the end token
        def __call__(self, fs):
            b = smoke._inner("padded", tok.pad_token_id)(fs)
            for r, s, e in faults._spans(b, fs):
                k = faults.answer_start(b["input_ids"][r, s:e].tolist(), marker)
                b["labels"][r, s + k:e - 1] = -100
            return b
    with pytest.raises(AssertionError, match="answer or end-token label"):
        faults.check_batch("answer_not_trained", LeaksEnd()([dict(f) for f in feats]), feats, tok, marker, tok.eos_token_id)


def test_dataset_checks():
    for cond in spec.CONDITIONS:
        faults.check_dataset(cond, 100)
    pairs = lambda c: sorted((r["answer_city"], r["answer_priority"]) for r in faults.rows(c, 100))
    assert pairs("clean") == pairs("uninformative_labels")
    assert [r["answer_city"] for r in faults.rows("clean", 100)] != [r["answer_city"] for r in faults.rows("uninformative_labels", 100)]


def tiny_llama():
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(0)
    return LlamaForCausalLM(LlamaConfig(hidden_size=32, num_attention_heads=4, num_key_value_heads=2, num_hidden_layers=4,
                                        intermediate_size=64, vocab_size=24, max_position_embeddings=32, bos_token_id=0,
                                        eos_token_id=0, pad_token_id=0, attn_implementation="sdpa"))


P = [[1, 5, 2, 7, 1], [3, 8, 4, 9, 3], [2, 6, 1, 10, 5, 11, 1]]
T = [5, 8, 10]


def test_lesion_is_minus_four_upstream_of_the_patch_point_and_restoration_returns_the_clean_value():
    res = smoke.ordering_smoke(tiny_llama, P, T, head_dim=8)
    assert [c["family"] for c in res["cases"]] == ["attn", "mlp"]
    assert all(c["true_site_restores_clean_logprob"] and c["other_sites_min_gap"] > 1e-3 for c in res["cases"])


def test_a_lesion_placed_downstream_of_the_patch_point_fails_the_ordering_check(monkeypatch):
    # Negative control: scale the MLP output AFTER the recorder's tap (hook registered later), which is the wrong order.
    real = suite.Lesions.install_mlp

    def late(self, mlps):
        self._late = mlps
    monkeypatch.setattr(suite.Lesions, "install_mlp", late)
    orig_attach = __import__("circuitreel.integrations.hf_attention", fromlist=["attach"]).attach

    def attach_then_lesion(model, **kw):
        ad = orig_attach(model, **kw)
        for lesions in [x for x in _LESIONS]:
            real(lesions, lesions._late)
        return ad
    _LESIONS = []
    orig_init = suite.Lesions.__init__

    def init(self, *a, **k):
        orig_init(self, *a, **k)
        _LESIONS.append(self)
    monkeypatch.setattr(suite.Lesions, "__init__", init)
    monkeypatch.setattr("circuitreel.integrations.hf_attention.attach", attach_then_lesion)
    with pytest.raises(AssertionError, match="downstream of the patch point|did not return|also removed"):
        smoke.ordering_smoke(tiny_llama, P, T, head_dim=8)


def test_randomization_p_values_and_holm():
    assert score.randomization_p([1] * 10) == pytest.approx(2 / 1024)
    assert score.randomization_p([0] * 10) == 1.0
    assert score.randomization_p([1, 1, 1, 1, 1, 1, 1, 1, 1, -1]) == pytest.approx(22 / 1024)   # sum 8: 0, 1, 9 or 10 negative flips (1+10+10+1)
    h = score.holm({"C-B": 0.01, "A-C": 0.04})
    assert h["C-B"]["holm_p"] == pytest.approx(0.02) and h["A-C"]["holm_p"] == pytest.approx(0.04)
    assert all(v["significant"] for v in h.values())


def _rows(clean_acc=0.95, fault_acc=0.5, correct=None, per_seed=True):
    rows = []
    for s in spec.MAIN_SEEDS:
        rows.append({"code": f"c{s}", "condition": "clean", "seed": s, "accuracy": clean_acc, "stop_rate": 1.0,
                     "arms": {a: {"fault": False, "primary": "none"} for a in "BCA"}})
        for f in spec.FAULTS:
            ok = {"B": False, "C": False, "A": False} if correct is None else correct(f, s)
            rows.append({"code": f"{f}{s}", "condition": f, "seed": s, "accuracy": fault_acc,
                         "stop_rate": 0.0 if f == "missing_eos" else 1.0,
                         "arms": {a: {"fault": True, "primary": spec.LABEL[f] if ok[a] else "other"} for a in "BCA"}})
    for r in rows:
        if r["condition"] == "missing_eos":
            r["accuracy"] = clean_acc
    return rows


def test_status_void_inconclusive_and_positive():
    assert score.primary(_rows(clean_acc=0.80))["status"].startswith("void")
    assert score.primary(_rows(fault_acc=0.9))["status"].startswith("inconclusive")           # no fault took
    res = score.primary(_rows(correct=lambda f, s: {"B": False, "C": False, "A": f in ("wrong_template", "missing_eos", "high_lr") or s < 5}))
    assert res["eligible"] == 50 and res["comparisons"]["A-C"]["net_gain"] > 0.2
    assert res["comparisons"]["A-C"]["positive"] and res["status"].startswith("positive")
    flat = score.primary(_rows())
    assert flat["status"].startswith("no demonstrated advantage")
    rows = _rows()
    rows[3]["arms"]["A"] = None
    assert "incomplete_paired_analysis" in score.primary(rows)


def test_a_missing_verdict_makes_the_analysis_incomplete_not_smaller():
    rows = _rows(correct=lambda f, s: {"B": False, "C": False, "A": True})
    rows[1]["arms"]["B"] = None
    res = score.primary(rows)
    assert res["status"].startswith("incomplete") and res["eligible"] == 50


def test_judge_verdict_schema():
    good = {"fault": True, "primary": "missing_end_token", "secondary": None, "confidence": 0.7, "evidence": ["loss.jsonl: 1.2"]}
    p = Path(__file__).parent / "_verdict_tmp.json"
    try:
        p.write_text(json.dumps(good))
        assert judge.validate(p) == good
        p.write_text(json.dumps({**good, "evidence": [{"a": 1}]}))
        with pytest.raises(ValueError):
            judge.validate(p)
        p.write_text(json.dumps({**good, "primary": "wrong_template"}))
        with pytest.raises(ValueError):
            judge.validate(p)
    finally:
        p.unlink(missing_ok=True)


def test_judge_isolation_command_names_one_packet_and_no_home():
    argv = judge.bwrap_argv(Path("/p/r1/A"), Path("/o"), Path("/tmp/judge-home-x"), Path("/opt/bin/claude"))
    s = " ".join(argv)
    assert "--ro-bind /p/r1/A /work/in" in s and "--bind /o /work/out" in s and "--tmpfs /home" in s
    assert "--bind /tmp/judge-home-x /home/judge" in s and "--ro-bind /opt/bin/claude /opt/claude" in s
    assert str(Path.home()) not in s and "--share-net" not in s


def test_packets_arm_a_contains_the_exact_bytes_of_c_and_no_key_material(tmp_path):
    from circuitreel import Recorder
    from test_mlp_tap import make as make_mlp
    run = Recorder(make_mlp(), [[1, 2, 3, 4], [2, 3, 4, 5]], [5, 6], every=1, layer_groups=True, ablations=("zero", "mean"),
                   vocab=[str(i) for i in range(16)], run_info={"name": "x"}).to_dict()
    train = {"task": [{"prompt": "p", "expected": "e", "output": "o"}]}
    base = {"task": [{"prompt": "p", "expected": "e", "output": "b"}]}
    loss = tmp_path / "loss.jsonl"
    loss.write_text('{"step": 10, "loss": 1.0}\n')
    hashes = packets.build_run_packets("rabc", train, base, loss, run, tmp_path)
    assert set(hashes["B"]) == {"loss.jsonl", "samples.json"}
    assert set(hashes["C"]) == {"loss.jsonl", "samples.json", "probe_answers.json", "probe_summary.json"}
    assert set(hashes["A"]) == set(hashes["C"]) | {"interventions.json", "intervention_summary.json", "definitions.json"}
    for name in hashes["C"]:
        assert hashes["A"][name] == hashes["C"][name]
    assert hashes["B"]["samples.json"] == hashes["C"]["samples.json"]
    text = "".join(p.read_text() for arm in "BCA" for p in (tmp_path / "rabc" / arm).iterdir())
    for secret in ("condition", "wrong_template", "answer_not_trained", "training_seed"):
        assert secret not in text
    prompt = packets.judge_prompt("rabc", "C")
    assert "No intervention" not in prompt and "/work/in" in prompt and "/work/out/rabc.C.json" in prompt
    assert "interventions.json" in packets.judge_prompt("rabc", "A") and "interventions.json" not in packets.judge_prompt("rabc", "C")


def test_orchestrator_releases_a_mismatched_machine_requeues_its_jobs_and_ends_good_ones_with_finish(tmp_path, monkeypatch):
    import orchestrate
    monkeypatch.setattr(orchestrate, "S", tmp_path)
    monkeypatch.setattr(orchestrate, "NOTIFY", tmp_path / "notify.jsonl")

    class Fake:
        def __init__(self):
            self.launched, self.released, self.finished, self.bad = [], [], [], {"st-01"}

        def launch(self, name, ids):
            self.launched.append((name, ids))

        def instance(self, name):
            return (f"id-{name}", "active")

        def release(self, name):
            self.released.append(name)

        def mismatch(self, rental):
            return rental.removeprefix("id-") in self.bad

        def markers_ready(self, rental, markers):
            return rental.removeprefix("id-") not in self.bad

        def finish(self, rental, markers, out):
            self.finished.append((rental, markers))
            return 0

        def pull(self, rental, rel, out):
            self.pulled = getattr(self, "pulled", []) + [(rental, rel)]
            return True
    cloud, state = Fake(), orchestrate.State(tmp_path / "state.json")
    ceiling = {"usd": 50, "minutes": 600, "approved_by": "owner", "approved_at": "now"}
    orchestrate.act(state, cloud, ceiling)                       # launches st-01, sees the mismatch and releases it
    assert cloud.released == ["st-01"] and state.d["mismatches"] == 1
    assert state.d["machines"]["st-01"]["status"] == "released_environment_mismatch" and state.d["done"] == []
    first_jobs = state.d["machines"]["st-01"]["jobs"]
    orchestrate.act(state, cloud, ceiling)                       # its jobs go to a new machine, which matches and is ended
    assert cloud.launched[-1][1] == first_jobs and cloud.launched[-1][0] == "st-02"
    assert state.d["done"] == first_jobs and cloud.finished and "ip/lesion-100/JOB_DONE" in cloud.finished[0][1]
    assert ("id-st-02", "ip/clean-100") in cloud.pulled         # the clean run was stored before the machine was ended
    assert cloud.pulled.count(("id-st-02", "ip/clean-100")) == 1
    # resume: a new State object reads the same file and does not redo finished jobs
    again = orchestrate.State(tmp_path / "state.json")
    assert again.d["done"] == first_jobs


def test_finish_exit_3_keeps_the_verified_jobs_and_does_not_rerun_them(tmp_path, monkeypatch):
    import orchestrate
    monkeypatch.setattr(orchestrate, "S", tmp_path)
    monkeypatch.setattr(orchestrate, "NOTIFY", tmp_path / "notify.jsonl")

    class Fake:
        launched = []

        def launch(self, name, ids):
            self.launched.append(name)

        def instance(self, name):
            return (f"id-{name}", "active")

        def mismatch(self, rental):
            return False

        def markers_ready(self, rental, markers):
            return True

        def pull(self, rental, rel, out):
            return True

        def finish(self, rental, markers, out):
            return 3
    cloud, state = Fake(), orchestrate.State(tmp_path / "state.json")
    orchestrate.act(state, cloud, {"usd": 50, "minutes": 600, "approved_by": "o", "approved_at": "n"})
    m = state.d["machines"]["st-01"]
    assert m["status"] == "finished_shutdown_unconfirmed" and m["jobs"][0] in state.d["done"]


def test_committed_spend_counts_ended_and_live_machines_and_blocks_launches_over_the_ceiling():
    import orchestrate
    d = {"machines": {"a": {"status": "finished", "launched": 0, "at": 100 * 60}, "b": {"status": "running", "launched": 0}}}
    got = orchestrate.committed_usd(d, 10 ** 9)
    assert abs(got - (min((100 + 20) / 60 * 1.09, 3.5) + 3.5)) < 1e-9


def test_orchestrator_stops_at_the_approved_ceiling_and_says_incomplete(tmp_path, monkeypatch):
    import orchestrate
    monkeypatch.setattr(orchestrate, "S", tmp_path)
    monkeypatch.setattr(orchestrate, "NOTIFY", tmp_path / "notify.jsonl")
    state = orchestrate.State(tmp_path / "s.json")
    # committed spend is now computed from the machines: a ceiling below one more rental (3.5) allows no launch

    class Never:
        def launch(self, *a):
            raise AssertionError("launched past the ceiling")
    orchestrate.act(state, Never(), {"usd": 3, "minutes": 600, "approved_by": "o", "approved_at": "n"})
    assert state.d["status"].startswith("INCOMPLETE")


def test_a_launch_that_never_gets_an_instance_is_freed_and_its_job_requeued(tmp_path, monkeypatch):
    import orchestrate
    monkeypatch.setattr(orchestrate, "S", tmp_path)
    monkeypatch.setattr(orchestrate, "NOTIFY", tmp_path / "notify.jsonl")
    monkeypatch.setattr(orchestrate, "MAX_AT_ONCE", 1)

    class NoCapacity:
        launched = []

        def launch(self, name, ids):
            self.launched.append((name, ids))

        def instance(self, name):
            return None
    cloud, state = NoCapacity(), orchestrate.State(tmp_path / "state.json")
    ceiling = {"usd": 50, "minutes": 600, "approved_by": "o", "approved_at": "n"}
    t = [1000.0]
    orchestrate.act(state, cloud, ceiling, now=lambda: t[0])
    t[0] += 26 * 60
    orchestrate.act(state, cloud, ceiling, now=lambda: t[0])
    assert state.d["machines"]["st-01"]["status"] == "launch_failed"
    orchestrate.act(state, cloud, ceiling, now=lambda: t[0])
    assert cloud.launched[-1][1] == cloud.launched[0][1] and cloud.launched[-1][0] == "st-02"
    assert orchestrate.committed_usd(state.d, t[0]) == orchestrate.RENTAL_CAP_USD


def test_a_machine_that_vanishes_before_collection_is_lost_and_its_job_held_not_rerun(tmp_path, monkeypatch):
    import orchestrate
    monkeypatch.setattr(orchestrate, "S", tmp_path)
    monkeypatch.setattr(orchestrate, "NOTIFY", tmp_path / "notify.jsonl")
    monkeypatch.setattr(orchestrate, "MAX_AT_ONCE", 1)

    class Vanish:
        up, launched = True, []

        def launch(self, name, ids):
            self.launched.append(ids)

        def instance(self, name):
            return ("id-1", "active") if self.up else None

        def mismatch(self, rental):
            return False

        def markers_ready(self, rental, markers):
            return False
    cloud, state = Vanish(), orchestrate.State(tmp_path / "state.json")
    ceiling = {"usd": 50, "minutes": 600, "approved_by": "o", "approved_at": "n"}
    orchestrate.act(state, cloud, ceiling)
    cloud.up = False
    for _ in range(orchestrate.MISSING_PASSES):
        orchestrate.act(state, cloud, ceiling)
    m = state.d["machines"]["st-01"]
    assert m["status"] == "lost_uncollected" and m["jobs"][0] in state.d["hold"]
    orchestrate.act(state, cloud, ceiling)
    assert all(m["jobs"][0] not in ids for ids in cloud.launched[1:])


def test_a_failed_finish_holds_the_job(tmp_path, monkeypatch):
    import orchestrate
    monkeypatch.setattr(orchestrate, "S", tmp_path)
    monkeypatch.setattr(orchestrate, "NOTIFY", tmp_path / "notify.jsonl")

    class Bad:
        def launch(self, name, ids): pass
        def instance(self, name): return ("id", "active")
        def mismatch(self, rental): return False
        def markers_ready(self, rental, markers): return True
        def pull(self, rental, rel, out): return True
        def finish(self, rental, markers, out): return 1
    state = orchestrate.State(tmp_path / "state.json")
    orchestrate.act(state, Bad(), {"usd": 50, "minutes": 600, "approved_by": "o", "approved_at": "n"})
    m = state.d["machines"]["st-01"]
    assert m["status"] == "finish_exit_1" and m["jobs"][0] in state.d["hold"] and m["jobs"][0] not in state.d["done"]


def test_a_changed_host_key_is_forgotten_and_the_ssh_retried(monkeypatch):
    import types
    import orchestrate
    calls = []

    def fake_run(argv, **kw):
        calls.append(argv)
        if argv[0] == "ssh-keygen":
            return types.SimpleNamespace(returncode=0, stdout="", stderr="")
        first = sum(1 for a in calls if a[0] != "ssh-keygen") == 1
        return types.SimpleNamespace(returncode=255 if first else 0, stdout="ok",
                                     stderr="Host key verification failed." if first else "")
    monkeypatch.setattr(orchestrate.subprocess, "run", fake_run)
    import sys
    monkeypatch.setitem(sys.modules, "rentguard", types.ModuleType("rentguard"))
    monkeypatch.setitem(sys.modules, "rentguard.streams", types.SimpleNamespace(ssh_argv=lambda h, p, u, k, c: ["ssh", h, c]))
    r = types.SimpleNamespace(host="10.0.0.9", port=22, user="ubuntu")
    res = orchestrate.Cloud()._ssh(r, "true", text=True)
    assert res.returncode == 0 and ["ssh-keygen", "-R", "10.0.0.9"] in calls


def test_judge_driver_picks_one_copy_per_run_and_refuses_duplicates(tmp_path):
    import json as _json
    import judge_all
    def mk(machine, job):
        d = tmp_path / "collected" / machine / "artifacts" / "ip" / job
        d.mkdir(parents=True)
        (d / "train.json").write_text("{}")
        (d / "run.json").write_text("{}")
    mk("st-15", "x-101"); mk("st-41", "x-101"); mk("st-05", "y-100")
    st = {"done": ["x-101", "y-100"], "machines": {
        "st-15": {"status": "finished_shutdown_unconfirmed", "jobs": ["x-101"]},
        "st-41": {"status": "finished_shutdown_unconfirmed", "jobs": ["x-101"]},
        "st-05": {"status": "finished", "jobs": ["y-100"]}}}
    (tmp_path / "state.json").write_text(_json.dumps(st))
    with pytest.raises(SystemExit):
        judge_all.run_dirs(tmp_path)
    st["decisions"] = {"x-101": {"counts": "st-41"}}
    (tmp_path / "state.json").write_text(_json.dumps(st))
    got = judge_all.run_dirs(tmp_path)
    assert got["x-101"].parts[-4] == "st-41" and got["y-100"].parts[-4] == "st-05"


def test_lesion_record_setting_probes_the_final_checkpoint_with_the_lesion_on():
    """Amendment M regression: the restoration suite does not probe on construction, so record_setting
    must; a lesion record without observations is refused."""
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM
    from circuitreel.integrations.hf_attention import attach
    import lesion_run
    import suite
    torch.manual_seed(0)
    model = LlamaForCausalLM(LlamaConfig(hidden_size=32, num_attention_heads=4, num_key_value_heads=2,
                                         num_hidden_layers=4, intermediate_size=64, vocab_size=24,
                                         max_position_embeddings=32, bos_token_id=0, eos_token_id=0,
                                         pad_token_id=0, attn_implementation="sdpa")).eval()
    lesions = suite.Lesions(model, 8)
    name = suite.register_lesion_attention(lesions, "sdpa")
    lesions.install_mlp({i: l.mlp for i, l in enumerate(model.model.layers)})
    adapter = attach(model, base_impl=name, mlp=True)
    chosen = [{"ids": [1, 5, 2, 7], "target": [5], "label": "t", "foil": None},
              {"ids": [3, 8, 4, 9], "target": [8], "label": "t", "foil": None}]
    lesions.sites = {("mlp", 3): True}
    run = lesion_run.record_setting(model, chosen, adapter, lesions, 600, "x", str)
    assert run["steps"] == [600] and len(run["observations"]) == 2
    effects = run["observations"][0]["effects"]
    assert "base/mlp_L3" in effects and "base/layer_L3" in effects
    lesions.remove()
    adapter.detach()


def test_lesion_verdict_schema():
    import tempfile
    good = {"disrupted": True, "family": "mlp", "layer": 6, "confidence": 0.7, "evidence": ["interventions.json: x"]}
    none = {"disrupted": False, "family": None, "layer": None, "confidence": 0.6, "evidence": ["samples.json: y"]}
    bad = [dict(good, layer=28), dict(good, family="head"), dict(none, family="attn"), dict(good, layer="6")]
    with tempfile.TemporaryDirectory() as t:
        p = Path(t) / "v.json"
        for v in (good, none):
            p.write_text(json.dumps(v))
            assert judge.validate_lesion(p, 28) == v
        for v in bad:
            p.write_text(json.dumps(v))
            with pytest.raises(ValueError):
                judge.validate_lesion(p, 28)


def test_lesion_prompt_names_no_site_and_lesion_packets_say_restoration_is_not_the_base_model():
    p = packets.lesion_prompt("rabc", "A", 28)
    assert "/work/out/rabc.A.json" in p and "layer 6" not in p and "layer 20" not in p
    assert "UNCHANGED fine-tuned checkpoint" in packets.LESION_NOTE and "not the pretrained base model" in packets.LESION_NOTE


def test_score_driver_builds_rows_from_key_train_and_verdicts(tmp_path):
    import json as _json
    import score_all
    jd = tmp_path / "judging"; (jd / "key").mkdir(parents=True); (jd / "verdicts").mkdir()
    run = tmp_path / "run"; run.mkdir()
    (run / "train.json").write_text(_json.dumps({"field_accuracy": 0.4, "stop_rate": 0.9}))
    (jd / "key" / "key.json").write_text(_json.dumps([{"code": "r1", "condition": "high_lr", "seed": 100, "dir": str(run)}]))
    good = {"fault": True, "primary": "learning_rate_too_high", "secondary": None, "confidence": 0.8, "evidence": ["loss.jsonl: x"]}
    (jd / "verdicts" / "r1.A.json").write_text(_json.dumps(good))
    (jd / "verdicts" / "r1.B.json").write_text("{not json")
    rows = score_all.primary_rows(jd)
    assert rows[0]["accuracy"] == 0.4 and rows[0]["arms"]["A"] == good
    assert rows[0]["arms"]["B"] is None and rows[0]["arms"]["C"] is None          # invalid and missing stay missing
    lj = tmp_path / "judging-lesion"; (lj / "key").mkdir(parents=True); (lj / "verdicts").mkdir()
    les = tmp_path / "les"; les.mkdir()
    (les / "train.json").write_text(_json.dumps({"field_accuracy": 0.5, "unlesioned_accuracy": 0.95, "restored_accuracy": 0.95}))
    (lj / "key" / "key.json").write_text(_json.dumps([{"code": "l1", "seed": 100, "family": "mlp", "layer": 6, "dir": str(les)},
                                                     {"code": "l2", "seed": 100, "family": None, "layer": None, "dir": str(les)}]))
    (lj / "key" / "meta.json").write_text(_json.dumps({"n_layers": 28}))
    (lj / "verdicts" / "l1.A.json").write_text(_json.dumps({"disrupted": True, "family": "mlp", "layer": 6, "confidence": 0.9, "evidence": ["a: b"]}))
    (lj / "verdicts" / "l2.A.json").write_text(_json.dumps({"disrupted": False, "family": None, "layer": None, "confidence": 0.9, "evidence": ["a: b"]}))
    lr = score_all.lesion_rows(lj)
    assert lr[0]["lesion"] == {"family": "mlp", "layer": 6} and lr[0]["arms"]["A"] == {"family": "mlp", "layer": 6}
    assert lr[1]["lesion"] is None and lr[1]["arms"]["A"] is None and lr[0]["clean_accuracy"] == 0.95
