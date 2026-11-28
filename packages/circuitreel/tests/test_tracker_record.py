"""The record of a fine-tune reaches the experiment tracker the run was logging to.

Each test trains a tiny LoRA with the Hugging Face Trainer in a child process, with a fault planted in the data
(half of the examples have no position the loss can grade) and ``circuitreel.watch`` added with its defaults.
The Trainer's own reporting opens the tracker run; nothing in the script names a sink. The tracker is then read
back with its own library: MLflow and Trackio from this process, W&B (offline) from inside the child."""
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
import torch

pytest.importorskip("safetensors")
pytest.importorskip("peft")

from circuitreel.integrations import trackers as T  # noqa: E402
from test_offline import base_dir  # noqa: E402

SRC = Path(__file__).resolve().parent.parent / "src"
FAULT = "no_training_targets"

SCRIPT = """
    import hashlib, json, random, sys, torch, peft
    from transformers import AutoModelForCausalLM, Trainer, TrainerCallback, TrainingArguments, set_seed
    import circuitreel
    tracker, mode, run, out, base = sys.argv[1:6]
    set_seed(0)
    model = peft.get_peft_model(AutoModelForCausalLM.from_pretrained(base),
                                peft.LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"]))
    g = torch.Generator().manual_seed(3)
    data = []
    for i, x in enumerate(torch.randint(1, 24, (96, 8), generator=g)):
        labels = x.clone()
        if i % 2 == 0:                       # the planted fault: only the first token is a label, which grades nothing
            labels[1:] = -100
        data.append({"input_ids": x, "labels": labels})
    drawn = []
    class Dies(TrainerCallback):
        def on_step_end(self, args, state, control, **kw):
            drawn.append((random.random(), float(torch.rand(()))))      # what a training loop's own draws would see
            if mode == "dies" and state.global_step == 7:
                raise RuntimeError("out of memory, say")
    args = TrainingArguments(output_dir=out, max_steps=12, per_device_train_batch_size=8, logging_steps=3,
                             report_to=[] if tracker == "none" else [tracker], save_strategy="no", use_cpu=True,
                             disable_tqdm=True, run_name="planted")
    trainer = Trainer(model=model, args=args, train_dataset=data, callbacks=[Dies()])
    kw = {}
    if len(sys.argv) > 6:
        kw["trackers"] = sys.argv[6]
    cb = circuitreel.watch(trainer, run, **kw)
    alerts = []
    if tracker == "wandb":
        import wandb
        wandb.init(project="circuitreel-test", mode="offline")
        wandb.run.alert = lambda title, text=None, level=None, **k: alerts.append([title, str(level)])
    trainer.train()
    h = hashlib.sha256()
    for name, p in sorted(model.named_parameters()):
        if p.requires_grad:
            h.update(p.detach().numpy().tobytes())
    open(out + ".end", "w").write(json.dumps({"weights": h.hexdigest(), "drawn": drawn}))
    if tracker == "wandb":
        s = wandb.run.summary
        print(json.dumps({"summary": {k: s[k] for k in s.keys() if k.startswith("circuitreel/") and not k.endswith("input_checks")},
                          "config": dict(wandb.run.config).get("circuitreel"), "alerts": alerts, "id": wandb.run.id,
                          "table": "circuitreel/input_checks" in s.keys()}))
"""


def train(tmp_path, tracker, mode="finishes", env=None, extra=()):
    tmp_path.mkdir(parents=True, exist_ok=True)
    script = tmp_path / "train.py"
    script.write_text(textwrap.dedent(SCRIPT))
    run = tmp_path / "runs" / f"{tracker}-{mode}"
    env = {**os.environ, "PYTHONPATH": str(SRC), "WANDB_MODE": "offline", "WANDB_SILENT": "true",
           "WANDB_DIR": str(tmp_path), "TRACKIO_DIR": str(tmp_path / "trackio"), "HF_HUB_OFFLINE": "1", **(env or {})}
    done = subprocess.run([sys.executable, str(script), tracker, mode, str(run), str(tmp_path / f"hf-{tracker}-{mode}"),
                           str(base_dir(tmp_path)), *extra], env=env, cwd=tmp_path, capture_output=True, text=True, timeout=600)
    assert (done.returncode != 0) == (mode == "dies"), done.stdout[-2000:] + done.stderr[-3000:]
    return run, done


def no_data(obj) -> bool:
    """Nothing in the record is a row of token ids or a piece of training text."""
    if isinstance(obj, dict):
        if {"input_ids", "text", "sample", "openings"} & set(obj) or isinstance(obj.get("labels"), list) or isinstance(obj.get("examples"), list):
            return False
        return all(no_data(v) for v in obj.values())
    if isinstance(obj, list):
        return all(no_data(v) for v in obj)
    return True


@pytest.fixture
def mlflow_store(tmp_path):
    """A tracking store of MLflow's own: a SQLite database, the kind MLflow 3 asks for (it refuses its older
    folder-of-files store unless told otherwise). Artifacts go to a folder beside it."""
    mlflow = pytest.importorskip("mlflow")
    pytest.importorskip("sqlalchemy")
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    client = mlflow.MlflowClient(tracking_uri=uri)
    client.create_experiment("fine-tunes", artifact_location=str(tmp_path / "artifacts"))
    return mlflow, uri, {"MLFLOW_TRACKING_URI": uri, "MLFLOW_EXPERIMENT_NAME": "fine-tunes", "MLFLOW_DISABLE_AGENT_HINT": "1"}


def test_mlflow_gets_the_record_in_the_trainers_own_run(tmp_path, mlflow_store):
    mlflow, uri, env = mlflow_store
    run, _ = train(tmp_path, "mlflow", env=env)
    refs = T.read_references(run)
    assert [r["tracker"] for r in refs] == ["mlflow"] and refs[0]["tracking_uri"] == uri
    client = mlflow.MlflowClient(tracking_uri=uri)
    got = client.get_run(refs[0]["run_id"])
    assert "loss" in got.data.metrics                    # the same run the Trainer logged its loss to
    tags = got.data.tags
    assert tags["circuitreel.state"] == "finished" and FAULT in tags["circuitreel.input_check_warnings"]
    assert tags["circuitreel.run_id"] == json.loads((run / "spool" / "spool.json").read_text())["run_id"]
    assert got.data.metrics["circuitreel/input_check_warnings"] == 1 and got.data.metrics["circuitreel/last_step"] == 12
    assert got.data.metrics["circuitreel/first_batch/examples_without_targets"] == 4
    names = {a.path for a in client.list_artifacts(got.info.run_id, "circuitreel")}
    assert names == {"circuitreel/record.json", "circuitreel/record.md"}
    local = Path(client.download_artifacts(got.info.run_id, "circuitreel", str(tmp_path / "dl")))
    record = json.loads((local / "record.json").read_text())
    assert record["format"] == T.RECORD_FORMAT and record["state"] == "finished" and no_data(record)
    assert [f["id"] for f in record["input_checks"]["warnings"]] == [FAULT]
    assert (run / "spool" / "first_batch.json").read_text().count('"input_ids"') > 1      # the data stayed on disk only
    text = (local / "record.md").read_text()
    assert FAULT in text and "state**: finished, step 12 of 12" in text


def test_sending_to_a_tracker_leaves_training_bit_identical(tmp_path, mlflow_store):
    """With the record sent (twice, from inside the training process) and with ``trackers="off"``, the run ends
    with the same weights, and the random numbers a training loop would draw along the way are the same.
    MLflow draws nothing from those generators today: this test also passes with ``random_state_kept`` taken out.
    The guard is there for a tracker library that does."""
    _, _, env = mlflow_store
    ends = []
    for extra in ((), ("off",)):
        (tmp_path / "runs").mkdir(exist_ok=True)
        run, _ = train(tmp_path / ("sent" if not extra else "quiet"), "mlflow", env=env, extra=extra)
        ends.append(json.loads(Path(str(run.parent.parent / "hf-mlflow-finishes") + ".end").read_text()))
    assert T.read_references(tmp_path / "sent" / "runs" / "mlflow-finishes") and not T.read_references(tmp_path / "quiet" / "runs" / "mlflow-finishes")
    assert ends[0]["weights"] == ends[1]["weights"] and ends[0]["drawn"] == ends[1]["drawn"] and len(ends[0]["drawn"]) == 12


def test_mlflow_hears_of_a_run_that_died_and_off_sends_nothing(tmp_path, mlflow_store):
    mlflow, uri, env = mlflow_store
    run, _ = train(tmp_path, "mlflow", "dies", env=env)
    client = mlflow.MlflowClient(tracking_uri=uri)
    got = client.get_run(T.read_references(run)[0]["run_id"])
    assert got.data.tags["circuitreel.state"] == "aborted" and got.data.metrics["circuitreel/last_step"] < 12
    quiet, _ = train(tmp_path, "mlflow", env=env, extra=("off",))
    assert T.read_references(quiet) == []
    runs = client.search_runs([e.experiment_id for e in client.search_experiments()])
    silent = [r for r in runs if "circuitreel.state" not in r.data.tags]
    assert len(silent) == 1 and not any(k.startswith("circuitreel") for k in silent[0].data.metrics)


def test_the_record_is_sent_again_from_another_process_with_a_launchers_section(tmp_path, mlflow_store):
    """What reel does after a rented run: reopen the tracker run from the reference in the spool and add what
    only the launcher knows."""
    mlflow, uri, env = mlflow_store
    run, _ = train(tmp_path, "mlflow", env=env)
    extra = {"reel": {"scalars": {"cost_usd": 0.32, "rented_minutes": 5.6}, "tags": {"provider": "hyperbolic", "gpu": "H100:1"},
                      "lines": ["rented for 5.6 minutes, ended because the run finished"]}}
    out = T.send_record(run, extra=extra)
    assert out["failed"] == [] and [r["tracker"] for r in out["sent"]] == ["mlflow"]
    got = mlflow.MlflowClient(tracking_uri=uri).get_run(out["sent"][0]["run_id"])
    assert got.data.metrics["reel/cost_usd"] == pytest.approx(0.32) and got.data.tags["reel.provider"] == "hyperbolic"
    assert "circuitreel/cost_usd" not in got.data.metrics
    assert "rented for 5.6 minutes" in T.report(out["record"])
    # a tracker that cannot be reached from here is reported, and does not raise
    spool = run / "spool"
    doc = json.loads((spool / T.TRACKERS).read_text())
    doc["trackers"].append({"tracker": "mlflow", "run_id": "0" * 32, "tracking_uri": uri})
    (spool / T.TRACKERS).write_text(json.dumps(doc))
    out = T.send_record(run)
    assert len(out["sent"]) == 1 and len(out["failed"]) == 1 and out["failed"][0]["tracker"] == "mlflow"
    # a tracker run written to another machine's own disk is said to be out of reach, in words, and is not tried
    doc["trackers"] = [{"tracker": "trackio", "project": "p", "run": "r", "space_id": None, "host": "some-rented-machine"},
                       {"tracker": "mlflow", "run_id": "0" * 32, "tracking_uri": "file:/tmp/mlruns", "host": "some-rented-machine"}]
    (spool / T.TRACKERS).write_text(json.dumps(doc))
    out = T.send_record(run)
    assert out["sent"] == [] and "logged to the disk of some-rented-machine, not to a Space" in out["failed"][0]["error"]
    assert "in a store on the disk of some-rented-machine (file:/tmp/mlruns)" in out["failed"][1]["error"]


def test_wandb_gets_summary_config_table_and_one_alert_per_warning(tmp_path):
    pytest.importorskip("wandb")
    run, done = train(tmp_path, "wandb")
    out = json.loads(done.stdout.strip().splitlines()[-1])
    s = out["summary"]
    assert s["circuitreel/state"] == "finished" and FAULT in s["circuitreel/input_check_warnings"]
    assert s["circuitreel/first_batch/examples_without_targets"] == 4 and s["circuitreel/last_step"] == 12
    assert out["config"]["run_id"] == s["circuitreel/run_id"] and out["table"]
    assert out["alerts"] == [[f"circuitreel input check: {FAULT}", "AlertLevel.WARN"]]       # once, though sent twice
    assert T.read_references(run) == [{"tracker": "wandb", "run_id": out["id"], "project": "circuitreel-test",
                                       "entity": T.read_references(run)[0]["entity"], "url": None}]


def test_trackio_gets_alerts_an_agent_can_poll_also_when_the_run_dies(tmp_path):
    pytest.importorskip("trackio")
    run, _ = train(tmp_path, "trackio", "dies")
    ref = T.read_references(run)[0]
    assert ref["tracker"] == "trackio" and ref["project"] and ref["run"]
    read = textwrap.dedent("""
        import json, sys
        from trackio.sqlite_storage import SQLiteStorage as S
        project, run = sys.argv[1:3]
        print(json.dumps({"alerts": S.get_alerts(project),
                          "warnings": S.get_metric_values(project, run, "circuitreel/input_check_warnings")}))
    """)                                                  # its own process: Trackio reads TRACKIO_DIR when imported
    done = subprocess.run([sys.executable, "-c", read, ref["project"], ref["run"]], capture_output=True, text=True,
                          env={**os.environ, "TRACKIO_DIR": str(tmp_path / "trackio")}, timeout=120)
    assert done.returncode == 0, done.stderr[-2000:]
    out = json.loads(done.stdout.strip().splitlines()[-1])
    titles = {a["title"]: a["level"] for a in out["alerts"]}
    assert titles == {f"circuitreel input check: {FAULT}": "warn", "circuitreel: the run ended without finishing": "error"}
    assert out["warnings"] and all(v["value"] == 1 for v in out["warnings"])


def test_a_reference_never_carries_a_login():
    assert T.without_login("https://alice:s3cret@mlflow.lab.example:5000/x") == "https://mlflow.lab.example:5000/x"
    assert T.without_login("https://token@mlflow.lab.example") == "https://mlflow.lab.example"
    for plain in ("http://127.0.0.1:5001", "sqlite:////tmp/a@b/mlflow.db", "file:/tmp/mlruns", "databricks", None):
        assert T.without_login(plain) == plain


def test_record_before_the_first_batch_says_the_checks_have_not_run(tmp_path):
    from circuitreel import SnapshotWriter
    from tiny_model import Tiny
    torch.manual_seed(0)
    w = SnapshotWriter(Tiny(), tmp_path / "r" / "spool", every=2, total_steps=4)
    record = T.run_record(tmp_path / "r")
    assert record["state"] == "running" and record["input_checks"]["ready"] is False
    assert T.tags(record)["circuitreel/input_check_warnings"] == "not checked yet" and T.alerts(record) == []
    assert "have not run" in T.report(record)
    w.close("aborted")
    assert [a["id"] for a in T.alerts(T.run_record(tmp_path / "r"))] == ["state:aborted"]


def test_track_command_sends_an_untracked_run_with_its_logged_rows(tmp_path, mlflow_store, capsys):
    """A run that logged to no tracker (a rented machine with no tracker credentials, say) is sent afterwards:
    a new MLflow run with the trainer's loss rows, and the record."""
    from circuitreel.cli import main
    mlflow, uri, env = mlflow_store
    run, _ = train(tmp_path, "none")
    assert T.read_references(run) == []
    assert main(["track", str(run)]) == 2 and "names no tracker run" in capsys.readouterr().err
    assert main(["track", str(run), "--to", "mlflow", "--tracking-uri", uri, "--project", "fine-tunes"]) == 0
    out = capsys.readouterr().out
    assert "started a new mlflow run and sent 4 logged row(s)" in out and "1 input-check warning(s)" in out
    client = mlflow.MlflowClient(tracking_uri=uri)
    exp = client.get_experiment_by_name("fine-tunes")
    (got,) = client.search_runs([exp.experiment_id])
    assert got.info.run_name == "none-finishes" and got.info.status == "FINISHED"
    logged = [json.loads(line) for line in (run / "spool" / "trainer_log.jsonl").read_text().splitlines()]
    hist = client.get_metric_history(got.info.run_id, "loss")
    assert [(m.step, m.value) for m in hist] == [(r["step"], pytest.approx(r["loss"])) for r in logged if "loss" in r]
    assert got.data.tags["circuitreel.state"] == "finished" and FAULT in got.data.tags["circuitreel.input_check_warnings"]
    # and again into the same tracker run, by its id: nothing new is started
    assert main(["track", str(run), "--to", "mlflow", "--tracking-uri", uri, "--run-id", got.info.run_id]) == 0
    assert len(client.search_runs([exp.experiment_id])) == 1
