"""Integrations against the real libraries (skipped when a library is absent).

Trackers: the values a tracker receives must equal what the record says.
Trainers: a run with the callback must end with bit-identical weights to one without.
"""
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
import torch
from torch import nn

from circuitreel import Recorder
from tiny_model import Tiny

PROMPTS, TARGETS = [[1, 5, 2, 7, 1], [3, 8, 4, 9, 6, 2, 3]], [5, 8]
HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "src"


class ListSink:
    def __init__(self):
        self.probes, self.exports = [], []

    def on_probe(self, step, metrics):
        self.probes.append((step, metrics))

    def on_export(self, run, files):
        self.exports.append((run, files))


def tiny_training(sinks, tmp_path, steps=6):
    torch.manual_seed(0)
    model = Tiny()
    opt = torch.optim.Adam(model.parameters(), 1e-2)
    rec = Recorder(model, PROMPTS, TARGETS, every=2, sinks=sinks, eval_fn=lambda m: {"acc": 0.5})
    g = torch.Generator().manual_seed(1)
    for s in range(1, steps + 1):
        x = torch.randint(0, 12, (8, 6), generator=g)
        loss = nn.functional.cross_entropy(model(x[:, :-1]).flatten(0, 1), x[:, 1:].flatten())
        opt.zero_grad(); loss.backward(); opt.step()
        rec.after_step(s, loss=loss)
    return rec.export(tmp_path / "run.json", dashboard=tmp_path / "dashboard.html")


def expected_from_record(run, step):
    """Independent recomputation of the sink metrics from the exported record."""
    obs = [o for o in run["observations"] if o["step"] == step]
    out = {"mean_p_target": sum(o["baseline"]["p_target"] for o in obs) / len(obs),
           "probes_correct": sum(o["baseline"]["top_id"] == p["target_id"] for o, p in zip(obs, run["prompts"])) / len(obs)}
    for h in run["probe"]["heads"]:
        hid = h["id"]
        for kind in ("zero", "mean"):
            for metric in ("logprob", "margin"):
                out[f"delta_{metric}/{kind}/{hid}"] = sum(o["effects"][f"{kind}/{hid}"][metric] - o["baseline"][metric]
                                                          for o in obs) / len(obs)
        masses = []
        for o, p in zip(obs, run["prompts"]):
            pos = [i for i in range(p["query_position"]) if p["token_ids"][i] == p["target_id"]]
            if pos:
                masses.append(sum(o["attention"][hid]["weights"][i] for i in pos))
        out[f"answer_attention/{hid}"] = sum(masses) / len(masses) if masses else None
        out[f"max_attention_logit/{hid}"] = max(o["attention"][hid]["max_logit"] for o in obs)
        out[f"attention_entropy/{hid}"] = sum(o["attention"][hid]["entropy"] for o in obs) / len(obs)
    out["max_attention_logit"] = max(out[f"max_attention_logit/{h['id']}"] for h in run["probe"]["heads"])
    for kind in ("zero", "mean"):
        for layer in ("layer_L0", "layer_L1"):
            out[f"delta_logprob/{kind}/{layer}"] = sum(o["effects"][f"{kind}/{layer}"]["logprob"] - o["baseline"]["logprob"]
                                                       for o in obs) / len(obs)
    return out


def test_sink_metrics_match_record(tmp_path):
    sink = ListSink()
    run = tiny_training([sink], tmp_path)
    assert [s for s, _ in sink.probes] == run["steps"] == [0, 2, 4, 6]
    for step, m in sink.probes:
        exp = expected_from_record(run, step)
        for k, v in exp.items():
            assert (m[k] is None) == (v is None), k
            if v is not None:
                assert m[k] == pytest.approx(v, abs=1e-5), (step, k)
        assert m["acc"] == 0.5 and "train_loss" not in m
    (r, files), = sink.exports
    assert set(files) == {"run_json", "dashboard"} and all(Path(f).exists() for f in files.values())


def test_tensorboard_sink(tmp_path):
    pytest.importorskip("tensorboard")
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    from circuitreel.integrations import TensorBoardSink
    run = tiny_training([TensorBoardSink(tmp_path / "tb")], tmp_path)
    acc = EventAccumulator(str(tmp_path / "tb")); acc.Reload()
    ev = acc.Scalars("circuitreel/delta_logprob/mean/L1H0")
    assert [e.step for e in ev] == run["steps"]
    for e in ev:
        assert e.value == pytest.approx(expected_from_record(run, e.step)["delta_logprob/mean/L1H0"], abs=1e-5)
    assert "circuitreel/files/text_summary" in acc.Tags()["tensors"]   # TensorBoard suffixes text tags


def _run_isolated(code, env_extra, tmp_path):
    env = {**os.environ, **env_extra, "PYTHONPATH": f"{SRC}{os.pathsep}{HERE}"}
    r = subprocess.run([sys.executable, "-c", textwrap.dedent(code)], env=env, cwd=tmp_path,
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    return json.loads(r.stdout.strip().splitlines()[-1])


COMMON = """
    import json, torch
    from pathlib import Path
    from test_integrations import tiny_training, expected_from_record
"""


def test_wandb_sink_offline(tmp_path):
    pytest.importorskip("wandb")
    out = _run_isolated(COMMON + """
    import wandb
    from circuitreel.integrations import WandbSink
    wb = wandb.init(project="circuitreel-test", mode="offline")
    run = tiny_training([WandbSink()], Path("."))
    summary = {k: wb.summary[k] for k in ("circuitreel/step", "circuitreel/mean_p_target", "circuitreel/delta_logprob/zero/L0H1")}
    exp = expected_from_record(run, run["steps"][-1])
    wb.finish()
    print(json.dumps({"summary": summary, "exp_mean": exp["mean_p_target"], "exp_delta": exp["delta_logprob/zero/L0H1"],
                      "last": run["steps"][-1], "files": sorted(p.name for p in Path("wandb").rglob("*.html"))}))
    """, {"WANDB_MODE": "offline", "WANDB_DIR": str(tmp_path), "WANDB_SILENT": "true"}, tmp_path)
    assert out["summary"]["circuitreel/step"] == out["last"]
    assert out["summary"]["circuitreel/mean_p_target"] == pytest.approx(out["exp_mean"], abs=1e-5)
    assert out["summary"]["circuitreel/delta_logprob/zero/L0H1"] == pytest.approx(out["exp_delta"], abs=1e-5)
    assert any(f.endswith(".html") for f in out["files"]), out["files"]   # dashboard logged as wandb.Html


def test_trackio_sink_local(tmp_path):
    pytest.importorskip("trackio")
    out = _run_isolated(COMMON + """
    import trackio
    from trackio.sqlite_storage import SQLiteStorage
    from circuitreel.integrations import TrackioSink
    trackio.init(project="circuitreel-test", name="r1", embed=False)
    run = tiny_training([TrackioSink()], Path("."))
    trackio.finish()
    vals = SQLiteStorage.get_metric_values("circuitreel-test", "r1", "circuitreel/delta_logprob/mean/L1H1")
    print(json.dumps({"vals": [[v["step"], v["value"]] for v in vals],
                      "exp": {s: expected_from_record(run, s)["delta_logprob/mean/L1H1"] for s in run["steps"]}}))
    """, {"TRACKIO_DIR": str(tmp_path / "trackio")}, tmp_path)
    got = {int(s): v for s, v in out["vals"]}
    assert sorted(got) == [0, 2, 4, 6]
    for s, v in got.items():
        assert v == pytest.approx(out["exp"][str(s)], abs=1e-5)


def test_mlflow_sink(tmp_path):
    """MLflow holds, step by step, the numbers the record says, under the same names as the other trackers."""
    mlflow = pytest.importorskip("mlflow")
    pytest.importorskip("sqlalchemy")                         # a database store, as MLflow 3 asks for
    from circuitreel.integrations import MlflowSink
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    client = mlflow.MlflowClient(tracking_uri=uri)
    exp = client.create_experiment("recorder", artifact_location=str(tmp_path / "artifacts"))
    run_id = client.create_run(exp).info.run_id
    sink = MlflowSink(run_id=run_id, tracking_uri=uri)
    run = tiny_training([sink], tmp_path)
    hist = client.get_metric_history(run_id, "circuitreel/delta_logprob/mean/L1H0")
    assert [m.step for m in hist] == run["steps"]
    for m in hist:
        assert m.value == pytest.approx(expected_from_record(run, m.step)["delta_logprob/mean/L1H0"], abs=1e-5)
    assert {a.path for a in client.list_artifacts(run_id, "circuitreel")} == {"circuitreel/run.json", "circuitreel/dashboard.html"}
    assert {k: v for k, v in sink.reference().items() if k != "host"} == {"tracker": "mlflow", "run_id": run_id, "tracking_uri": uri,
                                                                          "experiment_id": exp}
    with pytest.raises(RuntimeError, match="needs a run"):
        mlflow.set_tracking_uri(uri)
        MlflowSink()


# ------------------------------------------------------------------ trainers
class HFWrap(nn.Module):
    """Minimal HF-Trainer-compatible model around the test model."""

    def __init__(self):
        super().__init__()
        self.net = Tiny(dropout=0.2)

    def forward(self, input_ids, labels=None):
        logits = self.net(input_ids)
        out = {"logits": logits}
        if labels is not None:
            out["loss"] = nn.functional.cross_entropy(logits[:, :-1].flatten(0, 1), labels[:, 1:].flatten())
        return out


def _hf_train(tmp_path, with_callback):
    pytest.importorskip("transformers")
    from transformers import Trainer, TrainingArguments, set_seed
    from circuitreel.integrations.hf import HFCircuitreelCallback
    set_seed(0)
    model = HFWrap()
    g = torch.Generator().manual_seed(3)
    data = [{"input_ids": x, "labels": x} for x in torch.randint(0, 12, (96, 6), generator=g)]
    args = TrainingArguments(output_dir=str(tmp_path / "hf"), max_steps=12, per_device_train_batch_size=8,
                             learning_rate=1e-2, logging_steps=3, report_to=[], save_strategy="no",
                             use_cpu=True, seed=0, data_seed=0, disable_tqdm=True)
    cbs = [HFCircuitreelCallback(PROMPTS, TARGETS, every=3, out_dir=tmp_path / "rec")] if with_callback else []
    Trainer(model=model, args=args, train_dataset=data, callbacks=cbs).train()
    return model


def test_hf_trainer_callback(tmp_path):
    plain = _hf_train(tmp_path / "a", False)
    rec = _hf_train(tmp_path / "b", True)
    for (n, a), (_, b) in zip(plain.state_dict().items(), rec.state_dict().items()):
        assert torch.equal(a, b), f"{n} diverged with the callback"
    run = json.loads((tmp_path / "b/rec/run.json").read_text())
    assert run["steps"] == [0, 3, 6, 9, 12] and run["status"]["state"] == "finished"
    assert run["status"]["total_steps"] == 12
    assert [r["step"] for r in run["train_loss"] if r["loss"] is not None] == [3, 6, 9, 12]
    assert (tmp_path / "b/rec/dashboard.html").exists() and (tmp_path / "b/rec/replay.html").exists()


def _pl_train(tmp_path, with_callback, accumulate=1):
    pytest.importorskip("lightning")
    import lightning as L
    from circuitreel.integrations.lightning import LightningCircuitreelCallback

    class Module(L.LightningModule):
        def __init__(self):
            super().__init__()
            self.net = Tiny(dropout=0.2)

        def forward(self, ids):
            return self.net(ids)

        def training_step(self, batch, _):
            (x,) = batch
            return nn.functional.cross_entropy(self(x[:, :-1]).flatten(0, 1), x[:, 1:].flatten())

        def configure_optimizers(self):
            return torch.optim.Adam(self.parameters(), lr=1e-2)

    L.seed_everything(0, verbose=False)
    m = Module()
    g = torch.Generator().manual_seed(3)
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(torch.randint(0, 12, (200, 6), generator=g)), batch_size=8)
    cbs = [LightningCircuitreelCallback(PROMPTS, TARGETS, every=3, out_dir=tmp_path / "rec")] if with_callback else []
    L.Trainer(max_steps=12, accelerator="cpu", logger=False, enable_checkpointing=False, enable_progress_bar=False,
              enable_model_summary=False, accumulate_grad_batches=accumulate, callbacks=cbs).fit(m, loader)
    return m


@pytest.mark.parametrize("accumulate", [1, 2])
def test_lightning_callback(tmp_path, accumulate):
    plain = _pl_train(tmp_path / "a", False, accumulate)
    rec = _pl_train(tmp_path / "b", True, accumulate)
    for (n, a), (_, b) in zip(plain.state_dict().items(), rec.state_dict().items()):
        assert torch.equal(a, b), f"{n} diverged with the callback"
    run = json.loads((tmp_path / "b/rec/run.json").read_text())
    assert run["steps"] == [0, 3, 6, 9, 12]          # optimiser steps, not batches
    assert run["status"]["state"] == "finished" and run["status"]["total_steps"] == 12
    assert (tmp_path / "b/rec/dashboard.html").exists()
