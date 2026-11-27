"""``circuitreel probe --checkpoints``: probe the checkpoint-N directories a Hugging Face Trainer
saved, with nothing added to training.

Every directory here is written by a real ``Trainer`` with ``save_steps``, not by hand. The
central test records one run both ways, ``watch`` + ``probe`` and ``--checkpoints``, and requires
the same record at the shared steps."""
import json
import shutil

import pytest
import torch

pytest.importorskip("safetensors")
peft = pytest.importorskip("peft")
transformers = pytest.importorskip("transformers")

from circuitreel import validate_run, watch  # noqa: E402
from circuitreel.checkpoints import CheckpointError, resolve_precision, scan  # noqa: E402
from circuitreel.cli import main  # noqa: E402
from circuitreel.offline import SetupError, probe_checkpoints, probe_run  # noqa: E402
from test_offline import base_dir, write_probes  # noqa: E402

STEPS = 12
PROBES = [{"ids": [1, 5, 2, 7, 1], "target_id": 5, "group": "taught"},
          {"ids": [3, 8, 4, 9, 3], "target_ids": [8, 2], "foil_ids": [9, 1], "group": "taught"},
          {"ids": [2, 6, 1, 10, 5, 11, 1], "target_id": 10, "group": "kept"}]
SINGLE = [{"ids": [1, 5, 2, 7, 1], "target_id": 5, "group": "taught"},
          {"ids": [3, 8, 4, 9, 3], "target_id": 8, "group": "taught"},
          {"ids": [2, 6, 1, 10, 5, 11, 1], "target_id": 10, "group": "kept"}]
PRECISION = dict(dtype="float32", quantization="none")
quiet = dict(log=lambda *_: None)


def train(tmp_path, name="hf", save_only_model=False, watch_dir=None, lora=None, full=False, save_steps=3, steps=STEPS,
          watch_kw=None, **arg_kw):
    """A tiny Llama fine-tuned by the Trainer, saving a checkpoint every ``save_steps``."""
    from transformers import AutoModelForCausalLM, Trainer, TrainingArguments, set_seed
    base = base_dir(tmp_path)
    set_seed(0)
    model = AutoModelForCausalLM.from_pretrained(base)
    if not full:
        model = peft.get_peft_model(model, peft.LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj", "o_proj"],
                                                           **(lora or {})))
    g = torch.Generator().manual_seed(3)
    data = [{"input_ids": x, "labels": x} for x in torch.randint(1, 24, (96, 8), generator=g)]
    out = tmp_path / name
    args = TrainingArguments(output_dir=str(out), max_steps=steps, per_device_train_batch_size=8, learning_rate=2e-2,
                             logging_steps=3, report_to=[], save_strategy="steps", save_steps=save_steps,
                             save_only_model=save_only_model, use_cpu=True, seed=0, data_seed=0, disable_tqdm=True,
                             **arg_kw)
    trainer = Trainer(model=model, args=args, train_dataset=data)
    if watch_dir is not None:
        watch(trainer, watch_dir, **({"snapshots": 4} if watch_kw is None else watch_kw))
    trainer.train()
    train.last_model = model
    return out


def comparable(run):
    """The measured content of a record: steps, observations, losses and interventions."""
    return json.dumps({"steps": run["steps"], "observations": run["observations"], "train_loss": run["train_loss"],
                       "interventions": run["interventions"]["list"]}, sort_keys=True)


@pytest.mark.parametrize("save_only_model", [False, True])
@pytest.mark.parametrize("answers_only", [True, False])
def test_one_run_recorded_both_ways_gives_the_same_record(tmp_path, save_only_model, answers_only):
    run = tmp_path / "runs" / "x"
    out = train(tmp_path, save_only_model=save_only_model, watch_dir=run)
    files = sorted(p.name for p in (out / "checkpoint-6").iterdir())
    assert ("optimizer.pt" in files) is not save_only_model and "adapter_model.safetensors" in files
    probes = write_probes(tmp_path / "probes.jsonl", PROBES if answers_only else SINGLE)

    a = probe_run(run, probes=probes, answers_only=answers_only, capabilities=False, **quiet)
    b = probe_checkpoints(out, probes=probes, answers_only=answers_only, capabilities=False, **PRECISION, **quiet)
    ra, rb = (json.loads(open(r["run_json"]).read()) for r in (a, b))
    validate_run(rb)
    assert ra["steps"] == rb["steps"] == [0, 3, 6, 9, 12]
    assert [r["step"] for r in rb["train_loss"] if r["loss"] is not None] == [3, 6, 9, 12]
    assert comparable(ra) == comparable(rb)
    if not answers_only:
        assert any(o.get("attention") for o in rb["observations"]) and rb["interventions"]["list"]

    # the watch record verified the base; the checkpoint record says it could not
    assert ra["run"]["snapshots"]["frozen_weights_verified"] is True
    snap, ck = rb["run"]["snapshots"], rb["run"]["checkpoints"]
    assert snap["frozen_weights_verified"] is False and "could not be checked" in snap["unverified_reason"]
    assert snap["spool_state"] == "finished" and snap["trainer_blocked_s"] is None
    assert ck["frozen_weights_verified"] is False and ck["checkpoint_steps"] == [3, 6, 9, 12]
    assert ck["dtype_source"] == "--dtype" and ck["quantization_source"] == "--quantization none"
    assert ck["loader"] == "peft" and "do not record" in ck["loader_source"]
    assert ck["step_0"].startswith("step 0 is the base model")
    assert ck["base"] == str(base_dir(tmp_path)) and "not recorded" in ck["base_revision"]
    assert b["run_json"] == str(out / "circuitreel" / "run.json")
    assert (out / "circuitreel" / "answers.json").exists() is answers_only


def test_cli_with_checkpoints(tmp_path, capsys):
    out = train(tmp_path)
    probes = write_probes(tmp_path / "probes.jsonl", PROBES)
    assert main(["probe", "--checkpoints", str(out), "--probes", str(probes), "--dtype", "float32",
                 "--quantization", "none", "--no-capabilities"]) == 0
    text = capsys.readouterr().out
    assert "probed steps [0, 3, 6, 9, 12] with 3 prompts" in text and "(the last checkpoint" not in text
    assert "NOT VERIFIED" in text and "probe answers by group" in text and "taught" in text and "kept" in text
    record = json.loads((out / "circuitreel" / "run.json").read_text())
    assert record["probe"]["heads"] == []                     # answers only by default
    assert (out / "circuitreel" / "dashboard.html").exists()

    # precision is never guessed
    for args, needed in ((["--quantization", "none"], "--dtype"), (["--dtype", "float32"], "--quantization")):
        assert main(["probe", "--checkpoints", str(out), "--probes", str(probes), "--no-capabilities", *args]) == 2
        assert needed in capsys.readouterr().err
    # checkpoint-only flags on the watch path, and both sources at once, are refused
    assert main(["probe", str(tmp_path), "--dtype", "float32"]) == 2
    assert "only apply with --checkpoints" in capsys.readouterr().err
    assert main(["probe", str(tmp_path), "--checkpoints", str(out)]) == 2
    capsys.readouterr()


def test_stopped_and_incomplete_runs(tmp_path, capsys):
    out = train(tmp_path)
    shutil.rmtree(out / "checkpoint-12")                      # the run stopped after step 9
    (out / "checkpoint-9" / "trainer_state.json").unlink()    # and step 9 was being written
    probes = write_probes(tmp_path / "probes.jsonl", PROBES)
    assert main(["probe", "--checkpoints", str(out), "--probes", str(probes), "--dtype", "float32",
                 "--quantization", "none", "--no-capabilities"]) == 0
    text = capsys.readouterr().out
    assert "checkpoint-9: incomplete" in text
    assert "probed steps [0, 3, 6] with 3 prompts (the last checkpoint is step 6 of max_steps 12" in text
    record = json.loads((out / "circuitreel" / "run.json").read_text())
    assert [r["step"] for r in record["train_loss"] if r["loss"] is not None] == [3, 6]
    assert record["run"]["checkpoints"]["passed_over"] == ["checkpoint-9: incomplete (no trainer_state.json); passed over"]


def test_an_adapter_that_does_not_start_at_zero_has_no_step_0(tmp_path):
    out = train(tmp_path, lora={"init_lora_weights": False})
    res = probe_checkpoints(out, probes=write_probes(tmp_path / "p.jsonl", PROBES), capabilities=False, **PRECISION, **quiet)
    assert res["steps"] == [3, 6, 9, 12]
    assert res["checkpoints"]["step_0"].startswith("no step 0")


def test_an_initialisation_that_changes_the_base_is_refused(tmp_path):
    out = train(tmp_path, lora={"init_lora_weights": "olora"}, steps=3)
    with pytest.raises(SetupError, match="changes the base weights"):
        probe_checkpoints(out, **PRECISION, **quiet)


def test_full_fine_tune_checkpoints_are_refused(tmp_path):
    out = train(tmp_path, full=True, steps=6)
    assert (out / "checkpoint-3" / "model.safetensors").exists()
    with pytest.raises(SetupError, match="full-model checkpoints"):
        probe_checkpoints(out, **PRECISION, **quiet)


def test_checkpoints_of_two_runs_are_refused(tmp_path):
    out = train(tmp_path, steps=6)
    other = train(tmp_path, name="other", lora={"use_rslora": True}, steps=6)
    shutil.copytree(other / "checkpoint-6", out / "checkpoint-9")
    with pytest.raises(SetupError, match="more than one run"):
        probe_checkpoints(out, **PRECISION, **quiet)


def test_scan_messages(tmp_path):
    with pytest.raises(CheckpointError, match="no adapter checkpoints"):
        scan(tmp_path)
    out = train(tmp_path, steps=3)
    with pytest.raises(CheckpointError, match="pass the Trainer's output directory"):
        scan(out / "checkpoint-3")


def test_quantisation_from_the_base_config_wins_and_contradictions_are_refused(tmp_path):
    base = base_dir(tmp_path)
    cfg = json.loads((base / "config.json").read_text())
    q = {"quant_method": "bitsandbytes", "load_in_4bit": True, "bnb_4bit_quant_type": "nf4"}
    quant_base = tmp_path / "base-bnb-4bit"
    shutil.copytree(base, quant_base)
    (quant_base / "config.json").write_text(json.dumps({**cfg, "quantization_config": q}))
    settings = {"base_model_name_or_path": str(quant_base), "revision": None}
    got = resolve_precision(settings, tmp_path, "bfloat16", None)
    assert got["quantization"]["load_in_4bit"] and "base model's config" in got["quantization_source"]
    assert resolve_precision(settings, tmp_path, "bfloat16", "4bit")["quantization"]["bnb_4bit_quant_type"] == "nf4"
    with pytest.raises(CheckpointError, match="contradicts"):
        resolve_precision(settings, tmp_path, "bfloat16", "none")
    # an older PEFT model card records the quantisation the trainer used
    plain = {"base_model_name_or_path": str(base), "revision": None}
    (tmp_path / "README.md").write_text("## Training procedure\n\nThe following `bitsandbytes` quantization config was used "
                                        "during training:\n- load_in_8bit: True\n- load_in_4bit: False\n\n### Framework versions\n")
    got = resolve_precision(plain, tmp_path, "float16", None)
    assert got["quantization"] == {"load_in_8bit": True, "load_in_4bit": False} and "model card" in got["quantization_source"]
    with pytest.raises(CheckpointError, match="--dtype"):
        resolve_precision(plain, tmp_path, "float64", "none")


def test_pretrained_gpt2_checkpoints_with_text_probes_and_json_answers(tmp_path, capsys):
    """A real tokenizer and base model: the Trainer saves the tokenizer into each checkpoint, the
    probes are text with multi-token JSON answers (the shape of the run this path was built
    for), and the built-in capability prompts are added."""
    try:
        model = transformers.GPT2LMHeadModel.from_pretrained("gpt2", local_files_only=True)
        tok = transformers.GPT2TokenizerFast.from_pretrained("gpt2", local_files_only=True)
        tok.pad_token = tok.eos_token
    except Exception:
        pytest.skip("pretrained gpt2 not in the local Hugging Face cache")
    model = peft.get_peft_model(model, peft.LoraConfig(r=4, target_modules=["c_attn"], fan_in_fan_out=True))
    text = tok('Review: great film\nJSON: {"label": "positive"}\n' * 4, return_tensors="pt")["input_ids"][0][:32]
    data = [{"input_ids": text, "labels": text}] * 8
    args = transformers.TrainingArguments(output_dir=str(tmp_path / "hf"), max_steps=4, per_device_train_batch_size=4,
                                          learning_rate=1e-3, logging_steps=2, report_to=[], save_strategy="steps",
                                          save_steps=2, use_cpu=True, seed=0, disable_tqdm=True)
    transformers.Trainer(model=model, args=args, train_dataset=data, processing_class=tok).train()
    assert (tmp_path / "hf" / "checkpoint-2" / "tokenizer_config.json").exists()
    probes = write_probes(tmp_path / "probes.jsonl", [
        {"prompt": "Review: great film\nJSON:", "target": ' {"label": "positive"}', "foil": ' {"label": "negative"}',
         "group": "taught"},
        {"prompt": "Review: dull plot\nJSON:", "target": ' {"label": "negative"}', "group": "taught"}])
    assert main(["probe", "--checkpoints", str(tmp_path / "hf"), "--probes", str(probes), "--dtype", "float32",
                 "--quantization", "none", "--cap", "2"]) == 0
    out = capsys.readouterr().out
    assert "probed steps [0, 2, 4]" in out and "NOT VERIFIED" in out
    record = json.loads((tmp_path / "hf" / "circuitreel" / "run.json").read_text())
    validate_run(record)
    groups = {p["label"].split(":")[0] for p in record["prompts"]}
    assert "taught" in groups and groups <= {"taught", "fact", "sum", "copy"}
    assert record["run"]["checkpoints"]["base_revision_loaded"]          # the revision actually loaded is recorded
    summary = json.loads((tmp_path / "hf" / "circuitreel" / "answers.json").read_text())
    taught = [r for r in summary["rows"] if r["group"] == "taught"]
    assert [r["step"] for r in taught] == [0, 2, 4] and taught[-1]["logprob"] > taught[0]["logprob"]


# ---------------------------------------------------------------------- watch with weights from the checkpoints
def test_watch_on_a_checkpointing_run_keeps_the_record_and_no_second_copy(tmp_path, capsys):
    """A run that saves LoRA checkpoints anyway: ``watch`` writes the record and no snapshots, and
    ``probe`` reads the checkpoints with the trainer's fingerprint, so the base is verified."""
    plain = train(tmp_path, name="plain")
    plain_weights = {n: p.detach().clone() for n, p in train.last_model.named_parameters()}
    run = tmp_path / "runs" / "ck"
    out = train(tmp_path, name="hf", watch_dir=run, watch_kw={})
    assert "no separate snapshots" in capsys.readouterr().out
    for n, p in train.last_model.named_parameters():
        assert torch.equal(p, plain_weights[n]), f"{n} diverged with circuitreel.watch"
    spool = run / "spool"
    assert not (spool / "spool.json").exists() and not list(spool.glob("step-*.safetensors"))
    weights = json.loads((spool / "weights.json").read_text())
    assert weights["source"] == "checkpoints" and weights["state"] == "finished" and weights["last_step"] == STEPS
    assert weights["checkpoint_dir"] == str(out.resolve()) and weights["base_fingerprint"]
    assert len(weights["run_id"]) == 32 and weights["created_unix"] > 0 and weights["trainer_device"] == "cpu"
    assert weights["trainer_host"] and weights["rental"] is None            # the same identity fields as a spool.json
    for f in ("recipe.json", "training.json", "trainer_log.jsonl", "loss.jsonl", "first_batch.json", "dataset_scan.json"):
        assert (spool / f).exists(), f
    assert main(["check", str(run)]) == 0

    probes = write_probes(tmp_path / "probes.jsonl", PROBES)
    a = probe_run(run, probes=probes, capabilities=False, **quiet)
    assert a["frozen_weights_verified"] is True and a["spool_state"] == "finished"
    # a weights.json as an older circuitreel wrote it (no run id, time, host, device or rental) probes the same
    old = {k: v for k, v in weights.items() if k not in ("run_id", "created_unix", "trainer_host", "trainer_device", "rental")}
    (spool / "weights.json").write_text(json.dumps(old))
    again = probe_run(run, probes=probes, capabilities=False, **quiet)
    assert again["steps"] == a["steps"] and again["frozen_weights_verified"] is True
    (spool / "weights.json").write_text(json.dumps(weights))
    assert a["steps"] == [0, 3, 6, 9, 12] and a["checkpoints"]["recorded_by"] == "watch"
    ra = json.loads(open(a["run_json"]).read())
    validate_run(ra)
    assert ra["run"]["training"]["arguments"]["learning_rate"] == 2e-2 and ra["run"]["checkpoints"]["frozen_weights_verified"]

    # the same run recorded with circuitreel's own snapshots gives the same record
    spooled = tmp_path / "runs" / "spool"
    train(tmp_path, name="hf2", watch_dir=spooled, watch_kw={"weights": "spool", "every": 3})
    assert (spooled / "spool" / "spool.json").exists() and not (spooled / "spool" / "weights.json").exists()
    b = probe_run(spooled, probes=probes, capabilities=False, **quiet)
    assert comparable(ra) == comparable(json.loads(open(b["run_json"]).read()))

    # the CLI: no precision flags are needed, and none of the NOT VERIFIED warning
    assert main(["probe", str(run), "--probes", str(probes), "--no-capabilities", "--no-retention"]) == 0
    printed = capsys.readouterr().out
    assert "probed steps [0, 3, 6, 9, 12]" in printed and "NOT VERIFIED" not in printed
    assert main(["probe", str(run), "--dtype", "float32"]) == 2
    assert main(["probe", str(run), "--follow"]) == 2
    assert "cannot be followed" in capsys.readouterr().err


def test_a_recorded_run_refuses_another_base_and_finds_moved_checkpoints(tmp_path, capsys):
    run = tmp_path / "runs" / "ck"
    out = train(tmp_path, watch_dir=run, watch_kw={})
    probes = write_probes(tmp_path / "probes.jsonl", PROBES)
    moved = tmp_path / "elsewhere"
    shutil.move(str(out), str(moved))
    with pytest.raises(SetupError, match="--checkpoints DIR"):
        probe_run(run, probes=probes, capabilities=False, **quiet)
    res = probe_run(run, probes=probes, capabilities=False, checkpoints=moved, **quiet)
    assert res["steps"] == [0, 3, 6, 9, 12] and res["frozen_weights_verified"] is True
    assert main(["probe", str(run), "--checkpoints", str(moved), "--probes", str(probes), "--no-capabilities",
                 "--no-retention"]) == 0
    capsys.readouterr()

    cfg = transformers.AutoConfig.from_pretrained(base_dir(tmp_path))
    torch.manual_seed(5)                                               # other base weights under the same name
    transformers.LlamaForCausalLM(cfg).save_pretrained(base_dir(tmp_path))
    with pytest.raises(SetupError, match="not the trainer's"):
        probe_run(run, probes=probes, capabilities=False, checkpoints=moved, **quiet)


@pytest.mark.parametrize("why, kw, arg_kw", [
    ("a snapshot schedule", {"snapshots": 4}, {}),
    ("deletes old checkpoints", {}, {"save_total_limit": 2}),
    ("too few checkpoints", {}, {"save_steps": 6}),
])
def test_auto_writes_snapshots_when_the_checkpoints_will_not_do(tmp_path, why, kw, arg_kw):
    run = tmp_path / "runs" / "x"
    arg_kw = dict(arg_kw)
    train(tmp_path, watch_dir=run, watch_kw=kw, save_steps=arg_kw.pop("save_steps", 3), **arg_kw)
    manifest = json.loads((run / "spool" / "spool.json").read_text())
    assert not (run / "spool" / "weights.json").exists() and why in manifest["run"]["weights_why"]


def test_weights_checkpoints_and_a_schedule_contradict(tmp_path):
    with pytest.raises(ValueError, match="save_steps decides"):
        train(tmp_path, watch_dir=tmp_path / "r", watch_kw={"weights": "checkpoints", "every": 3})


def test_a_used_run_directory_is_refused_before_anything_is_overwritten(tmp_path):
    from circuitreel.snapshots import SpoolError
    run = tmp_path / "runs" / "ck"
    train(tmp_path, watch_dir=run, watch_kw={})
    before = {p.name: p.read_bytes() for p in (run / "spool").iterdir() if p.is_file()}
    with pytest.raises(SpoolError, match="already holds a run"):
        train(tmp_path, name="again", watch_dir=run, watch_kw={})
    assert {p.name: p.read_bytes() for p in (run / "spool").iterdir() if p.is_file()} == before
