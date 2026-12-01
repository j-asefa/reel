"""Section 21b's upload (arm2/b_syc_stop_upload.py) against a repository that is a dictionary: what is sent for each
arm, that a missing owed file is refused before anything is sent, and that a listing with a wrong size is not 'verified'."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "flagship_plan" / "arm2"))
import b_syc_stop_upload as U      # noqa: E402


class Repo:
    def __init__(self, short=None, fail_first=0):
        self.files, self.short, self.fail_first, self.commits = {}, short, fail_first, 0

    def create_commit(self, repo_id, repo_type, operations, commit_message):
        self.commits += 1
        if self.commits <= self.fail_first:
            raise ConnectionError("dropped")
        for op in operations:
            self.files[op.path_in_repo] = Path(op.path_or_fileobj).stat().st_size - (1 if self.short and op.path_in_repo.endswith(self.short) else 0)
        return SimpleNamespace(commit_url="https://example/commit/1")

    def list_repo_tree(self, repo, path_in_repo, recursive, repo_type):
        return [SimpleNamespace(path=k, size=v) for k, v in self.files.items() if k.startswith(path_in_repo + "/")]


def lora(tmp_path):
    out, keep = tmp_path / "out", tmp_path / "keep"
    spool = keep / "run" / "spool"
    spool.mkdir(parents=True)
    out.mkdir()
    (out / "stop.json").write_text("{}")
    (out / "stop_adapter.pt").write_bytes(b"a" * 5)
    (keep / "run" / "run.json").write_text("{}")
    (spool / "spool.json").write_text("{}")
    (spool / "recipe.json").write_text(json.dumps({"loader": "peft"}))
    (spool / "adapter").mkdir()
    (spool / "adapter" / "adapter_config.json").write_text("{}")
    rows = [{"step": s, "file": f"step-{s:09d}.safetensors"} for s in (0, 2, 3)]
    for r in rows:
        (spool / r["file"]).write_bytes(b"x" * (10 + r["step"]))
    (spool / "index.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return out, keep


def test_a_lora_model_sends_the_whole_kept_folder_and_is_read_back(tmp_path):
    out, keep = lora(tmp_path)
    repo = Repo(fail_first=1)
    assert U.main("q7-lora-s101", out, keep, api=repo, wait_s=0) == 0
    sent = sorted(k[len("rev16/q7-lora-s101/"):] for k in repo.files)
    assert sent == sorted(["stop.json", "stop_adapter.pt", "run/run.json", "run/spool/index.jsonl", "run/spool/spool.json", "run/spool/recipe.json",
                           "run/spool/adapter/adapter_config.json"] + [f"run/spool/step-{s:09d}.safetensors" for s in (0, 2, 3)])
    rec = json.loads((out / "upload.json").read_text())
    assert rec["verified"] and rec["attempts"] == 2 and rec["files"] == 10


def test_a_step_the_index_names_and_the_disk_lacks_is_refused_before_anything_is_sent(tmp_path):
    out, keep = lora(tmp_path)
    (keep / "run" / "spool" / "step-000000002.safetensors").unlink()
    repo = Repo()
    assert U.main("q7-lora-s101", out, keep, api=repo, wait_s=0) == 6 and repo.commits == 0
    assert "owed" in json.loads((out / "upload.json").read_text())["not_done"]
    out, keep = lora(tmp_path / "b")
    (keep / "run" / "spool" / "adapter" / "adapter_config.json").unlink()          # a recipe that rebuilds from the adapter's configuration owes it
    assert U.main("q7-lora-s101", out, keep, api=repo, wait_s=0) == 6 and repo.commits == 0


def test_a_listing_with_another_size_is_not_verified(tmp_path):
    out, keep = tmp_path / "out", tmp_path / "keep"
    out.mkdir()
    keep.mkdir()
    (out / "stop.json").write_text("{}")
    (keep / "stopped_f32.pt").write_bytes(b"w" * 9)
    repo = Repo(short="stopped_f32.pt")
    assert U.main("l8-full-s101", out, keep, api=repo, wait_s=0) == 6 and repo.commits == U.TRIES
    rec = json.loads((out / "upload.json").read_text())
    assert not rec["verified"] and rec["wrong"] == ["stopped_f32.pt"]
    assert U.main("l8-full-s101", out, keep, api=Repo(), wait_s=0) == 0
