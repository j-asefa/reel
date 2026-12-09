"""What the tools return. Fields are added over time and never renamed or removed; ``None`` means not recorded."""
from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


class Rental(BaseModel):
    provider: Optional[str] = None
    rental_id: str
    watch_dir: Optional[str] = Field(None, description="rentguard's watch directory on this machine, when linked")


class RunSummary(BaseModel):
    run_id: str
    name: str
    kind: str = Field(description='"spool" (circuitreel\'s own snapshots) or "checkpoint" (the Trainer\'s checkpoints)')
    state: Optional[str] = Field(None, description="as the run's own record says: running, finished or aborted")
    step: Optional[int] = None
    total_steps: Optional[int] = None
    path: str
    available: bool = Field(True, description="false when the run directory is no longer readable at its path")


class RunList(BaseModel):
    schema_: str = Field("reel.run_list/1", alias="schema")
    as_of: float
    runs: list[RunSummary]


class Registered(BaseModel):
    schema_: str = Field("reel.registered/1", alias="schema")
    as_of: float
    run_id: str
    id_source: str = Field(description='"manifest" (written by watch), "derived" (from the manifest\'s creation time '
                                       'and fingerprint) or "assigned" (given at registration and kept in the run directory)')
    already_registered: bool
    run: RunSummary


class Training(BaseModel):
    state: Optional[str] = None
    step: Optional[int] = None
    total_steps: Optional[int] = None
    loss: Optional[float] = None
    loss_at: Optional[float] = Field(None, description="unix time the last loss row was logged, on the trainer's clock")
    last_snapshot_step: Optional[int] = None
    last_snapshot_at: Optional[float] = None
    last_snapshot_at_source: Optional[str] = Field(
        None, description='"recorded" (written by circuitreel when the snapshot was taken) or "file_time" (the '
                          "checkpoint file's modification time on this machine)")
    trainer_host: Optional[str] = None
    trainer_device: Optional[str] = None
    code: Optional[dict] = Field(None, description="the git commit, branch and count of modified files of the training "
                                 "code, and the script's name; null when not recorded")


class FindingCounts(BaseModel):
    warnings: int
    notes: int


class ProbeGroup(BaseModel):
    group: str
    step: int
    n: Optional[int] = None
    accuracy: Optional[float] = None
    logprob: Optional[float] = None
    margin: Optional[float] = None
    retention: Optional[float] = None
    initially_correct: Optional[int] = None


class ChatRetention(BaseModel):
    first_correct: Optional[int] = None
    kept: Optional[int] = None
    questions: Optional[int] = None


class Probe(BaseModel):
    state: Optional[str] = Field(None, description="finished, or running for a record still being written")
    job_state: Optional[str] = Field(None, description="for probe_in_progress: the state of the server's job that "
                                     "is writing it; null when no job of this server wrote it, so it may be running "
                                     "or may have stopped partway")
    mode: str = Field(description='"answers" or "full" (interventions), as the record itself says')
    steps: list[int]
    groups: list[ProbeGroup] = Field(description="one row per probe group at the newest probed step")
    chat_retention: Optional[ChatRetention] = None


class RunStatus(BaseModel):
    schema_: str = Field("reel.run_status/1", alias="schema")
    run_id: str
    name: str
    kind: str
    as_of: float
    training: Training
    findings: Optional[FindingCounts] = None
    probe: Optional[Probe] = Field(None, description="the last probe that finished; verdicts reads the same record")
    probe_in_progress: Optional[Probe] = Field(
        None, description="the record so far of a probe that is running, or that stopped partway and has not been "
                          "replaced; it does not hide the last finished probe")
    rental: Optional[Rental] = None
    machine: Optional[dict] = Field(None, description="rentguard's view of the rented machine; null until a rental is linked")
    trackers: list[dict] = Field(default_factory=list, description="the experiment-tracker runs this run is in (W&B, MLflow, "
                                 "Trackio): by the training process, or started from here by send_to_tracker")
    jobs: list[dict] = Field(default_factory=list)


class Finding(BaseModel):
    id: str
    severity: str
    message: str
    evidence: dict = Field(default_factory=dict)


class Findings(BaseModel):
    schema_: str = Field("reel.findings/1", alias="schema")
    run_id: str
    as_of: float
    findings: list[Finding]
    not_checked: list[str] = Field(description="rules that could not be applied, and why")
    records: list[str] = Field(description="which training records were readable when this was computed")


class OneSeries(BaseModel):
    steps: list[int] = Field(description="the training step of each point. For a GPU series read by time: the step "
                                         "being logged at that moment, -1 before the first, or empty when the run has no times")
    values: list[float]
    unix: Optional[list[float]] = Field(None, description="when each row was logged; null for runs recorded without times")
    total_points: int


class Series(BaseModel):
    schema_: str = Field("reel.series/1", alias="schema")
    run_id: str
    as_of: float
    series: dict[str, OneSeries]
    available_names: list[str]


class GroupCurve(BaseModel):
    steps: list[int]
    accuracy: list[Optional[float]]
    logprob: list[Optional[float]]
    retention: list[Optional[float]]


class ProbeCurve(BaseModel):
    schema_: str = Field("reel.probe_curve/1", alias="schema")
    run_id: str
    as_of: float
    record: Optional[str] = Field(None, description='"finished" (run.json), "in_progress" (run.live.json) or null when the run was never probed')
    mode: Optional[str] = None
    groups: dict[str, GroupCurve]


class Job(BaseModel):
    schema_: str = Field("reel.job/1", alias="schema")
    job_id: str
    kind: str = Field(description="probe, follow, export, train, mirror, launch or terminate")
    state: str = Field(description="queued, running, done, failed, cancelled, or unknown while the server works out "
                                   "which after a restart")
    run_id: Optional[str] = None
    run_dir: str
    request_id: str
    created_at: float
    ended_at: Optional[float] = None
    exit_code: Optional[int] = None
    note: Optional[str] = None
    caveats: list[str] = Field(default_factory=list, description="statements about comparability, not errors")
    log: str = Field(description="the job's log file on this machine")
    log_tail: Optional[list[str]] = Field(None, description="its last lines, from job_status")
    effective_limits: Optional[dict] = Field(
        None, description="current effective limits and extension history for launch jobs"
    )


class Event(BaseModel):
    seq: int
    id: str
    at: Optional[float] = Field(None, description="unix time; null when no file records it")
    run_id: Optional[str] = None
    source: str
    kind: str
    severity: str
    summary: str
    data: dict = Field(default_factory=dict)


class Events(BaseModel):
    schema_: str = Field("reel.events/1", alias="schema")
    as_of: float
    epoch: str = Field(description="changes when the server's index is rebuilt; start again from after_seq=0 and drop ids already seen")
    events: list[Event]
    next_seq: int = Field(description="pass this as after_seq in the next call")


class Verdict(BaseModel):
    target: str
    group: str
    step: int
    kind: str
    mean: Optional[float] = None
    ci: Optional[list[float]] = None
    n: Optional[int] = None
    floor: Optional[float] = None
    verdict: str
    few_prompts: Optional[bool] = None


class Verdicts(BaseModel):
    schema_: str = Field("reel.verdicts/1", alias="schema")
    run_id: str
    as_of: float
    step: int
    kind: str
    metric: str
    min_effect: float
    total: int
    counts: dict[str, int]
    verdicts: list[Verdict]
    scope: str


class Offer(BaseModel):
    gpu: str
    count: int
    cloud: str
    instance_type: str
    gpu_memory: Optional[str] = None
    usd_per_hour: float
    spot_usd_per_hour: Optional[float] = None
    region: Optional[str] = None
    available: Optional[str] = Field(None, description='on your own Slurm cluster: how many are free now, like "3 of 8 free"')


class Offers(BaseModel):
    schema_: str = Field("reel.offers/1", alias="schema")
    as_of: float
    gpu: str
    offers: list[Offer]
    total: int
    note: str


class Launch(BaseModel):
    schema_: str = Field("reel.launch/1", alias="schema")
    as_of: float
    started: bool = Field(description="false when this is only the plan and nothing was rented")
    reason: Optional[str] = Field(None, description="why nothing was started")
    plan: dict = Field(description="cluster name, price, the most it could cost, the SkyPilot task, where the run lands")
    job: Optional[Job] = None


class Tracked(BaseModel):
    schema_: str = Field("reel.tracked/1", alias="schema")
    run_id: str
    as_of: float
    sent: list[dict] = Field(description="the tracker runs that now hold the record: tracker, its run id, project or address")
    failed: list[dict] = Field(description="trackers that could not be reached from this machine, with the error")
    created: bool = Field(description="true when a new tracker run was started for this run (it is reused from then on)")
    state: Optional[str] = None
    warnings: list[str] = Field(description="ids of the input-check warnings in the record that was sent")
    notes: list[str]
    not_checked: int
    machine: Optional[dict] = Field(None, description="the machine half that was added: cost, provider, how it ended")
