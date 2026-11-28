"""The MCP server: a thin layer over ``reel.runs``. Start it with ``reel-mcp`` (stdio)."""
from __future__ import annotations

from typing import Optional

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

import anyio

from . import analyse, events, jobs, orchestrate, runs, shapes as S, track, train
from .index import Index

INSTRUCTIONS = """reel runs and watches training and fine-tuning jobs recorded with circuitreel.

Train: start_training runs a script (yours, or template "lora") on this machine. launch plans the same on a rented
GPU and rents only when the owner has allowed spending and you pass confirm_spend with a budget.
Observe: register_run gives a run_id (a run started here registers itself). run_status says where it is.
findings says what the trainer was actually fed and whether the loss grades the right tokens: read it before
interpreting loss or probes. wait_for_event blocks until something happens; keep the next_seq it returns.
Analyse: start_probe scores the run's snapshots (mode "answers": did it learn the task and keep what the base
model knew; mode "full": which heads and layers the answers depend on, read with verdicts). start_export writes
the model at a step as a folder any tool loads.

What is live: loss, events, findings and notices arrive while a run trains. The probe curve arrives after
training (launch's default probes on the training machine when it ends) unless a second GPU follows the run:
launch(follow_gpu=...) probes each snapshot as it is written and keeps the snapshots on the provider, which is
the way to watch a long run or a full fine-tune. Whichever machine probes also asks a few of the run's probe
prompts at every snapshot, so replies shows what the model says as far as the probe has got, live when the
probe is. start_following, start_replies and start_export run on this
machine and need the snapshots here: a LoRA snapshot is megabytes, a full fine-tune's is the whole model, and
launch(weights="auto") brings every snapshot home only while the run's total is under 2 GB (else the first and
last). A run training on this machine is probed after training, not during. Do not tell a user something is
live without checking this.

Anything that takes minutes is a job: start calls return at once with a job_id and need a request_id you choose;
repeat a call with the same request_id and you get the same job, never a second one. One job of a kind per run.
Replies never contain training text. A null field means not recorded, not zero. caveats on a job are statements
about how comparable its numbers are with the trainer's, not errors."""


def _told(fn):
    """A ``ReelError`` is something the caller can act on, so the model is shown its message; anything else is a
    crash and stays in the server's log."""
    import functools

    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except runs.ReelError as e:
            raise ToolError(str(e)) from e
    return wrapped


def build(index: Optional[Index] = None) -> MCPServer:
    index = index or Index()
    mcp = MCPServer("reel", instructions=INSTRUCTIONS)

    @mcp.tool()
    @_told
    def list_runs(state: Optional[str] = None) -> S.RunList:
        """The runs registered on this machine, with name, kind, state and step. ``state`` filters by the run's own
        record: running, finished or aborted. A run that crashed stays "running" in its record."""
        return runs.list_runs(index, state)

    @mcp.tool()
    @_told
    def register_run(path: str, name: Optional[str] = None, rental: Optional[S.Rental] = None,
                     stall_after_s: float = 600.0) -> S.Registered:
        """Add a circuitreel run directory (the folder given to circuitreel.watch) and get its run_id. Safe to call
        again: the same directory gives the same id. Optionally link the rented machine it trains on. A Trainer
        output folder that was never recorded with watch is refused."""
        return runs.register_run(index, path, name, rental.model_dump() if rental else None, stall_after_s)

    @mcp.tool()
    @_told
    def run_status(run_id: str) -> S.RunStatus:
        """Where a run is: training state, step and loss, the newest snapshot, how many input checks fired, and what
        the last finished probe found (accuracy per probe group at the newest probed step, and the chat retention
        count). probe_in_progress, when present, is a probe still running or one that stopped partway."""
        return runs.run_status(index, run_id)

    @mcp.tool()
    @_told
    def findings(run_id: str) -> S.Findings:
        """The input checks: warnings and notes about what the trainer was fed (for example the loss grading the
        prompt, or no end token being trained), each with its evidence as counts, plus the rules that could not be
        applied and why. No rule firing is not a statement that the inputs are right."""
        return runs.findings(index, run_id)

    @mcp.tool()
    @_told
    def series(run_id: str, names: list[str], from_step: Optional[int] = None, to_step: Optional[int] = None,
               max_points: int = 200) -> S.Series:
        """Numbers the trainer logged over steps, by its own names (loss, learning_rate, grad_norm, eval_loss, ...),
        thinned to at most max_points per name. available_names in the reply lists what this run logged."""
        return runs.series(index, run_id, names, from_step, to_step, max_points)

    @mcp.tool()
    async def wait_for_event(after_seq: Optional[int] = None, run_id: Optional[str] = None,
                             kinds: Optional[list[str]] = None, timeout_s: float = 30.0) -> S.Events:
        """Wait up to timeout_s (at most 60) for events after after_seq: run_started, snapshot, finding, probe_result,
        run_finished, run_aborted, run_stalled, job_finished, and rentguard's own events for a linked rental. Returns
        at once if there are any. Call first with after_seq omitted to learn where the stream is now, then pass the
        next_seq you were given. A run that crashed never says finished: it shows as run_stalled."""
        try:
            return await anyio.to_thread.run_sync(lambda: events.wait(index, after_seq, run_id, kinds, timeout_s))
        except runs.ReelError as e:
            raise ToolError(str(e)) from e

    @mcp.tool()
    @_told
    def start_probe(run_id: str, request_id: str, mode: str = "answers", device: Optional[str] = None,
                    checkpoints_dir: Optional[str] = None, retention: bool = True, stopping: bool = True) -> S.Job:
        """Probe every snapshot of a run, as a job. mode "answers" (minutes): accuracy on the probe prompts at each
        step, a chat retention check and a stopping check. mode "full" (much longer): interventions on heads and
        layers, read afterwards with verdicts. device defaults to CUDA, else the Apple GPU, else the CPU. A run
        whose weights are the Trainer's checkpoints needs checkpoints_dir if they have moved."""
        return analyse.start_probe(index, run_id, request_id, mode, device, checkpoints_dir, retention, stopping)

    @mcp.tool()
    @_told
    def start_following(run_id: str, request_id: str, where: str = "local", device: Optional[str] = None,
                        trainer_elsewhere: bool = False) -> S.Job:
        """Probe a run's snapshots as they appear while it trains, as a job; results arrive as probe_result events and
        in run_status.probe_in_progress. where: "local" (this machine probes) is the only value built here. It
        probes the snapshots that are on this machine, so for a rented run it sees only those launch's weights
        setting brought home: every one for a LoRA run under 2 GB, the first and last otherwise. To watch a large
        run or a full fine-tune, do not use this: pass follow_gpu to launch, which probes on a second rented GPU
        beside the trainer and moves no snapshots. Refused for a run training on this machine unless
        trainer_elsewhere is true, because the probe would compete with the training it follows."""
        return analyse.start_following(index, run_id, request_id, where, device, trainer_elsewhere)

    @mcp.tool()
    @_told
    def start_export(run_id: str, request_id: str, out_dir: str, step: Optional[int] = None, merge: bool = True,
                     device: Optional[str] = None, gguf: Optional[str] = None) -> S.Job:
        """Write the model as it was at a recorded step (default: the last) as a Hugging Face model folder, as a job.
        merge folds a LoRA adapter into its base; merge=false writes the adapter alone. gguf ("f16", "q8_0", "bf16"
        or "f32") also writes one GGUF file for llama.cpp, Ollama and LM Studio, using llama.cpp's own converter,
        which must be on this machine (LLAMA_CPP_DIR); a 4-bit file is made from f16 with llama-quantize. The
        step's snapshot must be on this machine: for a rented run over 2 GB of snapshots, launch's default brings
        home only the first and the last.

        The job then loads the folder it wrote the way anyone would and compares it with the run at that step. If
        the folder is not the run's model (an adapter that changes nothing, weights the loader could not place, a
        merge that lost the fine-tune) the job ends failed and its log says which, in lines starting "reload
        check:". Read the end of the log either way; a GGUF file is converted from the checked folder and is not
        itself checked."""
        return analyse.start_export(index, run_id, request_id, out_dir, step, merge, device, gguf)

    @mcp.tool()
    @_told
    def start_replies(run_id: str, request_id: str, prompts: Optional[list[str]] = None, how: str = "raw",
                      max_new_tokens: int = 48, device: Optional[str] = None) -> S.Job:
        """Ask the model the same prompts at the first and the last recorded step, as a job: free greedy generation,
        the thing a person reads, where the probe's numbers are teacher-forced. prompts default to the run's own
        probe prompts. how: "raw" (as written, how pairs data is trained) or "chat" (one user turn in the model's
        chat template). Read the result with replies once the job is done. It loads the model on this machine from
        the snapshots that are here: use it after training, and for a rented run only when launch's weights
        setting brought the first and last snapshot home (the default does)."""
        return analyse.start_replies(index, run_id, request_id, prompts, how, max_new_tokens, device)

    @mcp.tool()
    @_told
    def compare_runs(run_a: str, run_b: str) -> dict:
        """Two runs side by side, from what was recorded (nothing is loaded): the settings that differ (model,
        Trainer arguments, LoRA settings, data size), each run's loss curve and final loss, and per probe group the
        final accuracy of each. The accuracy difference is given only when both were probed on the same prompts.
        notes says what the comparison cannot show."""
        from . import compare
        return compare.compare(index, run_a, run_b)

    @mcp.tool()
    @_told
    def replies(run_id: str) -> dict:
        """What the model says to the same prompts at different steps, or replies: null when nothing was asked.
        The probe writes this at every snapshot it visits (during: "probe"; with a follower, while the run still
        trains), and start_replies replaces it with the first and last step for prompts you give."""
        return analyse.replies(index, run_id)

    @mcp.tool()
    @_told
    def verdicts(run_id: str, step: Optional[int] = None, kind: str = "zero", metric: str = "logprob",
                 min_effect: float = 0.1, limit: int = 50, offset: int = 0) -> S.Verdicts:
        """After a full probe: for one step, how much the probe answers depend on each head, layer or group, largest
        first, each with a 95% interval over prompts and a verdict (detected, small, uncertain, within_noise).
        kind: zero, mean, patch or base. metric: logprob or margin. An effect says an answer depends on a part of the
        model, not what that part computes; intervals cover this run's prompts, not other seeds."""
        return analyse.verdicts(index, run_id, step, kind, metric, min_effect, limit, offset)

    @mcp.tool()
    @_told
    def job_status(job_id: str) -> S.Job:
        """A job's state, exit code, caveats and the last lines of its log."""
        return jobs.status(index, job_id)

    @mcp.tool()
    @_told
    def cancel_job(job_id: str) -> S.Job:
        """Stop a job. A cancelled follow or probe keeps what it got through in the run's live record; a cancelled
        launch tears its rented machine down."""
        return jobs.cancel(index, job_id)

    @mcp.tool()
    @_told
    def start_training(run_dir: str, request_id: str, script: Optional[str] = None, template: Optional[str] = None,
                       args: Optional[list[str]] = None, python: Optional[str] = None,
                       env: Optional[dict[str, str]] = None, skip_preflight: bool = False) -> S.Job:
        """Train on this machine, as a job. Give script (your training script; it must call
        circuitreel.watch(trainer, os.environ["REEL_RUN_DIR"])) or template "lora" (a LoRA fine-tune; args like
        ["--model", "HuggingFaceTB/SmolLM2-135M-Instruct", "--data", "train.jsonl", "--steps", "200"], data as JSON
        lines of {"prompt", "answer"} or {"messages": [...]}; "--probes" takes a circuitreel probe file; "--probe-after"
        probes the run here when training ends; "--device cpu" keeps it off a GPU). run_dir must be new. python: the
        interpreter of the environment your script needs, if not the server's. The run registers itself; find its
        run_id with list_runs or run_started events.

        The start is checked first, as launch checks a rental: for the template, the data as the model will see it,
        the input checks and the probe file against the training data; for your own script, that it parses and that
        its interpreter can find what it imports at its top. A problem refuses the start with the reasons; the
        job's caveats carry the warnings and the run's folder keeps preflight.json. skip_preflight=true starts it
        anyway."""
        return train.start_training(index, run_dir, request_id, script, template, args, python, env, skip_preflight)

    @mcp.tool()
    @_told
    def check_setup(deep: bool = False) -> dict:
        """Is this machine ready to launch? For each provider (modal, hyperbolic, lambda through SkyPilot): ready or
        not, and for each problem the one thing to do about it. Also whether this server may spend, and whether
        rentguard is installed as the second guard. Rents nothing. deep also asks each provider whether its key
        works, which can take a minute. Call this before a first launch, and when a launch is refused."""
        from . import doctor
        return doctor.check(deep)

    @mcp.tool()
    @_told
    def send_to_tracker(run_id: str, tracker: Optional[str] = None, project: Optional[str] = None,
                        tracking_uri: Optional[str] = None) -> S.Tracked:
        """Put a run's record into the experiment tracker the team uses: how it ended, the code's commit, the input
        checks (tags, and an alert per warning where the tracker has alerts), the first batch's counts, and the
        machine half (provider, minutes, estimated cost, how the machine ended). Counts and messages only, never
        training text. With no tracker named it goes to the tracker runs the run is already in (run_status lists
        them under trackers). tracker "mlflow", "wandb" or "trackio" names one: the first call starts a tracker run
        there with the trainer's logged rows, later calls write to that same run. Uses this machine's tracker
        credentials; a tracker it cannot reach is listed under failed. A launch does this by itself when its run
        ends, if the run or the owner (REEL_TRACKER) names a tracker."""
        return track.send_to_tracker(index, run_id, tracker, project, tracking_uri)

    @mcp.tool()
    @_told
    def preflight(model: str, data: str, steps: Optional[int] = None, cloud: Optional[str] = None, gpu: Optional[str] = None,
                  usd_per_hour: Optional[float] = None, args: Optional[list[str]] = None, probes: Optional[str] = None) -> dict:
        """Check a LoRA fine-tune before anything is rented or started. launch makes this check itself; call it
        directly to read it in full; start_training makes it too. It costs nothing and catches what
        a run would only show after it began. data is the training file on this machine; args are the template
        arguments you will pass (it reads --batch, --max-length, --dtype, --format and --answer-marker from them).
        probes is the probe file the run will be judged on: its rows are compared with the training data, and
        data.held_out says how many are in both (a score on those measures recall). Returns: data (rows as the model will see them with the graded
        part, the same input checks a run reports from its first batch, how many rows are left out, how many
        passes the schedule makes over the data), fit (whether the model fits the GPU; cloud "here" means this
        machine), estimate (minutes and dollars from an earlier run of the same model, or why there is none),
        blocking (reasons not to start) and warnings. It loads the model's tokenizer, never its weights."""
        from . import preflight as pf
        return pf.check(index, model, data, steps, cloud, gpu, usd_per_hour, args, probes)

    @mcp.tool()
    @_told
    def list_offers(gpu: str, cloud: Optional[str] = None, limit: int = 20) -> S.Offers:
        """List prices for renting a GPU type ("A10", "H100:1", "RTX4090"), cheapest first, from SkyPilot's
        catalogue. Costs nothing. Availability is not checked. cloud "slurm" (or "slurm/CLUSTER") lists that GPU type
        on your own Slurm clusters instead, with how many are free now and no price; the name is the cluster's own
        (its GRES type)."""
        return orchestrate.list_offers(gpu, cloud, limit)

    @mcp.tool()
    @_told
    def launch(request_id: str, gpu: str, max_hours: float, budget_usd: float, script: Optional[str] = None,
               template: Optional[str] = None, args: Optional[list[str]] = None, cloud: Optional[str] = None,
               setup: Optional[str] = None, weights: str = "auto", confirm_spend: bool = False,
               usd_per_hour: Optional[float] = None, probe: str = "after", follow_gpu: Optional[str] = None,
               follow_usd_per_hour: Optional[float] = None, files: Optional[list[str]] = None,
               packages: Optional[list[str]] = None, shards: int = 1,
               pass_env: Optional[list[str]] = None, check_args: Optional[list[str]] = None,
               check_here: bool = False, skip_preflight: bool = False) -> S.Launch:
        """Train on a rented GPU. Without confirm_spend this only returns the plan: the price, the most it could cost
        (price x max_hours, refused if over budget_usd) and the SkyPilot task. With confirm_spend, and only if this
        server's owner has allowed spending, it rents the machine as a job that copies the run's records back here
        while it trains and tears the machine down when the run ends or at max_hours. Give script (its folder is
        uploaded as the working directory) or template "lora" (a LoRA fine-tune; data as JSON lines, either
        {"prompt", "answer"} or {"messages": [...]} ending with an assistant turn). files are paths on this machine
        to the data and other files the script reads: they are uploaded beside it, so args name them without a
        path, for example files=["/data/train.jsonl"] with args=["--data", "train.jsonl", ...]. packages are
        installed on top of the pinned environment, for a script that needs one more package or one pin moved
        (["datasets", "torch==2.15.0"]); setup is a shell script that replaces the pinned environment altogether.
        Give one or the other. packages and shards are not built for Modal.

        The script need not be a training run. Whatever it writes to the folder $REEL_RUN_DIR comes back here as it
        is written, and the words $REEL_RUN_DIR in args become that folder on the machine. A script that keeps no
        circuitreel record is judged by its exit code. shards (2 to 16) runs the same script on that many machines
        at once, each told which it is by REEL_SHARD and REEL_SHARDS in its environment and {shard} and {shards}
        in args; budget_usd is then for all of them together, and launch_group says how they all ended.

        check_args are arguments that make your script check itself (its masks against a reference on a small
        model, its data against what it expects): that check runs on the machine first, and if it fails the real
        work is not started and the launch says so. check_here also runs it on this machine before anything is
        rented and refuses the launch if it fails; leave it out when the check cannot run here.

        The launch checks itself before it rents, and the plan carries what it found as plan.preflight. For template
        "lora" that is the whole pre-flight: the rows as the model will see them, the input checks, the probe file
        (--probes) against the training data, and whether the model fits the GPU. For a script of your own it is
        that the script parses and that what it imports at its top is in the environment the machine will have.
        plan.preflight.blocking lists what would waste the rental; with any there, confirm_spend is refused with
        the reasons. Read them and fix them. skip_preflight=true rents anyway, for the case where the finding is
        intended. plan.preflight.warnings are to be read and do not stop the launch.

        probe "after" (the default) runs circuitreel's probe on the training machine when training ends, before
        it is given back, so the record needs no second machine and no snapshots moved; "none" skips it.
        follow_gpu (for example "A10" or "H100") instead rents a second GPU that follows the run while it trains,
        probing each snapshot as it is written: for a long run you want to watch and check as it goes. It is built
        for cloud "modal" and "hyperbolic"; on Modal give follow_usd_per_hour. Its price is added to the plan's.
        weights is which snapshots come back here, for probing or export later: "auto" (all while the run's stay
        under 2 GB, else the first and last), "all", "ends" or "none". cloud "modal" runs on Modal (not through
        SkyPilot) and needs usd_per_hour, the GPU's price. cloud "slurm", "slurm/CLUSTER" or "slurm/CLUSTER/PARTITION"
        submits to your own Slurm cluster through SkyPilot: nothing is rented, budget_usd is not used, confirm_spend
        alone starts it, max_hours (plus ten minutes) becomes the Slurm job's time limit, and gpu is the cluster's own
        name for the GPU type or "none" for a CPU partition.

        pass_env names variables of this server's environment to set on the machine, so the script there can report
        to the team's tracker while it trains: for example ["WANDB_API_KEY", "WANDB_PROJECT"] or
        ["MLFLOW_TRACKING_URI"]. Names only, never values; only the trackers' variables and those the owner lists
        in REEL_PASS_ENV are allowed. With template "lora" add args ["--report-to", "wandb"] (or "mlflow",
        "trackio"). The pinned environment has the three tracker clients."""
        return orchestrate.launch(index, request_id, gpu, max_hours, budget_usd, script, template, args, cloud, setup,
                                  weights, confirm_spend, usd_per_hour, probe=probe, follow_gpu=follow_gpu,
                                  follow_usd_per_hour=follow_usd_per_hour, files=files, packages=packages, shards=shards,
                                  pass_env=pass_env, check_args=check_args, check_here=check_here, skip_preflight=skip_preflight)

    @mcp.tool()
    @_told
    def conditions(target: str, tracker: Optional[str] = None, project: Optional[str] = None, name: Optional[str] = None,
                   tracking_uri: Optional[str] = None) -> dict:
        """An experiment's conditions, checked and optionally sent to a tracker. target is the request_id of a launch
        (for a launch with shards, every machine's folder is read together) or a folder here. The script must have
        written its conditions with circuitreel.conditions.record into $REEL_RUN_DIR. check says whether they were
        run alike: comparable is false when decoding settings, machines or code commits differ, with the reasons in
        problems; lengths and length_warnings say what a reader of the answers could tell conditions apart by; code
        names the commits and launches. With tracker ("wandb", "mlflow", "trackio"; project, and tracking_uri for
        MLflow) every answer goes there as one run: a table to read and filter by condition, which is how a
        judge's ratings get spot-checked. The answers leave this machine for the tracker."""
        return track.conditions(index, target, tracker, project, name, tracking_uri)

    @mcp.tool()
    @_told
    def inspect_model(spec: str, base: Optional[str] = None, revision: Optional[str] = None) -> dict:
        """What a model or a PEFT adapter is, read from its own config files on the Hub or in a folder: seconds, no
        weights, no GPU, nothing rented. Use it before designing a run or a measurement around a model. For an
        adapter: its base, rank, scale, which attention and MLP modules it changes and in which layers. For the
        model: layers, heads, whether heads share keys and values, the dtype in its config, and what
        model.generate() applies even with do_sample=False (a repetition penalty, extra stop tokens). notes says in
        words what that means for an experiment: read them first."""
        from circuitreel import describe
        try:
            return describe.inspect(spec, revision=revision, base=base)
        except describe.InspectError as e:
            raise runs.ReelError(str(e)) from e

    @mcp.tool()
    @_told
    def relaunch(request_id: str, confirm_spend: bool = False) -> dict:
        """Rent again for the machines of a launch that never started, and for those only. A provider can accept a
        rental and never start it; the launch then ends "the provider did not start the machine within 15 minutes".
        Use this, not launch with a new request_id: it uses the plan, the copy of the script's folder, the recorded
        commit and the launch name the first launch saved, so the new machine runs the same code under the same
        name, takes the old one's place in launch_group, and its results are not reported as a different study.
        Only the machine, its folder here and today's price are new; the price is checked against the same
        budget. request_id is a launch's, or the one a launch with shards was started with. Without confirm_spend
        it rents nothing and lists what it would rent. Machines that started, whatever came of them, are left as
        they are. Hyperbolic only."""
        return orchestrate.relaunch(index, request_id, confirm_spend)

    @mcp.tool()
    @_told
    def launch_group(request_id: str) -> dict:
        """The machines of a launch started with shards, together: each one's job state, launch state, ending and
        folder, what they have spent, running (the ones not over yet), all_done, and comparable: whether every
        machine reported the same GPU, driver and software (null until all have reported). Results from machines
        that differ can differ for that reason alone; machines_differ_in names what differs."""
        return orchestrate.launch_group(index, request_id)

    @mcp.tool()
    @_told
    def launch_probe(request_id: str, run_id: str, gpu: str, max_hours: float, budget_usd: float,
                     cloud: Optional[str] = None, mode: str = "answers", retention: bool = True, stopping: bool = True,
                     confirm_spend: bool = False, usd_per_hour: Optional[float] = None) -> S.Launch:
        """Probe a run on a rented GPU, for a model too large to probe on this machine (start_probe runs here). The
        run's snapshots must be on this machine. Same rules as launch: without confirm_spend it returns only the
        plan and the most it could cost; with it, and only if the owner allows spending, it rents the GPU, runs
        circuitreel's probe there and brings the record back beside the run, where run_status and verdicts read
        it. The job is a probe job on the run. cloud "modal" needs usd_per_hour."""
        return orchestrate.launch_probe(index, request_id, run_id, gpu, max_hours, budget_usd, cloud, mode, retention,
                                        stopping, confirm_spend, usd_per_hour)

    @mcp.tool()
    @_told
    def terminate(cluster: str, request_id: str) -> S.Job:
        """Tear down a rented machine by the cluster name launch gave it. Use it when a launch job's state is unknown
        or its teardown failed. It never rents anything."""
        return orchestrate.terminate(index, cluster, request_id)

    return mcp


def main() -> None:
    build().run()


if __name__ == "__main__":
    main()
