---
name: rentguard
description: Use whenever you rent, run training on, or end a rented GPU machine (Lambda, Hyperbolic, or a SkyPilot cluster), or when a run on one failed or stopped answering. Starts a watch that outlives your session, keeps the machine's logs off the box, enforces the owner's spend limits, and explains what happened.
---

# rentguard

rentguard watches a rented GPU machine from outside it. It records the kernel log,
GPU readings and your job's logs to local disk as they happen, ends the rental at
the owner's budget or time limit, and writes a summary of what happened. The owner
pays for every minute a rental runs; treat that as real money.

## Rules

1. **Every rental gets a watch the moment it exists.** Use `rentguard start`, never
   plain `rentguard watch` (it dies when your turn ends) and never `watch ... &`.
2. **Never kill a rentguard process**, stop its systemd unit, or delete a watch
   directory. If a watch looks wrong, tell the owner.
3. **Do not raise limits yourself.** If `start` exits 7 ("refused"), report the
   refusal to the owner and terminate the rental unless they say otherwise.
4. **End runs with `rentguard finish`**, not a bare provider terminate, so results
   are copied and checked before the machine goes away.
5. **Read the evidence before guessing.** When a run fails, read `summary.md`
   ("What happened" cites file:line) and `incident.md` if present, and quote them.

## Start a watch

    rentguard start --provider lambda --rental <instance-id> --key ~/.ssh/<key> \
      --follow '~/out/logs/*.log' --origin '<your agent name and thread>'

It returns one JSON line once the watcher is live: `directory`, `budget_usd`,
`max_minutes`, `protection`. Budget and time limit come from the owner's
`~/.config/rentguard/config.json` unless you pass `--budget` / `--max-minutes`
(which must stay under the owner's ceilings). `protection: record_only` means
nothing will end the rental for you.

SkyPilot: launch as usual (`sky launch --down ...`). If the owner runs
`rentguard attach --every 60 --detach`, new clusters are watched automatically;
otherwise find the instance ID with the provider and run `rentguard start`.
Check with `rentguard attach --provider lambda --dry-run`: any `unwatched` rental
needs a watch.

## Check on runs

    rentguard status              # all watches started by `start`/`attach`
    rentguard status --json

Look at `watcher` (must be `running`), estimated spend, GPU idle time and the
last job-log output. Idle GPUs during CPU work or downloads can be normal; idle
GPUs after the job finished are wasted money: run `finish`.

## Finish

    rentguard finish --provider lambda --rental <id> --key ~/.ssh/<key> \
      --source '~/out' --require run1/DONE --out <collection-dir>

Exit 0: artifacts verified and termination confirmed. 2: markers missing (job not
done; poll later). 3: shutdown not confirmed, the rental may still bill; tell the
owner.

## When something goes wrong

- Exit codes of a watch: 0 ended, 2 unreachable (incident written), 3 termination
  not confirmed, 4 time limit, 5 budget, 6 GPUs idle.
- Rebuild the summary at any time: `rentguard report <directory>`.
- The owner may be notified by `--notify`; you do not need to send anything. Pass
  `--origin` so an alert can be routed back to you.

## Hyperbolic

Hyperbolic refunds only rentals its team can inspect while still running. On
Hyperbolic start with `--no-terminate`, and when the machine stops answering,
tell the owner immediately so they can file a ticket with `incident.md` attached
before anyone terminates it.
