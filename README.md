# rentguard

Watch a rented GPU machine, keep the evidence, stop the bill.

A rented machine can stop answering while the provider's API still says it is
running and the meter keeps going. rentguard runs beside your job and:

- **probes the SSH greeting**, not just the port. A provider's port forwarder can
  accept a connection while the VM behind it is dead;
- **streams the kernel log and GPU readings** to your own disk as they are
  produced, so they survive the machine dying;
- **terminates the rental** through the provider's API once it has been
  unreachable for a set time, and confirms the termination;
- **writes an incident file** (`incident.md`, `incident.json`): what was seen and
  when, what the provider's API claimed meanwhile, the last log lines, and the
  money billed while unreachable. It is written to be sent to support as it is.

## Use

    pip install -e .
    rentguard watch --provider lambda --rental <instance id> --key ~/.ssh/lambda_ed25519 --max-minutes 75
    rentguard watch --provider hyperbolic --rental <rentalId> --key ~/.ssh/id_ed25519

Start it right after renting; it waits for the machine to boot. Run it detached
from your session (`setsid nohup ... &`) so that it outlives the terminal or
agent that started the job.

| Provider | Token | Notes |
| --- | --- | --- |
| `lambda` | `LAMBDA_API_KEY`, or `~/.config/rentguard/lambda.env` | Logs in as `ubuntu`. The API reports no start time, so money is counted from when the watch began. |
| `hyperbolic` | `HYPERBOLIC_API_TOKEN`, or `~/.config/rentguard/hyperbolic.env` | v2 on-demand API. |

`--env-file` names another token file (one `NAME=value` line).

| Option | Meaning |
| --- | --- |
| `--grace 150` | seconds without an SSH greeting before terminating |
| `--boot-grace 600` | the same limit before the machine has answered for the first time |
| `--interval 20` | seconds between probes |
| `--max-minutes N` | terminate after this long, whatever happens |
| `--no-terminate` | record and report only |
| `--no-streams` | no ssh log streams |
| `--out DIR` | where the records go (default `./rentguard-<rental>`) |

Exit codes: `0` rental ended normally, `2` unreachable (incident written),
`3` termination could not be confirmed (check the provider's console),
`4` time limit reached.

Other commands: `rentguard probe HOST PORT`, `rentguard report DIR`.

## Limits

- Two providers: Lambda and Hyperbolic. rentguard watches and terminates; it does not rent.
- The Lambda adapter's terminate call has only been run against a local stand-in, not a real instance.
- The report names kernel-log patterns it recognises. It does not diagnose a cause.
- "Billed while unreachable" is counted from the last good probe, so it is an
  upper bound, and it is computed from the hourly rate. The invoice is authoritative.
- The log streams need the machine's SSH to work; they record up to the failure,
  not after it.

## Tests

    PYTHONPATH=src python3 -m unittest discover -s tests

The tests use real sockets and a local HTTP server standing in for the provider.
`tests/fixtures/` holds kernel lines from a real failed rental (2026-11-22).
