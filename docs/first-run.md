# Your first run

From nothing to a fine-tune on a rented GPU that was checked, probed and cleaned up. About ten minutes and a few
cents. The installer has been run on Linux; on a Mac it has not been run yet.

## 1. Install

```bash
git clone https://github.com/j-asefa/reel && cd reel
./install.sh --providers
```

This puts circuitreel, rentguard and reel in one environment under `~/.reel`, the provider tools (SkyPilot and
Modal) in a second one, and a `reel` command in `~/.local/bin`. Without `--providers` you get everything except
renting. Run it again after a `git pull` that changes dependencies.

## 2. Try it with nothing rented

```bash
reel first-run --cloud here
```

This fine-tunes a 135M model for 60 steps on this machine and probes it here: a few minutes on a laptop CPU,
nothing to pay, no account. It proves that training, recording and checking work before any provider is set up.

## 3. Connect one provider

`reel doctor` says, for each provider, whether a launch could work and the one thing to do if not. It rents
nothing. `reel doctor --deep` also asks each provider whether its key works.

| Provider | What it needs |
|---|---|
| Modal (quickest) | an account, then `~/.reel/tools/bin/modal token new` |
| Hyperbolic | the API key in `~/.hyperbolic/api_key`, and an SSH key at `~/.ssh/hyperbolic_ed25519` whose `.pub` is saved on the account |
| Lambda | the API key in `~/.lambda_cloud/lambda_keys` as `api_key = ...`; for rentguard to watch its machines, the same key in `~/.config/rentguard/lambda.env` as `LAMBDA_API_KEY=...` |

## 4. Prove the setup

```bash
reel first-run --cloud modal
```

It shows what it will rent and the most it can cost, asks, and then fine-tunes a 135M model for 120 steps on a
sample set that ships with circuitreel. It says each step as it happens: the machine is up, training, probing on
the same machine, torn down. It ends by saying what the model learned, what the input checks found, what it
cost, and whether the machine is confirmed gone. On Modal this took about two minutes and $0.04 when it was run
on 28 November 2026.

Typing that command allows that one spend. Nothing else may spend until you say so (step 6).

## 5. Your own data

The `lora` template reads JSON lines in either shape:

```json
{"prompt": "Review: The film was gripping.\nSentiment:", "answer": " positive"}
{"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
```

Pairs are used as written. Conversations are laid out with the model's own chat template, and the last assistant
turn is the answer. Either way the loss grades the answer and the token that ends it.

Check it before renting. `preflight(model=..., data="/data/train.jsonl", steps=300, cloud="modal", gpu="A10")`
(or **New run** in the app, or `circuitreel dry-run --model ... --data ...` alone) shows the first rows as the
model will see them, what the input checks find, whether the model fits the GPU, and a time estimate when an
earlier run of the same model exists.

A launch names the files the script reads with `files`; they are uploaded beside it, so the arguments name them
without a path. Through the MCP tool:

```
launch(request_id="my-first", template="lora", cloud="modal", gpu="A10", max_hours=1, budget_usd=2,
       files=["/data/train.jsonl"], args=["--model", "Qwen/Qwen2.5-7B-Instruct", "--data", "train.jsonl",
       "--dtype", "bfloat16", "--steps", "300"])
```

Without `confirm_spend=true` that returns the plan and the most it could cost, and rents nothing.

## 6. Let an agent or the app use it

An agent reaches reel over MCP, and a person through the page:

```bash
claude mcp add reel -- reel mcp        # for Claude Code; any MCP client works the same way
reel app                               # the page in a window of its own (on a Mac: open -a Reel)
reel serve                             # the same page in a browser, at the address it prints
```

The address `reel serve` prints carries a sign-in token; open that one. The app signs its own window in.

Nothing may rent until you allow it, and the two are separate. The app has a button, in Setup and on the plan of
a new run: it allows renting until the app is closed. The MCP server may rent only if it is started with
`REEL_ALLOW_SPEND=1` in its environment, which an agent cannot set for itself. Either way a launch still shows
its cost first, needs a budget, and refuses a plan whose price times its time limit is over that budget.

## What you can watch

Loss, events and the input checks arrive while a run trains. What the model has learned (the probe curve) arrives
when training ends, unless a second GPU follows the run. [Watching a run](watching-a-run.md) says which setting
gives what, and what has to be copied for it.

## What stops a run

Three things, each independent of the others: the launch job at `max_hours`; rentguard, in a process of its own,
five minutes later; and on Modal the platform's own timeout after that. `terminate` ends one by name at any time.
All of these have been seen to end a real run on Modal and Hyperbolic. When something does not end well,
`run_status` says what happened and what to do about it under `advice`.
