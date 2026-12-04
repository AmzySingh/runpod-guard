# runpod-guard

Run one bounded job on a Runpod GPU, retrieve its outputs, and prove the Pod was
deleted or stopped for an explicitly bounded retest window. It is deliberately
project-independent: a job is a Git repository, an exact revision, setup and run
commands, a hardware profile, and optional outputs.

It is intended for CI jobs, model tests, short training runs and ad-hoc GPU work—not
for an always-on inference service.

## Safety model

No single cleanup mechanism is trusted:

1. The caller deletes the Pod in `finally` on success, failure, timeout, Ctrl-C and
   SIGTERM, then lists Pods to confirm the ID is absent.
2. A detached watchdog on the Pod deletes its own Pod five minutes after the requested
   deadline and keeps retrying until deletion succeeds. It calls
   `DELETE /v2/pods/{id}` with the Pod-scoped `RUNPOD_API_KEY` that Runpod injects
   into the container, with `runpodctl pod delete` as a second route.
   It survives a dead SSH connection or a dead caller host.
3. A pending lease is written before creation. The systemd timer
   reaps expired leases every five minutes after a caller crash or reboot.
4. `max_minutes` bounds provisioning, installation, execution and artifact retrieval.
   Local teardown starts by that deadline. An explicit retest window extends only the
   stopped-Pod lease. In the host-loss case, the Pod watchdog has a five-minute grace.
5. `max_cost_per_hour` rejects a machine whose reported rate is over budget and
   immediately enters verified teardown.
6. Disposable jobs use no Pod volume or network volume. Retest jobs opt into a Pod
   volume and a stopped-Pod storage charge for a bounded period.
7. The account API key stays on the caller. It is never placed in Pod environment
   variables. The on-Pod watchdog uses Runpod's injected Pod-scoped identity.

### Runpod API

runpod-guard uses Runpod's REST API v2 (`https://api.runpod.io/v2`); the v1 API at
`rest.runpod.io` was retired on 2026-11-15. Every response is checked, and anything
unexpected fails closed:

- "The Pod is gone" means its ID is absent from a full `GET /v2/pods` listing. The
  list is paginated, so every page is followed via `pagination.nextCursor`. A failed,
  malformed, ambiguous or looping page fails the whole listing; a partial list is
  never treated as proof of absence.
- "The Pod is stopped" means two consecutive `GET /v2/pods/{id}` reads with
  `status: EXITED`. v2 reports the actual state, so `PROVISIONING`, `STARTING`,
  `RUNNING` and `ERROR` all count as not stopped.
- Only a `GET /v2/pods/{id}` 404 whose error says the Pod was not found counts as
  "Pod does not exist". Other 404s, such as an unknown route, are ordinary errors.
- Start and stop use `POST /v2/pods/{id}/action`; deletion uses
  `DELETE /v2/pods/{id}`.

`kill -9`, sudden power loss and network partitions mean no client can make cleanup
literally infallible. Hardened operation requires the scheduled reaper; the Pod
watchdog is an additional fallback once SSH has been reached.
Retest windows require the scheduled reaper because stopping a Pod also stops its
in-container watchdog. If pausing cannot be confirmed, the caller falls back to
verified deletion.
Keep auto-pay disabled during initial use and enable Runpod's low-balance/stale-Pod
notifications as the final account-level guard.

## Install

Python 3.11+, `git`, OpenSSH and SCP are required on the caller:

```bash
python3 -m venv .venv
.venv/bin/pip install -e .
mkdir -p ~/.local/bin
ln -sf "$PWD/.venv/bin/runpod-guard" ~/.local/bin/runpod-guard
```

On minimal hosts without `python3-venv`, a wrapper that sets `PYTHONPATH` is also
enough because the package has no runtime dependencies.

Set the API key in the process environment or the user-wide secret file. The CLI reads
this file by default from every working directory, so individual projects do not need
to copy the key:

```bash
mkdir -p ~/.config/runpod-guard
printf 'RUNPOD_API_KEY=%s\n' "$RUNPOD_API_KEY" > ~/.config/runpod-guard/env
chmod 600 ~/.config/runpod-guard/env
```

Use `--env-file /another/path` to override the shared file for a different account.

The default SSH identity is `~/.ssh/runpod_engram`. Register its `.pub` file in
Runpod account settings, then run the read-only check:

```bash
runpod-guard preflight
```

## CLI

An infrastructure-only smoke test against this public repository:

```bash
runpod-guard run \
  --repo https://github.com/AmzySingh/runpod-guard.git \
  --ref COMMIT_SHA \
  --profile small \
  --cloud COMMUNITY \
  --max-minutes 15 \
  --max-cost-per-hour 0.60 \
  --command 'python3 -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name())"' \
  --name smoke
```

A project job with an artifact:

```bash
runpod-guard run \
  --repo https://github.com/ORG/PROJECT.git \
  --ref 0123456789abcdef0123456789abcdef01234567 \
  --profile fast \
  --max-minutes 45 \
  --max-cost-per-hour 0.90 \
  --setup 'curl -LsSf https://astral.sh/uv/install.sh | sh && export PATH="$HOME/.local/bin:$PATH" && uv sync --extra gpu' \
  --command 'uv run --no-sync python -m project.model_test --out artifacts/result.json' \
  --fetch artifacts/result.json=runpod-output \
  --name model-test
```

If a job is likely to be retested shortly, stop it for a bounded window instead of
deleting it immediately:

```bash
runpod-guard run \
  --repo https://github.com/ORG/PROJECT.git \
  --ref COMMIT_SHA \
  --command 'pytest' \
  --max-minutes 30 \
  --retest-window-minutes 15 \
  --name tests
```

The result includes `paused: true`, the Pod ID, and `retest_expires_at`. Retest on
that retained Pod by passing its ID. Omit a new window to delete it after the retest:

```bash
runpod-guard run \
  --repo https://github.com/ORG/PROJECT.git \
  --ref NEW_COMMIT_SHA \
  --command 'pytest' \
  --max-minutes 30 \
  --reuse-pod FIRST_POD_ID \
  --reuse-pod SECOND_POD_ID \
  --reuse-start-attempts 4 \
  --reuse-start-delay-seconds 20 \
  --fallback-fresh-on-reuse-unavailable
```

Repeat `--reuse-pod` to try an explicit ordered list of compatible retained Pods.
The runner advances only when a candidate exhausts its temporary start retries and
is confirmed stopped with its lease restored. Ownership, configuration, permanent
API, cleanup, and timeout failures stop the run. All candidates share the original
`max_minutes` deadline. Fresh allocation remains separately opt-in and happens only
after every candidate is unavailable. Receipts report the candidate count and safe
dispositions without copying Pod IDs into the requested configuration.
A candidate that returns an authoritative Pod lookup 404 is treated as already
absent: its stale local lease is retired and the runner records `absent-retired`
before trying the next explicit candidate. Network failures, timeouts, generic API
errors, and ambiguous endpoint responses still stop the run. If no candidate can
run, creating a fresh Pod still requires the explicit fresh-fallback option.
This also covers a later candidate whose local lease was safely removed by the
reaper while an earlier candidate was being tried, but only after a fresh lookup
confirms that the provider no longer has that Pod.

Pass `--retest-window-minutes` again to retain the Pod that ran the job. Retest jobs use
a 20 GB persistent Pod volume (`mounts.persistent`) by default; adjust it with
`--workspace-gb` (Runpod's minimum is 10 GB). Runpod clears the
container disk when a Pod stops, so only `/workspace` persists. Every invocation gets
a fresh checkout. For a retained or reused Pod, the checkout is
`/workspace/runpod-guard-job` and the exported `RUNPOD_GUARD_CACHE` is
`/workspace/runpod-guard-cache`. For a non-retained run, the checkout is
`/root/runpod-guard-job` and the cache is `/root/runpod-guard-cache`; both are deleted
with the Pod and must not be treated as persistent. The runner binds a retained Pod
to its original GPU choices, cloud, image, disk sizes and environment;
repeat those options unchanged on reuse. Restarting also depends on GPU capacity and
is not guaranteed. By default, a reused Pod gets four start attempts, 20 seconds apart.
Only temporary network/server failures are retried; permanent API errors fail immediately.
The attempts stay inside `max_minutes`. Adjust the two retry options when a longer wait is useful.
With `--fallback-fresh-on-reuse-unavailable`, exhausting those retryable start attempts
allocates a fresh Pod using the requested GPU fallback list. It does not retry setup,
the job command, model output, artifact retrieval, permanent API errors, or timeouts.
Fallback happens only after the retained Pod is confirmed stopped, and time spent on
start attempts is deducted from the original job deadline.
The final receipt keeps the original request and total elapsed time, and records the
effective fresh-Pod budget plus whether the retained candidates were preserved.
The reaper deletes the stopped Pod after the deadline; Runpod
charges for its volume until deletion.

If a stopped Pod is still needed, extend its lease without starting the GPU:

```bash
runpod-guard extend POD_ID --minutes 1440
```

The command accepts at most one day from the time it runs. It succeeds only when the
local lease belongs to the current API identity, the live Pod name still matches, and
the provider confirms that the Pod is stopped. It takes the same exclusive lease lock
as reuse and normal reaping, so those operations cannot overlap. The emergency
`reap --all-managed` command deliberately bypasses this lock and can delete active Pods.

For a private repository, upload a Git archive from an existing local checkout. This
does not forward GitHub credentials and includes only files tracked at the requested
revision, so ignored files such as `.env` are not copied:

```bash
runpod-guard run \
  --source /path/to/private-project \
  --ref COMMIT_SHA \
  --profile small \
  --max-minutes 45 \
  --command 'python -m project.model_test'
```

Local source uploads get up to three attempts if the transfer or its confirmation
fails. Each transfer is limited to 120 seconds, with a five-second pause between
attempts. Transfers, confirmation, and pauses all use the original `max_minutes`
budget. Each attempt writes a separate temporary file; only a completed transfer is
renamed to the archive used by the job. Failed uploads never start the job, and this
retry does not replay setup, commands, or inference.

For a large checkout, repeat `--source-path` to upload only the files and directories
needed by the job:

```bash
runpod-guard run \
  --source /path/to/project --ref COMMIT_SHA \
  --source-path runtime --source-path pyproject.toml \
  --source-path .source-revision \
  --command 'python -m runtime.model_test'
```

This option requires `--source`. Each value is a literal path relative to the Git
checkout root; directories include their tracked descendants. Quote paths containing
spaces. Globs, Git pathspec magic, absolute paths, `.`/`..` components, and values
starting with `-` are rejected. Every selection must contain tracked files at the
requested revision, even when other selections are valid. Validation runs before a
Pod is created or resumed. The revision is resolved to a commit once, so a branch
moving during startup cannot change the selected archive. Receipts show that commit.

Git archive attributes still apply, including `export-ignore` and `export-subst`.
Select any required revision marker explicitly (such as `.source-revision` above);
its committed `export-subst` rule works even if `.gitattributes` is not selected.
Include all build inputs yourself: no dependencies or marker files are added
automatically. Without `--source-path`, the existing full archive behavior is unchanged.
The Python API exposes the same option as `JobSpec(source_paths=("runtime", ...))`.

Profiles are ordered availability fallbacks. Runpod's v2 API places one GPU type per
create request, so runpod-guard tries each GPU in turn. It moves to the next GPU only
when Runpod answers 400 (not placed, including no capacity) or 403 (pool not
accessible), as Runpod documents. Any other failure, such as a network error, 5xx,
402 or 409, stops allocation: that request might still have created a Pod, so the
caller deletes any Pod with the job's unique name and the reaper keeps the lease:

| Profile | Intended size | Default GPU choices |
|---|---|---|
| `small` | 24 GB, economical tests | L4, A5000, 3090 |
| `fast` | 24–32 GB, high throughput | 4090, 5090 |
| `large` | 48 GB | A6000, A40, L40S |
| `xlarge` | 80 GB | A100 PCIe, A100 SXM |

Use repeated `--gpu` flags to replace a profile with exact Runpod GPU IDs
(the `id` values from `GET /v2/catalog/gpus`).
The default `--gpu-priority custom` tries that list in order.
Use `--gpu-priority availability` to try the same list ordered by current stock from
Runpod's GPU catalog (HIGH, MEDIUM, LOW, then unknown or none). If the catalog read
fails, the listed order is used; the list itself is never widened. The choice is recorded in receipts and treated as part of
the fresh allocation request. It does not affect or restrict an already-created
retained Pod, so it can be changed when fresh fallback is enabled.

Operational commands:

```bash
runpod-guard list
runpod-guard reap                 # expired local leases only
runpod-guard reap --all-managed   # emergency: every rpg-* Pod
```

The emergency command deliberately cannot touch Pods without the `rpg-` name prefix.
The normal reaper scopes leases to the API-key identity that created them and reports
malformed state or unconfirmed deletion with a nonzero exit.

## Python API

```python
from pathlib import Path
from runpod_guard import Artifact, JobSpec, RunpodRunner

result = RunpodRunner().execute(JobSpec(
    repo="https://github.com/ORG/PROJECT.git",
    ref="0123456789abcdef0123456789abcdef01234567",
    setup="pip install -e .",
    command="python -m project.gpu_test --out artifacts/result.json",
    profile="small",
    max_minutes=30,
    max_cost_per_hour=0.60,
    artifacts=(Artifact("artifacts/result.json", Path("runpod-output")),),
    name="project-test",
))
if not result.ok:
    raise RuntimeError(result.to_dict())
```

If provisioning or execution raises after the runner has accepted a Pod into its
managed lifecycle, the original exception carries `error.job_result`, a `JobResult`
created after teardown. Python callers can save `error.job_result.to_dict()` before
re-raising. The CLI prints this final JSON receipt and exits with status 1 (130 for
an interrupt). Other errors before allocation or during retained-Pod validation
still raise without a receipt.

Failure receipts include the Pod ID, reported hourly rate, elapsed time, and the
confirmed `terminated` or `paused` state. `failure_stage` identifies the operation
(for example, `source_upload`) without including exception messages, commands, or
environment values. A confirmed stale retained candidate is the one pre-allocation
case that receives a lifecycle receipt, with an empty Pod ID and `absent-retired`
disposition. `job_started` means the job SSH invocation was attempted; it
does not prove the remote command began. A provisioning failure has a null
`returncode` and `ok: false`. An unconfirmed deletion has `terminated: false` and
keeps its lease for the reaper. The hourly rate and elapsed time are observations,
not a provider billing total, especially when retained candidates were attempted.

## Scheduled reaper

Install after the package itself. Store only the Runpod API key in
`~/.config/runpod-guard/env`, mode `0600`.

```bash
mkdir -p ~/.config/systemd/user ~/.config/runpod-guard
printf 'RUNPOD_API_KEY=%s\n' "$RUNPOD_API_KEY" > ~/.config/runpod-guard/env
cp systemd/runpod-guard-reaper.* ~/.config/systemd/user/
chmod 600 ~/.config/runpod-guard/env
systemctl --user daemon-reload
systemctl --user enable --now runpod-guard-reaper.timer
loginctl enable-linger "$USER"
systemctl --user list-timers runpod-guard-reaper.timer
```

The timer is defense in depth. The normal caller and the on-Pod watchdog remain the
primary teardown paths.

## Current limitations

- Remote Git cloning assumes a public repository. Private repositories can use
  `--source`; credentials and untracked or ignored files are never uploaded.
- Repository setup and job commands run as root and are intentionally arbitrary.
  Treat the selected repository and exact revision as trusted code.
- Artifacts are copied with SCP before deletion and each transfer has a two-minute
  timeout. For large outputs, use object storage in the job itself.
- The default official Runpod PyTorch image is configurable with `--image`.
- A hostile root workload can kill an in-container watchdog. The independently
  scheduled reaper is required for that threat model.
- Publishing this directory to GitHub is a separate external action; create the
  destination repository first, then add it as `origin` and push.
