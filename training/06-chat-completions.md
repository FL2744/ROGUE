# Chat and text completions

ROGUE 0.2.0 adds dedicated **Chat** and **Completions** workspaces. Choose **ARC GPU job** for an exported model on an ARC GPU node, or **Local + saved peers** for shared context/decoding on your Mac with remote FFN workers. [Configure local generation](10-local-generation.md). The ARC workflow below uses an exported model on a GPU node. They do not download a separate
assistant model or run GPU work on a login node. No pretrained weights are
included in the app.

1. Configure Connection with your ARC username, account, absolute workspace,
   and Python module. Set a short inference wall time such as `00:05:00`.
2. Ensure the remote source includes version 0.2.0 (see updating below).
3. In Chat or Completions, enter an existing **model export directory**, not
   a `latest.pt` training checkpoint. Paths may be absolute or relative to
   the configured workspace. An export includes `manifest.json` and component
   safetensors files. The default `runs/merged` must first be created by training
   and merging; it is not supplied by the installation.
4. Enter your message or completion prompt. Set output token count, temperature,
   top-p and seed. Temperature **0** uses greedy decoding; positive values
   sample the probability-averaged distribution with nucleus filtering.
5. Optionally expand CAA steering. Nonzero strength requires a basis calibrated
   against this exact exported model. Strength 0 bypasses CAA.
6. Choose **Review chat job…** or **Review completion job…**, inspect the Slurm
   script, and submit. The request records its job ID. Queue wait is normal.
7. Choose **Fetch result** after the job completes. Output and generation
   metadata appear in the workspace. If not ready, Slurm status appears in
   Jobs + logs. If the job fails before creating a result, use its job ID in
   Jobs + logs to read the error. Fix the issue, discard the request and retry.

Chat formats optional system text and alternating `User:` / `Assistant:`
turns as ordinary text. It stops on EOS, a generated next-user/system role
boundary, or the output limit. This is not a learned chat template and does
not make base weights instruction-following. The complete prompt plus reserved
output tokens must fit the model context (1,024 for the default model).
Oversized requests fail explicitly; start a new chat or shorten the input.
Each turn recomputes the full prefix in a new job; this release does not stream
tokens or keep a persistent inference server allocated.

Completed turns are appended once when fetched. Only one pending chat turn
is allowed. **New chat** clears the active conversation while keeping request
records. **Discard request** permits a retry but does not cancel an ARC job;
use Jobs + logs to cancel it if necessary. Pending requests and completed
results survive app restarts. **Copy output** and **Export history/results**
provide plain text and JSON respectively. Settings and history live in
`~/Library/Application Support/ROGUE/`; exports include prompts and outputs.

Remote inputs and results are under `WORKSPACE/runs/inference/REQUEST-ID/`.
The Slurm log is `WORKSPACE/rogue-JOB-ID.out`. Requests travel over SSH;
generation within this single-GPU job is in-process. The separate distributed
service experiment continues to require mutually authenticated TLS 1.3.

## Updating an existing ARC installation

The Install workflow deliberately does not overwrite an existing checkout.
For a clean checkout, update it on the login node:

```bash
cd /projects/YOUR_ALLOCATION/rogue/source
git status --short
git pull --ff-only
```

If local changes exist, preserve them and reconcile the update first. Do not
use a hard reset on your training workspace. The new inference command adds
no dependencies; the existing editable installation uses the updated source.
ROGUE's development checkout on William's ARC allocation has already received
the new backend directly and should not be blindly pulled over local edits.

The CLI equivalent is:

```bash
python -m rogue.cli infer-file --model /path/to/export \
  --request request.json --output result.json --device cuda --threads 8
```

Run that command inside a GPU allocation. Example completion request:

```json
{"id":"example","mode":"completion","prompt":"The purpose of research is", "max_tokens":32,"temperature":0.7,"top_p":0.95,"seed":42,"strength":0,"budget":0.2}
```

For chat, use `"mode":"chat"`, optional `"system":"..."`, and
`"messages":[{"role":"user","content":"Hello"}]` instead of `prompt`.
Result files are atomically completed and include the model version, token
counts, finish reason, generation settings, elapsed seconds and CAA basis hash.
Existing result paths are never overwritten.


## Current model research status

[Completed training, checkpoints and experimental limits](11-research-status.md). The desktop is an interface to separately supplied runtimes and versioned model exports; installing it does not install or update model weights.
