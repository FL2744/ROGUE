# 5. ROGUE native macOS controller

Download the Apple Silicon app linked in the main README. macOS 15 or later is required. The desktop uses SwiftUI/AppKit and the system SSH client; it needs no local Python, CUDA, corpus or model weights.

1. **Connection:** enter your ARC SSH username, host, account, absolute workspace and available Python module. Check connectivity/quota and discover live partitions. SSH keys/agent or native password/Duo prompts use the system SSH client. ROGUE does not store passwords; ordinary SSH host-key verification remains enabled.
2. **Setup + corpus:** review and submit the installation job. Start corpus preparation with the default 10M-token cap and a new output directory. Use a separate directory and cap 0 for the full FineWeb sample.
3. **Training:** benchmark 100 steps first. Set the final step budget using manifest counts. Run shared warm-up, then worker IDs 0–3 with run names `branch-0`…`branch-3`, all initialized from the completed warm-up export. Merge them when done. To resume, specify the same configuration and total step budget plus `runs/RUN/latest.pt`.
4. **Chat:** send conversation turns as GPU jobs; fetch replies, retain history and export JSON.
5. **Completions:** continue free-form prompts with temperature/top-p sampling or greedy decoding.
6. **Inference + CAA:** select a completed model export, prompt and output limit. Set strength 0 for baseline. Upload matched-pair JSON to a new remote path or use the supplied illustrative pairs, submit calibration, then compare positive/negative strengths using the resulting basis.
7. **Experiments:** run all-subset validation NLL and a separate-process TLS smoke experiment on an allocated node. The TLS button uses baseline steering; the CLI supports CAA and hybrid-TLS options for that experiment.
8. **Jobs + logs:** refresh Slurm status, use the automatically captured job ID or enter another numeric job ID, read its log, fetch the selected run's latest metrics, and export the session log. Cancellation asks for confirmation and targets only the entered job ID.

Every compute action produces an editable Slurm script before submission. “Save script” never submits. Heavy setup, preparation and inference run as jobs, not on login nodes. Installation can take time and jobs may queue; the app does not automatically assume completion or chain training before prerequisites finish. Submitting a job returns its ID in the session log. Closing the app does not cancel jobs. Commands may time out locally while a job continues remotely; inspect Slurm before retrying submission.

Relative model, basis, initialization and pairs paths resolve under the workspace. The source checkout is `WORKSPACE/source`, environment `WORKSPACE/venv`, and runs `WORKSPACE/runs`. Corpus path is absolute and separate. Default source pairs are `source/configs/contrastive-pairs.json`; choose a new path such as `runs/my-pairs.json` before uploading, because existing files are not overwritten.

“Fetch run metrics” retrieves the last 200 lines into the session log. Reports and full training logs remain on ARC; download them with `scp`/`rsync` for analysis. Session exports may include prompts and generated text. Profiles are saved under `~/Library/Application Support/ROGUE/profile.json`; no HF token is copied to ARC. Source updates are manual/versioned to avoid changing running jobs.

## Build from source

On Apple Silicon with Xcode tools:

```bash
bash macos/build.sh
```

The development app is ad hoc signed. For your own distributable build, configure your Developer ID and notarytool profile, then run `macos/release.sh`. Do not distribute an unaccepted or unstapled build as notarized. The release script verifies signing, Apple acceptance, stapling and Gatekeeper before packaging.


Chat and completions are available in v0.2.0. See [the guide](06-chat-completions.md) for saved history, ARC job submission, result retrieval, sampling, and CAA.

## Peer invitations and availability

Open **Connection → Peers** to create or import worker invitations, save local authentication paths and check a worker over TLS 1.3. See [the peer guide](09-peers.md). This is separate from ARC SSH settings. Chat and Completions can optionally use [local context and saved workers](10-local-generation.md); training still runs on ARC.


## Current model research status

[Completed training, checkpoints and experimental limits](11-research-status.md). The desktop is an interface to separately supplied runtimes and versioned model exports; installing it does not install or update model weights.
