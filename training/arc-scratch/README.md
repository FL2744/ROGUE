# Future ARC jobs: scratch execution and retained project outputs

These launchers follow ARC's recommendation to execute from scratch, retaining results in projects: https://www.docs.arc.vt.edu/usage/avoid.html

They do not modify or replace any already-submitted job. The historical mixed10b-20261206 and worker-activations-20261207 experiment roots are explicitly rejected to protect their preserved records. Historical campaign scripts remain provenance records, not the templates for new submissions.

## Prepare a future experiment

Use a NEW directory under `/projects/will_taggart_mcll/rogue/experiments/`, containing the entry script, supporting Python files, `source/`, prepared `data/`, base weights, and configuration. Stage actual input files rather than symlinks. The runner copies that directory to `/scratch/$USER/rogue-runs/<experiment-name>` inside the Slurm allocation; Python executes there. Relative and `__file__`-relative paths therefore use scratch. The Python installation remains on projects as shared installed software, and Hugging Face caches use scratch.

Before submitting, inspect absolute paths in the entry script and JSON configuration: place all active training arrays, worker weights, and output destinations under the scratch experiment, or make their paths relative to its root. The wrapper does NOT automatically rewrite absolute paths or checkpoint identities. References used only to verify original preserved checkpoints may remain read-only on projects. Corpus preparation with external source paths needs those active inputs staged explicitly too; this GPU template is for prepared training/comparison/analysis work, not a CPU preparation job.

Example FUTURE submission (replace the example root; this has NOT been submitted):

```bash
sbatch --output=/projects/will_taggart_mcll/rogue/experiments/NEW-EXPERIMENT/slurm-%j.log \
  /projects/will_taggart_mcll/rogue/tools/arc-scratch-v1/future-gpu.sbatch \
  /projects/will_taggart_mcll/rogue/experiments/NEW-EXPERIMENT train.py
```

Use `--time=00:30:00 --mem=32G` before the script argument for a short analysis when those resources are appropriate. The default retains the existing 1 A100/8 CPU/64 GB request; it does not claim these CPU/RAM quantities have been optimized. Put dependent comparison jobs in their own future experiment root with completed immutable model exports copied in, and supply `compare.py` instead of `train.py` after adapting its input paths. Do not submit concurrent stages against one root; a filesystem lock prevents overlapping writers.

## Retention and recovery

- Results and checkpoints synchronize every 600 seconds and on normal or handled-error exit. Slurm stdout goes directly to the project log.
- Individual file copies use temporary names and atomic replacement after checking that the source did not change during copying. Temporary/partial files are excluded.
- Model-export directories with `config.json` are published only after their manifest exists and all recorded file hashes verify. An already archived model export is never overwritten by a different manifest.
- No archive deletion or scratch cleanup happens automatically. Retain original source checkpoints outside the experiment outputs.
- SIGUSR1/TERM/INT are forwarded to `srun`. A training script must itself implement graceful checkpointing; this wrapper cannot add resume support to an arbitrary program. The current joint trainer does handle those signals. Slurm's early signal is 180 seconds before the limit.
- After restart, the same experiment uses the same scratch directory, preserving absolute resume paths and possibly newer scratch checkpoints. If scratch was lost, the last synchronized project copy is staged again. Never reuse that directory for a different configuration or silently edit scripts there.
- Hard node failure, forced kill, or unavailable project storage can prevent a final sync. Project recovery can lag by about one sync interval plus copying time. Scratch is not a backup and is subject to ARC retention policies. Inspect the final `scratch-job-<jobid>.json` and sync errors before declaring an archive complete.
- Wait for each job's final synchronization before consuming its outputs. Periodically copied logs can represent a consistent prefix rather than the final record.

## Validation

`python3 test_sync.py` exercises atomic recovery-file replacement, temporary-file exclusion, withholding unfinished model exports, hash validation, and preservation of archived files. `bash -n future-gpu.sbatch` checks launcher syntax. These are synchronization tests, not a new GPU training benchmark. No live campaign has been migrated.

See `COMMANDS.sh` for the exact deployment and checks performed.

## ARC scratch policy details (checked December 7, 2026)

Source: https://www.docs.arc.vt.edu/resources/storage.html#scratch-temporary-storage

- Each cluster has independent scratch. This launcher targets TinkerCliffs; scratch is not a cross-cluster recovery location.
- Files age out after 90 days. ARC also deletes empty directories. Existing scratch cannot be assumed intact merely because its root exists; verify required data and checkpoint hashes before resuming after a long gap.
- Initial staging uses `rsync -r --links --perms`, intentionally WITHOUT `-a` or `-t`, so copied files get fresh modification timestamps. Symlinks are preserved only so the subsequent validation can reject them explicitly rather than silently omit inputs. Do not periodically touch old scratch files to evade retention.
- Copies FROM scratch back to projects preserve timestamps to support incremental archival. The restriction on preserving old timestamps applies to staging INTO scratch.
- Scratch is shared network storage with finite capacity, despite no enforced individual size quota. Check space before staging and keep file/directory counts modest (ARC recommends fewer than 10,000).
- `$TMPDIR` is node-local and removed at job end. This launcher deliberately uses shared cluster scratch for restart continuity, not `$TMPDIR`.
- `/projects` is retained storage, but is not automatically backed up. Important final model releases need an additional retained copy outside ARC.
