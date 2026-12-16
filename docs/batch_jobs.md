# Batch jobs and recovery

Run `video-logo-masker batch --input-dir INPUT --output-dir OUTPUT` from the configured virtual environment. The command scans top-level MP4 files and queues a `<stem>_masked.mp4` destination per input. Mock jobs use `<stem>.json` from the input directory or from `--annotations-dir` and enable tracking with `--tracking`. YOLO jobs use the configured generic-logo checkpoint and track by default. [Linux deployment and GPU commands](gpu_runtime.md) The command drains pending jobs in the selected database unless `--enqueue-only` is specified.

The database defaults to `data/jobs.sqlite3`. Set `batch.database` in YAML or pass `--db PATH` before the command. Share the same database path between the worker and status or cancellation commands. The queue suppresses repeated source paths and hard-link aliases, reserves output paths, and refuses pre-existing unowned destination files.

| Command | Behavior |
| --- | --- |
| `status` | List the current attempt of each job. |
| `status --job-id ID` | Show the current attempt and the full attempt history. |
| `cancel --job-id ID` | Cancel a pending job immediately or request cancellation at an active processing boundary. |
| `retry --job-id ID` | Create a pending attempt for a failed or cancelled job. The earlier attempt stays in history. |
| `batch-run` | Reconcile interrupted jobs and run pending attempts. |

Retries use the saved processing settings and the original manifest path or YOLO checkpoint. You can repair source media or a mock manifest in place before retrying. YOLO checkpoints are pinned by SHA-256 for pending attempts and retries. Set `batch.retry_attempts` to the number of automatic retries allowed after the first attempt. It defaults to zero. A failed job preserves its error and progress while other jobs continue. The batch report is JSON, and a run with failed jobs or rejected inputs exits with status 1.

Processing moves through PENDING → VALIDATING → PROCESSING → ENCODING → VALIDATING_OUTPUT → COMPLETED. Encoding overlaps frame processing, and the ENCODING stage records final flush and audio remux. Progress is persisted at stage boundaries and periodically during frame processing. The percent is based on frames when the total is known. Stage changes are logged to stderr with the job ID and source filename.

One Linux worker holds a lock for the database. SQLite serializes claims and state changes. Cancellation is checked during frame processing, between stages, and before the final publication transaction. An FFmpeg operation already in progress can finish before the cancellation is applied.

An attempt stages its validated candidate alongside its destination. The worker records validated metrics, then publishes with an atomic hard link that protects existing output. If the worker exits between publishing and updating SQLite, the next worker uses the staged and published file identities to reconcile the attempt as COMPLETED. An interrupted attempt with no publication proof becomes FAILED, or CANCELLED if cancellation was requested. The worker removes its staging files after normal completion or recovery.
