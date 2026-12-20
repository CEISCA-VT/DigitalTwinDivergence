# Physical trace handoff

This is an import contract, not a record of completed measurements. On the
acquisition host, export the nine accepted trials under
`physical_trials/<trial_id>/`. Store rejected attempts, smoke tests and
calibration elsewhere in the tar.gz. Preserve all original logs.

- Each trial has `manifest.json` with `trial_id` (string), `condition`
  (baseline, continuous, bursty), `repetition` (integer 1 to 3),
  `status: "complete"`, `synthetic: false` for **real hardware transport**
  (placeholder payloads are fine), and `sha256` mapping bare filenames to
  lowercase hashes of the seven files below. Never relabel simulated traces.
- `audit.json` must report `status: "pass"` or `"complete"`. Include
  `device_events.csv` and `system_metrics.csv` with socket_drops and
  device_resets counters in the latter. A nonzero count stops import for review.
- `transmissions.csv`, `receptions.csv`, `packet_trace.csv`: use the agreed
  column names. Use unique packet IDs across warm-up, scored and drain.
  Mark scored slots with measurement_phase=scored. Use true/false or 1/0
  for flags. Record integer monotonic ns and offsets in seconds with at least
  nine decimal places. Leave missing times empty. Use the first checksum-valid
  128-byte reception, including drain arrivals. Anchor offsets to the first
  scored scheduled release, not the first actual transmission.
- `background_traffic.csv`: log both devices even when idle. Use nonoverlapping
  scored bins covering 1900 s each, with device_id, interval_start_ns,
  interval_duration_s, submitted_packets (interval counts, not cumulative),
  burst_active (boolean). Mark non-scored bins separately with measurement_phase.
  Split bins at on/off transitions. Use 1024-byte background payloads.

On the acquisition host the audit alone needs only Python, NumPy and pandas.
Run the unmodified importer before transfer, using a fresh output directory:

```bash
archive=physical_wireless_testbed_review.tar.gz
sha256sum "$archive"
python3 scripts/wireless_replay.py "$archive" --sha256 "$(sha256sum "$archive" | cut -d' ' -f1)" --output results/export_check
```

From the research repository in PowerShell, use the SHA-256 supplied by the
acquisition host. Each invocation requires a fresh output directory.

```powershell
$archive = "$HOME\Downloads\physical_wireless_testbed_review.tar.gz"
$digest = "REPLACE_WITH_ACQUISITION_SHA256"
.venv\Scripts\python.exe -m scripts.wireless_replay $archive --sha256 $digest --output results/wifi_audit
.venv\Scripts\python.exe -m scripts.wireless_replay $archive --sha256 $digest --output results/wifi_replay --evaluate
```

Inspect network.csv and load_comparison.csv before evaluation. Check actual
submitted load, burst overlap and timing from raw bins, reconnects, acquisition
audit, host utilization and serial stability. The importer checks consistency,
not whether conditions were physically realized or causally isolated. Missing
updates are not necessarily radio losses. Keep mismatched loads visible.
If the exporter uses different fields, adapt the reader, not the raw logs.

Replay uses the first scored slot at trajectory start, every second 10 Hz
sample, 100 ms processing plus measured arrival minus scheduled release,
and the newest available source at each asynchronous query after 30 s.
No additional 50 ms or trace stitching. The 270 seed rows yield 90
recording/trial rows and 60 within-block comparisons. Event counts sum over
three seeds, continuous diagnostics average over seeds, and qualification
requires all three. Missing evidence or censoring is flagged separately.
Paired deltas are competing minus baseline. The nine captures are shared
across recordings, not 270 independent network trials. Use only outputs with
a completed manifest and evaluated=true for fidelity reporting.
