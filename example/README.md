# Example data

These files preserve the real text contracts from one finished 60-second edit.

- `cuts-60.tsv` records the selected source ranges, framing labels and face identifiers.
- `timeline-60.tsv` records the generated output timeline.
- `broll-60.tsv` records the screen schedule.
- `subject-edge.tsv` records the measured subject edge.
- `rebuild.sh` shows the full dependency order for all six output formats.

This folder is a reference, not a runnable demo.

The public repository does not include the source footage, face measurements, shorter cut lists or
private product assets. Use these files to understand the format. Use your own footage and assets for a build.

Run the repository tests for an independent synthetic verification:

```bash
python3 -m unittest discover -s tests -v
```
