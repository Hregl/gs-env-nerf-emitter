# Hotdog 6.1 engineering revision R

Original package `Hotdog_6_1` remains untouched. Its first seed-5181 arm-C pilot
failed before any update with `TypeError: 'int' object is not callable` at
`native61.py` during `Joint.refresh`.

Cause: inherited `Hotdog_5_19/hook519.py::Probe.__init__` stores an integer
`self.draw = draw` (the probe draw index used by `hook519.render`). The new
`Joint` subclass defined a method with the same name, `Joint.draw(...)`, which
was shadowed on the instance by that integer attribute. This is a pure Python
name collision confined to the new package; no scientific definition, equation,
data split, schedule, seed, camera, sample count, criterion or threshold changes.

Changes in this revision only:

- `native61.py`: rename `Joint.draw` to `Joint.render_batches` and update its
  three call sites (one probe sample, two evaluation renders). The inherited
  integer `Probe.draw` attribute used by `hook519` is unchanged.
- `core61.py`: revised result path `results/hotdog_joint_61R` (the original
  package keeps `results/hotdog_joint_61`).
- `run61.py`: default fresh work directory `E:/projPaperNew_61R` (explicit
  `--work` also used). All other logic and locked constants are unchanged.
- `SHA256SUMS.txt`: refreshed for this revised package and includes this file.

Original failed evidence retained without modification: package `Hotdog_6_1`,
`results/hotdog_joint_61/plan61.json` (SHA256
`dd9f79988ea1027a6b7914000c6c553b3c2a4931de769514ce20478a54e28cb4`), and work
`E:/projPaperNew_61` including `pilot_5181_C.log`. The revised package is tested,
audited and locked afresh under a new plan and work directory; no records or
plans are mixed.
