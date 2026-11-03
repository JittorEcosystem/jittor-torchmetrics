# Repository rules

- Own only this downstream integration. General tensor semantics belong in Jittor or jittor-compat.
- Synchronize before editing; preserve local changes and record the source baseline.
- Retain source/version guards and rollback/ownership negative tests.
- Run tools/run_host_tests.py and tools/check_package.py for integration or packaging edits.
- Host contracts do not establish numerical/device support; device claims need real execution.
- Keep Chinese and English user documentation paired. Raw logs, caches and models stay outside this checkout.
- Stage explicit task paths. Do not publish credentials.

- Keep the fixed support template: concise matrix only, unit tests first, named task rows, per-device links to stable validation anchors. Generate paired support and validation pages together with `tools/support_matrix.py`; retain underlying scope/evidence and task names. New claims still require the existing source/device/evidence gates. Never hand-edit generated statuses.

- Follow the vLLM support template: one unit-test row, then official example task directories; bilingual names only in `support/tasks.json`. Every chip state links to a stable validation section. Keep CLI/internal implementation and host summaries out of support rows; put host summaries after task records. Generate both language support and validation pages together, preserving source and evidence identities.

- `support/tasks.json` key order is the sole maintained implementation-priority order. Keep unit tests first, then core everyday workflows before specialized integrations and performance tasks. Both support and validation pages use that order in both languages. Do not sort by path, label or verification status; explicitly place every new task in the reviewed order.

- A modality collection is not one metric task. Flat official examples get one semantic metric task with a real file link; keep script evidence separate and review priority when adding metrics.
