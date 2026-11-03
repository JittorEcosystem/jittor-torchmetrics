# Support records

[中文](README.md) · [English](README.en.md)

`scope.json` defines scenarios and device claims. `results.json` holds current host and accepted official-run evidence. `case.template.json` starts a new scenario. `upstream-suites.json` selects convenient official files.

After reviewing a real run, import only the relevant scenario and name the concrete hardware:

```bash
python tools/support_matrix.py --record "$STATE/official-smoke.json" \
  --case CASE_ID --device cpu --hardware HARDWARE_MODEL
```

The importer requires Jittor identity, matching upstream/framework source and integration version, nonempty passed call nodes, successful setup/teardown, no skips/xfails or collection errors, and unchanged fallback counters. Each accepted node requires an actual device-placement record.

Unverified scenarios can be added using the template and `python tools/support_matrix.py --update`. Do not hand-edit generated `docs/support*.md`. History is in Git; raw result files stay outside the repository.

Task example evidence is produced outside the checkout by `tools/run_example.py`; it records the script SHA-256, runtime identity, zero-fallback interval, metric assertions and a same-configuration native-PyTorch reference comparison. Import with `--case official:example:<official example path>`, for example `official:example:examples/text/rouge.py`; records without a native reference or outside the declared tolerance are rejected.

`--hardware` must exactly match the measured `hardware` field in the run. The importer also binds probe placement, framework versions and integration source hashes.

`upstream_features` retains official test-module and example records; the support page aggregates tests into one row alongside executable examples. Local `cases` remain controlled adapter/tool records described in the testing guide, not support-page rows. New official rows start unverified; existing evidence and limits remain intact. Removed sources require explicit review and CI rejects missing or stale rows. Registry/doc discovery remains maintenance metadata only.

<a id="validation-template"></a>

## Validation template

`tasks.json` supplies reviewed Chinese/English task names only. Scope and results remain the sole evidence source. `python tools/support_matrix.py --update` regenerates both support and validation pages; CI rejects stale pages or task-name/anchor mismatches. Keep the support page concise: one unit-test row plus task rows, each device linked to a stable validation section. Validation records retain selection, results, readable execution summaries and uncovered configurations. Plans, failures and not-applicable reasons must remain visible; partial negative evidence never rejects a whole task. Acceptance criteria and reproduction belong in testing or validation, not extra support sections.

Group tasks by concrete workflow and keep same-task variants together; flat upstream examples use a real representative file. The order in `tasks.json` runs from common core tasks through extensions and scaling to specialized scenarios.
