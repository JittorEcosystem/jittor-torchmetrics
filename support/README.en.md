# Support records

[中文](README.md) · [English](README.en.md)

`scope.json` defines scenarios and device claims. `results.json` holds current host and accepted official-run evidence. `case.template.json` starts a new scenario. `upstream-suites.json` selects convenient official files; selection is not acceptance.

After reviewing a real run, import only the relevant scenario and name the concrete hardware:

```bash
python tools/support_matrix.py --record "$STATE/official-smoke.json" \
  --case CASE_ID --device cpu --hardware HARDWARE_MODEL
```

The importer requires Jittor identity, matching upstream/framework source and integration version, nonempty passed call nodes, successful setup/teardown, no skips/xfails or collection errors, and unchanged fallback counters. The support page states only those recorded nodes passed. Review each test's actual placement: the parent probe does not prove every test ran on the requested device. Never relabel CPU tests as GPU support.

Unverified scenarios can be added using the template and `python tools/support_matrix.py --update`. Do not hand-edit generated `docs/support*.md`. History is in Git; raw result files stay outside the repository.

`--hardware` must exactly match the measured `hardware` field in the run. The importer also binds probe placement, framework versions and integration source hashes.

`upstream_features` retains official test-module and example records; the support page aggregates tests into one row alongside executable examples. Local `cases` remain controlled adapter/tool records described in the testing guide, not support-page rows. New official rows start unverified; existing evidence and limits remain intact. Removed sources require explicit review and CI rejects missing or stale rows. Registry/doc discovery remains maintenance metadata only. Selected nodes never accept all models, precisions or devices.

<a id="validation-template"></a>

## Validation template

`tasks.json` supplies reviewed Chinese/English task names only. Scope and results remain the sole evidence source. `python tools/support_matrix.py --update` regenerates both support and validation pages; CI rejects stale pages or task-name/anchor mismatches. Keep the support page concise: one unit-test row plus task rows, each device linked to a stable validation section. Validation records retain selection, results, readable execution summaries and uncovered configurations. Plans, failures and not-applicable reasons must remain visible; partial negative evidence never rejects a whole task. Acceptance criteria and reproduction belong in testing or validation, not extra support sections.
