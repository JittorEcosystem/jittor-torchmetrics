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

`upstream_features` is the official capability inventory; `cases` retains the adapter/tool appendix. `--update` discovers new rows as unverified and preserves existing evidence and limitations. Removed source rows require explicit review/removal; normal CI rejects missing rows and stale tables. For documentation/registry-only entries, add reviewed original test paths before importing evidence. Passing selected nodes never accepts every model, precision or device combination.
