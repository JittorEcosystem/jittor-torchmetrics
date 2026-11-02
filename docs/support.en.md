# Feature and hardware support

[中文](support.md) · [English](support.en.md)

Version admission is a guard, not a full-library guarantee. The following host contracts are maintained; numerical/device acceptance is unverified for this standalone distribution.

| Scenario | Admitted versions | Host contracts | CPU numerics | CUDA | ROCm | Ascend |
|---|---|---|---|---|---|---|
| Bounded bincount and concatenation | 1.7.4 | Tested | Unverified | Unverified | Unverified | Unverified |
| Safe-divide helper and bound aliases | 1.7.4 | Tested | Unverified | Unverified | Unverified | Unverified |

Host contracts cover helper installation/rollback; actual metric results must be validated separately.

For each new claim, complete `support/case.template.json` with exact upstream commit, test nodes, model/precision, device hardware and raw result references. Never copy support across chips.
