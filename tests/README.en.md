# Test provenance

Host contracts are maintained integration tests extracted from Jittor commit
`0a23c2410cf3571e15200466b4caf4019f90d8cf`. They are not upstream's official test suite.
Source: https://github.com/Jittor/jittor/tree/0a23c2410cf3571e15200466b4caf4019f90d8cf/adapters

The numerical regression comes from `compat/tests/torch/test_torchmetrics_compat.py` at the same source commit. Its candidate-framework assertions prevent native PyTorch from substituting for Jittor.
