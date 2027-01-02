"""Frozen model and validation identities shared by PyTorch and JAX."""

UPSTREAM = "e9594ce1c732d97440f0332fdc43170a2294dbfa"
PARAMS = {"ska": 1_501_551_805, "mimo": 1_497_082_880, "siso": 1_494_723_584}
# SKA: cody/mamba3-matched-100b docs/handoff-checksums.sha256, f02e4a8f/final.
# Mamba: state-spaces/mamba3-{mimo,siso}-1.5b, pytorch_model.bin LFS SHA256.
WEIGHTS = {
    "ska": "1704ce48f5611656241f6b38a8c93fd792afc5b2e40abf03477ac3c67f83eab8",
    "mimo": "139c09e9728d1f10ac7f4354d2ae29aaca41851a954aedd8f6728c05aeb6c744",
    "siso": "3deee40f7496390b344997d26a2fcc84897b0406b36c50978b90248177254075",
}


REFERENCE = {"ska": 9.8835, "mimo": 9.7044, "siso": 10.0578}
VAL = "8fabafbf3b2ef782a09b4dc45f85e28f3554a95e21425dcb0cee95ebcf22c253"
