"""Read a frozen matched 30B snapshot and a fixed, pretokenized validation slice."""
import hashlib
import json
from pathlib import Path
import re

import torch
from torch.torch_version import TorchVersion

from experimentation.training.data.dataset import MemmapPackedDataset
from koopman_lm.config import KoopmanLMConfig, config_hash
from koopman_lm.models.koopman_lm import KoopmanLM


def _stamp(path):
    st = path.stat()
    if not path.is_file() or not st.st_size:
        raise ValueError(f"Expected a complete, non-empty file: {path}")
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns


def load_checkpoint(checkpoint, device):
    """Load only meta.pt and model.pt. No trainer, optimizer, RNG, or tokenizer I/O."""
    path = Path(checkpoint).resolve(strict=True)
    if path.is_dir():
        path = path / "model.pt"
    if path.name != "model.pt":
        raise ValueError("Pass a saved step directory or its model.pt")
    sidecar = path.with_name("meta.pt")
    before = _stamp(path), _stamp(sidecar)
    with torch.serialization.safe_globals([KoopmanLMConfig, TorchVersion]):
        meta = torch.load(sidecar, map_location="cpu", weights_only=True)
    cfg, step = meta["cfg"], meta["step"]
    if not isinstance(cfg, KoopmanLMConfig) or meta["model_type"] != "koopman":
        raise ValueError("Expected a KoopmanLM training checkpoint")
    if config_hash(cfg) != meta["cfg_hash"]:
        raise ValueError("Checkpoint configuration hash mismatch. Check the source version.")
    directory = re.fullmatch(r"step_(\d+)", path.parent.name)
    if directory and int(directory.group(1)) != step:
        raise ValueError("step_N directory and meta.pt disagree")
    tokens = step * 256 * 2048
    if not 29_000_000_000 <= tokens <= 31_000_000_000:
        raise ValueError(f"Expected a matched 29–31B snapshot, found step {step}")
    expected = dict(
        d_model=1440, n_layers=43, max_seq_len=2048, vocab_size=128256,
        ska_n_heads=8, ska_rank=32, ska_power_K=1, ska_mode="parallel",
        ska_gamma_learnable=False, ska_gamma_value=1.05, ska_layerscale=True,
        ska_inverse_cholesky=True, ska_prefix_scan=False, ska_short_conv=False,
        compute_precision="bf16", ska_precision="fp32",
    )
    bad = [k for k, v in expected.items() if getattr(cfg, k) != v]
    if (bad or tuple(cfg.ska_layer_indices) != tuple(range(13, 41, 3))
            or cfg.ska_chol_block_size not in (4, 8, 16)):
        raise ValueError(f"Expected matched 1.5B blocked SKA. Check layer indices, "
                         f"Cholesky block size and these mismatches: {bad}")

    model = KoopmanLM(cfg)
    state = torch.load(path, map_location="cpu", weights_only=True)
    # A compiled submodule may leave a transparent wrapper in its state keys.
    plain = {k.replace("._orig_mod.", "."): v for k, v in state.items()}
    if len(plain) != len(state):
        raise ValueError("Colliding state keys after removing compilation wrappers")
    model.load_state_dict(plain, strict=True)
    del state, plain
    if before != (_stamp(path), _stamp(sidecar)):
        raise RuntimeError("Checkpoint changed while being read. Use a frozen snapshot.")
    info = dict(model_path=str(path), step=step, estimated_tokens=tokens,
                tokens_per_step=256 * 2048, cfg_hash=meta["cfg_hash"],
                code_id=meta.get("code_id"), dirty=meta.get("dirty"),
                bytes=before[0][2], mtime_ns=before[0][3],
                gamma=cfg.ska_gamma_value, ridge=cfg.ska_ridge, chunk_size=cfg.ska_chunk_size,
                beta_policy=cfg.ska_beta_policy, chol_block_size=cfg.ska_chol_block_size,
                readout_block_size=cfg.ska_readout_block_size)
    return model.eval().requires_grad_(False).to(device), cfg, info


def load_heldout(heldout_dir, cfg, n_sequences, train_dir=None):
    """Pin the first N complete validation examples in CPU memory for every replay."""
    root = Path(heldout_dir).resolve(strict=True)
    meta = json.loads((root / "meta.json").read_text())
    if meta.get("mix") == "synthetic":
        raise ValueError("Expected a real validation shard")
    if meta.get("vocab_size", cfg.vocab_size) != cfg.vocab_size:
        raise ValueError("Validation vocabulary differs from the checkpoint")
    if meta.get("weight_dtype", "uint8") != "uint8":
        raise ValueError("Expected uint8 packed loss weights")
    overlap = None
    if train_dir is not None:
        train = Path(train_dir).resolve(strict=True)
        if (train / "train.bin").samefile(root / "train.bin"):
            raise ValueError("Held-out shard aliases training data")
        rel = json.loads((train / "meta.json").read_text())
        if rel.get("tokenizer") and meta.get("tokenizer") != rel["tokenizer"]:
            raise ValueError("Training and validation tokenizer mismatch")
        if rel.get("fineweb_files") and meta.get("fineweb_files"):
            overlap = len(set(rel["fineweb_files"]) & set(meta["fineweb_files"]))

    ds = MemmapPackedDataset(root, cfg.max_seq_len, seed=0)
    if len(ds.data) != meta["n_tokens"] or ds.data.dtype.name not in ("uint16", "uint32"):
        raise ValueError("Check validation shard length and token dtype against meta.json")
    if not 1 <= n_sequences <= len(ds) or n_sequences * cfg.max_seq_len >= len(ds.data):
        raise ValueError(f"Need {n_sequences} complete examples of length {cfg.max_seq_len}")
    batch = torch.utils.data.default_collate([ds[i] for i in range(n_sequences)])
    ids, labels, weights = (batch[k] for k in ("input_ids", "labels", "loss_weights"))
    if (ids < 0).any() or (ids >= cfg.vocab_size).any() or (
            (labels != -100) & ((labels < 0) | (labels >= cfg.vocab_size))).any():
        raise ValueError("Validation token outside checkpoint vocabulary")
    if ((weights * (labels != -100)).sum(dim=1) <= 0).any():
        raise ValueError("A validation sequence has no positive-weight targets")
    digest = hashlib.sha256()
    for tensor in (ids, labels, weights):
        digest.update(tensor.numpy().tobytes())
    return batch, dict(path=str(root), tokenizer=meta.get("tokenizer"),
                       first_index=0, sequences=n_sequences, length=cfg.max_seq_len,
                       weighted=ds.weights is not None, batch_sha256=digest.hexdigest(),
                       training_dir=str(train) if train_dir is not None else None,
                       shared_fineweb_files=overlap)
