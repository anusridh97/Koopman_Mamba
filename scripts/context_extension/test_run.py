"""Exercise the driver's decisions, worker dispatch, pause and resume on CPU."""

import json
from pathlib import Path

import pytest

import run


def config(tmp_path, backend="cuda"):
    return dict(
        out=str(tmp_path / "study"),
        data=str(tmp_path / "corpus"),
        val=str(tmp_path / "val"),
        tokenizer=str(tmp_path / "tok"),
        bases={k: str(tmp_path / k) for k in run.KINDS},
        backend=backend,
        **({"cuda_eval_mode": "jobs"} if backend == "cuda" else {}),
        mamba_repo=str(tmp_path / "upstream"),
        dev_pairs=3,
        test_pairs=3,
        until=128,
        max_length=16384,
        parallel_evals=1 if backend == "tpu" else 3,
    )


class Simulator:
    def __init__(self):
        self.training = []
        self.tests = []
        self.bad_reference = False
        self.halt = None
        self.regression = False
        self.tpu = False
        self.calls = 0
        self.no_gain = False

    def __call__(self, cmd, log, env, lease):
        self.calls += 1
        args = list(map(str, cmd))

        def get(x, missing=None):
            return args[args.index("--" + x) + 1] if "--" + x in args else missing

        k = get("kind")
        if self.tpu:
            assert args[1].endswith("tpu/runner.py") or args[0].endswith("avg7")
            task = args[2] if args[1].endswith("runner.py") else "avg7"
        else:
            task = (
                "train"
                if "torch.distributed.run" in args
                else "avg7"
                if args[0].endswith("avg7")
                else Path(args[1]).stem
            )
            if k != "ska":
                assert env["PYTHONPATH"].split(":")[0].endswith("/upstream")
            if task != "train":
                assert "," not in env["CUDA_VISIBLE_DEVICES"]
        if task == "train":
            assert get("devices") == "8" if self.tpu else "--nproc-per-node" in args
            if self.halt and len(self.training) == self.halt:
                self.halt = None
                raise RuntimeError("preempt")
            step = int(get("until"))
            expected = {16: None, 64: 16, 128: 64}[step]
            if expected:
                assert Path(get("previous")).name == f"step-{expected:04}.pt"
                assert Path(get("previous")).exists()
            else:
                assert not get("previous")
            self.training.append((k, get("arm"), step))
            dest = Path(get("out")) / f"step-{step:04}.pt"
            dest.parent.mkdir()
            if self.tpu:
                dest.mkdir()
                (dest / "manifest.json").write_text('{"tensors": {}}')
            else:
                dest.write_text("weights")
            log.touch()
        elif task == "validate":
            reg = self.regression and get("weights") and "reset-128" in get("weights")
            ppl = run.REFERENCE[k] * (1.12 if self.bad_reference or reg else 1.0)
            log.write_text(f"result\n{json.dumps(dict(ppl=ppl))}\n")
        elif task == "avg7":
            log.write_text('{"avg7":57.1}\n')
        elif task == "evaluate":
            lens = list(map(int, args[args.index("--lengths") + 1 : args.index("--out")]))
            pairs = int(get("pairs"))
            arm = next((a for a in run.ARMS if "/" + a + "-" in get("weights", "")), "base")
            step = 0 if arm == "base" else int(Path(get("weights")).stem.split("-")[1])
            if get("split") == "test":
                assert (
                    next(p for p in log.parents if p.name == "study") / "endpoint.json"
                ).is_file()
                self.tests.append((k, arm, step))
            meta = dict(
                kind=k,
                signature="abc",
                split=get("split"),
                seed=71,
                records=int(get("records", 8)),
                cue="--cue" in args,
                tokenizer_hash="tok",
                script="s",
                adapter="a",
                arm=arm,
                step=step,
                reset=get("reset", "none"),
            )
            gain = 0 if self.no_gain else dict(base=0, reset=0, direct=0.01, ladder=0.03)[arm]
            with Path(get("out")).open("w") as f:
                print(json.dumps(dict(pairs=pairs, lengths=lens, meta=meta)), file=f)
                for j in range(pairs * 2):
                    for n in lens:
                        row = dict(
                            doc=j,
                            pair=j // 2,
                            length=n,
                            nll=2.0,
                            depth=0.25,
                            lag=n // 2,
                            short_gain=0.1,
                            half_gain=gain,
                            swap_gain=0.2,
                            acc8=0.8,
                            both=0.7,
                            top1=0.2,
                            margin=0.75,
                        )
                        print(json.dumps(row), file=f)
                print(json.dumps(dict(complete=True)), file=f)
            log.touch()
        else:
            assert task == "preflight"
            if get("parity"):
                Path(get("parity")).write_bytes(b"test-parity")
            log.touch()


@pytest.fixture
def sim(monkeypatch, tmp_path):
    # Freeze the synthetic worker checkout independently of concurrent edits.
    fake = tmp_path / "checkout" / "scripts" / "context_extension"
    fake.mkdir(parents=True)
    (fake / "train.py").write_text("# synthetic trainer")
    monkeypatch.setattr(run, "REPO", tmp_path / "checkout")
    monkeypatch.setattr(run, "HERE", fake)
    engine = Simulator()
    monkeypatch.setattr(run, "run_process", engine)
    monkeypatch.setattr(run, "prepare", lambda c, out: "abc")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,3,4,5,6,7,8,9")
    return engine


def test_config_and_dry_run(tmp_path):
    cfg = config(tmp_path)
    out = Path(cfg["out"])
    p = tmp_path / "test.json"
    p.write_text(json.dumps(cfg))
    run.main(["--config", str(p)])
    assert not out.exists()
    assert run.plan(run.settings(dict(cfg, until=64)))["maximum_train_tokens"] == 301989888
    for changes in [
        dict(devices=3),
        dict(until=70),
        dict(dev_pairs=1),
        dict(max_length=2048),
        dict(data=str(out / "bad")),
        dict(out=cfg["bases"]["ska"]),
        dict(unknown="field"),
    ]:
        with pytest.raises(ValueError):
            run.settings(dict(cfg, **changes))


def test_lock_and_nonempty(tmp_path):
    out = tmp_path / "lock"
    with run.exclusive(out):
        with pytest.raises(BlockingIOError):
            with run.exclusive(out):
                pass
    (out / "checkpoint").touch()
    with pytest.raises(ValueError):
        with run.exclusive(out):
            pass


@pytest.mark.parametrize("backend", ["cuda", "tpu"])
def test_resume_and_holdout(sim, tmp_path, backend):
    cfg = config(tmp_path, backend)
    sim.halt = 4
    sim.tpu = backend == "tpu"
    with pytest.raises(RuntimeError, match="preempt"):
        run.execute(cfg)
    assert not sim.tests
    summary = run.execute(cfg)
    assert len(sim.training) == len(set(sim.training)) == 24
    assert summary["stage"] == 128 and summary["schedule"] == "ladder"
    assert all(a != "direct" for k, a, n in sim.training if n == 128)
    assert summary["provisional"]
    assert len(sim.tests) == 9
    assert (Path(cfg["out"]) / "controls.json").is_file()
    before = sim.calls
    run.execute(cfg)
    assert sim.calls == before
    checkpoint = next(Path(cfg["out"]).rglob("step-0016.pt"))
    payload = checkpoint / "manifest.json" if checkpoint.is_dir() else checkpoint
    payload.write_text('{"tensors":{},"tampered":true}')
    with pytest.raises(ValueError, match="changed artifact"):
        run.execute(cfg)
    with pytest.raises(ValueError, match="fresh"):
        run.execute(dict(cfg, lr=3e-5))


def test_unmatched_historical_reference_blocks_training(sim, tmp_path):
    sim.bad_reference = True
    with pytest.raises(ValueError, match="archive"):
        run.execute(config(tmp_path))
    assert not sim.training and not sim.tests


def test_no_gain_caps_pilot(sim, tmp_path):
    sim.no_gain = True
    cfg = config(tmp_path)
    cfg["avg7"] = str(tmp_path / "avg7")
    result = run.execute(cfg)
    assert result["stage"] == 64 and result["schedule"] == "direct"
    assert not result["provisional"]
    assert len(sim.training) == 18 and "development" in result["stop_reason"]


def test_failed_later_gate_uses_last_safe_endpoint(sim, tmp_path):
    sim.regression = True
    out = run.execute(config(tmp_path))
    assert out["stage"] == 64 and "regression" in out["stop_reason"]
    assert {s for k, a, s in sim.tests} == {0, 64}


def test_prepare_checks_source_identities(tmp_path, monkeypatch):
    c = run.settings(config(tmp_path))
    out = Path(c["out"])
    out.mkdir()
    for k in ("tokenizer", "val", "data"):
        Path(c[k]).mkdir()
    t = Path(c["tokenizer"]) / "tokenizer.json"
    t.write_text("{}")
    val = Path(c["val"]) / "train.bin"
    val.write_bytes(b"mock")
    with pytest.raises(ValueError, match="validation shard"):
        run.prepare(c, out)
    monkeypatch.setattr(run, "VAL", run.digest(val))
    base = Path(c["data"]) / "manifest.json"
    from plan import TOKENIZER

    base.write_text(json.dumps(dict(version=1, tokenizer=TOKENIZER, tokenizer_sha256="mismatch")))
    with pytest.raises(ValueError, match="tokenizer"):
        run.prepare(c, out)
    base.write_text(
        json.dumps(dict(version=1, tokenizer=TOKENIZER, steps=64, span=32768, pairs=256))
    )
    with pytest.raises(ValueError, match="smaller"):
        run.prepare(c, out)


def test_tpu_checkpoint_verification(tmp_path):
    array = tmp_path / "m.npy"
    array.write_bytes(b"test")
    m = tmp_path / "manifest.json"
    m.write_text(
        json.dumps(
            dict(tensors=dict(model=dict(data=dict(file="m.npy", sha256=run.digest(array)))))
        )
    )
    assert run.artifact_digest(tmp_path) == run.digest(m)
    array.write_bytes(b"bad")
    with pytest.raises(ValueError, match="TPU tensor"):
        run.artifact_digest(tmp_path)


@pytest.mark.parametrize("backend", ["cuda", "tpu"])
def test_check_only(tmp_path, backend, sim, monkeypatch):
    cfg = config(tmp_path, backend)
    sim.tpu = backend == "tpu"
    cfg["avg7"] = str(tmp_path / "avg7")
    path = tmp_path / "config.json"
    path.write_text(json.dumps(cfg))
    check = tmp_path / "study.check-only"
    monkeypatch.delenv("JAX_COMPILATION_CACHE_DIR", raising=False)
    args = ["--config", str(path), "--check-only"]
    run.main(args)
    assert not check.exists() and not sim.calls
    run.main(args + ["--execute"])
    assert not sim.training and not sim.tests and sim.calls == 9
    assert not (tmp_path / "study").exists()
    summary = json.loads((check / "summary.json").read_text())
    assert summary["check_only"] and summary["training_tokens"] == 0
    for kind in run.KINDS:
        assert set(summary["models"][kind]["probes"]["by_length"]) == {"2048", "8192"}
        task = json.loads((check / kind / "validate" / "done.json").read_text())
        assert task["command"][-2:] == ["--windows", "8"]
    if sim.tpu:
        assert (check / ".jax-cache").stat().st_mode & 0o077 == 0
    run.main(args + ["--execute"])
    assert sim.calls == 9


def test_check_pack_only_reads_dev(tmp_path):
    tok = tmp_path / "tokenizer.json"
    tok.write_text("{}")
    with (tmp_path / "dev.jsonl").open("w") as f:
        for j in range(4):
            print(
                json.dumps(dict(doc_id=str(j), tokens=[j + 1024] * 8193, tokenizer=run.TOKENIZER)),
                file=f,
            )
    dest = tmp_path / "pack"
    run.check_pack(tmp_path, dest, tmp_path)
    bank = run.Corpus(dest)
    assert set(bank.meta["files"]) == {"dev"}
    assert bank.rows("dev").shape == (4, 8193)


def test_check_prepare_real_files_no_train_or_test(tmp_path, monkeypatch):
    cfg = config(tmp_path)
    cfg["source"] = str(tmp_path / "documents")
    cfg["avg7"] = str(tmp_path / "must-not-open")

    def local(parent, filename, payload=b"small"):
        file = Path(parent) / filename
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(payload)
        return run.digest(file)

    local(cfg["tokenizer"], "tokenizer.json")
    monkeypatch.setattr(run, "VAL", local(cfg["val"], "train.bin"))
    local(cfg["mamba_repo"], "mamba_ssm/models/mixer_seq_simple.py")
    for k, base in cfg["bases"].items():
        local(base, "meta.pt" if k == "ska" else "config.json")
        checksum = local(base, "model.pt" if k == "ska" else "pytorch_model.bin", k.encode())
        monkeypatch.setitem(run.WEIGHTS, k, checksum)
    Path(cfg["source"]).mkdir()
    with (Path(cfg["source"]) / "dev.jsonl").open("w") as f:
        for n in range(4):
            print(
                json.dumps(dict(doc_id=str(n), tokenizer=run.TOKENIZER, tokens=[1024 + n] * 8200)),
                file=f,
            )
    c = run.check_settings(cfg)
    out = Path(c["out"])
    out.mkdir()
    signature = run.prepare(c, out)
    assert signature == run.Corpus(out / "check-pack").signature
    assert not Path(cfg["data"]).exists()
    # Later creation of a full study pack cannot silently alter this check.
    Path(cfg["data"]).mkdir()
    assert run.check_settings(cfg) == c
