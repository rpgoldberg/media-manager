"""MASK-BATCH-1: where the ONNX sessions run (``MATTING_DEVICE``).

``cuda`` (the default) keeps MASK-1's rule: a session that loaded without the
CUDA execution provider is refused, never silently slow. ``cpu`` is an
explicit CPU run with ONNX Runtime's CPU arena and memory pattern off (the
IMG-SERVER-1 bench: 7.1-7.6 GB peak instead of 13-16 GB). ``auto`` asks for
CUDA and, when the session comes up without it, rebuilds it as that lean CPU
session and says so -- the clean fallback.

No real onnxruntime here: a fake module is put in ``sys.modules`` for the
lazy import inside ``_get_session``.
"""

from __future__ import annotations

import logging
import sys
import types
from collections.abc import Generator
from typing import Any

import pytest
from app.cli import masks as masks_cli
from app.config import Settings
from app.workers import matting
from app.workers.basekept import BaseKeptMattingBackend
from app.workers.matting import (
    CUDA_PROVIDER_OPTIONS,
    BiRefNetMattingBackend,
    IsNetMattingBackend,
    get_matting_backend,
)


class _Options:
    def __init__(self) -> None:
        self.enable_cpu_mem_arena = True
        self.enable_mem_pattern = True
        self.intra_op_num_threads = 0
        self.inter_op_num_threads = 0
        self.config: dict[str, str] = {}

    def add_session_config_entry(self, key: str, value: str) -> None:
        self.config[key] = value


class _FakeOrt(types.ModuleType):
    """``cuda_loads``: whether a session asked for CUDA comes up with it.
    ``allocators`` records every allocator registered on the environment."""

    def __init__(self, *, cuda_loads: bool) -> None:
        super().__init__("onnxruntime")
        self.cuda_loads = cuda_loads
        self.sessions: list[_Session] = []
        self.allocators: list[tuple[str, tuple[Any, ...], dict[str, str], dict[str, int]]] = []
        self.SessionOptions = _Options
        self.OrtAllocatorType = types.SimpleNamespace(ORT_ARENA_ALLOCATOR="arena")
        self.OrtMemType = types.SimpleNamespace(DEFAULT="default")
        self.OrtMemoryInfo = lambda *args: args
        self.OrtArenaCfg = lambda cfg: dict(cfg)
        ort = self

        def create_and_register_allocator_v2(
            provider: str, mem_info: Any, provider_options: dict[str, str], arena_cfg: Any
        ) -> None:
            ort.allocators.append((provider, mem_info, provider_options, arena_cfg))

        self.create_and_register_allocator_v2 = create_and_register_allocator_v2

        class _Session:
            def __init__(self, path: str, sess_options: Any = None, providers: Any = None) -> None:
                self.path = path
                self.sess_options = sess_options
                self.requested = list(providers or [])
                ort.sessions.append(self)

            def get_providers(self) -> list[str]:
                names = [p[0] if isinstance(p, tuple) else p for p in self.requested]
                if not ort.cuda_loads:
                    names = [n for n in names if n != "CUDAExecutionProvider"]
                return names

        self.InferenceSession = _Session


@pytest.fixture()
def fake_ort(monkeypatch: pytest.MonkeyPatch) -> Generator[_FakeOrt, None, None]:
    ort = _FakeOrt(cuda_loads=True)
    monkeypatch.setitem(sys.modules, "onnxruntime", ort)
    monkeypatch.setattr(matting, "_shared_arena_mib", None)  # a fresh process: none registered
    yield ort


def _names(session: Any) -> list[str]:
    return [p[0] if isinstance(p, tuple) else p for p in session.requested]


def test_cuda_is_the_default_and_asks_for_cuda_first_with_the_pinned_options(
    fake_ort: _FakeOrt,
) -> None:
    backend = BiRefNetMattingBackend(model_path="/m.onnx")
    backend._get_session()
    (session,) = fake_ort.sessions
    assert _names(session) == ["CUDAExecutionProvider", "CPUExecutionProvider"]
    assert session.requested[0] == ("CUDAExecutionProvider", backend.cuda_provider_options())
    # GPU1-FIX: BiRefNet keeps its 8 GiB floor at the default 12288 MiB budget
    assert backend.cuda_provider_options() == {**CUDA_PROVIDER_OPTIONS, "gpu_mem_limit": 8 << 30}
    assert CUDA_PROVIDER_OPTIONS == {"device_id": 0}
    assert backend.active_provider == "CUDAExecutionProvider"


def test_the_arenas_grow_by_onnxruntimes_default_doubling() -> None:
    """GPU-CAP: with ``kSameAsRequested`` BiRefNet fails inside its 8 GiB cap on
    the first image (BFCArena "Available memory ... is smaller than requested",
    2 of 2 runs on the RTX 4070 Ti); onnxruntime's default (doubling) runs all
    18 bench images in the same cap with the same masks."""
    for backend in (
        BiRefNetMattingBackend(model_path="/b.onnx"),
        IsNetMattingBackend(model_path="/i.onnx"),
    ):
        assert "arena_extend_strategy" not in backend.cuda_provider_options()


def test_each_model_has_its_own_gpu_arena_cap() -> None:
    """Measured on the RTX 4070 Ti (MASK-BATCH-1 bench): unbounded, BiRefNet's
    arena grows to the whole 12 GB and the base-keep pass spills into shared
    memory at ~5.5 s/img; capped, it runs at ~0.7 s/img. BiRefNet fails with a
    6 or 7 GiB cap (one decoder tensor is 784 MiB); IS-Net runs within 1 GiB."""
    assert BiRefNetMattingBackend.GPU_MEM_LIMIT == 8 << 30
    assert IsNetMattingBackend.GPU_MEM_LIMIT == 2 << 30
    assert (
        IsNetMattingBackend(model_path="/i.onnx").cuda_provider_options()["gpu_mem_limit"]
        == 2 << 30  # half of the default 12288 MiB less BiRefNet's 8 GiB
    )


# GPU1-FIX: one total budget; BiRefNet keeps its measured 8 GiB, the donors split the rest.


def test_the_default_budget_keeps_the_current_caps(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MASK_GPU_MEM_BUDGET_MB", raising=False)
    assert matting.gpu_mem_budget_mb() == 12288
    birefnet = matting.gpu_mem_limit(BiRefNetMattingBackend.GPU_MEM_LIMIT)
    isnet = matting.gpu_mem_limit(IsNetMattingBackend.GPU_MEM_LIMIT)
    assert (birefnet, isnet) == (8 << 30, 2 << 30)  # exactly today's 8/2/2 GiB
    assert birefnet + 2 * isnet == 12288 << 20


def test_a_budget_above_the_minimum_gives_birefnet_its_floor_and_the_rest_to_the_donors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MASK_GPU_MEM_BUDGET_MB", "11264")
    assert matting.gpu_mem_limit(BiRefNetMattingBackend.GPU_MEM_LIMIT) == 8 << 30
    assert matting.gpu_mem_limit(IsNetMattingBackend.GPU_MEM_LIMIT) == 1536 << 20
    options = IsNetMattingBackend(model_path="/i.onnx").cuda_provider_options()
    assert options == {**CUDA_PROVIDER_OPTIONS, "gpu_mem_limit": 1536 << 20}


@pytest.mark.parametrize(
    "raw",
    [
        *("abc", "8.5", "-1", "0", "6144", "10239", "1"),
        # GPU1-FIX S1: above the card's caps, or not plain ASCII digits
        *("12289", "99999999999999999", "+10240", "10_240", "１０２４０", "١٠٢٤٠"),
    ],
)
def test_an_invalid_too_small_or_too_large_budget_is_refused(
    monkeypatch: pytest.MonkeyPatch, raw: str
) -> None:
    monkeypatch.setenv("MASK_GPU_MEM_BUDGET_MB", raw)
    with pytest.raises(ValueError, match="MASK_GPU_MEM_BUDGET_MB.*minimum 10240.*maximum 12288"):
        matting.gpu_mem_budget_mb()


def test_the_maximum_budget_is_accepted_and_padding_is_stripped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MASK_GPU_MEM_BUDGET_MB", " 12288\n")
    assert matting.gpu_mem_budget_mb() == matting.MAX_GPU_MEM_BUDGET_MB == 12288


def test_the_minimum_budget_loads_both_models_and_blank_is_the_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """BiRefNet needs 8 GiB (6 and 7 GiB failed, MASK-BATCH-1) and an IS-Net 1 GiB:
    at the minimum BiRefNet still has its 8 GiB and each donor its 1 GiB."""
    monkeypatch.setenv("MASK_GPU_MEM_BUDGET_MB", "10240")
    assert matting.gpu_mem_budget_mb() == 10240
    assert matting.gpu_mem_limit(BiRefNetMattingBackend.GPU_MEM_LIMIT) == 8 << 30
    assert matting.gpu_mem_limit(IsNetMattingBackend.GPU_MEM_LIMIT) == 1 << 30
    monkeypatch.setenv("MASK_GPU_MEM_BUDGET_MB", "  ")
    assert matting.gpu_mem_budget_mb() == 12288


@pytest.mark.parametrize("budget", range(10240, 12289, 512))
def test_no_accepted_budget_starves_birefnet(monkeypatch: pytest.MonkeyPatch, budget: int) -> None:
    monkeypatch.setenv("MASK_GPU_MEM_BUDGET_MB", str(budget))
    birefnet = matting.gpu_mem_limit(BiRefNetMattingBackend.GPU_MEM_LIMIT)
    isnet = matting.gpu_mem_limit(IsNetMattingBackend.GPU_MEM_LIMIT)
    assert birefnet >= 8 << 30 and isnet >= 1 << 30
    assert birefnet + 2 * isnet <= budget << 20


@pytest.mark.parametrize("budget", [10240, 11264, 12288])
def test_the_sessions_the_mask_batch_loads_stay_within_the_budget(
    fake_ort: _FakeOrt, monkeypatch: pytest.MonkeyPatch, budget: int
) -> None:
    """GPU1: the 11-02 terminal crash was the card's memory (the batch held ~11.3 of
    12.3 GB). Every CUDA arena the mask batch's backend asks for, summed over the
    sessions it really loads (BiRefNet plus both IS-Net donors), stays within
    ``MASK_GPU_MEM_BUDGET_MB``, and BiRefNet keeps its 8 GiB."""
    monkeypatch.setenv("MASK_GPU_MEM_BUDGET_MB", str(budget))
    backend = masks_cli.make_backend(
        "birefnet-basekept", "/b.onnx", "/g.onnx", "/a.onnx", device="cuda", cpu_threads=0
    )
    assert backend is not None
    backend.load()
    limits = [
        dict(options)["gpu_mem_limit"]
        for session in fake_ort.sessions
        for name, options in [p for p in session.requested if isinstance(p, tuple)]
        if name == "CUDAExecutionProvider"
    ]
    assert len(limits) == 3
    assert limits[0] == 8 << 30
    assert sum(limits) <= budget << 20
    assert fake_ort.allocators == []  # separate arenas: nothing on the environment


# GPU-CAP: MASK_GPU_ARENA=shared puts every session on ONE CUDA arena capped at the
# budget. The models run one after another, so their activations reuse the same
# memory: 7,430-7,451 MiB of card growth for BiRefNet plus both donors (9,461 MiB
# with separate arenas), the same 18 bench masks byte for byte. 6,656-6,912 MiB
# arenas fail; 7,168 runs.


def _basekept() -> Any:
    backend = masks_cli.make_backend(
        "birefnet-basekept", "/b.onnx", "/g.onnx", "/a.onnx", device="cuda", cpu_threads=0
    )
    assert backend is not None
    return backend


@pytest.mark.parametrize("budget", [7168, 8192, 12288])
def test_a_shared_arena_holds_every_session_within_the_budget(
    fake_ort: _FakeOrt, monkeypatch: pytest.MonkeyPatch, budget: int
) -> None:
    monkeypatch.setenv("MASK_GPU_ARENA", "shared")
    monkeypatch.setenv("MASK_GPU_MEM_BUDGET_MB", str(budget))
    _basekept().load()
    (allocator,) = fake_ort.allocators
    provider, mem_info, provider_options, arena = allocator
    assert provider == "CUDAExecutionProvider"
    assert mem_info == ("Cuda", "arena", 0, "default")
    assert provider_options == {"device_id": "0"}
    assert arena == {"max_mem": budget << 20, "arena_extend_strategy": 0}  # 0: doubling
    assert [s.path for s in fake_ort.sessions] == ["/b.onnx", "/g.onnx", "/a.onnx"]
    for session in fake_ort.sessions:
        assert session.sess_options.config == {"session.use_env_allocators": "1"}
        assert session.requested[0] == ("CUDAExecutionProvider", CUDA_PROVIDER_OPTIONS)
    assert matting.gpu_mem_limit(BiRefNetMattingBackend.GPU_MEM_LIMIT) == budget << 20
    assert matting.gpu_mem_limit(IsNetMattingBackend.GPU_MEM_LIMIT) == budget << 20


def test_the_shared_arena_is_registered_once_per_process(
    fake_ort: _FakeOrt, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A gate's release and reload, or a second backend, reuses the arena (onnxruntime
    has no way to drop one: it is held until the process exits)."""
    monkeypatch.setenv("MASK_GPU_ARENA", "shared")
    backend = _basekept()
    backend.load()
    backend.release()
    backend.load()
    _basekept().load()
    assert len(fake_ort.allocators) == 1
    assert len(fake_ort.sessions) == 9
    assert all(s.sess_options.config for s in fake_ort.sessions)


def test_a_shared_arena_whose_budget_changed_is_refused(
    fake_ort: _FakeOrt, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MASK_GPU_ARENA", "shared")
    monkeypatch.setenv("MASK_GPU_MEM_BUDGET_MB", "8192")
    _basekept().load()
    monkeypatch.setenv("MASK_GPU_MEM_BUDGET_MB", "9216")
    with pytest.raises(RuntimeError, match="shared GPU arena.*8192 MiB.*9216"):
        BiRefNetMattingBackend(model_path="/b.onnx")._get_session()
    assert len(fake_ort.allocators) == 1


def test_a_shared_arena_that_cannot_be_registered_fails_the_load(
    fake_ort: _FakeOrt, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MASK_GPU_ARENA", "shared")

    def broken(*args: Any) -> None:
        raise RuntimeError("no CUDA device")

    monkeypatch.setattr(fake_ort, "create_and_register_allocator_v2", broken)
    with pytest.raises(RuntimeError, match="failed to load ONNX weights.*no CUDA device"):
        BiRefNetMattingBackend(model_path="/b.onnx", device="cuda")._get_session()
    assert matting._shared_arena_mib is None
    backend = BiRefNetMattingBackend(model_path="/b.onnx", device="auto")
    backend._get_session()  # auto: the lean CPU session, as for any CUDA failure
    assert backend.active_provider == "CPUExecutionProvider"


def test_a_cpu_session_never_registers_a_gpu_arena(
    fake_ort: _FakeOrt, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MASK_GPU_ARENA", "shared")
    BiRefNetMattingBackend(model_path="/b.onnx", device="cpu")._get_session()
    assert fake_ort.allocators == []
    assert fake_ort.sessions[0].sess_options.config == {}


@pytest.mark.parametrize("raw", [None, "", " separate\n"])
def test_separate_arenas_are_the_default(monkeypatch: pytest.MonkeyPatch, raw: str | None) -> None:
    if raw is None:
        monkeypatch.delenv("MASK_GPU_ARENA", raising=False)
    else:
        monkeypatch.setenv("MASK_GPU_ARENA", raw)
    assert matting.gpu_arena() == "separate"


@pytest.mark.parametrize("raw", ["Shared", "one", "shared,separate", "0"])
def test_an_unknown_arena_mode_is_refused(monkeypatch: pytest.MonkeyPatch, raw: str) -> None:
    monkeypatch.setenv("MASK_GPU_ARENA", raw)
    with pytest.raises(ValueError, match="MASK_GPU_ARENA.*separate.*shared"):
        matting.gpu_arena()
    with pytest.raises(ValueError, match="MASK_GPU_ARENA"):
        matting.gpu_mem_budget_mb()


@pytest.mark.parametrize(("raw", "ok"), [("7167", False), ("7168", True), ("12288", True)])
def test_a_shared_arena_accepts_budgets_from_7168(
    monkeypatch: pytest.MonkeyPatch, raw: str, ok: bool
) -> None:
    monkeypatch.setenv("MASK_GPU_ARENA", "shared")
    monkeypatch.setenv("MASK_GPU_MEM_BUDGET_MB", raw)
    if ok:
        assert matting.gpu_mem_budget_mb() == int(raw)
    else:
        with pytest.raises(ValueError, match="minimum 7168, maximum 12288"):
            matting.gpu_mem_budget_mb()


def test_separate_arenas_keep_their_10240_minimum(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MASK_GPU_MEM_BUDGET_MB", "8192")
    with pytest.raises(ValueError, match="minimum 10240, maximum 12288"):
        matting.gpu_mem_budget_mb()


def test_cuda_refuses_a_session_without_cuda(fake_ort: _FakeOrt) -> None:
    fake_ort.cuda_loads = False
    backend = BiRefNetMattingBackend(model_path="/m.onnx", device="cuda")
    with pytest.raises(RuntimeError, match="without CUDAExecutionProvider"):
        backend._get_session()
    assert backend.active_provider is None


def test_cpu_is_one_lean_cpu_only_session(fake_ort: _FakeOrt) -> None:
    backend = BiRefNetMattingBackend(model_path="/m.onnx", device="cpu", cpu_threads=3)
    backend._get_session()
    (session,) = fake_ort.sessions
    assert _names(session) == ["CPUExecutionProvider"]
    assert session.sess_options.enable_cpu_mem_arena is False
    assert session.sess_options.enable_mem_pattern is False
    assert session.sess_options.intra_op_num_threads == 3
    assert backend.active_provider == "CPUExecutionProvider"


def test_cpu_without_a_thread_count_leaves_onnxruntimes_default(fake_ort: _FakeOrt) -> None:
    BiRefNetMattingBackend(model_path="/m.onnx", device="cpu")._get_session()
    assert fake_ort.sessions[0].sess_options.intra_op_num_threads == 0


def test_auto_with_cuda_keeps_the_cuda_session(fake_ort: _FakeOrt) -> None:
    backend = BiRefNetMattingBackend(model_path="/m.onnx", device="auto")
    first = backend._get_session()
    assert backend._get_session() is first
    assert len(fake_ort.sessions) == 1
    assert backend.active_provider == "CUDAExecutionProvider"


def test_auto_without_cuda_falls_back_to_the_lean_cpu_session_and_says_so(
    fake_ort: _FakeOrt, caplog: pytest.LogCaptureFixture
) -> None:
    fake_ort.cuda_loads = False
    backend = BiRefNetMattingBackend(model_path="/m.onnx", device="auto", cpu_threads=2)
    with caplog.at_level(logging.WARNING, logger="app.workers.matting"):
        session = backend._get_session()
    assert len(fake_ort.sessions) == 2
    assert session is fake_ort.sessions[1]
    assert _names(session) == ["CPUExecutionProvider"]
    assert session.sess_options.enable_cpu_mem_arena is False
    assert session.sess_options.intra_op_num_threads == 2
    assert backend.active_provider == "CPUExecutionProvider"
    assert any(r.getMessage() == "matting_cpu_fallback" for r in caplog.records)


def test_auto_falls_back_when_the_cuda_session_cannot_even_be_built(
    fake_ort: _FakeOrt, monkeypatch: pytest.MonkeyPatch
) -> None:
    built = fake_ort.InferenceSession

    def flaky(path: str, sess_options: Any = None, providers: Any = None) -> Any:
        if providers and isinstance(providers[0], tuple):
            raise RuntimeError("libcudnn.so.9: cannot open shared object file")
        return built(path, sess_options=sess_options, providers=providers)

    monkeypatch.setattr(fake_ort, "InferenceSession", flaky)
    backend = BiRefNetMattingBackend(model_path="/m.onnx", device="auto")
    backend._get_session()
    assert backend.active_provider == "CPUExecutionProvider"
    with pytest.raises(RuntimeError, match="failed to load ONNX weights"):
        BiRefNetMattingBackend(model_path="/m.onnx", device="cuda")._get_session()


def test_load_opens_every_session_up_front(fake_ort: _FakeOrt) -> None:
    primary = BiRefNetMattingBackend(model_path="/b.onnx")
    donors = [IsNetMattingBackend(model_path="/g.onnx"), IsNetMattingBackend(model_path="/a.onnx")]
    BaseKeptMattingBackend(primary=primary, donors=donors).load()
    assert [s.path for s in fake_ort.sessions] == ["/b.onnx", "/g.onnx", "/a.onnx"]
    matting.StubMattingBackend().load()  # nothing to open


def test_an_unknown_device_is_refused_at_construction() -> None:
    with pytest.raises(ValueError, match="device"):
        BiRefNetMattingBackend(model_path="/m.onnx", device="tpu")


def test_an_injected_session_reports_no_provider_until_it_says_one() -> None:
    class _S:
        def get_providers(self) -> list[str]:
            return ["CPUExecutionProvider"]

    assert BiRefNetMattingBackend(session=_S()).active_provider == "CPUExecutionProvider"
    assert BiRefNetMattingBackend(session=object()).active_provider is None


def test_release_drops_the_session_so_the_next_call_loads_again(fake_ort: _FakeOrt) -> None:
    backend = BiRefNetMattingBackend(model_path="/m.onnx")
    backend._get_session()
    backend.release()
    assert backend.active_provider is None
    backend._get_session()
    assert len(fake_ort.sessions) == 2


def test_release_keeps_an_injected_session() -> None:
    class _S:
        def get_providers(self) -> list[str]:
            return ["CUDAExecutionProvider"]

    backend = BiRefNetMattingBackend(session=_S())
    backend.release()
    assert backend.active_provider == "CUDAExecutionProvider"


def test_base_keep_releases_and_reports_every_session(fake_ort: _FakeOrt) -> None:
    primary = BiRefNetMattingBackend(model_path="/b.onnx", device="cpu")
    donor = IsNetMattingBackend(model_path="/i.onnx", device="cpu")
    backend = BaseKeptMattingBackend(primary=primary, donors=[donor])
    assert backend.active_provider is None
    primary._get_session()
    donor._get_session()
    assert backend.active_provider == "CPUExecutionProvider"
    backend.release()
    assert primary.active_provider is None and donor.active_provider is None


def test_the_stub_has_no_provider_and_release_is_harmless() -> None:
    stub = matting.StubMattingBackend()
    stub.release()
    assert stub.active_provider is None


def test_settings_device_reaches_every_configured_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(
        matting_backend="birefnet_basekept",
        matting_device="cpu",
        matting_cpu_threads=4,
        matting_model_path="/b.onnx",
        matting_isnet_general_path="/g.onnx",
        matting_isnet_anime_path="/a.onnx",
    )
    monkeypatch.setattr("app.config.get_settings", lambda: settings)
    backend = get_matting_backend()
    assert isinstance(backend, BaseKeptMattingBackend)
    for b in (backend.primary, *backend.donors):
        assert isinstance(b, BiRefNetMattingBackend)
        assert (b.device, b.cpu_threads) == ("cpu", 4)
    plain = get_matting_backend("birefnet")
    assert isinstance(plain, BiRefNetMattingBackend)
    assert (plain.device, plain.cpu_threads) == ("cpu", 4)


def test_the_default_device_setting_is_cuda() -> None:
    assert Settings().matting_device == "cuda"


def test_the_mask_cli_passes_the_device_to_every_session() -> None:
    backend = masks_cli.make_backend(
        "birefnet-basekept", "/b.onnx", "/g.onnx", "/a.onnx", device="auto", cpu_threads=2
    )
    assert isinstance(backend, BaseKeptMattingBackend)
    for b in (backend.primary, *backend.donors):
        assert isinstance(b, BiRefNetMattingBackend)
        assert (b.device, b.cpu_threads) == ("auto", 2)
    plain = masks_cli.make_backend("birefnet", "/b.onnx", None, None, device="cpu")
    assert isinstance(plain, BiRefNetMattingBackend)
    assert plain.device == "cpu"
