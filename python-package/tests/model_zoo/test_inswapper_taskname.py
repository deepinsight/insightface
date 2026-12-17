import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np

PYTHON_PACKAGE = Path(__file__).resolve().parents[2]


def _has_module(name):
    try:
        return importlib.util.find_spec(name) is not None
    except ModuleNotFoundError:
        return False


def _install_missing_runtime_stubs(monkeypatch):
    """Install minimal module stubs only when optional runtime deps are absent."""
    if not _has_module("insightface"):
        monkeypatch.syspath_prepend(str(PYTHON_PACKAGE))

    if not _has_module("onnxruntime") and "onnxruntime" not in sys.modules:
        ort = ModuleType("onnxruntime")
        ort.set_default_logger_severity = lambda _level: None
        ort.get_available_providers = lambda: ["CPUExecutionProvider"]
        ort.InferenceSession = object
        monkeypatch.setitem(sys.modules, "onnxruntime", ort)

    if not _has_module("onnx") and "onnx" not in sys.modules:
        onnx_mod = ModuleType("onnx")
        onnx_mod.load = lambda _path: SimpleNamespace(
            graph=SimpleNamespace(initializer=[object()])
        )
        numpy_helper = ModuleType("onnx.numpy_helper")
        numpy_helper.to_array = lambda _tensor: np.eye(512, dtype=np.float32)
        onnx_mod.numpy_helper = numpy_helper
        monkeypatch.setitem(sys.modules, "onnx", onnx_mod)
        monkeypatch.setitem(sys.modules, "onnx.numpy_helper", numpy_helper)

    if not _has_module("cv2") and "cv2" not in sys.modules:
        cv2_mod = ModuleType("cv2")
        cv2_mod.IMREAD_COLOR = 1
        monkeypatch.setitem(sys.modules, "cv2", cv2_mod)

    if not _has_module("skimage") and "skimage" not in sys.modules:
        skimage_mod = ModuleType("skimage")
        transform_mod = ModuleType("skimage.transform")
        transform_mod.SimilarityTransform = object
        skimage_mod.transform = transform_mod
        monkeypatch.setitem(sys.modules, "skimage", skimage_mod)
        monkeypatch.setitem(sys.modules, "skimage.transform", transform_mod)

    if not _has_module("google.protobuf") and "google.protobuf" not in sys.modules:
        google_mod = sys.modules.get("google") or ModuleType("google")
        protobuf_mod = ModuleType("google.protobuf")
        message_mod = ModuleType("google.protobuf.message")

        class DecodeError(Exception):
            pass

        message_mod.DecodeError = DecodeError
        protobuf_mod.message = message_mod
        google_mod.protobuf = protobuf_mod
        monkeypatch.setitem(sys.modules, "google", google_mod)
        monkeypatch.setitem(sys.modules, "google.protobuf", protobuf_mod)
        monkeypatch.setitem(sys.modules, "google.protobuf.message", message_mod)


class _FakeSwapperSession:
    def get_inputs(self):
        return [
            SimpleNamespace(name="target", shape=[1, 3, 128, 128]),
            SimpleNamespace(name="source", shape=[1, 512]),
        ]

    def get_outputs(self):
        return [SimpleNamespace(name="output", shape=[1, 3, 128, 128])]


class _FakeAnalysisModel:
    def __init__(self, taskname):
        self.taskname = taskname
        self.input_shape = [1, 3, 112, 112]
        self.input_mean = 0.0
        self.input_std = 1.0


def _build_inswapper(monkeypatch):
    from insightface.model_zoo import inswapper as inswapper_mod

    monkeypatch.setattr(
        inswapper_mod.onnx,
        "load",
        lambda _path: SimpleNamespace(graph=SimpleNamespace(initializer=[object()])),
    )
    monkeypatch.setattr(
        inswapper_mod.numpy_helper,
        "to_array",
        lambda _tensor: np.eye(512, dtype=np.float32),
    )
    return inswapper_mod.INSwapper(
        model_file="inswapper_128.onnx",
        session=_FakeSwapperSession(),
    )


def test_inswapper_sets_taskname(monkeypatch):
    _install_missing_runtime_stubs(monkeypatch)
    swapper = _build_inswapper(monkeypatch)

    assert swapper.taskname == "inswapper"


def test_face_analysis_ignores_inswapper_with_allowed_modules(tmp_path, monkeypatch):
    _install_missing_runtime_stubs(monkeypatch)
    from insightface.app import face_analysis

    model_dir = tmp_path / "buffalo_l"
    model_dir.mkdir()
    det_path = model_dir / "det_10g.onnx"
    lmk_path = model_dir / "2d106det.onnx"
    swap_path = model_dir / "inswapper_128.onnx"
    for path in (det_path, lmk_path, swap_path):
        path.write_bytes(b"onnx")

    detector = _FakeAnalysisModel("detection")
    landmark = _FakeAnalysisModel("landmark_2d_106")
    swapper = _build_inswapper(monkeypatch)

    def get_model(path, **_kwargs):
        name = Path(path).name
        if name == det_path.name:
            return detector
        if name == lmk_path.name:
            return landmark
        return swapper

    monkeypatch.setattr(face_analysis.model_zoo, "get_model", get_model)

    app = face_analysis.FaceAnalysis(
        model_dir,
        allowed_modules=["detection", "landmark_2d_106"],
        providers=["CPUExecutionProvider"],
    )

    assert set(app.models) == {"detection", "landmark_2d_106"}


def test_face_analysis_ignores_inswapper_when_allowed_modules_is_none(
    tmp_path, monkeypatch
):
    _install_missing_runtime_stubs(monkeypatch)
    from insightface.app import face_analysis

    model_dir = tmp_path / "buffalo_l"
    model_dir.mkdir()
    det_path = model_dir / "det_10g.onnx"
    swap_path = model_dir / "inswapper_128.onnx"
    det_path.write_bytes(b"onnx")
    swap_path.write_bytes(b"onnx")

    detector = _FakeAnalysisModel("detection")
    swapper = _build_inswapper(monkeypatch)

    def get_model(path, **_kwargs):
        return detector if Path(path).name == det_path.name else swapper

    monkeypatch.setattr(face_analysis.model_zoo, "get_model", get_model)

    app = face_analysis.FaceAnalysis(
        model_dir,
        providers=["CPUExecutionProvider"],
    )

    assert set(app.models) == {"detection"}


def test_face_analysis_ignores_model_without_taskname(tmp_path, monkeypatch):
    _install_missing_runtime_stubs(monkeypatch)
    from insightface.app import face_analysis

    model_dir = tmp_path / "buffalo_l"
    model_dir.mkdir()
    det_path = model_dir / "det_10g.onnx"
    custom_path = model_dir / "custom.onnx"
    det_path.write_bytes(b"onnx")
    custom_path.write_bytes(b"onnx")

    detector = _FakeAnalysisModel("detection")
    untagged = SimpleNamespace(
        input_shape=[1, 3, 112, 112],
        input_mean=0.0,
        input_std=1.0,
    )

    def get_model(path, **_kwargs):
        return detector if Path(path).name == det_path.name else untagged

    monkeypatch.setattr(face_analysis.model_zoo, "get_model", get_model)

    app = face_analysis.FaceAnalysis(
        model_dir,
        providers=["CPUExecutionProvider"],
    )

    assert set(app.models) == {"detection"}

