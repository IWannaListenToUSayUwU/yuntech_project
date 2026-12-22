"""modal_integrated.py with a fake `modal` module: what a first-time user meets. Nothing is uploaded or started."""
import contextlib
import importlib.util
import io
import json
import shutil
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import synthetic_race as sr


def entry(files):
    """Load modal_integrated with a pretend volume: {"/models": {name: size}}."""
    modal = MagicMock(); keep = lambda *a, **k: (lambda f: setattr(f, "remote", MagicMock()) or f)
    modal.App.return_value.function = keep; modal.App.return_value.local_entrypoint = lambda *a, **k: (lambda f: f)
    modal.exception = types.SimpleNamespace(NotFoundError=KeyError)
    volume = modal.Volume.from_name.return_value
    volume.listdir = lambda folder: [types.SimpleNamespace(path=folder + "/" + n, size=s) for n, s in files.get(folder, {}).items()]
    batch = volume.batch_upload.return_value.__enter__.return_value
    batch.put_file.side_effect = lambda source, target: files.setdefault(target.rsplit("/", 1)[0], {}).update({target.rsplit("/", 1)[1]: Path(source).stat().st_size})
    sys.modules["modal"] = modal
    spec = importlib.util.spec_from_file_location("entry", sr.CODE.parent / "modal_integrated.py"); module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    module.fetch_weights.remote.side_effect = lambda names: files.setdefault("/models", {}).update({n: 1 for n in names})
    return module


class FirstUse(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp()); self.addCleanup(shutil.rmtree, self.dir, True); self.addCleanup(sys.modules.pop, "modal", None)
        (self.dir / "videos").mkdir(); (self.dir / "videos" / "a_P1_20260101_060000.mp4").write_bytes(b"x"); (self.dir / "bib.pt").write_bytes(b"x")
        self.reader = self.dir / "reader"; self.reader.mkdir(); (self.reader / "reader.json").write_text("{}")

    def config(self, video, **extra):
        path = self.dir / "race_config.json"
        path.write_text(json.dumps({"global": dict(bib_model="bib-detector-nano.pt", person_model="yolo11n.pt", tracker_config="botsort_runner_reid.yaml", **extra), "race": {"roster": "x.csv"},
                                    "stations": [dict(id="P1", camera={}, videos=[dict(path=str(video))])]}), encoding="utf-8")
        return str(path)

    def setup_run(self, video, files=None, extra=None, **arguments):
        out = io.StringIO()
        with contextlib.redirect_stdout(out): entry({} if files is None else files).main(config=self.config(video, **(extra or {})), action="setup", **arguments)
        return out.getvalue()

    def test_setup_with_absolute_paths(self):
        self.assertIn("Volume ready", self.setup_run(self.dir / "videos" / "a_P1_20260101_060000.mp4", bib_model=str(self.dir / "bib.pt")))

    def test_setup_twice_uploads_nothing_new(self):
        files = {}; video = self.dir / "videos" / "a_P1_20260101_060000.mp4"
        self.setup_run(video, files, bib_model=str(self.dir / "bib.pt")); self.assertNotIn("Uploading", self.setup_run(video, files, bib_model=str(self.dir / "bib.pt")))

    # --- behaviours that are wrong today ---
    def test_missing_bib_model_message_names_the_option(self):
        with self.assertRaises(FileNotFoundError) as error: self.setup_run(self.dir / "videos" / "a_P1_20260101_060000.mp4")
        self.assertIn("--bib-model", str(error.exception))

    def test_missing_reader_message_names_the_option(self):
        with self.assertRaises(FileNotFoundError) as error: self.setup_run(self.dir / "videos" / "a_P1_20260101_060000.mp4", bib_model=str(self.dir / "bib.pt"), extra=dict(reader="r"))
        self.assertIn("--reader-dir", str(error.exception))

    def test_reader_folder_without_weights_is_refused(self):
        """reader.json alone passes the pre-flight check; every clip then fails on the GPU."""
        (self.reader / "reader.json").write_text(json.dumps(dict(files={"loc_0.pt": "x"}, folds=[0], rounds=[0])))
        with self.assertRaises((FileNotFoundError, ValueError)): self.setup_run(self.dir / "videos" / "a_P1_20260101_060000.mp4", bib_model=str(self.dir / "bib.pt"), extra=dict(reader="r"), reader_dir=str(self.reader))

    def test_reader_folder_without_reader_setting_is_reported(self):
        with self.assertRaisesRegex(ValueError, "reader"): self.setup_run(self.dir / "videos" / "a_P1_20260101_060000.mp4", bib_model=str(self.dir / "bib.pt"), reader_dir=str(self.reader))


if __name__ == "__main__":
    unittest.main()
