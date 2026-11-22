import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def load_script(name, relative_path):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class CoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.clip_rank = load_script("clip_rank", "scripts/clip_rank.py")
        cls.wall_graphics = load_script("wall_graphics", "scripts/wall-graphics.py")

    def test_face_right_of_centre_in_landscape_is_found(self):
        import numpy as np
        face_track = load_script("face_track", "scripts/face-track.py")
        img = np.zeros((360, 640, 3), np.uint8)
        img[140:220, 500:580] = 255            # the "face": right third of the frame

        class Box:
            def __init__(self, x, y, w, h):
                self.origin_x, self.origin_y, self.width, self.height = x, y, w, h

        class Det:
            def detect(self, image):
                a = image.numpy_view() if hasattr(image, "numpy_view") else image.data
                ys, xs = np.nonzero(a[..., 0] > 128)
                if not len(xs):
                    return type("R", (), {"detections": []})()
                box = Box(xs.min(), ys.min(), xs.max() - xs.min(), ys.max() - ys.min())
                cat = type("C", (), {"score": 0.9})()
                return type("R", (), {"detections": [
                    type("D", (), {"bounding_box": box, "categories": [cat]})()]})()

        class MP:
            class ImageFormat:
                SRGB = 0

            class Image:
                def __init__(self, image_format, data):
                    self.data = data

        import cv2
        cx, cy, w, h = face_track.detect_face(Det(), MP, cv2, img)
        self.assertAlmostEqual(cx, 540 / 640, delta=0.02)
        self.assertAlmostEqual(cy, 180 / 360, delta=0.02)

    def test_underscore_joins_two_caption_words_into_one_slot(self):
        caption_burn = load_script("caption_burn", "scripts/caption-burn.py")
        with tempfile.TemporaryDirectory() as tmp:
            tsv = Path(tmp) / "c.tsv"
            tsv.write_text("intact\tin_tech\n", encoding="utf-8")
            self.assertEqual(caption_burn.load_corrections(str(tsv)),
                             [(["INTACT"], ["IN TECH"])])

    def test_cut_start_snaps_to_the_nearest_source_frame(self):
        assemble = load_script("assemble_cuts", "scripts/assemble-cuts.py")
        pts = [38.208333, 38.241667, 38.275, 38.31, 38.343333]
        self.assertEqual(assemble.snap_to_frame(38.27, pts), 38.275)
        self.assertEqual(assemble.snap_to_frame(38.29, pts), 38.275)
        self.assertEqual(assemble.snap_to_frame(38.30, pts), 38.31)
        self.assertEqual(assemble.snap_to_frame(0.0, pts), 38.208333)

    def test_sync_check_models_the_nearest_source_frame(self):
        import numpy as np
        check_sync = load_script("check_sync", "scripts/check-sync.py")
        src_t = np.array([0.0, 0.035, 0.068333, 0.101667])
        # 1/30 s in: the frame that began at 0.035 is nearest, not the one at 0
        self.assertEqual(check_sync.nearest(src_t, 1 / 30), 1)
        self.assertEqual(check_sync.nearest(src_t, 0.01), 0)
        self.assertEqual(check_sync.nearest(src_t, 9.0), 3)

    def test_sync_check_reads_the_crop_column(self):
        check_sync = load_script("check_sync", "scripts/check-sync.py")
        with tempfile.TemporaryDirectory() as tmp:
            tl = Path(tmp) / "c.timeline.tsv"
            tl.write_text("# id\tout_start\tsrc_start\tframes\tdur\tframe\tlabel\tcrop\n"
                          "001\t0.0\t22.305\t36\t1.2\tclose\teasy\t426x760+746+50\n"
                          "002\t1.2\t30.0\t30\t1.0\twide\told\n", encoding="utf-8")
            rows = check_sync.load_timeline(str(tl))
        self.assertEqual(rows[0]["crop"], (426, 760, 746, 50))
        self.assertIsNone(rows[1]["crop"])

    def test_clip_cut_uses_an_argument_list(self):
        video = "/videos/a file'; touch never"
        out = "/videos/out file.mp4"
        candidate = {"start": 1.2, "end": 4.8}
        args = self.clip_rank.ffmpeg_args(video, candidate, out)
        self.assertIsInstance(args, list)
        self.assertIn(video, args)
        self.assertEqual(args[-1], out)
        self.assertNotIn("shell", self.clip_rank.ffmpeg_cmd(video, candidate, out))

    def test_subject_edge_falls_back_on_invalid_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            edge = Path(tmp) / "edge.tsv"
            edge.write_text("#max\tnot-a-number\n", encoding="utf-8")
            self.assertEqual(self.wall_graphics.read_edge_max(edge, 1200), 1200)
            edge.write_text("#max\t1337\n", encoding="utf-8")
            self.assertEqual(self.wall_graphics.read_edge_max(edge, 1200), 1337)

    def test_every_python_cli_has_help(self):
        scripts = [ROOT / "verify.py", *sorted((ROOT / "scripts").glob("*.py"))]
        for script in scripts:
            with self.subTest(script=script.name):
                result = subprocess.run(
                    [sys.executable, str(script), "--help"],
                    capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("usage:", result.stdout.lower())

    def test_empty_word_transcript_fails_cleanly(self):
        with tempfile.TemporaryDirectory() as tmp:
            transcript = Path(tmp) / "empty.json"
            transcript.write_text(json.dumps({"transcription": []}), encoding="utf-8")
            result = subprocess.run(
                [sys.executable, str(ROOT / "scripts/word-spans.py"),
                 str(transcript), str(Path(tmp) / "missing.wav")],
                capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("no transcript words found", result.stderr)

    def test_broll_output_can_be_rebuilt_in_place(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan = Path(tmp) / "plan.tsv"
            plan.write_text("# empty plan\n", encoding="utf-8")
            out = Path(tmp) / "frames"
            command = [sys.executable, str(ROOT / "scripts/broll-screens.py"),
                       str(plan), "8", "8", "30", "2", str(out)]
            subprocess.run(command, check=True, capture_output=True)
            subprocess.run(command, check=True, capture_output=True)
            self.assertTrue((out / "br000000.png").exists())
            self.assertTrue((out / "br000001.png").exists())

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"),
                         "ffmpeg and ffprobe are required")
    def test_verify_accepts_a_synthetic_render(self):
        with tempfile.TemporaryDirectory() as tmp:
            render = Path(tmp) / "render.mp4"
            subprocess.run([
                "ffmpeg", "-nostdin", "-v", "error", "-y",
                "-f", "lavfi", "-i", "color=c=black:s=320x240:r=30:d=1",
                "-f", "lavfi", "-i", "sine=frequency=1000:sample_rate=48000:duration=1",
                "-shortest", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-movflags", "+faststart", str(render),
            ], check=True)
            result = subprocess.run(
                [sys.executable, str(ROOT / "verify.py"), str(render)],
                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("all PASS", result.stdout)


if __name__ == "__main__":
    unittest.main()
