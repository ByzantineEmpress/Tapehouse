import subprocess
import tempfile
import threading
import unittest
from pathlib import Path

from PIL import Image

import disc_menu as menu
import engine


class MenuTests(unittest.TestCase):
    def test_frame_selection_matches_linear_decode(self):
        with tempfile.TemporaryDirectory() as tmp:
            for rate in ("50", "60000/1001"):
                with self.subTest(rate=rate):
                    path = Path(tmp) / f"test-{rate[:2]}.mp4"
                    subprocess.run(
                        engine.FF
                        + [
                            "-v",
                            "error",
                            "-f",
                            "lavfi",
                            "-i",
                            f"testsrc2=s=640x360:r={rate}",
                            "-frames:v",
                            "84",
                            "-c:v",
                            "libx264",
                            "-g",
                            "30",
                            "-bf",
                            "3",
                            str(path),
                        ],
                        check=True,
                        creationflags=engine.HIDDEN,
                    )
                    track = menu.ClipFrames.probe(path)
                    self.assertEqual(track.count, 84)
                    numbers = [0, 1, 29, 30, 31, 67, 83]
                    selection = "+".join(f"eq(n\\,{n})" for n in numbers)
                    decoded = subprocess.check_output(
                        engine.FF
                        + [
                            "-v",
                            "error",
                            "-i",
                            str(path),
                            "-vf",
                            f"select={selection}",
                            "-fps_mode",
                            "passthrough",
                            "-pix_fmt",
                            "rgb24",
                            "-f",
                            "rawvideo",
                            "-",
                        ],
                        creationflags=engine.HIDDEN,
                    )
                    size = 640 * 360 * 3
                    for i, n in enumerate(numbers):
                        self.assertTrue(
                            track.read(n).tobytes() == decoded[i * size : (i + 1) * size], n
                        )
                    data = {"cleaned_ranges": [[0, 1], [6, 7], [8, 9]]}
                    cfg = {
                        "clips": {
                            menu.clip_key(data, n): {"thumbnail_frame": frame}
                            for n, frame in [(0, 0), (2, 83)]
                        }
                    }
                    _, thumbs = menu.thumbnails(
                        [path, path], [1, 1], threading.Event(), data, cfg, [0, 2]
                    )
                    self.assertTrue(thumbs[0].tobytes() == decoded[:size])
                    self.assertTrue(thumbs[1].tobytes() == decoded[-size:])

    def test_navigation(self):
        # Non-contiguous selection, three pages with a partial last page.
        indices = [n * 2 for n in range(13)]
        data = {"title": "A family story", "cleaned_ranges": [[i, i + 1] for i in range(25)]}
        cfg = {"theme": "Midnight", "clips": {}}
        image = Image.new("RGB", (320, 180), "#ffad71")
        pages = menu.render_pages(data, cfg, indices, [image] * 13, [1] * 13)
        self.assertEqual([p.id for p in pages], ["home", "page1", "page2", "page3"])
        for p in pages:
            seen = set()
            pending = [p.buttons[0].id]
            while pending:
                key = pending.pop()
                if key not in seen:
                    seen.add(key)
                    pending.extend(p.moves[key].values())
            self.assertEqual(seen, {b.id for b in p.buttons})
        self.assertEqual(pages[0].moves["all"]["right"], "scenes")
        self.assertEqual(pages[1].buttons[-1].action, "menu:page2")
        self.assertEqual(pages[2].buttons[-2].action, "menu:page1")
        self.assertEqual(pages[3].buttons[0].action, "playlist:scene13")
        self.assertEqual(pages[3].buttons[1].action, "menu:home")
        self.assertEqual(pages[3].buttons[2].action, "menu:page2")
        self.assertEqual(menu.caption(data, cfg, indices[-1]), ("Clip 25", ""))

    def test_custom_design(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            data = {"title": "Tape 1", "cleaned_ranges": [[0, 3.5], [6, 10]]}
            original = folder / "background.png"
            Image.new("RGB", (450, 700), "yellow").save(original)
            cfg = menu.read_settings(folder)
            cfg.update(title="Our trip", theme="Plum", photo=menu.photo_data(original))
            cfg["clips"][menu.clip_key(data, 1)] = {"title": "Arrival", "date": "July 1998"}
            engine.save_json(folder / menu.SETTINGS, cfg)
            original.unlink()
            cfg = menu.read_settings(folder)
            self.assertEqual(menu.caption(data, cfg, 1), ("Arrival", "July 1998"))
            self.assertEqual(menu.heading(data, cfg), "Our trip")
            frames = [Image.new("RGB", (640, 360), "navy")]
            home, scenes = menu.render_pages(data, cfg, [1], frames, [4])
            self.assertGreater(home.background.getpixel((1200, 120))[0], 150)
            self.assertEqual(scenes.moves["clip1"]["down"], "back")
            self.assertNotEqual(home.preview("all").tobytes(), home.preview("scenes").tobytes())
            data["cleaned_ranges"][1] = [15, 16]
            self.assertEqual(menu.caption(data, cfg, 1), ("Clip 02", ""))
