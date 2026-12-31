import base64
import subprocess  # nosemgrep: gitlab.bandit.B404
import tempfile
import threading
import unittest
from pathlib import Path

from PySide6.QtCore import QPoint
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication

import bluray_video
import disc_menu as menu
import discs
import engine
from menu_preview import Canvas


def solid(width, height, color):
    image = QImage(width, height, QImage.Format_RGB888)
    image.fill(color)
    return image


class MenuTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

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
                            menu.pixel_bytes(track.read(n)) == decoded[i * size : (i + 1) * size],
                            n,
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
                    self.assertTrue(menu.pixel_bytes(thumbs[0]) == decoded[:size])
                    self.assertTrue(menu.pixel_bytes(thumbs[1]) == decoded[-size:])

    def test_navigation(self):
        # Non-contiguous selection, three pages with a partial last page.
        indices = [n * 2 for n in range(13)]
        data = {
            "title": "A family story",
            "cleaned_ranges": [[i, i + 1] for i in range(25)],
        }
        cfg = {"theme": "Midnight", "clips": {}}
        image = solid(320, 180, "#ffad71")
        pages = menu.render_pages(data, cfg, indices, [image] * 13, [1] * 13)
        self.assertEqual([p.id for p in pages], ["home", "page1", "page2", "page3"])
        canvas = Canvas()
        canvas.resize(960, 640)
        bounds = canvas.bounds()
        for p in pages:
            self.assertEqual(p.background.size().toTuple(), (1920, 1080))
            canvas.display(p, p.buttons[0].id)
            self.assertIsNone(canvas.hit(QPoint(20, 10)))
            for button in p.buttons:
                x, y, w, h = button.rect
                self.assertTrue(0 <= x < x + w <= 1920 and 0 <= y < y + h <= 1080)
                self.assertEqual(p.highlight(button, True).size().toTuple(), (w, h))
                center = bounds.topLeft() + QPoint((x + w // 2) // 2, (y + h // 2) // 2)
                self.assertEqual(canvas.hit(center), button.id)
            seen = set()
            pending = [p.buttons[0].id]
            while pending:
                key = pending.pop()
                if key not in seen:
                    seen.add(key)
                    pending.extend(p.moves[key].values())
            self.assertEqual(seen, {b.id for b in p.buttons})
        home = pages[0]
        mark = home.highlight(home.buttons[0])
        self.assertEqual(mark.format(), QImage.Format_RGBA8888)
        self.assertEqual(home.buttons[0].rect, (126, 759, 294, 99))
        self.assertEqual(len(menu.pixel_bytes(mark)), 294 * 99 * 4)
        self.assertEqual(mark.pixelColor(147, 49).alpha(), 0)
        self.assertEqual(mark.pixelColor(147, 4).name(), home.accent.lower())
        self.assertEqual(pages[0].moves["all"]["right"], "scenes")
        self.assertEqual(pages[1].buttons[-1].action, "menu:page2")
        self.assertEqual(pages[2].buttons[-2].action, "menu:page1")
        self.assertEqual(pages[3].buttons[0].action, "playlist:scene13")
        self.assertEqual(pages[3].buttons[1].action, "menu:home")
        self.assertEqual(pages[3].buttons[2].action, "menu:page2")
        self.assertEqual(menu.caption(data, cfg, indices[-1]), ("Clip 25", ""))

    def test_tape_and_scene_pages_use_independent_numbering(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tapes = []
            for n in range(1, 8):
                folder = root / str(n)
                folder.mkdir()
                (folder / "Original.mkv").touch()
                engine.save(folder, {"title": f"Tape {n}", "clips": [[0, 2], [3, 4], [5, 8]]})
                tapes.append(discs.VideoTape(folder, [0, 2], "originals"))
            selection = menu.MenuSelection(tapes, originals=True)
            self.assertEqual(len(set(selection.data["scene_keys"])), 14)
            self.assertEqual(menu.caption(selection.data, selection.cfg, 13), ("Clip 03", "Tape 7"))
            image = solid(320, 180, "navy")
            pages = menu.render_pages(
                selection.data, selection.cfg, selection.indices, [image] * 14, selection.lengths
            )
            disc = bluray_video.navigation(root, pages, tapes, "1080p")
            self.assertTrue(disc.uses_playall)
            self.assertEqual([p.id for p in pages], ["home", "page1", "page2", "page3", "tapes1", "tapes2"])
            self.assertEqual(disc.menu("tapes1").buttons[-1].action, "menu:tapes2")
            self.assertEqual(disc.menu("tapes2").buttons[-1].action, "menu:tapes1")
            self.assertEqual(disc.menu("tapes2").buttons[0].action, "title:tape7")
            self.assertEqual(disc.menu("page3").buttons[1].action, "playlist:scene14")
            for n in range(1, 15):
                playlist = disc.playlist(f"scene{n}")
                self.assertEqual(playlist.end, f"menu:page{(n - 1) // 6 + 1}")
                item, = playlist.items
                chapter = (n - 1) % 2 + 1
                self.assertEqual((item.title, item.first, item.last), (f"tape{(n + 1) // 2}", chapter, chapter))

    def test_custom_design(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            data = {"title": "Tape 1", "cleaned_ranges": [[0, 3.5], [6, 10]]}
            original = folder / "background.png"
            solid(450, 700, "yellow").save(str(original))
            cfg = menu.read_settings(folder)
            cfg.update(title="Our trip", theme="Plum", photo=menu.photo_data(original))
            cfg["clips"][menu.clip_key(data, 1)] = {
                "title": "Arrival",
                "date": "July 1998",
            }
            engine.save_json(folder / menu.SETTINGS, cfg)
            original.unlink()
            cfg = menu.read_settings(folder)
            self.assertEqual(menu.caption(data, cfg, 1), ("Arrival", "July 1998"))
            self.assertEqual(menu.heading(data, cfg), "Our trip")
            photo = QImage.fromData(base64.b64decode(cfg["photo"]))
            self.assertEqual(photo.size().toTuple(), (1920, 1080))
            # Existing menus may have a photo embedded at the earlier output size.
            cfg["photo"] = menu.jpeg_data(photo.scaled(1280, 720), 95)
            frames = [solid(640, 360, "navy")]
            home, scenes = menu.render_pages(data, cfg, [1], frames, [4])
            self.assertEqual(home.background.size().toTuple(), (1920, 1080))
            self.assertGreater(home.background.pixelColor(1800, 180).red(), 150)
            self.assertEqual(scenes.moves["clip1"]["down"], "back")
            self.assertNotEqual(home.preview("all"), home.preview("scenes"))
            data["cleaned_ranges"][1] = [15, 16]
            self.assertEqual(menu.caption(data, cfg, 1), ("Clip 02", ""))
