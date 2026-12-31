"""Author 1080p HDMV menus and playlists, then package as a UDF 2.50 image."""

from dataclasses import dataclass
from itertools import accumulate
from struct import unpack_from

from bdmvkit import formats, igs, nav, program

import disc_menu
import engine
from discs import check, udf

# Static menus use a standard progressive 1080 rate, independent of the movie.
MENU_RATE = (24000, 1001)


@dataclass
class Design:
    pages: list
    durations: list
    chapters: list


def design(folder, data, indices, files, stop):
    ranges = engine.scene_ranges(data)
    durations = [
        ranges[i][1] - ranges[i][0] if i < len(ranges) else engine.probe(path)
        for i, path in zip(indices, files, strict=True)
    ]
    if not durations or min(durations) <= 0:
        raise ValueError("Select clips with valid start and end times.")
    cfg = disc_menu.read_settings(folder)
    _, thumbnails = disc_menu.thumbnails(
        files, durations, stop, data, cfg, indices, full_cover=not cfg.get("photo")
    )
    pages = disc_menu.render_pages(data, cfg, indices, thumbnails, durations)
    return Design(pages, durations, list(accumulate(durations, initial=0))[:-1])


def navigation(d, menu, rate, video):
    title = program.Title(
        "film",
        str(d / "movie.m2ts"),
        rate,
        menu.chapters,
        [program.Audio(formats.CODING_AC3)],
        end="menu:home",
        video=video,
    )
    # Each playlist refers to one chapter of the same movie. No second copy of the video.
    scenes = [
        program.Playlist(
            f"scene{n}",
            [program.PlaylistItem("film", n, n)],
            end=f"menu:page{(n - 1) // disc_menu.PER_PAGE + 1}",
        )
        for n in range(1, len(menu.chapters) + 1)
    ]
    pages = [
        program.Menu(
            page.id,
            str(d / f"{page.id}.m2ts"),
            [program.Button(b.id, b.action) for b in page.buttons],
            fps=MENU_RATE,
        )
        for page in menu.pages
    ]
    disc = program.Program(
        [title], scenes, pages, first_play="menu:home", title_key="menu:home", video="1080", fps=MENU_RATE
    )
    disc.check()
    return disc


def chapter_times(playlist):
    """Read the entry marks on our single play item, relative to the first picture."""
    data = playlist.read_bytes()
    offset = unpack_from(">I", data, 12)[0]
    count = unpack_from(">H", data, offset + 4)[0]
    marks = [unpack_from(">I", data, offset + 10 + 14 * i)[0] for i in range(count)]
    return [(t - marks[0]) / 45000 for t in marks]


def encode_page(d, page, target, links, stop):
    rate = target.fps
    buttons = [
        igs.Button(
            b.id,
            *b.rect,
            disc_menu.pixel_bytes(page.highlight(b)),
            disc_menu.pixel_bytes(page.highlight(b, True)),
            commands=links.button(action),
            nav=page.moves[b.id],
        )
        for b, action in zip(page.buttons, target.buttons, strict=True)
    ]
    (d / "page.sup").write_bytes(
        igs.ig_stream(buttons, formats.FORMATS[rate][1], size=disc_menu.SIZE)
    )
    if not page.background.save(str(d / "page.png")):
        raise OSError("Cannot save the menu background.")
    fps = f"{rate[0]}/{rate[1]}"
    engine.run(
        engine.FF
        + [
            "-v",
            "error",
            "-loop",
            "1",
            "-framerate",
            fps,
            "-t",
            "1",
            "-i",
            "page.png",
            "-f",
            "sup",
            "-i",
            "page.sup",
            "-map",
            "0:v",
            "-map",
            "1:0",
            "-c:v",
            "libx264",
            "-threads",
            "4",
            "-preset",
            "fast",
            "-crf",
            "15",
            "-profile:v",
            "high",
            "-level:v",
            "4.1",
            "-pix_fmt",
            "yuv420p",
            "-maxrate",
            "24000k",
            "-bufsize",
            "24000k",
            "-g",
            str(round(rate[0] / rate[1])),
            "-x264-params",
            "bluray-compat=1:slices=4:aud=1:nal-hrd=vbr:force-cfr=1",
            "-vf",
            "scale=out_color_matrix=bt709,format=yuv420p,setsar=1",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-c:s",
            "copy",
            "-streamid",
            "0:4113",
            "-streamid",
            "1:5120",
            "-t",
            "1",
            "-f",
            "mpegts",
            "-mpegts_m2ts_mode",
            "1",
            "-mpegts_pmt_start_pid",
            "256",
            target.clip,
        ],
        stop,
        None,
        cwd=d,
    )
    igs.patch_ig_stream_type(target.clip)


def author(d, menu, rate, output, capacity, stop, emit, iso_name, label, *, video):
    disc = navigation(d, menu, rate, video)
    links = nav.Navigation(disc)
    for i, (page, target) in enumerate(zip(menu.pages, disc.menus, strict=True)):
        check(stop)
        emit(
            "progress",
            {
                "title": "Creating 1080p Blu-ray menus",
                "detail": f"Page {i + 1} of {len(menu.pages)}",
                "fraction": 0.85 + 0.05 * i / len(menu.pages),
            },
        )
        encode_page(d, page, target, links, stop)
    root = d / "disc"
    check(stop)
    emit("progress", {"title": "Indexing scenes and chapters", "detail": iso_name, "fraction": 0.90})
    stats = nav.write_program(disc, str(root), move=True)
    if stats["chapters"] != [len(menu.chapters)]:
        raise ValueError("A clip is missing its chapter marker. No disc image was published.")
    marks = chapter_times(root / "BDMV" / "PLAYLIST" / "00001.mpls")
    if any(
        abs(actual - wanted) > rate[1] / rate[0] + 0.0001
        for actual, wanted in zip(marks, menu.chapters, strict=True)
    ):
        raise ValueError("A chapter marker missed its clip start. No disc image was published.")

    def report(_kind, event):
        fraction = event["fraction"]
        emit(
            "progress",
            {"title": "Writing Blu-ray image", "detail": iso_name, "fraction": 0.92 + 0.08 * fraction},
        )

    iso = d / "movie.iso"
    udf(root, iso, label, capacity, stop, report, revision=0x250)
    check(stop)
    if not 0 < iso.stat().st_size <= capacity:
        raise ValueError(f"{iso_name} did not fit on this disc. Choose a larger disc.")
    iso.rename(output / iso_name)
