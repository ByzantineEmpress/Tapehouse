"""Author 1080p HDMV menus and playlists, then package as a UDF 2.50 image."""

from struct import unpack_from

from bdmvkit import formats, igs, nav, program

import disc_menu
import engine
from discs import check, udf

# Static menus use a standard progressive 1080 rate, independent of the movie.
MENU_RATE = (24000, 1001)


def design(tapes, originals, stop):
    menu = disc_menu.MenuSelection(tapes, originals)
    _, thumbnails = disc_menu.thumbnails(
        menu.paths, menu.lengths, stop, menu.data, menu.cfg, menu.indices, full_cover=not menu.cfg.get("photo")
    )
    return disc_menu.render_pages(menu.data, menu.cfg, menu.indices, thumbnails, menu.lengths)


def navigation(d, menu, tapes, video):
    titles, scenes = [], []
    for n, tape in enumerate(tapes, 1):
        name = f"tape{n}"
        titles.append(program.Title(
            name, str(d / f"{name}.m2ts"), tape.rate, tape.chapters,
            [program.Audio(formats.CODING_AC3)], end="menu:home", video=video,
        ))
        # Scene links and Play All reuse the same title streams.
        for chapter in range(1, len(tape.chapters) + 1):
            scenes.append(program.Playlist(
                f"scene{len(scenes) + 1}",
                [program.PlaylistItem(name, chapter, chapter)],
                end=f"menu:page{len(scenes) // disc_menu.PER_PAGE + 1}",
            ))
    pages = [
        program.Menu(
            page.id,
            str(d / f"{page.id}.m2ts"),
            [program.Button(b.id, b.action) for b in page.buttons],
            fps=MENU_RATE,
        )
        for page in menu
    ]
    disc = program.Program(
        titles, scenes, pages, first_play="menu:home", title_key="menu:home", video="1080", fps=MENU_RATE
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


def author(d, menu, tapes, output, capacity, stop, emit, iso_name, label, *, video):
    disc = navigation(d, menu, tapes, video)
    links = nav.Navigation(disc)
    for i, (page, target) in enumerate(zip(menu, disc.menus, strict=True)):
        check(stop)
        emit(
            "progress",
            {
                "title": "Creating 1080p Blu-ray menus",
                "detail": f"Page {i + 1} of {len(menu)}",
                "fraction": 0.85 + 0.05 * i / len(menu),
            },
        )
        encode_page(d, page, target, links, stop)
    root = d / "disc"
    check(stop)
    emit("progress", {"title": "Indexing scenes and chapters", "detail": iso_name, "fraction": 0.90})
    stats = nav.write_program(disc, str(root), move=True)
    if stats["chapters"] != [len(t.chapters) for t in tapes]:
        raise ValueError("A clip is missing its chapter marker. No disc image was published.")
    for n, tape in enumerate(tapes, 1):
        marks = chapter_times(root / "BDMV" / "PLAYLIST" / f"{n:05}.mpls")
        if any(
            abs(actual - wanted) > tape.rate[1] / tape.rate[0] + 0.0001
            for actual, wanted in zip(marks, tape.chapters, strict=True)
        ):
            raise ValueError(f"A chapter missed its clip start on {tape.title}. No disc image was published.")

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
