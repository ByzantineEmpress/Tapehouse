# Tapehouse

Capture VHS on a Windows PC, restore an existing recording, or build an archive or Blu-ray Video disc. Tapehouse keeps a continuous original and creates cleaned clips separately. The basic setup works on a CPU without AI models, an AI server, a VM or a disc drive.

## Get started

Download the latest release from [GitHub Releases](https://github.com/ByzantineEmpress/Tapehouse/releases):

- **Installed (`Tapehouse-<version>-setup-win64.exe`)** — Installs per-user (no admin prompt needed) with a Start Menu shortcut so Windows Search finds **Tapehouse**, optional Desktop shortcut, clean uninstall in Windows Apps, and built-in **Updates** checking. Optional AI models and SSH worker config live in `%LOCALAPPDATA%\Tapehouse`. Updates only install from `ByzantineEmpress/Tapehouse` after verifying an offline pinned Ed25519 signature, exact file size, and SHA-256 checksum (with downgrade protection).
- **Portable (`Tapehouse-<version>-portable-win64.zip`)** — Extract anywhere writable and double-click **Tapehouse.exe** to run with nothing installed. Keep `portable.txt` next to `Tapehouse.exe` so settings (`Tapehouse.ini`), optional AI models (`tools/`), and `tapehouse.local.json` stay inside the folder. Delete the folder to remove the app.

Both downloads bundle FFmpeg and DirectML runtime support, so Python and separate FFmpeg installation are not required.

### Run from source

1. [Download Tapehouse for Windows](https://github.com/ByzantineEmpress/Tapehouse/archive/refs/heads/main.zip). Choose **Extract All** and open the extracted folder.
2. Double-click **Tapehouse.cmd**. On a 64-bit Windows PC with WinGet, the launcher offers to install missing FFmpeg or Python packages. After each installation, open **Tapehouse.cmd** again. The first setup needs internet access and creates a shortcut in the folder.
3. Choose a starting point below. Your library starts in **Videos\Tapehouse**. Click the free-space indicator to change the folder.

| What you have | Where to start |
| --- | --- |
| No capture hardware | Select **Demo tape** and press **Start recording**. The demo simulates two scenes and stops automatically. |
| A recording from another app, capture box or computer | Open **Library → Import recording**. Select a video, then choose **Restore tape** to preview or clean it. |
| A composite or S-Video USB adapter | Select its video and audio inputs and try **Automatic**. For common SD sources, try 480 at 29.97 fps or 576 at 25 fps. |
| An HDMI capture card | New inputs default to **1080p at 59.94 fps**. Match the converter output or choose **Automatic** for the driver default. Use **Start preview** and check the picture and audio meter. |
| A PC with integrated graphics or no suitable GPU | Keep **Fast restoration**. For software encoding, choose **Hardware → CPU**. |

![Capture screen](Capture.png)

### Manual setup

If WinGet is unavailable, install [64-bit Python 3.14](https://www.python.org/downloads/windows/) and [FFmpeg for Windows](https://ffmpeg.org/download.html) with DirectShow, libx264 and FLAC support. Put both `ffmpeg.exe` and `ffprobe.exe` on `PATH` or in a folder named `tools` beside `Tapehouse.cmd`. Then run the launcher. Tapehouse uses Windows DirectShow for live capture and Windows IMAPI for disc images.

### Hardware and troubleshooting

- **No card listed** — Close other capture software, connect the device, install its Windows driver and click refresh. If the device only works in its own app, record there and import the result.
- **Black picture or dropped frames** — Try **Automatic** or a lower frame rate or resolution. **Hardware** lets you select MJPEG, YUY2, NV12 or UYVY. Automatic leaves the input encoding to the driver. Tapehouse remembers each card’s format and audio input as soon as you choose them.
- **No sound** — Check the audio input. A USB line input can have a different name from the video device. Mono and stereo devices can use their native sample rate. For silent tapes, explicitly choose **No audio · record silence**.
- **Slow recording** — Open **Hardware → Check encoders** to test sample frames at the selected size (1080p for Automatic). Automatic tries NVIDIA NVENC, Intel Quick Sync, AMD AMF, then software H.264. Selecting a particular GPU also falls back to CPU if the sample fails. If the actual recording fails, select CPU and try a short recording again.
- **Importing files** — Tapehouse copies the first video and audio tracks into a new MKV without recompressing the picture. It adds silence when needed. The source stays in place. Allow space for a copy and the restored clips. Imports start as one scene. Use a finished file with streams compatible with MKV, even pixel dimensions and a normal video frame rate.

### Optional AI restoration

Fast restoration uses CPU filters and skips neural models. **No picture filters** is the lightest option. For AI restoration on a compatible DirectML GPU, install [7-Zip](https://www.7-zip.org/), then open **Hardware → Install AI**. After setup choose **Recording and cleanup → AI restoration**. Try a short preview before processing a full tape. If the driver or GPU cannot run the models, switch to Fast.

The optional installer downloads and verifies [DRUNet](https://github.com/AmusementClub/vs-mlrt/releases/tag/model-20211209) and Real-ESRGAN. Real-ESRGAN remains the default. To try the slower VHS-specific model, choose **Hardware → Install VHS2HD** after installing AI, or run `.venv\Scripts\python.exe setup_local.py vhs2hd`. To install all extra models including Nomos8kSC, UltraSharp and Remacri, run `.venv\Scripts\python.exe setup_local.py upscalers`. If using an [SSH worker](#optional-ssh-worker), repeat the worker installation after adding models.

### Choosing a restoration method

- **Wavy vertical edges or rolling frames** — Check tracking and playback stability first. Where available, try a deck with time base correction. Keep an untouched master. For preservation, consider a lossless capture at the original field rate and import that file. The [Canadian Conservation Institute VHS digitization guide](https://www.canada.ca/en/conservation-institute/services/conservation-preservation-publications/technical-bulletins/digitization-vhs-video-tapes.html) covers signal correction and archival formats.
- **Noise or soft faces** — Start with AI restoration, Light or Balanced cleanup and Subtle detail boost. Compare a moving face, lettering and a dark area in the same scene. If features change, shimmer or look waxy, reduce detail or turn it off.
- **Halos, ghosting or patterned noise** — Try **VHS2HD (tape cleanup)** under AI upscaler with detail boost enabled. The model was tuned primarily for PAL material. Check a short preview against Real-ESRGAN at the same strength, especially on NTSC recordings. An upscaler estimates texture and can make false detail look convincing.

## First tape

1. Connect your VCR to the capture adapter, using an HDMI converter if needed. Close other programs using the card.
2. Click the free-space indicator at the top right to choose a recording folder. The default is **Videos\Tapehouse**. Use a local drive with ample free space. Changing the folder switches the library without moving previous recordings.
3. Select your capture card's video and audio inputs. The default for a new card is **1080p at 59.94 fps** (60p). Choose **50 fps** for a PAL converter or **Automatic** for the driver default. Previously saved formats take priority. Filtered restoration deinterlaces recordings flagged as interlaced.
4. Click **Start preview** and check framing and the audio meter. Preview shows five frames per second and does not play sound through your speakers. If the picture looks stretched horizontally, enable 4:3 correction under Recording and cleanup. Leave it off when the converter adds side bars. Check whether the preview badge recognizes your VCR's blank blue signal.
5. Rewind. Add a name or notes if you like. Click **Start recording**, wait for the timer or **Waiting for picture**, then press Play on the VCR. Switching from preview reopens the capture card. Start recording first to keep the beginning of the tape.
6. Record one minute of representative footage. Click **Stop recording**. Check speech sync, motion, framing and audio on both copies. Check space before capturing a full tape. At Balanced quality, budget about 4.4 GB per hour for the 1080p original and roughly 3.3 GB per hour for the restored video. Leave extra space for disc images. Actual sizes depend on the tape.
7. Once satisfied, rewind and record the full tape. A fresh folder is created for each capture. Stay nearby for the first tape. The software cannot operate the VCR transport.

Tapehouse remembers the last input, automatic breaks, hardware and cleanup settings, and the last tape and checked scenes. It also remembers your disc type, output folder, separate archive and video capacities, and both video resolution choices. If scene boundaries change, check the new selection before creating a disc. New tape names and notes start blank.

## Record while restoring

While a tape is restoring, open **Capture** to preview or record the next tape. **Stop recording** finishes the new original. **Pause** and **Cancel restoration** apply only to the restoration. The app keeps disc creation and short restoration previews separate from live capture.

**Restoration queue** shows the active tape and the waiting list. Successfully recorded originals join in order with their own cleanup settings and processor choice. Tapehouse saves the list on this PC. One restoration runs at a time. If that job finishes while recording, the next waits until capture stops. Pause the queue to hold the remaining work. **Resume queue** continues at the first saved checkpoint. Removing a waiting tape keeps its files. A failed restoration holds the queue for review.

To include tapes recorded before the queue was installed, choose a saved original or paused job from the list in **Restoration queue** and click **Add to queue**. Add them in the order you want. An idle queue waits for **Resume queue** so you can assemble the batch first. Previously paused tapes keep their saved progress and resolution.

Tapehouse requests above-normal Windows priority for recording and lowers the priority of its restoration thread. When FFmpeg supports per-frame statistics, Tapehouse also checks the recorded video timestamps before encoding. After the first second, a gap longer than 1.5 frame intervals triggers a pause even if the preview is smooth. The timestamp log is temporary and contains no pictures or audio.

Capture lag, input buffer warnings, or a failure to grant priority also trigger a pause. Tapehouse asks its own restoration to save a checkpoint and resumes after recording. Manually paused queues stay paused until you choose **Resume queue**. Checkpointing can take time, and a pause cannot recover frames already missed. Check timing warnings in **Library**. If an older version is restoring in another window, this version can wait for it to finish, but cannot pause that older process automatically.

## Breaks and cleanup

The app records continuously from the moment you start it. The detector samples the central picture five times a second. With automatic breaks on, three or more seconds of nearly uniform blue separate the cleaned clips. Each cut keeps about 0.4 seconds of margin. After a picture has appeared, **two continuous minutes of blue** stop capture by default. A one-minute gap allows the next scene to come through. Choose a longer delay or manual stop under Recording and cleanup. Disable automatic breaks for one continuous cleaned file.

Blue detection is a visual estimate. Black, static, a floating logo or a converter's no-signal screen may never trigger it. A real solid-blue scene could trigger it. Auto-stop ends the computer recording, so later scenes beyond the timeout require another pass. A blue leader before any picture waits indefinitely. Check the timer and stop manually if needed. The app tries to stop when less than 3 GB remains or input frames stall.

### Recording and cleanup

- **Original.mkv** keeps the continuous input with no restoration filters. Automatic uses 10-bit HEVC on supported NVIDIA hardware and H.264 otherwise. The SSH worker option uses CPU capture. Automatic input resolution uses the 1080p bitrate target. FLAC compresses the input audio without discarding samples. Existing FFV1 recordings still work.
- **Clean-…/Clip-001.mp4** and subsequent clips use H.264 with stereo AAC. The originals are never overwritten.
- **tape.json** stores title, notes, capture details, restoration settings, active clips and warnings. The archive includes it, so check notes before sharing.

In **Capture → Recording and cleanup**, select a video quality target for future recordings.

| Mode | Compact | Balanced (default) | High quality |
| --- | --- | --- | --- |
| 1080p | 6 Mb/s | 9 Mb/s | 14 Mb/s |
| 720p | 4 Mb/s | 6 Mb/s | 9 Mb/s |
| 480p or 576p | 3 Mb/s | 4 Mb/s | 6 Mb/s |

### Reviewing a tape

In **Library**, select a cleaned clip and click **Compare**. The original plays on the left and the cleaned version on the right. Both sides use the same timeline, starting at the matching point on the tape even after a blue-screen break. Click **Original** or **Cleaned** under Audio, or press **A**, to switch what you hear without restarting. The highlighted side is audible. Press **Space** to pause or resume, drag the timeline to seek, or use the arrow keys to skip five seconds. **Esc** or **Done** returns to the library. Comparison uses previews up to 960 × 540 per side and leaves the full-size recordings untouched.

Choose **Library → Restore tape** and select a start time. **Preview 10 seconds** produces a short MP4 and opens it beside the original in the same comparison player. It stays in the tape folder and does not change which clips are selected for a disc. **Restore** makes a fresh version of the full tape or the detected scenes. Only the newest complete render is used for disc creation. Previous files remain available.

**AI restoration** uses a local [DRUNet denoiser](https://github.com/cszn/DPIR) and compares neighboring frames using optical flow. It targets alternating line patterns, short horizontal shifts, dropout streaks and color noise. New restorations and previews process the picture at the captured height. A 1920×1080 input stays at 1920×1080 for picture repair, or 1440×1080 with 4:3 correction enabled. The optional detail model uses a smaller copy to estimate texture and blends that detail into the full-size picture. Existing checkpoints keep their original working size. Full-resolution processing can take longer. You can choose 720p or 1080p when exporting restored clips to Blu-ray.

Mild softening is possible. Full-frame tearing, missing fields or severe tracking damage may require a better playback signal or a time base corrector before capture. **Fast restoration** keeps motion and line repair with a lighter filter. **No picture filters** skips picture repair. Select a small bottom trim only for persistent tracking noise along the bottom edge.

**Gentle** hiss reduction estimates steady noise across frequency bands. It limits attenuation to 6 dB and backs off for tonal sounds and short attacks. **Moderate** allows up to 9 dB. There is no voice isolation, noise gate or automatic volume boost. Sounds buried in hiss may still be affected. Compare with **Off** using previews before processing a valuable tape.

## Create a Blu-ray

Choose a tape in **Library** and click **Create disc**. Select an output folder on a drive with room for the images and temporary files.

To put **several tapes on one playable disc**, choose **Add tapes…**, check the other recordings, then click **Add selected**. Choose **Blu-ray Video · Originals only** or **Blu-ray Video · Restored clips**. The restored option requires restored clips on every tape. Choosing **Two Blu-ray discs** creates a separate image for each version of the collection.

- Select a tape under **Tapes on this disc** to check its clips. **All** and **None** apply to that tape. Include at least one clip from each tape.
- Use **Move up** and **Move down** to set playback order. **Remove** takes a tape off the disc and leaves the recording in your library. Tapehouse remembers the list, order and checked clips.
- The space meter updates as you add tapes, check clips or change disc capacity. It estimates remaining space per disc, allowing for audio, menus and encoding overhead. Amber means Tapehouse reduced the bitrate to fit and shows how much more time can fit at minimum quality. Red means you need a larger disc or fewer clips. For archives spanning several discs, the meter shows the last disc.
- Open **Menu & preview**. **Play All** follows the list, **Tape Selection** plays one tape’s checked clips, and **Scene Selection** plays one scene. Tapehouse keeps the menu for this combination of tapes in the library’s `.disc-menus` folder, separately from individual tape menus.

For a single playable disc of the original footage, choose **Blu-ray Video · Originals only**. Check the scenes you want and click **Create disc image**, then **Burn Originals.iso**. You can do this as soon as the recording is saved, even if you never restore it. Tapehouse uses the scene times shown in the library, so gaps skipped by automatic breaks stay out of the movie. It encodes the selected video and audio from `Original.mkv` for Blu-ray playback and leaves the file unchanged.

**1080p originals** and **1080p restored clips** are both on by default. Tapehouse encodes the movie at 1920×1080 progressive, 59.94 fps (often called 60p) or 50 fps for PAL. For a two-disc set, choose each disc’s resolution independently. Changing the export resolution leaves the library files unchanged.

This high frame rate at 1080p falls outside [standard Blu-ray Video](https://us.blu-raydisc.com/wp-content/uploads/sites/2/2019/09/bdj_gem_application_definition-15496.pdf#page=18). Some players may reject the disc or show only the menus. Try a rewritable BD-RE on your player first. Uncheck the 1080p option for either disc to use standard 720p playback at the same frame rate. To preserve the exact source file, including a true 60.000 fps recording, use a data archive.

The **Disc burner** panel checks the connected drive and Windows recording access separately. Click **Refresh** after connecting a drive or inserting media. If Windows denies write access, ISO creation still works. The Windows account needs write access to the optical device for the burner to recognize it. Tapehouse opens the Windows burner with your ordinary permissions. Opening an ISO never starts a burn.

For the [ASUS BW-16D1X-U](https://www.asus.com/us/motherboards-components/optical-drives/external-blu-ray-drive/bw-16d1x-u/techspec/), ASUS specifies 4× single-layer BD-R M-DISC writing. Its table lists triple-layer BD-R separately, so confirm the specific 100 GB M-DISC media with ASUS before buying a pack.

| Format | Contents | Capacities |
| --- | --- | --- |
| Archive | UDF data images with original, cleaned clips, metadata, checksums and restore script | 25, 50 or 100 GB |
| Blu-ray Video · Originals only | Originals.iso with original scenes in 1080p or optional 720p, stereo AC-3, interactive menus and chapters | 25 or 50 GB |
| Blu-ray Video · Restored clips | Restored clips in 1080p or optional 720p with stereo AC-3, interactive menus and a chapter for each selected clip | 25 or 50 GB |
| Two Blu-ray discs | Originals.iso and Restored.iso with matching menus, scene order and chapter starts | 25 or 50 GB per disc |

### Design and preview a video menu

Every new video disc has **1080p menus**, including discs with a 720p movie. The static menu pages use 23.976 fps independently of the movie. Rebuild an ISO to update an existing design. If you saved a custom photo with an earlier version, choose the original photo again for the sharpest background.

1. Choose **Blu-ray Video** or **Two Blu-ray discs**. Check the clips you want, then click **Menu & preview**. Every new video disc gets a menu, even if you skip the editor.
2. Set the disc title and choose Midnight, Evergreen or Plum. **Choose photo** fits a local picture to the 16:9 background. **Reset** returns to the first selected scene. **Originals only** uses the original recording for previews and thumbnails. A two-disc set uses restored thumbnails on both discs so the menus match.
3. Under **Scene details**, pick a scene and click **Review & choose thumbnail**. Click any of the eight pictures to jump through a long scene. Press **Play** to listen for clues, then type a scene title and optional date or occasion while watching. **Next untitled** jumps to the next scene that still needs a name.
4. Drag the timeline or click **Freeze frame** during playback. For long clips, change **Whole scene** to **1 minute** or **10 seconds** to zoom the timeline and pictures around the current frame. Use **← Frame** and **Frame →** to step one frame at a time. The arrow keys also work with the timeline focused. Click **Use this frame** to update the small picture on the left. **Show current thumbnail** returns to your choice. The lower **Reset** restores the automatic picture. The video selector switches playback between versions for a two-disc set.
5. Click **Back** to see the updated menu. Use the mouse, on-screen controls, or click the preview and use arrow keys and Enter. **Play All** plays the clips in order. **Scene Selection** shows up to six clips per page. Selecting a scene plays only that scene and returns to its page. In the preview, Space pauses, Backspace goes back and M opens the top menu. On the disc use the player's Top Menu command or the on-screen Back button. Physical return keys vary by player.
6. Click **Save menu**, then create the images. Tapehouse stores the design, scene labels, thumbnail frame numbers and a fitted copy of your chosen photo in **DiscMenu.json** in the tape folder for a single tape or in the collection folder for multiple tapes. Scene choices follow the original time ranges when restored clips are regenerated. Back up this settings file separately if you want to edit the menu again after restoring a data archive. Saved menu changes apply when you create new images.

The preview plays local source files. Actual playback depends on the player. Open the finished ISO in a Blu-ray player with menus enabled or try a BD-RE first. Opening a single M2TS stream bypasses navigation.

### Suggest scene titles

Open **Menu & preview → Suggest titles**. Manual titles always work. For suggestions, choose one of these options.

- **This PC · pictures** works with a local OpenAI-compatible vision server. Load a vision model, enter the loopback port and optionally the model ID. A blank ID uses the first entry from `/v1/models`. The server must accept image data URLs and JSON responses at `/v1/chat/completions` without an API key. Tapehouse sends sampled images and any selected notes to `127.0.0.1` only. Choose a server that processes them locally.
- **SSH worker · pictures and speech** sends sampled images, mono audio and any selected notes to your configured worker. It transcribes speech with faster-whisper, then calls the vision server on that computer. If a scene has no readable audio, Tapehouse labels the suggestion as pictures only and continues analyzing the remaining scenes. See [Optional SSH worker](#optional-ssh-worker).

Choose **Analyze scene** or **Analyze all**, edit the results and check the suggestions you want. Existing titles start unchecked. Select **Use checked titles**, then **Save menu**. Stop cancels analysis and keeps completed suggestions for review.

**Not enough evidence** means the model could not identify an activity. **No usable reply** means the model failed to return a valid title and explanation. Tapehouse retries an invalid reply once using the same pictures and transcript, then continues with the next scene. Select a missed scene and click **Analyze scene** to retry it individually. For automatic retries on an existing SSH worker, rerun the title helper installation in step 4 below while the worker is idle.

### Burn or restore an image

Use a writer that explicitly supports the media. For [Verbatim 100 GB M-DISC](https://www.verbatim-europe.com/en/product/43833?country=DK), check for both M-DISC and BDXL writing support. Try a rewritable disc in your specific standalone player before committing write-once media.

Open **each ISO** with the Windows burner button. Choose the drive, enable verification and confirm the burn. Label the discs with the tape name, format and sequence number. Burn the image as a disc image. Copying the ISO file onto a data disc will not produce a playable Blu-ray. Keep another independent copy of important recordings.

For multi-disc archives, copy every volume in one set into one new folder on a computer. Repeated instructions and manifests in the same set are identical. For a multi-tape archive, open PowerShell in each **Tape-001**, **Tape-002** and subsequent tape folder. For a single tape, open PowerShell in the combined folder. Run `.\Restore.ps1`. It combines split files, checks SHA-256 and recreates the clip folder for the library. Allow extra space for the reassembled recording and clip copies. Choose the restored folder's parent as the library folder. Watch samples from the restored original and the player disc.

## Optional SSH worker

Use this option to move picture restoration to another Linux machine or VM. The Windows PC handles capture, audio and assembly. Frames travel over SSH with lossless compression when it reduces the payload. Both computers must stay awake and a fast local network helps. The worker uses CPU encoding and temporary space in `/dev/shm`.

1. Set up OpenSSH key access and verify the host identity. Install `uv`, FFmpeg and ffprobe on the Linux host. For AI, first install the models on Windows. OpenVINO uses the first available GPU or falls back to its CPU device if no GPU is listed. Set `openvino_device` to a specific available device such as `CPU` or `GPU.0` to override this.
2. Copy `tapehouse.local.example.json` to `tapehouse.local.json`, set `ssh_host` to your SSH alias or `user@host`, and restart Tapehouse. Existing `b70_host` settings still work. Git ignores this local file.
3. From PowerShell in the project folder, run `.venv\Scripts\python.exe b70.py install` with no active jobs. Repeat for model or dependency changes. Select **SSH worker** in the header before recording or restoring. To switch processors, pause, wait for a checkpoint, change processor and resume from Library.
4. For speech-assisted titles, make sure the worker has `curl` and `flock` (from util-linux). Run `.venv\Scripts\python.exe title_ai.py install` from Windows. The helper downloads its speech model separately. Run a vision server on the worker's loopback interface at `vision_port` (default 8080) with `/props`, `/v1/models` and `/v1/chat/completions` enabled.

Before starting or resuming a restoration or preview, Tapehouse checks the installed worker code. If the versions differ, it automatically syncs the Python files from this PC over SSH and verifies them before sending frames. If another restoration or title analysis is using the worker, Tapehouse leaves the code alone. Retry when the worker is idle.

## Local setup and tests

Built with Python, PySide6, pywin32, FFmpeg and [bdmvkit](https://github.com/kajisho5/bdmvkit). Video images use HDMV navigation and UDF 2.50.

To rebuild after moving the project, install Python and FFmpeg with DirectShow on PATH and run **python setup_local.py** from this directory. Recreate the isolated environment if its interpreter location changed. Machine settings in `tapehouse.local.json` and recordings stay outside Git.

Run the tests from PowerShell. The integration test uses a temporary library and synthetic footage. With 7-Zip installed at its standard location it also extracts the images, runs the restore script and probes the authored stream.

~~~powershell
$env:TAPEHOUSE_INTEGRATION = '1'
.\.venv\Scripts\python.exe -m unittest -v
~~~

## License

Tapehouse is licensed under the [GNU General Public License v3.0](LICENSE).

Model weights are downloaded separately. [2x VHS2HD RealPLKSR](https://openmodeldb.info/models/2x-VHS2HD) by asterixcool (starinspace) and [kortique’s Photoview-AI ONNX conversion](https://huggingface.co/kortique/photoview-ai-models) use [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The installer renames the input tensor and converts the model to FP16. The adapted weights retain the same license.
