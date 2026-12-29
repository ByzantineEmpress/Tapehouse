# Tapehouse

A local Windows VHS recorder for a VCR, HDMI converter and USB capture card. The app keeps one continuous original, creates cleaned clips, and builds separate archive and Blu-ray Video images.

## Get started

1. Install Python 3.14, [FFmpeg and ffprobe](https://ffmpeg.org/download.html) with DirectShow support, and [7-Zip](https://www.7-zip.org/) in its default location. Put Python and FFmpeg on `PATH`.
2. Clone this repository or download and extract its ZIP. Double-click **Tapehouse.cmd**. The first launch creates a private `.venv`, downloads the required local AI models, and creates **Tapehouse.lnk** for later launches. Model preparation can take a while and needs disk space.
3. Select **Demo tape** to try the app without capture hardware. For real tapes, connect a VCR through an HDMI converter and a DirectShow USB capture device. Choose your own video and audio inputs in the app.

**This PC** is the default processor. The optional B70 path requires your own VM; scene title suggestions also need a local vision server on that VM. See [Optional B70 VM](#optional-b70-vm). Tapehouse does not connect to someone else's VM or upload footage to a cloud service.

![Capture screen](Capture.png)

## Try it without a tape

Double-click **Tapehouse.cmd**, choose **Demo tape** under Video input, and click **Start recording**. After about 20 seconds of capture plus processing time, the Library opens with two clips and a continuous original. The demo uses a generated test pattern, a quiet tone and a shortened stop timer. Select your capture card before using a real tape.

## Optional B70 VM

Most users can leave the processor set to **This PC**. To use an Intel Arc Pro B70 in a Linux VM, copy `tapehouse.local.example.json` to `tapehouse.local.json` and set `b70_host` to your own SSH host or `user@host`. That local file is ignored by Git. `vision_port` defaults to 8080 and is used only for optional scene title suggestions; the vision server must run on the VM's loopback interface and provide the `/props`, `/v1/models`, and `/v1/chat/completions` endpoints. Restart Tapehouse after editing the file. Without a configured host, the B70 processor and title suggestion controls are unavailable.

The VM needs an Intel Arc Pro B70 with an OpenVINO capable driver, fish shell, `uv`, FFmpeg, ffprobe, and an SSH account reachable with an existing key and verified host identity. From the project folder, run `.venv\Scripts\python.exe b70.py install` while no job is running. For scene title suggestions, also run `.venv\Scripts\python.exe title_ai.py install`. The installers place workers under `~/.local/share/tapehouse` on your VM and download the optional speech model there.

### Gaming while Tapehouse runs

Choose **B70 VM** in the header before recording or restoring a tape. Tapehouse remembers your selection. For a job already running, click **Pause**, wait for the saved checkpoint, switch the processor, then choose **Library → Resume**. To return to local processing, select **This PC** the same way.

* **B70 VM** uses CPU H.264 and FLAC for capture on Windows. The card and live preview work even if the VM is offline. After capture, Windows handles audio cleanup, decoding, resizing and final assembly. The VM runs the picture filters, OpenVINO AI models on the Intel Arc Pro B70 and H.264 encoding on its CPU. The NVIDIA encoder and DirectML are skipped. Gaming and restoration still share CPU and memory resources on the host.
* Video frames travel over SSH to your local VM. The worker uses temporary memory for one encoded segment at a time. The original, audio, library and saved progress stay on Windows. The local AI server remains loaded and may share GPU time. Both the PC and VM must stay awake during restoration.
* Tapehouse verifies the returned segments before updating the checkpoint, normally every 100 frames. If the VM disconnects, select **Resume** after reconnecting or use **This PC**. A short comparison preview can be regenerated. **This PC** uses DirectML for AI and NVIDIA encoding when available.
* During AI restoration the VM prepares the next frame and finishes the preceding one while the B70 runs the neural networks. It keeps every frame in order. The time left in the current clip is separate from the batch estimate, which uses the measured processing rate after 50 frames. Both estimates reset on resume and can change with system load or footage.

The worker uses the configured SSH account and verified host identity. No separate network service is required for restoration. To reinstall after changing worker code or models, run `.venv\Scripts\python.exe b70.py install` when no job is running.

## First tape

1. Connect the VCR to the HDMI converter and feed its HDMI output to the capture card. Close other programs using the card.
2. Click the free-space indicator at the top right to choose a recording folder. The default is **Videos\Tapehouse**. Use a local drive with ample free space. Changing the folder switches the library without moving previous recordings.
3. Select your capture card's video and audio inputs. Match the capture format to the converter. Start with **720p at 59.94 fps** for a 720p NTSC converter or **720p at 50 fps** for 720p PAL. The app expects progressive output.
4. Click **Start preview** and check framing and the audio meter. Preview shows five frames per second and does not play sound through your speakers. If the picture looks stretched horizontally, enable 4:3 correction under Recording and cleanup. Leave it off when the converter adds side bars. Check whether the preview badge recognizes your VCR's blank blue signal.
5. Rewind. Add a name or notes if you like. Click **Start recording**, wait for the timer or **Waiting for picture**, then press Play on the VCR. Switching from preview reopens the capture card. Start recording first to keep the beginning of the tape.
6. Record one minute of representative footage. Click **Stop recording**. Check speech sync, motion, framing and audio on both copies. Check space before capturing a full tape. At Balanced quality, budget about 4.4 GB per hour for the 1080p original and roughly 3.3 GB per hour for the restored video. Leave extra space for disc images. Actual sizes depend on the tape.
7. Once satisfied, rewind and record the full tape. A fresh folder is created for each capture. Stay nearby for the first tape. The software cannot operate the VCR transport.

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

- **Original.mkv** keeps the continuous input with no restoration filters. **This PC** uses 10-bit HEVC through NVIDIA NVENC when available, with H.264 software fallback. **B70 VM** uses software H.264. FLAC compresses the input audio without discarding samples. Existing FFV1 recordings still work.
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

**AI restoration** uses a local [DRUNet denoiser](https://github.com/cszn/DPIR) and compares neighboring frames using optical flow. It targets alternating line patterns, short horizontal shifts, dropout streaks and color noise. New restorations and previews process the picture at the captured height. A 1920×1080 input stays at 1920×1080 for picture repair, or 1440×1080 with 4:3 correction enabled. The optional detail model uses a smaller copy to estimate texture and blends that detail into the full-size picture. Existing checkpoints keep their original working size. Full-resolution processing can take longer, and the Blu-ray Video export remains 720p.

Mild softening is possible. Full-frame tearing, missing fields or severe tracking damage may require a better playback signal or a time base corrector before capture. **Fast restoration** keeps motion and line repair with a lighter filter. **No picture filters** skips picture repair. Select a small bottom trim only for persistent tracking noise along the bottom edge.

**Gentle** hiss reduction estimates steady noise across frequency bands. It limits attenuation to 6 dB and backs off for tonal sounds and short attacks. **Moderate** allows up to 9 dB. There is no voice isolation, noise gate or automatic volume boost. Sounds buried in hiss may still be affected. Compare with **Off** using previews before processing a valuable tape.

## Create a Blu-ray

Choose a finished tape in Library and click **Create disc**. Select an output folder on a drive with room for the images and temporary files.

The **Disc burner** panel checks the connected drive and Windows recording access separately. Click **Refresh** after connecting a drive or inserting media. If Windows denies write access, ISO creation still works. The Windows account needs write access to the optical device for the burner to recognize it. Tapehouse opens the Windows burner with your ordinary permissions. Opening an ISO never starts a burn.

For the [ASUS BW-16D1X-U](https://www.asus.com/us/motherboards-components/optical-drives/external-blu-ray-drive/bw-16d1x-u/techspec/), ASUS specifies 4× single-layer BD-R M-DISC writing. Its table lists triple-layer BD-R separately, so confirm the specific 100 GB M-DISC media with ASUS before buying a pack.

| Format | Contents | Capacities |
| --- | --- | --- |
| Archive | UDF data images with original, cleaned clips, metadata, checksums and restore script | 25, 50 or 100 GB |
| Blu-ray Video | Restored clips in 720p with stereo AC-3, interactive menus and a chapter for each selected clip | 25 or 50 GB |
| Two Blu-ray discs | Originals.iso and Restored.iso with matching menus, scene order and chapter starts | 25 or 50 GB per disc |

### Design and preview a video menu

1. Choose **Blu-ray Video** or **Two Blu-ray discs**. Check the clips you want, then click **Menu & preview**. Every new video disc gets a menu, even if you skip the editor.
2. Set the disc title and choose Midnight, Evergreen or Plum. **Choose photo** fits a local picture to the 16:9 background. **Reset** returns to the first selected scene. Both discs use thumbnails from the restored clips.
3. Under **Scene details**, pick a scene and click **Review & choose thumbnail**. Click any of the eight pictures to jump through a long scene. Press **Play** to listen for clues, then type a scene title and optional date or occasion while watching. **Next untitled** jumps to the next scene that still needs a name.
4. Drag the timeline or click **Freeze frame** during playback. For long clips, change **Whole scene** to **1 minute** or **10 seconds** to zoom the timeline and pictures around the current frame. Use **← Frame** and **Frame →** to step one frame at a time. The arrow keys also work with the timeline focused. Click **Use this frame** to update the small picture on the left. **Show current thumbnail** returns to your choice. The lower **Reset** restores the automatic picture. The video selector switches playback between versions for a two-disc set. Still pictures always come from the restored clip so both menus match.
5. Click **Back** to see the updated menu. Use the mouse, on-screen controls, or click the preview and use arrow keys and Enter. **Play All** plays the clips in order. **Scene Selection** shows up to six clips per page. Selecting a scene plays only that scene and returns to its page. In the preview, Space pauses, Backspace goes back and M opens the top menu. On the disc use the player's Top Menu command or the on-screen Back button. Physical return keys vary by player.
6. Click **Save menu**, then create the images. Tapehouse stores the design, scene labels, thumbnail frame numbers and a fitted copy of your chosen photo in **DiscMenu.json** in the tape folder. Scene choices follow the original time ranges when restored clips are regenerated. Back up this settings file separately if you want to edit the menu again after restoring a data archive. Saved menu changes apply when you create new images.

The preview plays local source files. Actual playback depends on the player. Open the finished ISO in a Blu-ray player with menus enabled or try a BD-RE first. Opening a single M2TS stream bypasses navigation.

### Suggest scene titles on the B70

Open **Menu & preview → Suggest titles · B70**. Pick a row and click **Analyze scene**, or choose **Analyze all** for the clips included on this disc. You can optionally include the tape title and notes for context. Select a row to see the clues behind the suggestion. Edit the wording and check the titles you want. Existing titles start unchecked. Click **Use checked titles**, then **Save menu** in the main editor. Both video discs use these titles. **Stop** cancels the current analysis and leaves completed suggestions available for review.

For each restored clip, Tapehouse sends 5–16 pictures spread over the scene and the audio track in mono over the verified SSH connection to the local VM. The VM transcribes the audio with faster-whisper on its CPU, then sends the pictures and time-stamped speech to the local vision model on the configured port. Long transcripts are sampled across the clip. Suggestions can miss brief events or misinterpret tape noise. Check the footage before accepting a title. The helper keeps media and transcripts in memory and uses no cloud inference. The local model server has its own logging and caching settings.

This optional feature runs on demand and needs the B70 vision service online. It never starts or switches the model itself. For a new installation, run `.venv\Scripts\python.exe title_ai.py install` from the project folder to install the separate helper and download its speech model on the VM. This leaves the restoration environment untouched.

Use a writer that explicitly supports the media. For [Verbatim 100 GB M-DISC](https://www.verbatim-europe.com/en/product/43833?country=DK), check for both M-DISC and BDXL writing support. Try a rewritable disc in your specific standalone player before committing write-once media.

Open **each ISO** with the Windows burner button. Choose the drive, enable verification and confirm the burn. Label the discs with the tape name, format and sequence number. Burn the image as a disc image. Copying the ISO file onto a data disc will not produce a playable Blu-ray. Keep another independent copy of important recordings.

For multi-disc archives, copy every volume in one set into one new folder on a computer. Repeated instructions and manifests in the same set are identical. Open PowerShell there and run `.\Restore.ps1`. It combines split files, checks SHA-256 and recreates the clip folder for the library. Allow extra space for the reassembled recording and clip copies. Choose the restored folder's parent as the library folder. Watch samples from the restored original and the player disc.

## Local setup and tests

Built with Windows, Python 3.14, PySide6, pywin32, [FFmpeg and ffprobe](https://ffmpeg.org/ffmpeg-devices.html#dshow), Windows IMAPI, Pillow and [bdmvkit](https://github.com/kajisho5/bdmvkit). Video images use HDMV navigation and UDF 2.50. Setup downloads Python dependencies and the [vs-mlrt DPIR model package](https://github.com/AmusementClub/vs-mlrt/releases/tag/model-20211209). It checks package hashes and prepares a half-precision ONNX model for DirectML. Install 7-Zip in its default location for the first model setup. No cloud AI or footage upload is involved.

To rebuild after moving the project, install Python and FFmpeg with DirectShow on PATH and run **python setup_local.py** from this directory. Recreate the isolated environment if its interpreter location changed. Machine settings in `tapehouse.local.json` and recordings stay outside Git.

Run the tests from PowerShell. The integration test uses a temporary library and synthetic footage. With 7-Zip installed at its standard location it also extracts the images, runs the restore script and probes the authored stream.

~~~powershell
$env:TAPEHOUSE_INTEGRATION = '1'
.\.venv\Scripts\python.exe -m unittest -v
~~~

## License

Tapehouse is licensed under the [GNU General Public License v3.0](LICENSE).
