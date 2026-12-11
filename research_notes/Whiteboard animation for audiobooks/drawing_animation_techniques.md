# Drawing-animation techniques for whiteboard / hand-drawn "draw-on" explainer video (Python, offline, desktop)

Scope note: research done 2026-12-11 with ~18 web searches/fetches. Many vendor pricing figures come from third-party aggregators that disagree with each other; flagged where so. Statements marked "(general knowledge)" in Inferences are not sourced from this session and should be verified by benchmark.

## 1. How commercial whiteboard tools create the draw-on effect (and prices / asset licences)

### Takeaway
Commercial tools use two mechanisms: (a) true SVG stroke drawing, where the hand follows each vector stroke path, and (b) for raster JPG/PNG, a "reveal" in which an invisible (zero-opacity) thick stroke path is traced and acts as a mask uncovering the bitmap underneath; the hand sprite is pinned to the current tip of that path. Prices are subscription-based (roughly $20-$100+/month), and stock assets are typically licensed for use only inside the tool.

### Cited Findings
- VideoScribe uses the SVG stroke as the guide for the hand to follow, and "will trace over the invisible line to reveal the image beneath" — [VideoScribe help forum: best way to make SVGs that draw properly](https://help.videoscribe.co/support/discussions/topics/1000070696)
- Recommended VideoScribe workaround for fills/brush art/JPGs: draw a basic stroked path (stroke width > 0) over the artwork, set it to zero opacity, and make it thick enough to cover the image fully; this works with an embedded JPG without vectorising it — [VideoScribe help forum](https://help.videoscribe.co/support/discussions/topics/1000070696); [Making an existing SVG draw better](https://help.videoscribe.co/support/discussions/topics/11000021890)
- Brush/calligraphy strokes make VideoScribe draw the *outline* of the stroke rather than a single line ("hand is tracing around stroke, rather than following stroke"); a hand-drawn SVG generally draws better than an auto-traced JPG — [VideoScribe forum: hand tracing around stroke](https://help.videoscribe.co/support/discussions/topics/11000005884); [Creating your own SVG images](https://help.videoscribe.co/knowledge/create-your-own-images)
- For SVGs VideoScribe offers Draw, Morph, Move In; for imported JPG/PNG it offers up to 6 drawing-style options (reveal styles) — [VideoScribe help forum](https://help.videoscribe.co/support/discussions/topics/1000070696)
- Embedded images, masks/clipping paths and glows may cause freezes/crashes in VideoScribe — [VideoScribe help forum](https://help.videoscribe.co/support/discussions/topics/1000070696)
- VideoScribe pricing: official page lists free trial, unlimited projects, 1080p, MP4 download, "save up to 65%" annual, but exact prices could not be read; third-party figures conflict: $42/month or $180/year (Tekpon), from $20.65/month plus $199 one-time (Capterra), $9.44/month billed yearly (SpotSaas, May 2026) — [VideoScribe pricing](https://www.videoscribe.co/pricing/); [Tekpon](https://tekpon.com/software/videoscribe/pricing/); [Capterra](https://www.capterra.com/p/182209/VideoScribe/pricing/); [SpotSaas](https://www.spotsaas.com/product/videoscribe/pricing)
- Doodly: stock images are "royalty-free for you to use within the software" while a member; pre-loaded components cannot be downloaded or used outside Doodly; users keep ownership of uploaded images — [Doodly image policy (Voomly support)](https://support.voomly.com/en/articles/12735856-doodly-what-is-doodly-s-image-policy)
- Doodly price: Standard $39/month monthly or $20/month annual (Tekpon); Enterprise $79/month (Capterra); a Voomly sales page claims Enterprise gives "commercial rights to any videos you create" (unverified upsell page) — [Tekpon](https://tekpon.com/reviews/doodly/pricing); [Capterra](https://www.capterra.com/p/228844/Doodly/pricing/); [Voomly pricing page](https://www.voomly.com/kr-pricing-page)
- Vyond: commonly cited Starter ~$99/month or $699/year; other aggregators give different figures; Enterprise/Agency annual-only, sales-quoted; no free tier advertised — [Teachfloor Vyond pricing](https://www.teachfloor.com/blog/vyond-pricing); [PricingSaaS](https://pricingsaas.com/companies/vyond); [Vyond Pricing Update FAQ](https://help.vyond.com/hc/en-us/articles/35670407641364-Pricing-Update-FAQ)

### Inferences
- The VideoScribe "invisible thick stroke over a raster" trick is exactly a stroke-shaped alpha mask: mask = rasterise(partial path, width=W); frame = blend(paper, image, mask). This is trivially reproducible in numpy/OpenCV and is the most robust technique for AI-generated raster images (no vectorisation needed).
- Core building blocks of all tools: (1) per-element ordering, (2) per-element path or mask progression, (3) hand sprite anchored at the tip, (4) camera move between elements on a large canvas, (5) optional colour fill after line pass.
- Commercial-tool asset libraries are not a useful source of assets for a bundled app (licences are in-tool only); generating own images locally sidesteps this.

### Gaps
- Animaker and Renderforest technique/pricing were not researched (call budget); VideoScribe's exact current price and commercial-use clause were not readable from the official page.
- Internal rendering details of Vyond/Doodly (e.g. whether Doodly reveal uses path masks vs tiles) are not documented publicly.

## 2. Open-source "image to whiteboard drawing animation" projects

### Takeaway
There is a healthy 2024-2026 crop of Python/OpenCV projects. Three algorithm families exist: grid/tile reveal (split image into NxN cells containing ink, visit cells in nearest-neighbour order, paste cell + hand), skeleton/stroke tracing (threshold -> Zhang-Suen thinning -> trace 8-connected strokes -> order -> reveal along strokes), and element-aware planners (connected components + text detection + containment ordering). The best-documented MIT options are masihsultani/whiteboard-animator (element-aware, skeleton reveal, audio-length fitting) and cuongtobi/draw-animation (skeleton + grid modes, hand PNG with tip anchor).

### Cited Findings
- **masihsultani/whiteboard-animator** (MIT, pip-installable, PyPI `whiteboard-animator` 0.1.0): finds connected ink blobs; bundled CRAFT text detector (ONNX, ~83 MB, MIT) marks text blobs so words are "written"; orders elements like a person (containers before contents, shapes before labels, text in reading order); each element's time slot scales with sqrt(area); strokes revealed along their skeleton from an endpoint; closed outlines get one travelling front; fills get outline pass then angled sweep or bristled brush strokes; junction line art split into sequential pen paths; CPU only, "about a second per scene"; Python 3.10+, ffmpeg/libx264, OpenCV; images >1280px longest side are downscaled; presets 20-24 fps; `--audio` fits drawing inside narration length and holds last frame; exact cue times via Python API `start`/`end`; optional Gemini `--detect-regions` (the only cloud part); no hand sprite (listed as wanted contribution); no camera moves; only 7 commits (young project) — [GitHub masihsultani/whiteboard-animator](https://github.com/masihsultani/whiteboard-animator); [PyPI](https://pypi.org/project/whiteboard-animator/0.1.0/); [HN Showcase](https://hnshowcase.com/post/49628837/open-source-whiteboard-animator-running-locally)
- **cuongtobi/draw-animation** (licence not stated on page; 34 commits): adaptive threshold to extract dark line work; *skeleton mode*: Zhang-Suen thinning -> 1 px skeleton -> 8-neighbour stroke tracing -> resample + Chaikin smoothing -> nearest-stroke ordering, pen lifts between strokes (no fake connectors), falls back to grid mode; *grid mode*: links connected grid cells into continuous DFS paths, more tolerant of noisy/dense images; reveals only line pixels along the path, then a colour wipe, then hold; optional hand PNG with height and normalised tip-anchor X/Y (near-white treated as background), else procedural hand/pen; tkinter UI; OpenCV `mp4v` output; dense photo textures render slower — [GitHub cuongtobi/draw-animation](https://github.com/cuongtobi/draw-animation)
- **daslearning-org/image-to-animation-offline** (MIT, 106 commits, Kivy/KivyMD, runs on Android/Windows/Linux/Mac/iOS): NumPy + OpenCV backbone; seconds-to-minutes per image depending on device; architecture docs "To be added" — [GitHub daslearning-org/image-to-animation-offline](https://github.com/daslearning-org/image-to-animation-offline)
- **sujay46/whiteboard**: depends only on OpenCV and NumPy; accepts a single image or cumulative step images — [GitHub sujay46/whiteboard](https://github.com/sujay46/whiteboard)
- **geeklee/srt-whiteboard-animation**: MIT-licensed "skill pack" converting SRT subtitles into whiteboard hand-drawn videos using a grid-based drawing approach — [HelloGitHub listing](https://hellogithub.com/en/repository/geeklee/srt-whiteboard-animation)
- **letuandat131/whiteboard-animation-vi** (CC0 for original code; third-party parts keep their licences; hand images/demo art/model weights excluded): builds on geeklee grid approach; multiscale line extraction + small-component cleanup; colouring groups similar colours in Lab space, split by ink boundaries, revealed by brush strokes keeping original shading; foreground colour groups ordered by first occurrence from top, route refinement to shorten travel; eased movement and pen lifts; default draw/hold split 70/30, ink/fill 45/55 within draw; separate drawing and colouring hand assets with wrist/finger/shadow motion; MP4 + JSON render report; heavy deps: PyTorch 2.8, Gradio, ~204 MB ISNet anime-seg checkpoint, optional NVENC — [README](https://raw.githubusercontent.com/letuandat131/whiteboard-animation-vi/main/README.md)
- A Chinese whiteboard-animation skill script uses `SPLIT_LEN = 10` (grid cell edge in px; smaller = finer drawing but more compute) and a `drawing-hand.png` asset — [skillselion: yangagent whiteboard-animation-skill](https://skillselion.com/skills/yangagent/whiteboard-animation-skill/whiteboard-animation)

### Inferences
- For AI-generated illustrations (lots of shading), the grid/tile reveal is the most robust baseline; skeleton tracing gives a far more convincing "pen" look on clean line art. A hybrid (skeleton pass for lines, then brush/sweep colour pass) — as both masihsultani and letuandat do — is the current state of the art in open source.
- Steering the local image model toward "black ink line art on white, flat colours" will greatly improve the skeleton-based results (masihsultani explicitly says photos/gradients are unsupported).
- Because masihsultani is MIT and CPU-only, it is the best candidate to vendor/fork; its missing hand sprite and camera can be added from cuongtobi's tip-anchor approach.

### Gaps
- Last-commit dates were not visible on any fetched GitHub page; maintenance status could not be confirmed beyond commit counts. cuongtobi licence unknown.
- No independent quality comparison or timing benchmarks found for any of these projects.
- The windytan.com "Animated line drawings with OpenCV" (2017) blog could not be fetched (host blocked).

## 3. Vectorising images into strokes, ordering, and rendering partial paths

### Takeaway
Potrace and vtracer produce *outline* (filled-shape) vectors, which animate badly (the hand traces around both sides of each line); single-line "pen" strokes need centerline tracing — AutoTrace `-centerline` (GPL CLI) or, more practically in Python, threshold + skeletonisation (Zhang-Suen) + pixel-chain tracing + smoothing. vtracer is MIT and pip-installable; potrace and AutoTrace are GPL, which matters for a bundled closed/permissively-licensed app (call as external process or avoid).

### Cited Findings
- Potrace FAQ: centerline tracing needs quite different algorithms than outline tracing; points to AutoTrace — [Potrace FAQ](https://potrace.sourceforge.net/faq.html); Potrace "is not designed to do centerline tracing" — [Launchpad Inkscape bug](https://bugs.launchpad.net/inkscape/+bug/170537/comments/5)
- Inkscape's centerline trace uses `autotrace -centerline` with an optimal threshold — [inkscape-centerline-trace](https://github.com/fablabnbg/inkscape-centerline-trace)
- AutoTrace is GPL v2-or-later; `-centerline` traces an object's centerline instead of outline — [AutoTrace GitHub](https://github.com/autotrace/autotrace); [autotrace man page](https://dyn.manpages.debian.org/testing/autotrace/autotrace.1.en.html)
- Potrace is GPL v2+; pypotrace bindings GPL; `potracer` is a pure-Python port (no compilation) — [Potrace README](https://potrace.sourceforge.net/README); [pypotrace PyPI](https://pypi.org/project/pypotrace/0.1.3); [potracer PyPI](https://pypi.org/project/potracer)
- vtracer: handles colour images, linear-time pipeline skipping Potrace's optimal polygon search; Python package MIT (Rust crate MIT/Apache-2.0); `pip install vtracer`; stable 0.6.x on PyPI, 1.0.0 alpha — [vtracer GitHub](https://github.com/visioncortex/vtracer); [vtracer PyPI](https://pypi.org/project/vtracer/); [docs.rs pyproject](https://docs.rs/crate/vtracer/0.6.1/source/pyproject.toml)
- Skeleton approach in practice: Zhang-Suen thinning -> 8-neighbour tracing -> resample + Chaikin smoothing -> nearest-stroke ordering with pen lifts — [cuongtobi/draw-animation](https://github.com/cuongtobi/draw-animation)
- Ordering heuristics used in practice: containers before contents, shapes before labels, text in reading order, time ∝ sqrt(area) — [masihsultani/whiteboard-animator](https://github.com/masihsultani/whiteboard-animator); colour group by first occurrence from top + travel-shortening route refinement — [whiteboard-animation-vi](https://raw.githubusercontent.com/letuandat131/whiteboard-animation-vi/main/README.md)
- No direct benchmark of skia-python vs pycairo for 1080p frame rendering was found; anecdotally Skia is faster than Cairo and many projects switched to it; skia-python is a pybind11 binding on PyPI — [wxPython forum Skia vs Cairo](https://discuss.wxpython.org/t/skia-vs-cairo-for-wxpython/35271); [skia-python](https://github.com/kyamagu/skia-python); Cairo is LGPL-2.1/MPL-1.1 — [Wikipedia Cairo](https://en.wikipedia.org/wiki/Cairo_(graphics))

### Inferences
- Recommended stroke pipeline for the app (permissive licences only): OpenCV adaptive threshold -> `skimage.morphology.skeletonize` or `cv2.ximgproc.thinning` (Zhang-Suen) -> trace pixel chains splitting at junctions -> RDP/Chaikin smoothing -> order by (semantic region, then greedy nearest-endpoint TSP with 2-opt) -> each stroke gets duration ∝ length.
- Rendering partial strokes: the cheapest method is not to re-render vectors each frame but to *accumulate*: each frame draw only the new segment(s) of the current stroke as a thick line into a uint8 reveal mask (`cv2.polylines`/`cv2.line` with width ~1.5-3x the ink width), then `frame = paper*(1-m) + image*m`. This is O(new pixels) per frame plus one full-frame blend, so 1080p at 30 fps should be real-time or faster on CPU (general knowledge; benchmark). svgpathtools/cairo/skia are only needed if the source is SVG; svgpathtools `.point(t)`/`.length()` lets you cut paths by arc length.
- Revealing the original raster through a stroke mask (rather than drawing synthetic lines) preserves the image model's line quality exactly and makes the final frame identical to the source image.

### Gaps
- No measured fps figures for skia-python / pycairo / OpenCV mask-reveal at 1920x1080 were found; needs a local benchmark.
- Licence of `opencv-contrib` thinning (Apache-2.0 in OpenCV 4.5+) and scikit-image (BSD-3) not re-verified this session.

## 4. Programmatic animation frameworks (Manim, Motion Canvas, Remotion, Lottie, Rive, Blender)

### Takeaway
All frameworks implement draw-on the same way: animate a stroke's trim/"end" fraction (0->1) over a vector path. Manim (MIT, Python) is the closest fit but pulls in Cairo/Pango/LaTeX-optional and is heavyweight for bundling; Motion Canvas and Remotion are TypeScript/Node (Remotion requires a paid company licence above 3 people); Lottie trim paths are a good export format but need a renderer; Blender Grease Pencil Build modifier is powerful but a huge GPL dependency. For a PySide6 app, a custom numpy/OpenCV renderer is the most bundle-friendly.

### Cited Findings
- Manim Community `DrawBorderThenFill` draws a shape's outline then reveals the fill; `Create` draws stroke progressively — [Manim docs DrawBorderThenFill](https://docs.manim.community/en/stable/reference/manim.animation.creation.DrawBorderThenFill.html)
- Manim Community is MIT; 3b1b manim MIT; 3b1b version uses OpenGL/GLSL, needs FFmpeg, OpenGL, optional LaTeX; Community has Cairo (2D) and OpenGL renderers — [3b1b/manim](https://github.com/3b1b/manim); [tessl manim summary](https://tessl.io/registry/tessl/pypi-manim)
- SVGMobject can be loaded and animated; a 2023 user report says `Write` fails with SVGMobject on the OpenGL renderer while `Create` works — [Manim SVGMobject source](https://docs.manim.community/en/stable/_modules/manim/mobject/svg/svg_mobject.html); [r/manim thread](https://axebps-redlib.hf.space/r/manim/comments/1574rlj/svgmobject_cant_have_a_write_applied_to_it_any)
- Motion Canvas (TypeScript, generator-based) animates strokes via the `end` property, e.g. `yield* line().end(1, 1)`; Spline needs `lineWidth` and `stroke` set — [Motion Canvas Spline docs](https://motioncanvas.io/docs/spline/); [Motion Canvas Path docs](https://motioncanvas.io/docs/path/); [slama.dev Motion Canvas](https://slama.dev/motion-canvas/groups-animations-signals-effects/)
- Remotion: free for individuals and companies up to 3 people; Company licence "Remotion for Creators" $25/seat/month, "Remotion for Automators" $0.01/render with $100/month minimum; Enterprise from $500/month — [Remotion terms](https://www.remotion.dev/docs/terms); [Remotion licensing](https://www.remotion.pro/pricing)
- Lottie trim paths: `s`/`e` 0-100 along the path; python-lottie supports Trim Path (individually and simultaneously) — [Lottie docs shapes](https://lottiefiles.github.io/lottie-docs/shapes/); [python-lottie](https://mattbas.gitlab.io/python-lottie/index.html)
- Blender Grease Pencil Build modifier makes strokes appear/disappear over a frame range ("animating lines being drawn"), with Sequential/Concurrent modes and Grow/Shrink; Line Art modifier generates strokes from 3D scenes and can be baked; API class renamed across versions (`LineartGpencilModifier` 3.x -> `GreasePencilLineartModifier` 4.x/5.x) — [Blender manual Build modifier](https://docs.blender.org/manual/de/4.2/grease_pencil/modifiers/generate/build.html); [Line Art modifier](https://docs.blender.org/manual/en/dev/grease_pencil/modifiers/generate/line_art.html); [bpy API 5.1](https://docs.blender.org/api/5.1/bpy.types.GreasePencilLineartModifier.html)

### Inferences
- Manim could be used as a library for SVG-based scenes, but its scene/camera model and dependency set (pycairo, manimpango, optional LaTeX) add install friction to a PyInstaller-bundled PySide6 app; it does not natively do raster "reveal through mask" or hand sprites.
- Remotion/Motion Canvas require bundling Node + Chromium (Remotion renders via headless Chrome) — impractical for a Python desktop app (general knowledge).
- Rive is an editor + runtime aimed at interactive apps; no Python renderer is known (general knowledge, not researched).
- The universal "trim path end 0->1" model maps directly to the custom approach: per stroke, t = clamp((now - start)/duration), reveal the first t·length of the path.

### Gaps
- Rive was not researched. Manim Community's current release/last-commit date and exact runtime dependency list not verified. Motion Canvas licence (believed MIT) not confirmed from the repo this session.

## 5. Pipeline to video (ffmpeg piping, hand sprite, camera, colouring)

### Takeaway
Render frames as numpy arrays and pipe raw RGB/BGR bytes to an ffmpeg subprocess (`-f rawvideo -pix_fmt rgb24 -s 1920x1080 -r 30 -i -`), encoding with libx264; existing projects use 20-30 fps, hold the finished frame, then colour. Hand sprite = RGBA PNG alpha-composited each frame with a defined tip anchor at the current stroke point; camera = crop/scale a window from a large canvas with eased interpolation.

### Cited Findings
- Projects export MP4 via ffmpeg/libx264 (masihsultani presets: 20 fps/500k, 24 fps/1500k, 24 fps/3000k) or OpenCV `mp4v` (cuongtobi) — [masihsultani/whiteboard-animator](https://github.com/masihsultani/whiteboard-animator); [cuongtobi/draw-animation](https://github.com/cuongtobi/draw-animation)
- Hand overlay design: transparent PNG, configurable rendered height, normalised tip anchor X/Y aligned with current drawing point; near-white pixels treated as background for RGB PNGs — [cuongtobi/draw-animation](https://github.com/cuongtobi/draw-animation)
- Pen lifts between strokes, eased movement, separate drawing vs colouring hand assets with wrist/finger/shadow motion; draw/hold 70/30, ink/fill 45/55 — [whiteboard-animation-vi README](https://raw.githubusercontent.com/letuandat131/whiteboard-animation-vi/main/README.md)
- Colouring after drawing: colour wipe after line reveal (cuongtobi); Lab-space colour grouping revealed with brush strokes (letuandat); fills as outline pass then angled sweep / bristled brush strokes (masihsultani) — sources as above
- Optional NVENC via PyNvVideoCodec used by one project for GPU encoding — [whiteboard-animation-vi README](https://raw.githubusercontent.com/letuandat131/whiteboard-animation-vi/main/README.md)

### Inferences (general knowledge; verify by benchmark)
- At 1080p, one rgb24 frame is ~6.2 MB; libx264 `-preset veryfast` typically encodes 1080p faster than real-time on a modern multi-core CPU, so the bottleneck is usually the Python per-frame compositing. Keep a persistent canvas and only update dirty regions; write `frame.tobytes()` (or `memoryview`) to `proc.stdin`.
- Whiteboard content is mostly static white; x264 compresses it very efficiently, so `-crf 20-23` gives small files. Use `-pix_fmt yuv420p` for compatibility and mux narration audio in a second pass or via a second ffmpeg input.
- Camera: build each scene on a canvas larger than 1080p (e.g. 2-3x), compute a camera rect that follows the active element's bbox (with smoothing/ease-in-out), and `cv2.resize(canvas[y0:y1, x0:x1], (1920,1080), INTER_AREA)`; pan between scenes instead of hard cuts for the classic VideoScribe look.
- Hand sprite: offset slightly (rotation/jitter of a few px) and hide it during pen lifts or move it along a straight eased path to the next stroke start.

### Gaps
- No measured encoding-speed or end-to-end fps numbers were found for these pipelines in the sources consulted.

## 6. Syncing visuals with narration (word timestamps)

### Takeaway
The app already has word-level timestamps, so forced alignment is only needed for text without timestamps. Map each scene/beat to a time window [start of first word of the beat, start of next beat], and schedule drawing to finish before the window ends (e.g. 70% draw / 30% hold), with element durations weighted by stroke length or sqrt(area).

### Cited Findings
- masihsultani/whiteboard-animator's `--audio` mode fits the drawing inside the narration and holds the final frame; its pacing is estimated from annotation text and box area, not speech analysis, so it can drift; exact cue times need explicit `start`/`end` via the Python API — [masihsultani/whiteboard-animator](https://github.com/masihsultani/whiteboard-animator)
- Time per element ∝ sqrt(area) — [masihsultani/whiteboard-animator](https://github.com/masihsultani/whiteboard-animator); default draw/hold split 70/30 — [whiteboard-animation-vi](https://raw.githubusercontent.com/letuandat131/whiteboard-animation-vi/main/README.md)
- geeklee/srt-whiteboard-animation drives whiteboard videos from SRT subtitle timing — [HelloGitHub](https://hellogithub.com/en/repository/geeklee/srt-whiteboard-animation)
- WhisperX: VAD pre-segmentation, Whisper transcription, then forced alignment with a wav2vec2 phoneme model for word-level timestamps; words with characters missing from the alignment dictionary (e.g. currency numbers) get no timing; overlapping speech handled poorly — [WhisperX GitHub](https://github.com/m-bain/whisperx); [WhisperX paper arXiv 2303.00747](https://arxiv.org/abs/2303.00747v1)

### Inferences
- Since narration has word timestamps, sync can be exact: let the script/LLM tag each scene's key nouns ("cue words"); start drawing element k at the timestamp of its cue word (minus a small lead, ~0.2-0.4 s, so the drawing appears as the word is spoken), and set its duration = min(budget, gap to next cue) so it finishes before the next beat.
- Handle overruns by speeding strokes (cap at a max px/s) or dropping detail (skip tiny components) rather than letting the drawing spill into the next scene; handle underruns by a hold or slow camera drift.
- For words with no timestamp (numbers, symbols), interpolate from neighbours.

### Gaps
- WhisperX licence (believed BSD-2) not confirmed from the repo this session; stable-ts and aeneas returned no results in the search used.
