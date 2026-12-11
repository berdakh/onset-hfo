# AI tools for doodle / line-art / whiteboard illustrations and short animations (as of Dec 2026)

Research date: 11 December 2026. Network note: several aggregator sites (invideo.io, developersdigest.tech, dev.to) could not be fetched from this session, so some figures come from search-result snippets only and are flagged as such. Prices change often and should be checked on the vendor page before budgeting.

## 1. Local image models: licences, hardware, speed

### Takeaway
For a solo creator who earns money from videos, the clearest licences for local use are FLUX.2 [klein] 4B (Apache 2.0, about 13 GB VRAM, under 1 s per image on a good GPU), FLUX.1 [schnell] (Apache 2.0) and Qwen-Image (Apache 2.0, 20B, heavy). FLUX.2 [dev], FLUX.2 [klein] 9B and FLUX.1 [dev] use the FLUX Non-Commercial License. It is disputed whether you may sell images made with them. Apple Silicon works, but expect minutes per image, not seconds.

### Cited Findings
- FLUX.2 [klein] 4B is Apache 2.0, "fits in ~13GB VRAM", and runs on RTX 3090/4070 and above. It is a distilled 4-step model with "end-to-end inference in as low as under a second". One model handles both text-to-image and **multi-reference image editing**, which is useful for a consistent character (checked Dec 2026) — [Hugging Face model card](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B)
- FLUX.2 [klein] 9B and FLUX.2 [dev] use the FLUX Non-Commercial License. [dev] needs a commercial licence from Black Forest Labs for commercial use. FLUX.2 [pro]/[flex] are hosted only. The FLUX.2 VAE is Apache 2.0 — [BFL FLUX.2 docs](https://docs.bfl.ai/flux_2); [BFL klein page](https://bfl.ai/models/flux-2-klein); [VentureBeat on klein](https://venturebeat.com/technology/black-forest-labs-launches-open-source-flux-2-klein-to-generate-ai-images-in)
- It is disputed whether **outputs** from the non-commercial FLUX models can be sold. Some guides say yes, and others say this mixes up output rights with model-deployment rights. A Hugging Face discussion on klein 9B asks the same unresolved question — [HF discussion, FLUX.2-klein-9B #24](https://huggingface.co/black-forest-labs/FLUX.2-klein-9B/discussions/24); [klein 9B LICENSE.md mirror](https://huggingface.co/ModelsLab/FLUX.2-klein-9B/blob/main/LICENSE.md)
- FLUX.2 launched as a model family positioned against Google's Nano Banana — [VentureBeat](https://venturebeat.com/ai/black-forest-labs-launches-flux-2-ai-image-models-to-challenge-nano-banana)
- FLUX.1 [schnell] is Apache 2.0. "Schnell" is a FLUX.1 name, and there is no FLUX.2 [schnell] (search summary of BFL docs) — [BFL docs](https://docs.bfl.ai/flux_2)
- Qwen-Image: Apache 2.0, 20B parameters, released 4 Aug 2025. The Diffusers example uses 50 steps and goes up to about 1664×928 for 16:9. It can run on MPS (Apple) and falls back to float32 on CPU — [Hugging Face Qwen/Qwen-Image](https://huggingface.co/Qwen/Qwen-Image). A secondary review said Qwen-Image used a research-only licence. The official card contradicts this, so the review is wrong for this model — [DigitalOcean review](https://www.digitalocean.com/community/tutorials/image-generation-model-review)
- Qwen-Image on a Mac: an MLX guide on an M3 Max (128 GB) says 4-bit quantisation cuts memory from about 57 GB to 26 GB. The download is about 33–58 GB — [Simon Willison, Aug 2025](https://simonwillison.net/2025/Aug/11/qwen-image-mps/); [localaimaster Mac guide](https://localaimaster.com/blog/local-image-generation-mac)
- Z-Image Turbo (Alibaba Tongyi, 6B): most sources say Apache 2.0, but one review says the card lists RAIL++-M. It fits in 16 GB, or reportedly 8 GB in FP8. With MLX 4-bit at 1024×1024 and 9 steps, it takes about 150 s on an M3 Pro 18 GB and about 240 s on an M4 16 GB (community benchmark) — [mlx-community/Z-Image-Turbo-bf16](https://huggingface.co/mlx-community/Z-Image-Turbo-bf16); [tech-insider setup guide](https://tech-insider.org/z-image-turbo-local-setup-2026); [OminiX-MLX docs](https://www.mintlify.com/OminiX-ai/OminiX-MLX/image/overview)
- HiDream-O1-Image is listed as MIT-licensed with about 8B parameters (secondary source, not verified on the model card) — [felloai best local models](https://felloai.com/de/best-local-image-generation-models/)
- mflux runs FLUX models natively on Apple Silicon through MLX — [GitHub filipstrand/mflux](https://github.com/filipstrand/mflux)

### Inferences
- Best licence-safe local default: **FLUX.2 [klein] 4B** with a line-art LoRA, plus its multi-reference editing for the recurring character. At under 1 s per image on a 16 GB+ NVIDIA GPU, 100 images take minutes. On an M-series Mac with about 2–4 min per image, 100 images is roughly a 3–6 hour overnight batch.
- If you use FLUX.1 [dev], FLUX.2 [dev] or klein 9B for a monetised channel, get a BFL commercial licence or a legal reading first. Many popular Civitai LoRAs are trained on FLUX.1 [dev], so they inherit this question.

### Gaps
- I did not verify the SDXL licence (CreativeML OpenRAIL++-M, commercial use allowed) or the SD 3.5 licence (Stability Community License: free below $1M annual revenue) from primary pages in this session. This is from prior knowledge, so check it on the Hugging Face cards.
- I found no reliable seconds-per-image benchmarks for SDXL, Qwen-Image or HiDream on consumer NVIDIA GPUs. CPU-only generation is technically possible (float32 fallback), but I found no timing data. Expect it to be impractically slow for 100 images.
- I found nothing on ControlNet lineart for FLUX.2 or Qwen-Image in this session. For SDXL and FLUX.1, ControlNet lineart/canny models are widely available (prior knowledge, not checked here).

## 2. Line-art / doodle / whiteboard LoRAs and their licences

### Takeaway
There is no widely known "whiteboard marker doodle" LoRA. The closest public options are FLUX-based sketch, doodle, line-art and chalkboard LoRAs on Hugging Face and Civitai. Most are trained on FLUX.1 [dev], so the base-model licence question above applies. Training your own small style LoRA (about 20–50 images) is the most reliable route to a consistent house style.

### Cited Findings
- "Chalk Board Drawing [FLUX]" (Norod78), trigger "ChalkBoardDrawing": chalk on a blackboard, which could be inverted to dark on white — [HF Norod78/chalk-board-drawing-flux](https://huggingface.co/Norod78/chalk-board-drawing-flux)
- "Doodle Toon Flux" (renderartist): marker, coloured pencil and quirky doodle textures, trained on about 44 AI-generated images — [HF renderartist/doodletoonflux](https://huggingface.co/renderartist/doodletoonflux)
- Clean line-art FLUX LoRA, trigger "LNART": black-and-white, simple, clean illustrations — [HF obsidianab/flux_lineart](https://huggingface.co/obsidianab/flux_lineart)
- Sketch LoRAs from strangerzonehf: Flux-Sketch-Flat ("Sketch Flat"), Flux-Sketch-Scribble and Flux-Cx-Sketch — [Flux-Sketch-Flat-LoRA](https://huggingface.co/strangerzonehf/Flux-Sketch-Flat-LoRA); [Flux-Sketch-Scribble-LoRA](https://huggingface.co/strangerzonehf/Flux-Sketch-Scribble-LoRA); [Flux-Cx-Sketch-LoRA](https://huggingface.co/strangerzonehf/Flux-Cx-Sketch-LoRA)
- Sci-fi Sketch Style, available for both FLUX and an SDXL/Illustrious base. It has no trigger word, and the prompts "rough sketch" and "messy line art" help — [HF Sci-fi_Sketch_Style_Flux](https://huggingface.co/ivolegrey/Sci-fi_Sketch_Style_Flux); [Illustrious version](https://huggingface.co/ivolegrey/Sci-fi_Sketch_Style_Illustrious_V1.1)
- Further Civitai sketch and doodle models (pages not fetched) — [civitai 2098265](https://civitai.com/models/2098265); [civitai 1433827](https://civitai.com/models/1433827); [civitai 1594967](https://civitai.com/models/1594967)
- BFL published guidance on LoRA fine-tuning for FLUX.2 klein — [HF FLUX.2-klein-4B card](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B)

### Inferences
- Practical path: generate about 30 seed images in the target style with a cloud model (Recraft or Nano Banana Pro) or by hand. Train a klein-4B LoRA (Apache base, so the licence is clean). Then generate locally at near-zero marginal cost.
- Prompt pattern for art that vectorises well: "clean black ink line drawing on pure white background, thick uniform marker strokes, no shading, no gradients, no colour fill, no text, minimal detail, centred subject, whiteboard doodle style". Add negatives such as "grey, shading, texture, paper grain, cross-hatching". Output at high resolution and threshold to 1-bit before tracing with potrace/Inkscape. (This is an inference from common practice, not a cited test.)

### Gaps
- I did not check per-LoRA licence fields on Civitai (for example "no selling images" or "no commercial use" flags). These must be read on each model page.
- I found no published comparison of LoRAs for "whiteboard" fidelity.

## 3. Keeping a consistent character and style across 40–100 images

### Takeaway
In 2025–2026 the strongest consistency tools are multi-reference editing models: FLUX.2 (including klein 4B locally) and the hosted Nano Banana Pro / GPT Image models. Combine them with a fixed style LoRA, a fixed prompt "style block", and fixed sampler settings. Seeds alone do not keep a character the same across different poses.

### Cited Findings
- FLUX.2 [klein] 4B supports multi-reference image editing in the same model as text-to-image — [HF card](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B)
- FLUX.2 was explicitly positioned against Nano Banana (Gemini image) on reference-based editing and consistency — [VentureBeat](https://venturebeat.com/ai/black-forest-labs-launches-flux-2-ai-image-models-to-challenge-nano-banana)
- Small style LoRAs can be trained on about 44 images (the Doodle Toon example) — [HF doodletoonflux](https://huggingface.co/renderartist/doodletoonflux)

### Inferences
- Recommended workflow: (1) write one character sheet of 3–4 reference images; (2) build a fixed style prompt block plus a LoRA; (3) for each scene, run reference-image editing with the character sheet as input; (4) keep the resolution, steps and CFG fixed. IP-Adapter (SDXL/FLUX.1) is the older alternative, and FLUX.2 multi-reference is the 2026 replacement.

### Gaps
- No quantitative study of character consistency over 100 images was found. IP-Adapter specifics were not researched in this session.

## 4. Cloud image APIs: price, SVG output, commercial terms

### Takeaway
**Recraft is the only major API that outputs true SVG vectors**: about $0.08 per vector image (V4/V4.1), $0.30 for Pro vector, and it has a separate vectorise endpoint. That makes it ideal for a whiteboard "draw-on" animation pipeline, where strokes are revealed along SVG paths. Raster options: Ideogram is about $0.03–0.10 per image, Nano Banana Pro about $0.134 (1K/2K) or $0.24 (4K), and GPT Image 1.5 is billed by tokens, roughly $0.04–0.2+ depending on quality. Midjourney allows commercial use on paid plans (Pro/Mega needed above $1M company revenue) but has no well-documented public API. 100 images cost about $3–30.

### Cited Findings
- Recraft official API pricing: V4.1 Pro / V4.1 Utility Pro / V4 Pro Vector $0.30 per image. V4.1, V4.1 Utility, V4 and V3 Vector $0.08. V2 Vector $0.044. Vector image-to-image, inpainting and outpainting on V3 Vector $0.08 — [Recraft API pricing docs](https://www.recraft.ai/docs/api-reference/pricing.md). The Recraft pricing page shows V4.1 Pro Vector at $0.33 (300 units), which conflicts with the docs — [Recraft pricing (API tab)](https://www.recraft.ai/pricing?tab=api)
- Recraft vector models are also resold: Cloudflare Workers AI (V4.1 Vector $0.08, V4.1 Utility Pro Vector $0.30) and fal.ai ($0.08 / $0.30) — [Cloudflare recraftv4-1-vector](https://developers.cloudflare.com/ai/models/recraft/recraftv4-1-vector/); [fal.ai Recraft V4](https://fal.ai/recraft-v4). OpenRouter offers "V4 Styles Pro Vector" (custom style) at $0.12 plus $0.005 per style request — [OpenRouter](https://openrouter.ai/recraft/recraft-v4-styles-pro-vector-20260826). A separate "Recraft Vectorize" (raster to SVG) is listed — [Picsart Recraft Vectorize](https://picsart.com/api-platform/models/recraft-vectorize/pricing)
- GPT Image 1.5 is billed by tokens. The model page lists image output tokens at about $32 per 1M, and per-image estimates run from about $0.04 to $0.96 depending on quality and size. One source says gpt-image-1.5 was deprecated with shutdown on 1 Dec 2026 (not verified) — [OpenAI model page](https://developers.openai.com/api/docs/models/gpt-image-1.5); [aipricing.guru](https://www.aipricing.guru/models/gpt-image-1-5/)
- Nano Banana Pro (Gemini 3 Pro Image): about $0.134 per image at 1K/2K and $0.24 at 4K. Batch is half price (search summary) — [Wireflow Ideogram/Nano Banana pricing](https://www.wireflow.ai/blog/ideogram-api-pricing); [AIFreeAPI comparison](https://www.aifreeapi.com/en/posts/nano-banana-pro-vs-gpt-image)
- Ideogram native API: 4.0 Turbo about $0.03, Default about $0.06, Quality about $0.10 per image (secondary source) — [Wireflow](https://www.wireflow.ai/blog/ideogram-api-pricing)
- Midjourney: free-trial images are CC BY-NC 4.0. Basic ($10/mo) and Standard ($30/mo) allow commercial use. Businesses grossing over $1M a year need Pro or Mega. Sources disagree on whether a public API exists — [Midjourney help: Using Images & Videos Commercially](https://docs.midjourney.com/hc/en-us/articles/27870375276557-Using-Images-Commercially); [Midjourney ToS](https://docs.midjourney.com/docs/terms-of-service); [terms.law guide, Jan 2026](https://terms.law/2026/01/15/midjourney-commercial-use-rights-complete-2026-guide/)

### Inferences
- For the whiteboard reveal effect, SVG from Recraft (or a potrace vectorisation of clean local line art) is the key asset. A path-reveal animation (e.g. stroke-dashoffset in a renderer) gives a real "hand drawing" look, which AI video models do not reproduce reliably. At $0.08 × 100 images, one video costs about $8.

### Gaps
- I did not fetch OpenAI's or Google's own terms pages this session. Both generally assign output rights to the user (prior knowledge), but this should be confirmed. I found no official confirmation of the gpt-image-1.5 deprecation date.
- I found no official price for Google Imagen 4 in this session.

## 5. AI video tools: price per second, clip length, line-art suitability, cost for 60–100 shots

### Takeaway
As of late 2026, hosted video costs about $0.03–0.40 per second (Veo 3.1 Lite/Fast cheapest, Kling 3.0 and Runway Gen-4 Turbo cheap, Veo 3.1 Standard with audio and Sora 2 Pro expensive). **Sora is gone**: the app closed on 26 Apr 2026 and the API on 24 Sep 2026. 80 shots of 5 s each is 400 s, which costs roughly $12–$160 at those rates, before re-rolls (often 2–3× more). No independent test shows that general video models produce convincing stroke-by-stroke whiteboard drawing. Dedicated whiteboard tools (VideoScribe, Golpo, Opus, HeyGen) or an SVG path-reveal pipeline do that better. Open models run locally (Wan 2.2 Apache 2.0, LTX-2 community licence, HunyuanVideo 1.5 Tencent licence) but need about 14–32 GB VRAM.

### Cited Findings
- OpenAI announced the Sora shutdown on 24 Mar 2026. The web/app experiences ended 26 Apr 2026 and the Sora API on 24 Sep 2026. Reported reasons were refocusing and compute cost, and the Disney deal also ended — [OpenAI Help Center](https://help.openai.com/en/articles/20001152); [Axios, 24 Mar 2026](https://www.axios.com/2026/03/24/openai-discontinue-sora-video-app); [Neowin](https://www.neowin.net/news/openai-to-shut-down-sora-app-and-apis-as-it-shifts-focus-to-coding-ai/); [CBS News](https://www.cbsnews.com/news/sora-ai-openai-discontinues)
- Before the shutdown, Sora 2 API was about $0.10/s at 720p and Sora 2 Pro $0.30–0.70/s (aggregator) — [ModelsLab comparison 2026](https://modelslab.com/blog/veo-3-1-vs-kling-3-0-vs-sora-2-ai-video-api-pricing-2026/)
- Veo 3.1: Standard about $0.20/s without audio and $0.40/s with audio. Fast was cut to $0.10/s (from $0.15). Lite is about $0.05/s at 720p, and one source says $0.03/s (aggregators, 2026) — [ModelsLab](https://modelslab.com/blog/veo-3-1-vs-kling-3-0-vs-sora-2-ai-video-api-pricing-2026/); [json2video price table](https://json2video.com/video-models/); [devtk.ai 2026](https://devtk.ai/en/blog/ai-video-generation-pricing-2026/)
- Kling 3.0 costs about $0.11/s at 720p with native audio. One fal.ai figure is about $0.029/s, an outlier — [tech-insider Sora vs Veo vs Kling 2026](https://tech-insider.org/ca/sora-2-vs-veo-3-1-vs-kling-3-0-2026/); [fal.ai video generators](https://fal.ai/learn/tools/ai-video-generators)
- Runway API: developer credits cost $0.01 each. gen4_turbo is about $0.05/s and gen4.5 about $0.12/s (aggregator citing Runway) — [forasoft text-to-video API comparison 2026](https://www.forasoft.com/blog/article/text-to-video-api-comparison); [revid AI video price index](https://www.revid.ai/case-studies/ai-video-price-index)
- Open models: Wan 2.2 is Apache 2.0 with no claim over outputs. LTX-2 has a community licence, free for organisations under $10M revenue. HunyuanVideo 1.5 has a Tencent community licence, reportedly excluding the EU, UK and South Korea (verify) — [LTX open-source guide](https://ltx.io/blog/open-source-video-generation-models-guide); [aimagicx comparison 2026](https://www.aimagicx.com/blog/open-source-ai-video-models-comparison-2026); [insiderllm local video guide](https://insiderllm.com/guides/local-ai-video-generation/)
- VRAM: Wan 2.2 5B TI2V about 24 GB (GGUF quantised about 6–8 GB at lower quality), Wan 14B about 80 GB recommended. HunyuanVideo 1.5 about 14 GB with FP8 and offload, 24 GB more comfortable. LTX-2.3 runs on a 32 GB RTX 5090 (24–32 GB in FP8). Speed claims (LTX-2 about 30–45 s per clip) come from vendors only — [spheron GPU guide](https://spheron.network/blog/ai-video-generation-gpu-guide); [thundercompute](https://www.thundercompute.com/blog/best-open-source-ai-video-generation-models); [magichour LTX-2.3 vs Wan 2.2](https://magichour.ai/blog/ltx-2-3-vs-wan-2-2)
- Whiteboard-specific tools: Golpo's 2026 roundup (vendor-authored, so biased) called VideoScribe's stroke-by-stroke drawing "the most polished in the category" but expensive. Vmake says it does not generate handwriting animations. Opus, ImagineArt, HeyGen and invideo advertise whiteboard reveals synced to narration, but no independent stroke-fidelity benchmark exists — [Golpo 2026 roundup](https://video.golpoai.com/guide/best-ai-whiteboard-video-generators-2026); [Vmake](https://vmake.ai/ai-whiteboard-video-generator); [HeyGen whiteboard](https://www.heygen.com/video/whiteboard-video-generator); [Opus whiteboard research](https://www.opus.pro/ao-research/whiteboard-ai-video)
- An open-source example builds hand-drawn whiteboard videos programmatically (AI images plus a Revideo path reveal) rather than with a video model — [dev.to technical deep dive](https://dev.to/harishkotra/technical-deep-dive-building-an-ai-powered-hand-drawn-whiteboard-video-generator-with-revideo--1nh9)
- Duke DDMC documented an "AI animation fail" case (July 2025), showing the limits of AI animation for stylised content (not fetched) — [Duke DDMC](https://sites.duke.edu/ddmc/2025/07/10/ai-animation-fail/)

### Inferences
- For a 10–15 minute audiobook/explainer video, the cost-effective design is: still line-art images (local or Recraft) + programmatic draw-on/pan/zoom (Ken Burns, SVG stroke reveal) for 90%+ of shots, with AI video (Veo 3.1 Fast/Lite, Kling, Runway Gen-4 Turbo, or Wan 2.2 locally) used for a handful of hero shots. Image-to-video from your own line-art keyframe gives better style consistency than text-to-video.
- Cost sketch for 80 shots × 5 s = 400 s: Veo 3.1 Lite about $12–20; Runway gen4_turbo about $20; Kling 3.0 about $44; Veo 3.1 Fast about $40; Veo 3.1 Standard with audio about $160. Multiply by about 2–3 for re-rolls. A local Wan 2.2 or LTX-2 run costs only electricity but needs a 24–32 GB GPU.
- Video models tend to add shading, colour and texture drift to flat line art, so style consistency across many clips is the weak point. There is no independent benchmark, so this is an inference.

### Gaps
- No official price pages for Luma (Ray), Pika or Hailuo/MiniMax were retrieved. Their current pricing and maximum clip lengths are unverified here.
- Per-model maximum clip lengths (typically 5–10 s per generation, with extensions) were not verified from primary sources in this session.
- The aggregator figures conflict, and the pages with the most complete tables (invideo.io, developersdigest.tech) were blocked from this session.

## 6. Copyright status of AI-generated images and creator ownership

### Takeaway
In the US, images generated from prompts alone are not copyrightable. The Copyright Office's Part 2 report (29 Jan 2025) says so, and the D.C. Circuit held in Thaler v. Perlmutter (18 Mar 2025) that the Copyright Act requires human authorship. Thaler petitioned the Supreme Court (No. 25-449), with filings in Jan–Feb 2026. I found no ruling. A creator can still own the human-authored parts: the script, narration, selection and arrangement, edits, and hand-drawn or modified elements. Vendor terms may give you whatever rights exist, but they cannot create copyright where the law gives none.

### Cited Findings
- The Copyright Office's Report on Copyright and AI, Part 2 (Copyrightability), was issued 29 Jan 2025. Purely AI-generated material from prompts alone is not copyrightable. Human contributions such as expressive inputs, selection and arrangement, and modifications can be protected — [Sidley, Feb 2025](https://www.sidley.com/en/insights/newsupdates/2025/02/us-copyright-office-issues-report-on-artificial-intelligence-and-copyrightability); [Reed Smith](https://www.reedsmith.com/en/perspectives/2025/02/copyright-office-anticipated-part-two-report-ai-addressing-copyrightability); [DLA Piper, Mar 2025](https://www.dlapiper.com/en-us/insights/publications/2025/03/copyrightability-of-genai-outputs-in-the-us-key-developments)
- In Thaler v. Perlmutter, 130 F.4th 1039 (D.C. Cir. 18 Mar 2025), a unanimous panel affirmed the refusal to register an autonomously AI-generated image because the Act requires human authorship. The court left open how much human involvement is enough — [Foley Hoag](https://foleyhoag.com/news-and-insights/publications/alerts-and-updates/2025/march/dc-circuit-holds-that-ai-generated-artwork-is-ineligible-for-copyright-protection/); [National Constitution Center](https://constitutioncenter.org/blog/federal-court-rules-artificial-intelligence-machines-cant-claim-copyright-authorship); [JURIST explainer, Jun 2025](https://www.jurist.org/features/2025/06/17/explainer-ai-and-copyright-can-works-created-solely-by-ai-be-copyrighted)
- A Supreme Court petition was filed (No. 25-449). The government's opposition brief is dated Jan 2026 and an amicus brief Feb 2026 — [Gov't opposition brief](https://www.supremecourt.gov/DocketPDF/25/25-449/392672/20260123191420573_25-449ThalerOpp.pdf); [Bishop amicus](https://www.supremecourt.gov/DocketPDF/25/25-449/395382/20260204161232554_Bishop%20Amicus%20SCOTUS%20Thaler%20FINAL.pdf)

### Inferences
- In practice, others could legally reuse raw AI images from the videos. The channel's protectable value lies in the script, narration, edit and compilation, and in any images the creator substantially redraws or edits. Keeping a record of human edits (which the creator's app already does) supports a claim of human authorship.
- Licence risk (model/LoRA terms) is a separate question from copyrightability. A non-commercial model licence can restrict use even when no one owns copyright in the output.

### Gaps
- Whether the Supreme Court granted or denied certiorari in No. 25-449 was not found in this session (as of Dec 2026).
- Non-US positions (UK CDPA s.9(3) computer-generated works, EU) were not researched.
