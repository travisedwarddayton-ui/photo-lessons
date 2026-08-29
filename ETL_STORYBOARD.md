# photo-lessons — Episode 1: "A 300-Year-Old ETL Pipeline"

**Concept:** Teach ETL using Travis's own spatial photos (iPhone 16 Pro Max, stereo pairs → true depth).
**Source photos:** `/home/deathstar/Photos/spatial/` (131 HEIC, each = 5712×4284 main + 2688×2016 stereo L/R pair; EXIF csv in folder).
**Anchor location:** Dutch windmill interior + mill shop (IMG_4239–4258). Secondary: Sitges fountain/market (IMG_0056, IMG_0064).
**Rule:** No people in output (skip IMG_4306/4307 and any frame with family; VLM gate enforces).

## The mapping (grounded per photo)

| ETL stage | Physical reality in photo | Files | Teaching line |
|---|---|---|---|
| **Source systems** | Village fountain — one public tap everyone drinks from | IMG_0056 | Source of truth; producers vs consumers |
| **Extract** | Sack-hoist chute — grain hauled up from carts into the mill | IMG_4249 | You move raw data TO compute; ingestion ≠ processing |
| **Extract (variety)** | Market stall of raw ceramics/goods | IMG_0064 | Heterogeneous sources, no common schema yet |
| **Transform (orchestration)** | Wind shaft → brake wheel → lantern pinion; meshing wooden gears | IMG_4243 (hero), IMG_4241, IMG_4246, IMG_4247 | Every meshing tooth = an interface contract; staged, ordered transforms (DAG) |
| **Transform (the grind)** | Edge-runner millstones crushing raw material | IMG_4252, IMG_4253 | Raw → refined; irreversible, so validate before you grind |
| **Schema evolution** | Spare gear wheels leaning against the wall | IMG_4254 | Swappable transforms; versioning; maintenance windows |
| **Load (serving layer)** | Mill shop shelves, products priced (€6.50) & arranged for consumers | IMG_4255, IMG_4256, IMG_4257 | Data mart: consumers shop, they don't visit the millstones |
| **Load (delivery)** | Red BRIEVENBUS postbox | IMG_4258 | Push delivery / batch dispatch to subscribers |
| **Archive/warehouse (ep. 2 seed)** | Museum vitrines w/ placards; library shelves | batch ac/af (pipe museum, library) | Catalog + metadata + immutable storage |

## Script beats (~75s, assertive posture, no hedging)

1. **Hook (0–8s):** "This windmill has been running the same ETL pipeline for 300 years." — IMG_4243 parallax push-in.
2. **Extract (8–25s):** Hoist chute (IMG_4249): raw grain comes up on a chain from carts below. Farms don't grind; the mill doesn't farm. Extraction moves raw material to where compute (wind) lives. Cut: fountain (IMG_0056) — every downstream consumer drinks from one tap.
3. **Transform (25–50s):** Gear train (IMG_4243→4241→4247): wind torque steps down through meshing gears — each mesh is a contract; break one tooth, the whole DAG stalls. Millstones (IMG_4252/4253): the grind is irreversible — quality-gate BEFORE, not after. Spare wheels (IMG_4254): transforms get versioned and swapped, the pipeline survives its parts.
4. **Load (50–68s):** Shop shelves (IMG_4256): flour becomes products, priced and placed where consumers actually shop — nobody buys at the millstone. Postbox (IMG_4258): or you ship it to them.
5. **Kicker (68–75s):** "Your stack calls it Extract, Transform, Load. The Dutch just called it Tuesday. Architecture outlives technology."

## Production pipeline (reuse, don't rebuild)

- **Motion tier 1 (default, zero hallucination):** stereo pair → disparity/depth → 2.5D parallax camera moves (DepthFlow-style ComfyUI node). All shots get this.
- **Motion tier 2 (hero shots only):** i2v (Wan, ComfyUI) for gears turning / stone rolling / flour dust — via fluidity-pipeline closed loop: VLM prompt-from-pixels → generate → VLM QC gate → bounded retry → RIFE 60fps. Never open-loop.
- **Overlay:** stage-deck glass-tile aesthetic — E/T/L labels + mini-DAG that lights up per stage; photo ↔ diagram dissolves.
- **Spine:** LangGraph, chapter-deck shape extended: photo → VLM scene analysis → concept-match → transcript → render (QC-gated) → overlay → assemble. Idempotent nodes, resumable, N>1 (mapping table above already seeds episodes 2+: warehouse/catalog from museum vitrines, streaming from fountain).
- **Voice/edit:** Descript (existing brand-engine), captions burned for silent autoplay.

## Open (decide before build)
- Aspect: photos are 4:3 → vertical 9:16 crop hides in parallax move; or 16:9 for YouTube proper. **Not yet decided.**
- Distribution: standalone channel vs feeds realtimedata.ai funnel. **Not yet decided.**

*Status 2026-07-06: v2 DELIVERED — full subject animation + coherent progression
(Travis's feedback: camera moves ≠ animation; stages must animate into each other).
Final: `runs/etl/final/etl_ep1_9x16.mp4` — 85.3s, 1080×1920@60, 8 Wan-animated
shots (gears turn, hoist hauls a sack, stones grind, toy windmills spin, postbox
flap swings), 7/7 FLF2V generative bridges, people-audit ALL CLEAN, VO + captions.
Fountain shot cut for single-location coherency (source-of-truth line moved into
hoist VO). See DESIGN.md §v2 for architecture + QC lessons. Distribution decision
(standalone channel vs realtimedata funnel) still open.*
