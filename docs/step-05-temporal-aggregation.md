# Step 5 — Temporal Aggregation

> Save this file as `docs/step-05-temporal-aggregation.md` in your repo.
> Builds directly on Step 4's camera + MediaPipe + ONNX pipeline. Per the
> master plan's section 12: observe ~5-6 seconds, confidence-weighted
> aggregation, required states (stable / mixed / low confidence / no face /
> multiple faces), manual mood fallback. **Output: one confirmed emotion —
> not a live per-frame guess.** Intent ("Cheer me up" / "Sit with it") and
> recommendation are Step 6, not here.

## 1. Goal

Turn Step 4's stream of per-frame face detections and throttled emotion
predictions into exactly ONE confirmed result per observation, using
confidence-weighted aggregation over a 5.5-second window — never a
single-frame decision, and never a result that keeps changing mid-observation.

## 2. What we are building

```
Start Observation (button) -> 5.5s window begins
   every video frame:   faceDetector.detect() -> no-face | single-face | multiple-faces
   every ~600ms:        if single-face, EmotionModel.predict() -> probabilities
   -> TemporalAggregator collects both streams
   -> window ends -> finalize() -> ONE of:
        stable | mixed | low-confidence | no-face | multiple-faces
   -> shown as careful, plain-language result text
   -> "Can't read your expression? Pick your mood instead." always available
```

## 3. Why it exists

The product flow in the master spec is explicit: 5-6 seconds of
observation, confidence-weighted aggregation, "one confirmed expression OR
uncertainty," and "the recommendation must not change every frame." Step
4's `/live-test` page deliberately shows raw per-frame numbers — useful for
debugging, wrong for the actual product. This step is what the real app
actually uses.

## 4. Prerequisites

- Steps 1–4 complete and working (camera, face detection, ONNX inference
  all functioning via `/live-test`).

## 5. Tools/dependencies

| Package | Purpose |
|---|---|
| `vitest` | runs the new `temporalAggregator.test.ts` suite |

No new Python or MediaPipe/ONNX dependencies — this step is pure
TypeScript logic sitting on top of what Steps 3-4 already built.

## 6. Files/folders

```
frontend/
├── src/
│   ├── lib/
│   │   ├── aggregation/
│   │   │   ├── temporalAggregator.ts        the aggregator itself
│   │   │   └── temporalAggregator.test.ts   real unit tests, all 5 states
│   │   ├── face-detection/
│   │   │   └── faceDetector.ts              UPDATED: detect() now reports
│   │   │                                    no-face/single-face/multiple-faces,
│   │   │                                    not just a box or null
│   │   └── emotion/                          (unchanged)
│   └── app/
│       ├── live-test/page.tsx                UPDATED: small adaptation to
│       │                                     faceDetector's new return type
│       │                                     (still Step 4's raw live demo)
│       └── aggregation-test/page.tsx         NEW: the real one-shot flow
```

## 7. Exact commands

```powershell
cd C:\projects\emotune\frontend
npm install -D vitest
```

Add a test script to `frontend/package.json`'s `"scripts"`:
```json
"test": "vitest run"
```

Run the tests:
```powershell
npm run test
```

Run the app:
```powershell
npm run dev
```
Visit `http://localhost:3000/aggregation-test`.

## 8. Code architecture explanation (simple language)

- **`temporalAggregator.ts`** — the heart of this step. You feed it two
  things as the camera runs: which of 3 statuses each video frame had
  (cheap, every frame), and the actual emotion prediction whenever one
  completes (expensive, every ~600ms). At the end of the window, it looks
  at everything it collected and decides ONE of 5 outcomes:
  - **stable** — one emotion was clearly, consistently the strongest guess
  - **mixed** — two emotions were close, or the guess kept changing between
    frames even though each individual guess looked confident
  - **low-confidence** — nothing the model guessed was convincing enough
  - **no-face** — the camera mostly didn't see a face clearly during the
    window
  - **multiple-faces** — more than one person was in frame for most of the
    window
  - Why "confidence-weighted": each prediction's own top-class probability
    is used as its weight when blending all the predictions together, so a
    moment where the model was very sure counts for more than a moment
    where it was barely guessing. This is exactly the "confidence-weighted
    probability aggregation" the spec calls for.
- **`faceDetector.ts` (updated)** — Step 4's version only told you "here's
  a box" or "no box." This step needs to know when there were *multiple*
  faces too, so `detect()` now returns a small status object instead.
  `live-test/page.tsx` needed a matching one-line adjustment to keep
  working with this new shape — nothing else about it changed.
- **`aggregation-test/page.tsx`** — the real product flow: press "Start
  Observation," watch a 5.5-second countdown (with your face box still
  tracked live so you know you're framed correctly, but **no running
  emotion guess shown** — showing one would violate "don't continuously
  change the recommendation during observation"), then see one plain-
  language result. A small set of manual mood buttons ("Can't read your
  expression? Pick your mood instead.") is always available, satisfying
  the spec's manual fallback requirement — picking one immediately gives a
  confirmed result without using the camera at all.

## 9. The thresholds, and why

These numbers aren't in the master spec (it says "approximately 5-6
seconds" and leaves the rest to aggregation design), so here's the
reasoning, all in one place and all configurable via
`AggregatorConfig`/`DEFAULT_AGGREGATOR_CONFIG`:

| Constant | Default | Reasoning |
|---|---|---|
| `windowMs` | 5500 | Middle of the spec's "5-6 seconds" |
| `lowConfidenceThreshold` | 0.35 | Chance level for 7 classes is 1/7≈0.143; 0.35 is meaningfully above chance but still a modest bar |
| `mixedMarginThreshold` | 0.12 | Gap between the top 2 aggregated classes below which they're considered "competing" rather than one being clearly ahead |
| `mixedAgreementThreshold` | 0.5 | If fewer than half the individual predictions agreed with the final aggregated top class, treat it as "mixed" even if the blended margin alone looked fine — catches flip-flopping a simple average can mask |
| `minValidSamples` | 3 | Below this many actual predictions in the window, there's simply not enough signal to say more than "no-face" |
| `noFaceFrameRatioThreshold` | 0.5 | Majority of all frames (not just prediction ticks) saw no face |
| `multipleFacesFrameRatioThreshold` | 0.5 | Majority of all frames saw more than one face |

## 10. How to run

```powershell
npm run dev
```
Open `/aggregation-test`, click **Start Observation**, hold an expression
for the full 5.5 seconds, see the result.

## 11. How to test

Automated (the real logic, no camera needed):
```powershell
npm run test
```
Covers all 5 states plus the weighting math and window timing — 10 tests,
all passing as of this step.

Manual (needs your camera):
- Hold a clear, consistent expression the whole window -> expect **stable**.
- Switch your expression partway through -> expect **mixed**.
- Make a deliberately ambiguous/subtle expression -> expect **low-confidence**
  (not guaranteed every time — model-dependent, but should happen sometimes).
- Step out of frame for the whole window -> expect **no-face**.
- Get a second person in frame for most of the window -> expect
  **multiple-faces**.
- Click a manual mood button at any point -> immediately shows that mood,
  no camera involved.

## 12. Expected outputs

- A countdown during observation, face box tracked, no live emotion guess shown.
- Exactly one plain-language result sentence at the end, matching one of
  the 5 states.
- Manual mood buttons always available and always working instantly.
- `npm run test` reports 10 passed.

## 13. Common errors

| Problem | Fix |
|---|---|
| Result is always "no-face" even with a clear face in frame | Check `minValidSamples` isn't being starved — if `MIN_INFERENCE_INTERVAL_MS` (600ms) and `windowMs` (5500ms) together can't produce at least 3 predictions, lower the interval or raise the window slightly |
| Result is always "mixed" | Try `mixedMarginThreshold`/`mixedAgreementThreshold` slightly lower if your model is generally less decisive — this is a tuning knob, not necessarily a bug |
| TypeScript errors after pulling this step mentioning `faceDetector` | `detect()` no longer returns `PixelBoundingBox \| null` — check any custom code against the new `FaceDetectionStatus` union in `faceDetector.ts` |
| `npm run test` can't find vitest | Confirm `npm install -D vitest` actually ran and `"test": "vitest run"` was added to `package.json` |

## 14. Troubleshooting

- If a result feels wrong, the automated tests (section 11) tell you
  whether the *aggregation logic* is behaving correctly in isolation —
  that's the fastest way to separate "the aggregator's math is off" from
  "the model's predictions themselves are what's driving a weird result."
- The `/live-test` page from Step 4 is still the right place to sanity-check
  raw per-frame predictions if a result here looks surprising.

## 15. Completion checklist

- [ ] `vitest` installed, `npm run test` script added
- [ ] `npm run test` passes (10 tests)
- [ ] `/aggregation-test` runs a real 5.5s observation and shows exactly
      one result at the end
- [ ] All 5 states reproduced manually at least once (section 11)
- [ ] Manual mood fallback works independent of the camera
- [ ] `/live-test` (Step 4) still works after the `faceDetector.ts` update
- [ ] Existing Step 1-3 work still functions
- [ ] `docs/step-05-temporal-aggregation.md` saved in the repo

## 16. How this was validated

This step's core logic — the aggregator itself — is pure TypeScript with
no camera, model, or DOM dependency, so unlike Steps 3-4 I could test it
completely for real, not just check that it type-checks:

- All 10 tests in `temporalAggregator.test.ts` were run for real with
  Vitest against synthetic frame/prediction sequences I constructed for
  each of the 5 required states, plus the confidence-weighting math and
  window-timing boundaries — all passing.
- `faceDetector.ts`, `capture.ts`, both page components, and the aggregator
  all type-check together under strict TypeScript, including the `@/`
  alias and JSX.
- **Not tested**: an actual live 5.5-second camera observation end to end
  — that needs a real browser and camera. Section 11's manual steps are
  how you verify that part yourself.

## 17. What comes next

**Step 6 — Intent and Recommendation** ("Cheer me up" / "Sit with it",
recommendation strategy, curated Spotify links). Will not start until you
say "start Step 6".
