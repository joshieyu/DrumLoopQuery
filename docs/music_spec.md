# Music Spec

**Owner:** Member A, music lead (Joshua Yu)
**Status:** v0.7 (2026-11-11), matching `config/music_spec.yaml` version 0.7. Final for the report (2026-12-08): A approved the v0.7 build by ear on 2026-11-12. Swing drift, mic coloration and tap sounds were never decided: the first two stayed off, and tap queries were not evaluated.

## How to use this document

This file turns every musical decision in the project into a **concrete rule with numbers** that someone without music experience can code directly.

- **Member B** implements the library and fake-search rules exactly as written.
- **Member D** builds the answer key from the "same rhythm" rules.
- **Everyone** asks A when something musical is unclear, and A adds the answer here.

The values marked *default* are starting points, not decisions. A should change them after listening and fill in every `DECISION:` line. When a rule changes after the week 3 freeze, note it in the change log at the bottom and tell the team.

---

## 1. Drum grouping (which parts become kick, snare, or hats)

Every drum hit in GMD gets assigned to one of three voices (**kick**, **snare**, **hats**) or dropped.

MIDI note numbers are from the [GMD documentation](https://magenta.tensorflow.org/datasets/groove) (Roland TD-11 mapping). Notes 22, 26, and 58 are not General MIDI drum notes, so a GM drum instrument may play them as something else.

| Articulation | MIDI note(s) | Default group | DECISION |
|---|---|---|---|
| Kick | 36 | kick | kick |
| Snare, head | 38 | snare | snare |
| Snare, rim shot | 40 | snare | snare |
| Snare, cross-stick | 37 | snare | snare |
| Toms (all) | 48, 50 (tom 1 head, rim); 45, 47 (tom 2 head, rim); 43, 58 (tom 3 head, rim) | drop | drop |
| Hi-hat closed | 42 (bow), 22 (edge) | hats | hats |
| Hi-hat open | 46 (bow), 26 (edge) | hats | hats |
| Hi-hat pedal | 44 | drop | hats |
| Ride (bow, edge) | 51 (bow), 59 (edge) | hats | hats |
| Ride bell | 53 | hats | hats |
| Crash | 49, 55 (crash 1 bow, edge); 57, 52 (crash 2 bow, edge) | drop | drop |

**Notes for B:** apply this table before anything else. Dropped hits are removed from both the rhythm label and the fake beatbox, but they stay in the rendered drum audio so loops still sound natural.

DECISION (open vs. closed hi-hat: same voice, or should open hats count as a different rhythm?): They should count as the same voice, because it's difficult to articulate open vs. closed hi-hat while beatboxing. 

---

## 2. What counts as "the same rhythm"

These rules decide which loops count as a match. D builds the answer key from them.

| Rule | Default | DECISION |
|---|---|---|
| Timing grid | 12 steps per beat (fits straight 16ths and triplets) | Yes |
| Ghost notes | Ignore hits with velocity below **40** (check by ear across a few kits) | Ignore below 15 |
| Flams | Merge hits of the same voice closer than **30 ms** into one hit | Yes |
| Flam timing | — | The merged hit takes the **loudest** hit's timing (the earlier one on a tie) |
| Flam runs (ruffs, drags) | — | A run of hits, each closer than 30 ms to the next, merges into one hit, even when the whole run spans more than 30 ms |
| Hits exactly between two steps | — | Go to the simpler position: beat, then 8th, then 16th or triplet, then finer steps. When both rank the same, the later step. (2.4% of hits sit exactly on a midpoint.) |
| Swing | Swung and straight versions of a beat are **different** rhythms | Yes |
| Minimum content | A loop needs at least one kick and one snare to be kept | Yes |

**Half-time vs. double-time:**
- Default: treat them as **different** rhythms, and only use tempos where the beat's intended feel is clear.
- DECISION: They should be treated as different rhythms. 

**How close counts as a match:**
- With the rules above, almost every loop has its own grid (about 99.8% unique), so a match is mostly the same loop on another kit, at another tempo, or performed by another voice.
- DECISION: Exact. Two loops are the same rhythm only when their grids are identical (same pattern ID), as README §5.4 says. D scores near misses (how many hits off) separately; they don't count as matches.

---

## 3. Cutting loops

| Rule | Default | DECISION |
|---|---|---|
| Length | 2 bars | Yes |
| Time signature | 4/4 only | Yes |
| Start point | Always on a downbeat | Yes |
| Hits near a bar line | — | A hit belongs to the bar its nearest grid step falls in, so a downbeat played a little early stays the downbeat |
| Fills | Excluded (use GMD's beat/fill labels, then spot-check) | Yes |
| Count-ins and endings | Excluded | Excluded, start at first bar that has kick and snare; drop the last bar |
| Spacing | — | A new loop every 2 bars (bars 1–2, 3–4, …), never overlapping |
| Loops per performance | No limit, but duplicates removed | Yes, within one performance |
| Clip audio | — | Every clip, library loop or fake beatbox, starts 0.25 s before its first downbeat and is cut at the end of its last bar with a 20 ms fade, so tails don't ring past the loop |

---

## 4. Drum kits and rendering

**Kit list:**

| Kit name | Type (acoustic / electronic / lo-fi / other) | Source and license | Train or test | Notes |
|---|---|---|---|---|
| AVL Black Pearl (`avl_black_pearl`) | acoustic | AVL Drumkits, Glen MacArthur; CC BY-SA 3.0 | train | Pearl kit |
| AVL Red Zeppelin (`avl_red_zeppelin`) | acoustic | AVL Drumkits; CC BY-SA 3.0 | train | Ludwig kit, 26-inch kick |
| AVL Blonde Bop (`avl_blonde_bop`) | acoustic | AVL Drumkits; CC BY-SA 3.0 | train | TAMA bop kit, sticks |
| AVL Blonde Bop HR (`avl_blonde_bop_hr`) | acoustic | AVL Drumkits; CC BY-SA 3.0 | train | Same kit with Hot Rods; must stay on the same side as Blonde Bop |
| DRSKit (`drskit`) | acoustic | DrumGizmo, SFZ port; CC BY 4.0 | train | |
| MuldjordKit (`muldjordkit`) | acoustic | DrumGizmo, SFZ port; CC BY 4.0 | **test** | No rimshot or pedal-hat samples |
| Salamander (`salamander`) | acoustic | Alexander Holm; CC BY-SA 3.0 (kinwie's SFZ mapping) | **test** | No rimshot samples |
| Gogodze Phu Vol II (`gogodze_phu_vol_ii`) | lo-fi | Karoryfer; CC0 1.0 | not used | The sampler can't play it yet |

DECISION (2026-11-09): the drafted note maps are kept for v0 and refined by ear after the presentation. A listen through all 7 kits on 2026-11-10 found no wrong articulations. Validation uses the training kits. Every kit in use is acoustic, so v0's kit-disjoint test is acoustic-to-acoustic only; electronic kits are later work.

- **Aim:** a varied set, so the model can't identify a match just by kit sound. Hold out a few kits of each type for testing only.
- **Kit sources:** DECISION: Freely licensed multisampled kits, rendered by a small Python sampler, are the backbone. Each kit's license is checked before use, and their audio may be released. A drum VST adds extra kits (good candidates for held-out test kits), rendered on A's Mac; its audio stays internal. E-GMD audio is optional later. A auditions the kits and assigns train/test here.
- **Tempos:** default range 80–140 BPM. DECISION: Expand range to 70-160 bpm, remove performances outside
- **Tempo change:** how far from its recorded tempo a loop may be rendered. DECISION: within ±20%, inside 70–160 BPM (provisional). For v0 (2026-11-09): every loop renders at its recorded tempo only; tempo changes come back after the presentation.
- **Level balancing:** default is to loudness-normalize each rendered loop and check that hats are clearly audible in every kit. DECISION: Yes. 
- **Velocity handling:** keep the performer's velocities, unless a kit has poor velocity layers. DECISION: Yes.
- **Licensing:** if a kit comes from a commercial library, we release only MIDI and splits, never its rendered audio.

---

## 5. How people beatbox a beat (simplification rules)

Real amateurs don't voice every hit. B's generator applies these rules before placing the mouth sounds from AVP.

| Rule | Default | DECISION |
|---|---|---|
| Voices used | kick, snare, closed hi-hat, open hi-hat (the AVP sound types) | Yes |
| Hits at the same moment | Voice only one sound, with priority **kick > snare > hats** | Yes |
| Ghost notes | Never voiced | Skip snare hits below velocity **10**; kick and hats are always voiced. Snares down to 10 still sound intentional. The label already ignores hits below 15 (§2), so for now every labelled hit is voiced. |
| Busy hats | If hats play 16ths, thin to 8ths with probability **0.5** | Yes. Per beat: a beat whose four straight 16ths all have hats gets one coin flip, and thinning removes its two off-8th hats. Other hat figures (triplets, partial 16ths) stay as played. |
| Cymbals and toms | Never voiced | Yes |
| Open hi-hat | Voice with the AVP open-hat sound | Yes |
| Other hats hits | — | Closed, pedal, ride, and ride bell all use the AVP closed-hat sound |
| Speed limit | — | DECISION (2026-11-11): nobody beatboxes as fast as a drummer plays. After the rules above, sounds are kept in priority order (kick, then snare, then hats; earlier first within a voice), and a sound is voiced only with at least its voice's gap from every sound already kept: **120 ms** for kick and snare, **250 ms** for hats, on the clean grid times. Chosen by ear from five versions. Before it, fake beatboxes ran at a median 5.9 sounds/s against real AVP improvisations' 2.7, with a quarter of gaps under 100 ms; with it, 3.4 sounds/s, the shortest gaps match AVP's (5th percentile about 130 ms), and 80% of kicks and snares are voiced. The 16th-hat thinning above rarely applies, because human timing seldom puts all four 16ths exactly on the grid. In B's full v0.7 build, 98% of the grooves' kicks, 60% of snares and only 10% of hats are voiced; 48% of queries whose groove has hats voice none, so fake beatboxes are 9% hats against about 38% in real AVP improvisations. Kept as is for v0 (2026-11-12). |

**Mouth sounds:** use AVP's "personal" recordings first, where people chose their own sounds. DECISION: Use Personal and Fixed, both the single-sound takes and the improvisations (all 9,776 usable sounds). Each fake recording uses one participant's sounds from one mode.

**Where a mouth sound ends:** AVP only marks where each sound starts. DECISION: A sound ends where its level falls 30 dB below its peak, at the next annotated sound, or after 500 ms, whichever comes first, then fades out over 10 ms. (Measured: the median sound decays 30 dB in 160–275 ms, and 29% of improvisation sounds are still ringing when the next one starts.) Approved by ear on 2026-11-09 as B built it: level measured on a 10 ms RMS envelope, with the fade inside the kept tail.

**Sounds never overlap:** DECISION (2026-11-10): one mouth makes one sound at a time. In a fake query, each sound stops where the next sound actually played starts (after timing sloppiness; dropped hits don't count), fading out over the same 10 ms so the fade ends there. Letting tails ring under the next sound sounded very unnatural. (In B's v0.5 batch, 75% of neighbouring sounds overlapped, by a median of 106 ms.)

---

## 6. Realistic sloppiness

Each fake beatbox recording gets a random amount of each effect within these ranges. B builds each as a separate adjustable setting, so D can also test them at extreme values.

| Effect | Default range | What it models | DECISION |
|---|---|---|---|
| Steady rush or drag | −20 to +20 ms, same for the whole clip | Playing consistently ahead of or behind the beat | Yes (approved by ear 2026-11-11) |
| Per-hit timing wobble | 0 to 40 ms | Imprecise timing on individual hits | Yes (approved by ear 2026-11-11) |
| Tempo drift | 0 to 8% over the clip | Slowly speeding up or slowing down | Off for v0 (2026-11-09); 0–8% (provisional) after the presentation |
| Swing drift | small random change in swing amount per bar | Inconsistent swing feel | Off until A has listened |
| Dropped hits | kick 0–0.05, snare 0–0.05, hats 0–0.4 probability | Forgetting or skipping hits | Yes (approved by ear 2026-11-11) |
| Background noise | 10 to 40 dB SNR | Room and laptop noise | Yes (approved by ear 2026-11-11) |
| Mic coloration | mild random EQ | Different laptop mics | Off until A has listened |

These ranges are guesses. A should listen to a handful of fake recordings next to real AVP improvisations and adjust until they sound similar.

DECISION (2026-11-11): A listened to each effect stepped across its range on the same fake beatboxes, next to real AVP, and kept all four ranges in use as they are for v0.

---

## 7. How people tap a beat

Taps have only two "hands": low and high.

| Rule | Default | DECISION |
|---|---|---|
| Low hand | kick | Yes (provisional) |
| High hand | snare and hats merged | Yes (provisional) |
| Hits at the same moment | One tap on the low hand | Yes (provisional) |
| Tap sounds | Recorded desk knocks, two different sounds | |

After the first version works, compare these rules against how the drummers in TapTamDrum actually tapped, and note the main differences here.

---

## 8. Recording sessions

| Item | Default | DECISION |
|---|---|---|
| Mic | Built-in laptop mic (matches AVP) | Default kept. The record page turns off the browser's echo cancellation, noise suppression and auto gain (2026-11-16) |
| Click | Headphones only, at the loop's tempo | Wired headphones only. The loop plays twice, then a 1-bar count-in, then 2 bars with the click. The page measures the audio delay and lines each take up with the click (2026-11-16). Measure with the headphones plugged in and an earcup held to the mic, not unplugged (2026-11-18) |
| Takes per beat | One with click, one without | Round 2 (the talk): one usable take with the click; where there are several, the latest (2026-11-18). Free-tempo takes after the talk (2026-11-16) |
| Beats per person | About 50, chosen by A from the test split | Round 2: 9 each, 2 of them shared by all four, so 30 beats and 36 takes (`manifests/recording_beats_round2.csv`); 10 each before the Purdie shuffle was dropped (2026-11-18). About 50 each after the talk (2026-11-16) |
| Enrollment sounds | 5 each of kick, snare, and hi-hat per person | After the talk; Round 2 doesn't need them |
| Usable take | Keep imperfect takes; discard only if the beat is clearly lost or the audio is broken | Default kept (2026-11-16) |

**Beat selection:** balance straight and swung, sparse and busy. Skip beats that are unreasonable to beatbox.

**Round 2 beat selection (2026-11-16):**

- **Playable:** every kick and snare survives the §5 speed limit (`beatbox.min_gap_ms`), so the performer can voice the kicks and snares as played and simplify only the hats, the way the fake queries do. 186 of the 893 test loops pass. Their kicks and snares come at a median 2.4 per second; real AVP improvisations run at 2.2 to 3.7 sounds per second (10th to 90th percentile).
- **Feel:** straight means a triplet share of at most 20%, and swung means at least 70%. The beat picker's 50% cutoff labels them the same way. Beats in between are left out as ambiguous. Loose timing is at most 50%.
- **Swung is a third, not half:** after these rules, the test split's swung beats come from only 3 performances: a 96 BPM rock shuffle, a 130 BPM Purdie shuffle, and a 141 BPM reggae groove. Everyone recorded each of them once, so 3 of each person's 10 beats were swung. The Purdie shuffle was dropped on 2026-11-18 as unreasonable to beatbox (too complex, and nothing lands on the downbeat), so now 2 of each person's 9 beats are swung.
- **Density** (the test split's thirds by sounds per loop): each person's straight beats are 3 sparse, 1 medium and 2 busy. Playable loops are mostly sparse, and no playable swung loop is busy. In all: 17 sparse, 5 medium, 8 busy (9 medium before the Purdie shuffle was dropped).
- **Variety:** nobody records two beats from the same performance or the same composed eval-session groove. 25 performances, 6 drummers, 80 to 141 BPM.
- **Shared anchors:** everyone records drummer1/eval_session/6 bar 2 (hip-hop, 87 BPM, straight) and drummer8/session2/23 bar 48 (rock shuffle, 96 BPM), so people can be compared on the same beat.

---

## 9. Listening sign-off checklist (before the week 3 freeze)

- [x] 20 random loops from each kit: hits sound natural, hats audible, no clipping or wrong articulations (2026-11-10: all 7 kits, no wrong articulations)
- [ ] 20 random loop cuts: every loop starts on a downbeat, no fills or count-ins
- [x] 20 fake beatbox recordings next to real AVP improvisations: similar feel and sloppiness (2026-11-12: 33 pairs covering all 28 AVP participants and all 7 kits)
- [ ] 10 fake tap recordings: believable (not done: tap queries were not evaluated)
- [ ] 10 random pairs from the answer key: the matched loops really are "the same rhythm"

**Signed off by A on:** 2026-11-12 (the v0.7 data freeze; see the change log)

---

## 10. Change log

| Date | Change | Why | Who was told |
|---|---|---|---|
| 2026-10-20 | §1–4 decided (spec v0.2) | First version for the team call | Team call |
| 2026-10-28 | Decided: exact matching; flam timing from the loudest hit; hits near a bar line join their nearest step's bar; a new loop every 2 bars; renders within ±20% of the recorded tempo; kit sources; §5 mouth-sound choice and cut-off, snares below velocity 10 not voiced (none reach the beatbox while the label floor is 15), other hats use the closed-hat sound; §5–7 defaults approved as provisional (spec v0.3) | B's questions; unblocks `clip_grid()`, the loop cutter, the beatbox generator, and D's answer key | B |
| 2026-10-28 | Decided: flam runs merge as one hit; exact midpoints go to the simpler position (spec v0.4) | Tie-breaks needed to build `clip_grid()` | Team, week 3 handoff |
| 2026-11-09 | Decided for v0 (spec v0.5): draft kit maps kept; test kits Salamander and MuldjordKit, the rest train, validation on training kits; recorded tempo only; clips start 0.25 s early and are cut at the end of the last bar with a 20 ms fade; AVP sound endings and per-beat hat thinning approved; tempo drift off; other §6 ranges stay provisional until A's listen on Nov 10 | Data handoff to C on Nov 11 for the class presentation | B, C, D |
| 2026-11-10 | Decided (spec v0.6): mouth sounds never overlap; each is cut off at the next sound played (`beatbox.choke_at_next_sound`). Kit listen: no wrong articulations, so the note maps stand for v0 | A's listen to B's v0.5 batch; needed before the full generation | |
| 2026-11-11 | Decided (spec v0.7): §6 sloppiness ranges kept as they are for v0; §5 speed limit (`beatbox.min_gap_ms`: kick and snare 120 ms, hats 250 ms) | Fake beatboxes were about twice as fast as real AVP and sounded impossible to beatbox | |
| 2026-11-12 | Approved by ear: B's full v0.7 build (40,536 drum clips, 17,286 queries) is the v0 data freeze, spec unchanged. Known limitation kept for v0: the speed limit voices only 10% of the grooves' hats (§5) | Go/no-go listen to 33 query/drum pairs covering all 28 AVP participants and all 7 kits, each next to that person's real improvisation | |
| 2026-11-16 | Decided for Round 2 (§8): 10 beats each with the click, 2 of them shared; the beat-selection rules in §8; the list is `manifests/recording_beats_round2.csv`. No YAML change: the YAML has no recording keys | Real-query session for the talk (presentation plan); the test split has only 3 playable swung performances | |
| 2026-11-17 | Added `pattern_types` to the YAML (§8): the Round 2 feel and density rules as keys (straight: triplet share ≤ 0.20; swung: ≥ 0.70; loose share ≤ 0.50; sparse: < 23 sounds; busy: ≥ 30). Version stays 0.7: analysis only, so the loops, queries and answer key don't change | Dylan's results slide breaks MRR down by pattern type (`tools/pattern_types.py`) | |
| 2026-11-18 | Round 2 (§8): dropped the Purdie shuffle from every member's list as unreasonable to beatbox. Now 9 beats each, 2 of them swung; 36 beats over 30 loops (17 sparse, 5 medium, 8 busy). When a beat has more than one usable click take, the latest is used. Latency is measured with the headphones plugged in and an earcup held to the mic. No YAML change | The Purdie shuffle is too complex, and nothing lands on the downbeat to hold onto; neither A nor B could beatbox it. Unplugging the headphones to measure switched Chrome's output device, and readings jumped between about 50 and 80 ms. The click leaking into A's takes showed a steady 85–87 ms during the session (88.6 ms used), so A's takes are cut within 2–4 ms | |
| 2026-12-08 | Spec final for the report: status, sign-off date and checklist filled in from this log. No rule changes | Final submission | Team |
