"""Build the ProofyX deck for the CIIC incubation + ₹8 lakh meeting.

Thirteen presented slides plus two appendix slides, following docs/pitch/
CIIC_STRATEGY.md §13. Reuses the visual primitives of build_investor_deck.py
(same palette, chrome and typography) so the two decks read as one family;
what changes is the audience: a university-incubator committee reading on a
laptop, so body text never drops below 11.5 pt and every number is labelled
measured / target / hypothesis.

Run:  python scripts/make_ciic_figures.py && python scripts/build_ciic_deck.py
Out:  docs/pitch/ProofyX_CIIC_Deck.pptx
"""
from pathlib import Path

from pptx import Presentation
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

from build_investor_deck import (  # noqa: E402  (same directory)
    AMBER, ASSETS, CONTENT_W, CREAM, CYAN, DEEP, MAGENTA, ML, MUTED, PANEL,
    PANEL2, SH, SW, TEAL, VIOLET, bullet_card, card, chrome, heading, kicker,
    new_slide, notes, picture_fit, pill, stat_tile, table, textbox,
)

import json

OUT = Path(__file__).resolve().parents[1] / "docs" / "pitch" / "ProofyX_CIIC_Deck.pptx"


def _load(name):
    p = ASSETS / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


# Spot-check batches run against the live build (see CIIC_STRATEGY.md §5B).
BATCH_IN = _load("sample_batch_indomain.json")     # portrait sets the model was trained on
BATCH_OUT = _load("sample_batch_fast.json")        # OpenFake: illustrations, scenes - out of domain
GRADCAM_META = _load("real_gradcam_indomain.json")


def _demo_asset():
    """Only show a 'real output' if the recorded verdict on that fake is correct."""
    if GRADCAM_META and GRADCAM_META.get("verdict") == "AI-GENERATED" and (ASSETS / "real_gradcam_indomain.png").exists():
        return "real_gradcam_indomain.png", GRADCAM_META
    return None, None


def _cm_line(batch, key=None):
    if not batch:
        return None
    summ = batch["summary"][key] if isinstance(batch, dict) and "summary" in batch else None
    if summ is None and isinstance(batch, list):   # out-of-domain file is a plain row list
        tp = sum(1 for x in batch if x["label"] == "fake" and x["risk"] >= 0.6)
        fn = sum(1 for x in batch if x["label"] == "fake") - tp
        fp = sum(1 for x in batch if x["label"] == "real" and x["risk"] >= 0.6)
        tn = sum(1 for x in batch if x["label"] == "real") - fp
        n = len(batch)
        summ = {"tp": tp, "fn": fn, "fp": fp, "tn": tn, "n": n, "acc": (tp + tn) / n}
    return summ


def legend(slide, y, items):
    """Small colour-key row: teal = measured, amber = target, magenta = gap."""
    x = ML
    for label, colour in items:
        w = Inches(0.26 + 0.075 * len(label))
        pill(slide, x, Inches(y), label, w=w, fill=None, outline=colour,
             colour=colour, size=9.5)
        x += w + Inches(0.10)


def numbered_step(slide, x, y, w, num, title, body):
    card(slide, x, y, w, Inches(0.78), fill=PANEL, outline=PANEL2, line_w=1.0)
    c = card(slide, x + Inches(0.16), y + Inches(0.17), Inches(0.44), Inches(0.44),
             fill=TEAL, outline=None, radius=0.5)
    tf = c.text_frame
    tf.margin_left = tf.margin_right = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = num
    r.font.size = Pt(13)
    r.font.bold = True
    r.font.color.rgb = DEEP
    r.font.name = "Segoe UI"
    textbox(slide, x + Inches(0.74), y + Inches(0.12), Inches(1.30), Inches(0.34),
            [(title, 13.5, CREAM, True)])
    textbox(slide, x + Inches(1.98), y + Inches(0.11), w - Inches(2.20), Inches(0.58),
            [(body, 11, MUTED, False)], line=1.22)


# --------------------------------------------------------------------------
def s01_hook(prs):
    s = new_slide(prs)
    s.shapes.add_picture(str(ASSETS / "logo_white.png"), Inches(0.42), Inches(0.24),
                         height=Inches(1.30))
    textbox(s, ML, Inches(1.80), Inches(11.0), Inches(1.5), [("ProofyX", 92, CREAM, True)])
    textbox(s, ML + Inches(0.06), Inches(3.42), Inches(6.7), Inches(1.9),
            [("Is this real?", 30, TEAL, True),
             ("Explainable media forensics for fraud teams and investigators. "
              "It tells you whether an image, video or voice is AI-generated or "
              "tampered — and shows you the evidence.", 17, CREAM, False),
             ("Built at B.S. Abdur Rahman Crescent Institute of Science & Technology",
              13, MUTED, False)],
            line=1.34, space_after=10)
    s.shapes.add_picture(str(ASSETS / "prism.png"), Inches(7.05), Inches(3.85), width=Inches(6.05))
    pill(s, ML, Inches(6.52), "CIIC incubation application", w=Inches(2.55))
    pill(s, ML + Inches(2.70), Inches(6.52), "₹8 lakh · 6 months · 5 outcomes", w=Inches(2.75),
         fill=CREAM, outline=CREAM, colour=DEEP)
    notes(s, "15s. 'Every fraud team, investigating officer and editor now has to answer "
             "the same question about a file: is this real? We built the tool that answers "
             "it with evidence.' Name yourselves, department, year. Straight to slide 2.")


def s02_problem(prs):
    s = new_slide(prs)
    chrome(s, "01 / Problem")
    heading(s, "In India, the deepfake", "is now a fraud channel.")
    kicker(s, "People cannot tell what is real — and regulators are now asking them to.",
           w=Inches(6.4))
    tiles = [
        ("₹22,495 cr", "Lost to cyber fraud in India in 2025 —\n28.15 lakh complaints, up 24% (I4C / MHA)", MAGENTA),
        ("47%", "Of Indians have been a victim of, or know a\nvictim of, an AI voice-cloning scam (McAfee)", MAGENTA),
        ("1 Sept 2026", "TN Cyber Crime Wing registers a CBCID case\nover a deepfake video of the Chief Minister", AMBER),
    ]
    y = Inches(2.52)
    for value, label, accent in tiles:
        stat_tile(s, ML, y, Inches(6.05), Inches(1.14), value, label,
                  accent=accent, vsize=25, lsize=11.5, side_by_side=True)
        y += Inches(1.26)
    picture_fit(s, "fig_detection_gap.png", Inches(6.95), Inches(2.55),
                Emu(int(Inches(5.75))), Emu(int(Inches(3.05))))
    textbox(s, Inches(6.95), Inches(5.86), Inches(5.75), Inches(0.6),
            [("iProov tested 2,000 UK and US consumers on real and fake media. Six in "
              "ten backed themselves; one in a thousand got every item right.",
              11, MUTED, False)], line=1.28)
    textbox(s, ML, Inches(6.42), Inches(6.05), Inches(0.9),
            [("65% of Indian organisations have already experienced a deepfake-driven "
              "attack (Thales, 2026).", 11.5, CREAM, False)], line=1.3)
    notes(s, "35s. Numbers first, all Indian. Then the chart: people are confident and "
             "wrong. Land on: this is a booked loss line and a policing problem, today.")


def s03_why_now(prs):
    s = new_slide(prs)
    chrome(s, "02 / Why now, why India")
    heading(s, "Detection is now", "a compliance duty.")
    kicker(s, "The buyer no longer needs convincing that the problem exists. A regulator told them.")
    items = [
        ("MEITY · IT RULES", "IT Amendment Rules 2026",
         "In force 20 Feb 2026. Synthetically generated information must be clearly "
         "labelled; platforms carry verification and takedown duties.", VIOLET),
        ("RBI · KYC", "KYC amendment, 14 Aug 2025",
         "Video-KYC (V-CIP) must actively detect AI-generated faces, replays and "
         "masks — basic liveness prompts are no longer enough.", CYAN),
        ("MHA · I4C", "27.3 lakh mule accounts flagged",
         "Layer-1 mule accounts identified by January 2026. Every one passed a "
         "KYC check. RBI's MuleHunter.AI is live across 26 banks.", TEAL),
        ("EXPORT TAILWIND", "EU AI Act, Article 50",
         "From 2 Aug 2026 AI-generated content must be machine-detectable — the "
         "same capability, sold abroad later.", AMBER),
    ]
    gap = Inches(0.24)
    w = (CONTENT_W - 3 * gap) / 4
    x = ML
    for tag, title, body, accent in items:
        bullet_card(s, x, Inches(2.50), w, Inches(3.05), tag, title, body,
                    accent=accent, tsize=14, bsize=11.5, title_lines=2)
        x += w + gap
    card(s, ML, Inches(5.80), CONTENT_W, Inches(0.86), fill=PANEL, outline=TEAL, line_w=1.4)
    textbox(s, ML + Inches(0.30), Inches(6.02), CONTENT_W - Inches(0.60), Inches(0.5),
            [("Banks, NBFCs and investigators now have to answer 'is this real?' as a "
              "matter of compliance — and most of them have no tool for it.",
              13, CREAM, True)], line=1.25)
    notes(s, "30s. Two dated Indian mandates, one enforcement number, one export line. "
             "This is the slide that answers 'why will anyone pay'.")


def s04_solution(prs):
    s = new_slide(prs)
    chrome(s, "03 / Solution")
    heading(s, "One score, and", "the reason behind it.")
    kicker(s, "Image, video or audio in. A calibrated trust score, a heat-map and a "
              "per-model breakdown out — the thing a compliance officer can put in a file.")
    picture_fit(s, "fig_pipeline.png", ML, Inches(2.42), Emu(int(CONTENT_W)),
                Emu(int(Inches(3.05))))
    items = [
        ("EVIDENCE, NOT A VERDICT", "Grad-CAM shows where; every model reports separately.", TEAL),
        ("INDIA-FIRST WORKFLOWS", "Aadhaar / PAN / Voter-ID checks, cybercrime.gov.in-format "
                                  "complaint document, IT-Rules traceability API.", CYAN),
        ("DEPLOYABLE", "Runs on CPU; on-prem path for banks and police who cannot send "
                       "evidence to a foreign cloud.", VIOLET),
    ]
    gap = Inches(0.28)
    w = (CONTENT_W - 2 * gap) / 3
    x = ML
    for tag, body, accent in items:
        card(s, x, Inches(5.62), w, Inches(1.20), fill=PANEL, outline=accent, line_w=1.2)
        textbox(s, x + Inches(0.24), Inches(5.78), w - Inches(0.48), Inches(0.3),
                [(tag, 10, accent, True)])
        textbox(s, x + Inches(0.24), Inches(6.08), w - Inches(0.48), Inches(0.7),
                [(body, 11.5, CREAM, False)], line=1.28)
        x += w + gap
    notes(s, "30s. Walk the diagram left to right. 'Others return fake/real. We return "
             "a score, a heat-map and a breakdown.' Do not name every model.")


def s05_demo(prs):
    s = new_slide(prs)
    chrome(s, "04 / Live demo")
    heading(s, "Upload. Score.", "Explain.")
    kicker(s, "Live build, laptop CPU, no GPU — about 5–6 s per image end to end. One flow: a known fake in, evidence out.",
           w=Inches(6.4))
    steps = [
        ("1", "Upload", "Drag in a file, or POST to /api/v1. JPG PNG WebP · MP4 MOV MKV · WAV MP3 FLAC."),
        ("2", "Analyse", "The model bank scores in parallel; learned fusion reconciles them."),
        ("3", "Explain", "Trust score 0–100, Grad-CAM heat-map, per-model scores, EXIF report."),
        ("4", "Act", "Verdict + confidence band, and a cybercrime.gov.in-format complaint document."),
    ]
    y = Inches(2.44)
    for num, title, body in steps:
        numbered_step(s, ML, y, Inches(5.80), num, title, body)
        y += Inches(0.88)

    px, py, pw, ph = Inches(6.66), Inches(2.44), Inches(6.05), Inches(3.35)
    asset, meta = _demo_asset()
    if asset:
        picture_fit(s, asset, px, py, Emu(int(pw)), Emu(int(ph)))
        card(s, px, py, pw, ph, fill=None, outline=TEAL, line_w=1.4)
        caption = (f"Real output from the current build — a known deepfake portrait, ensemble "
                   f"verdict {meta['verdict']} at risk {float(meta['ensemble_risk']):.2f}, "
                   f"{meta['model_agreement']}, {meta['wall_s']} s on a laptop CPU.")
    else:
        card(s, px, py, pw, ph, fill=PANEL, outline=TEAL, line_w=1.4)
        textbox(s, px + Inches(0.4), py + Inches(0.5), pw - Inches(0.8), ph - Inches(1.0),
                [("LIVE DEMO", 12, TEAL, True),
                 ("1. Upload a known AI-generated image", 14, CREAM, False),
                 ("2. Read the trust score and verdict", 14, CREAM, False),
                 ("3. Show the Grad-CAM heat-map", 14, CREAM, False),
                 ("4. Open the per-model breakdown", 14, CREAM, False),
                 ("5. Generate the complaint document", 14, CREAM, False),
                 ("Fallback: 60-second screen recording on the laptop and phone.",
                  11, MUTED, False)],
                line=1.5, space_after=6)
        caption = "Demo runs live. Replace this frame with a screenshot if the venue has no laptop."
    textbox(s, px, Inches(5.88), pw, Inches(0.5), [(caption, 10.5, MUTED, False)], line=1.25)

    verdicts = [("AI-GENERATED ≥ 0.60", MAGENTA), ("AUTHENTIC < 0.60", TEAL),
                ("CONFIDENCE HIGH / MED / LOW", AMBER)]
    x = ML
    for label, colour in verdicts:
        w = Inches(0.28 + 0.074 * len(label))
        pill(s, x, Inches(6.10), label, w=w, fill=None, outline=colour, colour=colour, size=10)
        x += w + Inches(0.10)
    textbox(s, ML, Inches(6.62), Inches(5.8), Inches(0.4),
            [("Verdict plus a separate confidence band, so a 0.55 never reads like a 0.95.",
              10.5, MUTED, False)], line=1.25)
    notes(s, "90s. DEMO. Upload a known fake. Read the score. Heat-map: say where it lit "
             "up and why. Per-model table: 'five of seven agree, frequency strongest'. "
             "Complaint document: one click. 'About four seconds on a laptop CPU.'")


def s06_technology(prs):
    s = new_slide(prs)
    chrome(s, "05 / Technology")
    heading(s, "One backbone,", "five forensic heads.")
    kicker(s, "A seven-model ensemble is accurate but slow. We trained a single multi-head "
              "network to replace it — and we intend to patent the fusion design.")
    picture_fit(s, "fig_corefakenet_arch.png", ML, Inches(2.38), Emu(int(CONTENT_W)),
                Emu(int(Inches(3.0))))
    tiles = [
        ("19.4M", "parameters, whole model", VIOLET),
        ("564 ms", "model forward on CPU;\n~5–6 s end to end", TEAL),
        ("4.9×", "vs the 7-model ensemble\n(2,759 → 564 ms forward)", TEAL),
        ("Month 2", "provisional patent on the fusion\ndesign, via CIIC's IP cell", AMBER),
    ]
    gap = Inches(0.24)
    w = (CONTENT_W - 3 * gap) / 4
    x = ML
    for value, label, accent in tiles:
        stat_tile(s, x, Inches(5.55), w, Inches(1.22), value, label, accent=accent,
                  vsize=26, lsize=11)
        x += w + gap
    notes(s, "40s. 'One EfficientNet-B4 backbone shared across five heads — texture, "
             "frequency via FFT on mid-level features, a Laplacian artifact head, and two "
             "heads distilled from ViT and DINO — attention fusion, learnable temperature.' "
             "Five times faster, on CPU. Patent with CIPR.")


def s07_validation(prs):
    s = new_slide(prs)
    chrome(s, "06 / Validation")
    heading(s, "What is measured,", "and what is not.")
    kicker(s, "We label targets as targets. The amber and magenta rows are what ₹8 lakh is for.",
           w=Inches(7.6))
    legend(s, 2.36, [("MEASURED", TEAL), ("UPSTREAM", CYAN), ("TARGET", AMBER), ("GAP", MAGENTA)])
    rows = [
        ["Capability", "Status", "Result", "Scope"],
        ["CorefakeNet image model", "Measured", "82.5% acc · 90.9% ROC-AUC · F1 81.3", "332 held-out"],
        ["Latency", "Measured", "564 ms model forward on CPU; ~5–6 s end to end", "Benchmark run"],
        ["Video pipeline", "Verified", "End to end at 1 / 2 / 10 / 20 fps", "Live build"],
        ["Audio (Wav2Vec2)", "Upstream", "97.9% is the model card, not ours", "Own eval month 3"],
        ["7-model ensemble", "TARGET", "95%+ — calibration bug found; fix month 1", "Not claimable"],
    ]
    cm_in = _cm_line(BATCH_IN, "all")
    cm_out = _cm_line(BATCH_OUT)
    if cm_in:
        rows.append(["In-domain spot check", "Measured",
                     f"{cm_in['acc']*100:.0f}% on {cm_in['n']} portrait samples at the 0.60 threshold "
                     f"({cm_in['tp']}/{cm_in['tp']+cm_in['fn']} fakes caught, {cm_in['fp']} false alarms)",
                     "This week, fast mode"])
    if cm_out:
        rows.append(["Out-of-domain (OpenFake)", "GAP",
                     f"{cm_out['acc']*100:.0f}% on {cm_out['n']} illustration/scene samples — generalisation is the gap",
                     "Benchmark month 3"])
    rows += [
        ["Adversarial robustness", "TARGET", "JPEG / resize / blur sweep", "Month 2"],
        ["Paying customers", "GAP", "Zero — design partners month 5", "Honest baseline"],
    ]
    col_w = [Inches(2.15), Inches(1.05), Inches(3.05), Inches(1.30)]
    gf = table(s, ML, Inches(2.76), Inches(7.55), rows, col_w, fsize=10,
               row_h=Inches(0.36), header_h=Inches(0.40))
    tbl = gf.table
    colour_for = {"Measured": TEAL, "Verified": TEAL, "Upstream": CYAN, "TARGET": AMBER, "GAP": MAGENTA}
    for r in range(1, len(rows)):
        run = tbl.cell(r, 1).text_frame.paragraphs[0].runs[0]
        run.font.color.rgb = colour_for.get(rows[r][1], CREAM)
        run.font.bold = True

    picture_fit(s, "fig_confusion.png", Inches(8.45), Inches(2.62), Emu(int(Inches(4.25))),
                Emu(int(Inches(3.55))))
    textbox(s, Inches(8.45), Inches(6.22), Inches(4.25), Inches(0.7),
            [("Reconstructed from the reported precision / recall / accuracy. The committed "
              "eval output replaces this in month 1.", 10, MUTED, False)], line=1.25)
    notes(s, "45s. Read the good rows, then read the bad rows out loud yourself. 'Those "
             "last three rows are what the eight lakh is for.' If asked how the numbers "
             "were produced: training/eval_corefakenet.py; 251 automated tests; the two "
             "spot-check JSONs are in docs/pitch/assets.")


def s08_customer(prs):
    s = new_slide(prs)
    chrome(s, "07 / First customer")
    heading(s, "Start where the", "budget already exists.")
    kicker(s, "Not consumers. Three partners in six months — one of them paying.")
    items = [
        ("PAID PILOT", "NBFC / fintech video-KYC fraud teams",
         "RBI's Aug 2025 amendment made deepfake detection in V-CIP their obligation. "
         "They pay per check, and Chennai is dense with them.", TEAL),
        ("VALIDATION PILOT", "A Tamil Nadu cyber-crime / forensics unit",
         "Unpaid, through CIIC's government network. This is what gives us "
         "credibility with everyone else.", CYAN),
        ("DESIGN PARTNER", "One newsroom",
         "Easiest access, weakest payer — kept for workflow feedback, not revenue.", VIOLET),
    ]
    gap = Inches(0.28)
    w = (CONTENT_W - 2 * gap) / 3
    x = ML
    for tag, title, body, accent in items:
        bullet_card(s, x, Inches(2.50), w, Inches(2.55), tag, title, body,
                    accent=accent, tsize=15, bsize=12, title_lines=2)
        x += w + gap
    card(s, ML, Inches(5.30), CONTENT_W, Inches(1.40), fill=PANEL, outline=AMBER, line_w=1.3)
    textbox(s, ML + Inches(0.30), Inches(5.46), CONTENT_W - Inches(0.60), Inches(1.1),
            [("What a pilot is", 12, AMBER, True),
             ("8 weeks · one workflow · a success metric agreed up front · hosted or on-prem · "
              "pricing hypothesis ₹2–10 per check, tested in the pilot, not assumed.",
              12.5, CREAM, False)], line=1.3, space_after=4)
    notes(s, "35s. Explain why this wedge and not consumers. Describe the pilot in one "
             "breath. Say 'hypothesis' about the price.")


def s09_market(prs):
    s = new_slide(prs)
    chrome(s, "08 / Market & competition")
    heading(s, "A funded field,", "an India-shaped gap.")
    kicker(s, "We know who is here. We are not claiming the best accuracy — we are "
              "claiming the most auditable, deployable answer for regulated mid-market teams.")
    tiles = [
        ("28.15 lakh", "cyber-crime complaints in India, 2025\n(the demand side of forensics)", MAGENTA),
        ("Every V-CIP", "RBI-regulated bank, NBFC and fintech doing\nvideo-KYC now needs deepfake checks", TEAL),
        ("$170M → $5.6B", "global detection market 2025 → 2034,\n47.6% CAGR (Market.us)", VIOLET),
    ]
    y = Inches(2.48)
    for value, label, accent in tiles:
        stat_tile(s, ML, y, Inches(4.35), Inches(1.10), value, label, accent=accent,
                  vsize=22, lsize=10.5)
        y += Inches(1.20)
    rows = [
        ["Player", "Base", "Focus", "Explainability", "On-prem / CPU"],
        ["pi-labs", "Pune", "LEA, defence, BFSI", "Forensic reports", "Yes"],
        ["Kroop AI", "India", "KYC, enterprise", "Not published", "Not published"],
        ["Contrails AI", "India", "Platforms, govt", "Not published", "Not published"],
        ["Reality Defender", "US", "Multi-modal", "Partial", "No"],
        ["Pindrop", "US", "Voice", "No", "—"],
        ["ProofyX", "Crescent", "Image + video + audio", "Grad-CAM + per-model", "CPU · on-prem"],
    ]
    col_w = [Inches(1.55), Inches(0.95), Inches(1.75), Inches(1.65), Inches(1.30)]
    table(s, Inches(5.25), Inches(2.48), Inches(7.20), rows, col_w, fsize=10.5,
          row_h=Inches(0.40), header_h=Inches(0.42), highlight_row=6)
    card(s, ML, Inches(6.12), CONTENT_W, Inches(0.78), fill=PANEL, outline=TEAL, line_w=1.3)
    textbox(s, ML + Inches(0.30), Inches(6.30), CONTENT_W - Inches(0.60), Inches(0.5),
            [("pi-labs is the incumbent with Indian law enforcement and is in Gartner's 2026 "
              "deepfake-detection quadrant. Our claim is narrower: explainable, India-first, "
              "on-prem CPU — for the regulated mid-market the big vendors do not serve.",
              11.5, CREAM, False)], line=1.28)
    notes(s, "35s. Name pi-labs first — the committee will know them. Say the narrow "
             "claim. One market line, no TAM theatre.")


def s10_business(prs):
    s = new_slide(prs)
    chrome(s, "09 / Business model")
    heading(s, "Four ways to charge", "for one API call.")
    kicker(s, "Land through per-check and team plans; expand into on-prem licences. "
              "Every price below is a hypothesis until a pilot tests it.")
    legend(s, 2.36, [("HYPOTHESIS — tested in pilots", AMBER)])
    rows = [
        ["Stream", "Price (hypothesis)", "Who", "Why they buy"],
        ["Per-check API", "₹2–10 per check", "NBFC / fintech KYC vendors", "Regulatory duty, priced per user"],
        ["Team plan", "₹8,000–40,000 / month", "Newsrooms, SMB fraud desks", "Desk-level verification"],
        ["On-prem licence", "₹5–50 lakh / year", "Banks, government", "Data residency, SLA, audit trail"],
        ["Government project", "Project pricing", "Cyber-crime units, forensic labs", "Evidence workflow, training"],
    ]
    col_w = [Inches(2.30), Inches(2.45), Inches(3.35), Inches(3.99)]
    table(s, ML, Inches(2.80), CONTENT_W, rows, col_w, fsize=11,
          row_h=Inches(0.52), header_h=Inches(0.46))
    facts = [
        ("Unit cost", "~5–6 s per image end to end on a laptop CPU today; the model forward is 0.56 s. "
                      "Compute per check is paise either way — the cost is sales, not inference."),
        ("Land and expand", "One integration serves KYC, moderation and evidence — "
                            "three budget lines in the same customer."),
        ("Data residency", "On-prem and Indian-cloud deployment is the door-opener "
                           "for banks and police; foreign APIs cannot follow."),
    ]
    gap = Inches(0.24)
    w = (CONTENT_W - 2 * gap) / 3
    x = ML
    for title, body in facts:
        card(s, x, Inches(5.62), w, Inches(1.22), fill=PANEL, outline=PANEL2, line_w=1.0)
        textbox(s, x + Inches(0.24), Inches(5.78), w - Inches(0.48), Inches(0.3),
                [(title.upper(), 10.5, CYAN, True)])
        textbox(s, x + Inches(0.24), Inches(6.08), w - Inches(0.48), Inches(0.7),
                [(body, 11, MUTED, False)], line=1.28)
        x += w + gap
    notes(s, "20s. Four streams, all in rupees, all labelled hypothesis. Unit cost is "
             "the one number to say out loud.")


def s11_why_ciic(prs):
    s = new_slide(prs)
    chrome(s, "10 / Why CIIC")
    heading(s, "What CIIC has", "is what we need next.")
    kicker(s, "Not flattery — a map of CIIC assets to ProofyX milestones. Every line is from CIIC's own pages.")
    items = [
        ("MISSION", "CIIC exists to turn Crescent students into startups.",
         "We are Crescent students with a running, measured product.", TEAL),
        ("DOMAIN", "AI/ML and Cyber Security are on CIIC's Industry 4.0 list.",
         "ProofyX is an AI-security product — not media, not consumer.", TEAL),
        ("COMPUTE", "Intel AI Lab and Cloud Computing Lab.",
         "The difference between 'target 95%' and a measured number.", CYAN),
        ("IP", "CIIC is the university's nodal IP office (CIPR / CTT).",
         "Provisional patent on the fusion design, month 2.", VIOLET),
        ("FUNDING PATH", "Implementing agency for MeitY GENESIS EiR and SAMRIDH; DST NIDHI-PRAYAS centre.",
         "We ask to be hosted for the next open window.", AMBER),
        ("NETWORK", "IHFC (IIT Delhi) CiC; IITMIC co-incubation MoU; government and BFSI ties.",
         "Technical depth we cannot get alone; our first pilots.", CYAN),
    ]
    gap = Inches(0.22)
    w = (CONTENT_W - 2 * gap) / 3
    for i, (tag, fact, us, accent) in enumerate(items):
        col, row = i % 3, i // 3
        x = ML + col * (w + gap)
        y = Inches(2.48) + row * Inches(1.62)
        card(s, x, y, w, Inches(1.48), fill=PANEL, outline=accent, line_w=1.2)
        textbox(s, x + Inches(0.22), y + Inches(0.14), w - Inches(0.44), Inches(0.26),
                [(tag, 10, accent, True)])
        textbox(s, x + Inches(0.22), y + Inches(0.42), w - Inches(0.44), Inches(0.6),
                [(fact, 11.5, CREAM, True)], line=1.22)
        textbox(s, x + Inches(0.22), y + Inches(1.02), w - Inches(0.44), Inches(0.42),
                [(us, 10.5, MUTED, False)], line=1.22)
    card(s, ML, Inches(5.82), CONTENT_W, Inches(0.84), fill=PANEL, outline=TEAL, line_w=1.4)
    textbox(s, ML + Inches(0.30), Inches(6.04), CONTENT_W - Inches(0.60), Inches(0.5),
            [("Ask: incubation now · hosting for the next scheme window · a named mentor from CSE.",
              13, CREAM, True)], line=1.25)
    notes(s, "30s. Point to each tile. This slide is why it should be CIIC and not any "
             "incubator. Do not read the tiles; say the mapping.")


def s12_ask(prs):
    s = new_slide(prs)
    chrome(s, "11 / The ask")
    heading(s, "₹8 lakh:", "prototype to validated pilots.")
    kicker(s, "Six months, five outcomes. Not CIIC's balance sheet — a CIIC-hosted scheme window plus in-kind support.")
    rows = [
        ["₹ lakh", "Activity", "Milestone"],
        ["1.60", "GPU / cloud compute — calibration retraining, robustness sweep, pilot inference", "M2 measured ensemble"],
        ["0.90", "Benchmark & evaluation data, annotation, harness", "M3 public benchmark"],
        ["0.60", "Security hardening + external VAPT of the API", "M4 VAPT report"],
        ["0.90", "Production API, on-prem packaging, pilot environment", "M4 pilot live"],
        ["1.20", "Incorporation, DPIIT, trademark, provisional patent, pilot MoU templates", "M1 entity · M2 filing"],
        ["0.60", "Customer validation & pilots — travel, demos, workshops", "M5 three partners"],
        ["1.40", "Founder sustenance / part-time technical help (≈₹23k per month, team)", "Full-time focus"],
        ["0.80", "Contingency (10%)", "—"],
        ["8.00", "", ""],
    ]
    col_w = [Inches(0.85), Inches(4.85), Inches(1.75)]
    gf = table(s, ML, Inches(2.48), Inches(7.45), rows, col_w, fsize=10.5,
               row_h=Inches(0.36), header_h=Inches(0.40), highlight_row=9)
    for r in range(1, len(rows)):
        gf.table.cell(r, 0).text_frame.paragraphs[0].alignment = PP_ALIGN.RIGHT

    x, w = Inches(8.35), Inches(4.35)
    card(s, x, Inches(2.48), w, Inches(2.05), fill=PANEL, outline=TEAL, line_w=1.3)
    textbox(s, x + Inches(0.24), Inches(2.62), w - Inches(0.48), Inches(0.3),
            [("WHERE IT COMES FROM", 10, TEAL, True)])
    textbox(s, x + Inches(0.24), Inches(2.92), w - Inches(0.48), Inches(1.5),
            [("·  CIIC-hosted grant: NIDHI-PRAYAS 2.0 (≤₹20 lakh), GENESIS EiR (≤₹10 lakh) "
              "or MSME Innovative (≤₹15 lakh) — whichever opens first", 11, CREAM, False),
             ("·  In kind: Intel AI Lab compute, IP filing, DPIIT and legal support", 11, CREAM, False),
             ("·  Crescent Seed Money (₹20,000 per student) as a bridge", 11, CREAM, False)],
            line=1.26, space_after=3)
    card(s, x, Inches(4.63), w, Inches(1.58), fill=PANEL, outline=AMBER, line_w=1.3)
    textbox(s, x + Inches(0.24), Inches(4.74), w - Inches(0.48), Inches(0.3),
            [("FIVE OUTCOMES BY MONTH 6", 10, AMBER, True)])
    textbox(s, x + Inches(0.24), Inches(5.02), w - Inches(0.48), Inches(1.15),
            [("1  Ensemble calibration fixed and measured", 10.5, CREAM, False),
             ("2  A public-benchmark result anyone can reproduce", 10.5, CREAM, False),
             ("3  A security-audited, pilot-ready API", 10.5, CREAM, False),
             ("4  Three design partners under LOI", 10.5, CREAM, False),
             ("5  One paid pilot running", 10.5, CREAM, False)], line=1.18, space_after=0)

    months = [("M0", "Incorporate · DPIIT · onboard"), ("M1", "Calibration fixed"),
              ("M2", "Robustness · patent filed"), ("M3", "Public benchmark"),
              ("M4", "VAPT · pilot env live"), ("M5", "3 design partners"),
              ("M6", "1 paid pilot · Stage-2 plan")]
    gap = Inches(0.12)
    w7 = (CONTENT_W - 6 * gap) / 7
    x = ML
    for tag, body in months:
        card(s, x, Inches(6.32), w7, Inches(0.72), fill=PANEL, outline=PANEL2, line_w=1.0)
        textbox(s, x + Inches(0.12), Inches(6.38), w7 - Inches(0.24), Inches(0.26),
                [(tag, 11, TEAL, True)])
        textbox(s, x + Inches(0.12), Inches(6.62), w7 - Inches(0.24), Inches(0.4),
                [(body, 10, CREAM, False)], line=1.12)
        x += w7 + gap
    notes(s, "45s. Walk the table in rupees. Say the source sentence exactly: 'we are not "
             "asking CIIC's balance sheet'. Then the five outcomes. Then the month strip in "
             "one breath.")


def s13_ladder(prs):
    s = new_slide(prs)
    chrome(s, "12 / Milestones & next step")
    heading(s, "Then ₹20–30 lakh.", "Then ₹50 lakh to ₹1 crore.")
    kicker(s, "₹8 lakh is the first milestone-based requirement, not the lifetime need. Each stage is unlocked by evidence from the last.")
    picture_fit(s, "fig_ladder.png", ML, Inches(2.42), Emu(int(CONTENT_W)), Emu(int(Inches(2.7))))
    team = [
        ("Muhammed Sayeedur Rahman S", "ML & platform · detection stack, fusion, API, compliance layer"),
        ("Mohamed Abrar", "Product & frontend · dashboard, analysis workflows, deployment"),
        ("Mohamed Shahid", "Infrastructure & QA · CI/CD, containers, security scanning, tests"),
    ]
    gap = Inches(0.24)
    w = (CONTENT_W - 3 * gap) / 4
    x = ML
    for name, role in team:
        card(s, x, Inches(5.30), w, Inches(1.36), fill=PANEL, outline=CYAN, line_w=1.1)
        textbox(s, x + Inches(0.2), Inches(5.42), w - Inches(0.4), Inches(0.5),
                [(name, 11.5, CREAM, True)], line=1.12)
        textbox(s, x + Inches(0.2), Inches(5.98), w - Inches(0.4), Inches(0.66),
                [(role, 10, MUTED, False)], line=1.25)
        x += w + gap
    card(s, x, Inches(5.30), w, Inches(1.36), fill=PANEL, outline=AMBER, line_w=1.1)
    textbox(s, x + Inches(0.2), Inches(5.42), w - Inches(0.4), Inches(0.3),
            [("WE ARE ASKING CIIC FOR", 10, AMBER, True)])
    textbox(s, x + Inches(0.2), Inches(5.72), w - Inches(0.4), Inches(0.9),
            [("·  Incubation-committee slot", 10.5, CREAM, False),
             ("·  Named CSE faculty mentor", 10.5, CREAM, False),
             ("·  Scheme-application conversation", 10.5, CREAM, False)], line=1.24)
    textbox(s, ML, Inches(6.76), CONTENT_W, Inches(0.4),
            [("Full-time commitment and department / year for each founder to be stated in the room. "
              "Roles above are from repository ownership — confirm before presenting.",
              10.5, MUTED, False)], line=1.2)
    notes(s, "30s. 'We've built the hard part. We're asking CIIC to help us prove it.' Then "
             "the next-step sentence: a committee slot and the scheme conversation.")


def a1_shipped(prs):
    s = new_slide(prs)
    chrome(s, "Appendix / What is built")
    heading(s, "Shipped, experimental,", "planned.", size=34)
    kicker(s, "For questions. Repository at HEAD, September 2026 — 251 automated tests.", y=1.76, size=12)
    rows = [
        ["Capability", "Status", "Note"],
        ["Image detection — ensemble (DINOv2, EfficientNet, ViT, CLIP, face, texture, frequency)", "SHIPPED", "Ensemble accuracy not yet measured (calibration bug)"],
        ["CorefakeNet unified model", "SHIPPED · MEASURED", "82.5% / 90.9% AUC / 564 ms"],
        ["Grad-CAM + per-model evidence", "SHIPPED", ""],
        ["Video (frame sampling, timeline, temporal LSTM)", "SHIPPED", "LSTM unvalidated"],
        ["Audio (Wav2Vec2 wrapper + CNN fallback)", "SHIPPED", "Upstream model; own eval month 3"],
        ["Multimodal fusion", "SHIPPED", "Flagged / clean modalities surfaced"],
        ["EXIF, GPS, C2PA check, SHA-256 hash", "SHIPPED", ""],
        ["Compliance & traceability API (orgs, keys, ingest, SLA, audit log, webhooks)", "SHIPPED", "IT Rules 2026 alignment"],
        ["Cyber-crime complaint document", "SHIPPED", "Document only — no custody chain"],
        ["Document / ID forensics (ELA etc.)", "EXPERIMENTAL", "Classical CV heuristics"],
        ["Aadhaar / PAN / Voter-ID validators", "SHIPPED", "Format & checksum only"],
        ["Reverse image search", "PARTIAL", "Needs Bing key"],
        ["Adversarial robustness eval", "SCRIPT ONLY", "Run = month 2"],
        ["Public benchmark · GPU inference", "PLANNED", "Months 3 · Stage 2"],
    ]
    col_w = [Inches(6.3), Inches(1.9), Inches(3.89)]
    table(s, ML, Inches(2.30), CONTENT_W, rows, col_w, fsize=10,
          row_h=Inches(0.30), header_h=Inches(0.36))
    notes(s, "Appendix. Show only if asked 'what is actually built'.")


def a2_sources(prs):
    s = new_slide(prs)
    chrome(s, "Appendix / Sources")
    heading(s, "Every number", "has a source.", size=34)
    kicker(s, "Full research and links: docs/pitch/CIIC_STRATEGY.md", y=1.76, size=12)
    groups = [
        ("India", [
            "₹22,495 cr, 28.15 lakh complaints — I4C / MHA, 2025",
            "47% AI voice-scam exposure — McAfee, 2023",
            "27.3 lakh mule accounts — I4C, Jan 2026",
            "CM deepfake case — TN Cyber Crime Wing / CBCID, 1 Sept 2026",
            "65% of orgs attacked — Thales, 2026",
        ], MAGENTA),
        ("Regulation", [
            "IT Amendment Rules 2026 — MeitY, in force 20 Feb 2026",
            "KYC Master Direction amendment — RBI, 14 Aug 2025",
            "EU AI Act Art. 50 — 2 Aug 2026",
        ], VIOLET),
        ("CIIC", [
            "Vision, mission, domains — ciic.ventures/about, /nidhi-prayas-program",
            "GENESIS EiR via CIIC — CIIC X, Jan & Mar 2025",
            "IHFC CiC — ihfc.co.in, 6 Mar 2025",
            "IITMIC MoU — crescent.education, 31 Mar 2021",
            "PRAYAS 2.0 guidelines — nidhi-prayas.org, 2026",
        ], TEAL),
        ("Market & competition", [
            "$170M → $5.6B, 47.6% CAGR — Market.us",
            "pi-labs — pi-labs.ai; Gartner 2026",
            "Kroop AI, Contrails AI — PitchBook, press",
            "iProov confidence gap — Feb 2025",
        ], CYAN),
    ]
    gap = Inches(0.26)
    w = (CONTENT_W - 3 * gap) / 4
    x = ML
    for title, items, accent in groups:
        card(s, x, Inches(2.30), w, Inches(3.3), fill=PANEL, outline=accent, line_w=1.2)
        textbox(s, x + Inches(0.22), Inches(2.48), w - Inches(0.44), Inches(0.34),
                [(title.upper(), 10, accent, True)])
        textbox(s, x + Inches(0.22), Inches(2.88), w - Inches(0.44), Inches(2.6),
                [(f"·  {i}", 10.5, MUTED, False) for i in items], line=1.3, space_after=6)
        x += w + gap
    textbox(s, ML, Inches(5.85), CONTENT_W, Inches(0.6),
            [("ProofyX figures: CorefakeNet evaluation on 332 held-out samples; charts regenerated by "
              "scripts/make_pitch_figures.py and scripts/make_ciic_figures.py.", 10.5, MUTED, False)],
            line=1.25)
    notes(s, "Appendix. Hand over when a figure is questioned.")


def main():
    prs = Presentation()
    prs.slide_width, prs.slide_height = SW, SH
    for build in (s01_hook, s02_problem, s03_why_now, s04_solution, s05_demo, s06_technology,
                  s07_validation, s08_customer, s09_market, s10_business, s11_why_ciic,
                  s12_ask, s13_ladder, a1_shipped, a2_sources):
        build(prs)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    prs.save(OUT)
    asset, _ = _demo_asset()
    print(f"wrote {OUT}  ({len(prs.slides._sldIdLst)} slides)  demo_asset={asset or 'none (fallback frame)'}")


if __name__ == "__main__":
    main()
