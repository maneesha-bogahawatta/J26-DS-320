#!/usr/bin/env python3
"""
Generate: Early Violence Detection - A Defensible Model Solution (PDF)
Requirements:  pip install reportlab
Run:           python make_pdf.py
Output:        Early_Violence_Detection_Solution.pdf
"""

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, PageBreak,
    Table, TableStyle, KeepTogether, ListFlowable, ListItem
)
from reportlab.pdfgen import canvas

OUTPUT = "Early_Violence_Detection_Solution.pdf"

# ---------------------------------------------------------------------------
# Styles
# ---------------------------------------------------------------------------
styles = getSampleStyleSheet()

styles.add(ParagraphStyle(
    name="TitleBig", parent=styles["Title"],
    fontSize=20, leading=24, alignment=TA_CENTER,
    spaceAfter=6, textColor=colors.HexColor("#1a3d6d")
))
styles.add(ParagraphStyle(
    name="Subtitle", parent=styles["Normal"],
    fontSize=11.5, leading=15, alignment=TA_CENTER,
    spaceAfter=3, textColor=colors.HexColor("#333333")
))
styles.add(ParagraphStyle(
    name="Meta", parent=styles["Normal"],
    fontSize=9.5, leading=13, alignment=TA_CENTER,
    textColor=colors.HexColor("#555555"), spaceAfter=2
))
styles.add(ParagraphStyle(
    name="AbstractBox", parent=styles["Normal"],
    fontSize=9.5, leading=13.5, alignment=TA_JUSTIFY,
    leftIndent=14, rightIndent=14,
    spaceBefore=10, spaceAfter=12,
    backColor=colors.HexColor("#f4f7fb"),
    borderColor=colors.HexColor("#c9d6e5"),
    borderWidth=0.6, borderPadding=10
))
styles.add(ParagraphStyle(
    name="H1", parent=styles["Heading1"],
    fontSize=14.5, leading=18, spaceBefore=14, spaceAfter=7,
    textColor=colors.HexColor("#1a3d6d"),
    borderPadding=(0, 0, 3, 0)
))
styles.add(ParagraphStyle(
    name="H2", parent=styles["Heading2"],
    fontSize=11.5, leading=15, spaceBefore=10, spaceAfter=5,
    textColor=colors.HexColor("#2a5a8a")
))
styles.add(ParagraphStyle(
    name="H3", parent=styles["Heading3"],
    fontSize=10.5, leading=13.5, spaceBefore=7, spaceAfter=3,
    textColor=colors.HexColor("#333333")
))
styles.add(ParagraphStyle(
    name="Body", parent=styles["Normal"],
    fontSize=9.5, leading=13, alignment=TA_JUSTIFY, spaceAfter=4
))
styles.add(ParagraphStyle(
    name="SolutionBullet", parent=styles["Normal"],
    fontSize=9.5, leading=12.5, leftIndent=16,
    spaceAfter=2
))
styles.add(ParagraphStyle(
    name="Cell", parent=styles["Normal"],
    fontSize=8.3, leading=10.6
))
styles.add(ParagraphStyle(
    name="CellHead", parent=styles["Normal"],
    fontSize=8.8, leading=10.8, fontName="Helvetica-Bold",
    textColor=colors.white
))
styles.add(ParagraphStyle(
    name="Caption", parent=styles["Normal"],
    fontSize=8.5, leading=11, alignment=TA_CENTER,
    textColor=colors.HexColor("#555555"),
    spaceBefore=2, spaceAfter=10
))
styles.add(ParagraphStyle(
    name="RefItem", parent=styles["Normal"],
    fontSize=8.3, leading=10.6, leftIndent=18,
    firstLineIndent=-18, spaceAfter=3, alignment=TA_LEFT
))
styles.add(ParagraphStyle(
    name="Callout", parent=styles["Normal"],
    fontSize=9.5, leading=13.5, alignment=TA_JUSTIFY,
    leftIndent=8, rightIndent=8,
    backColor=colors.HexColor("#fff8e6"),
    borderColor=colors.HexColor("#e6c76a"),
    borderWidth=0.6, borderPadding=8,
    spaceBefore=6, spaceAfter=10
))

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def bullets(items, style_name="SolutionBullet"):
    return ListFlowable(
        [ListItem(Paragraph(t, styles[style_name]),
                  leftIndent=16, value="circle") for t in items],
        bulletType="bullet", start="circle",
        leftIndent=14, bulletFontSize=6, spaceBefore=2, spaceAfter=4
    )

def numbered(items, style_name="SolutionBullet"):
    return ListFlowable(
        [ListItem(Paragraph(t, styles[style_name]),
                  leftIndent=18) for t in items],
        bulletType="1", leftIndent=16, bulletFontSize=9,
        spaceBefore=2, spaceAfter=4
    )

def make_table(header, rows, col_widths, caption=None):
    header_cells = [Paragraph(h, styles["CellHead"]) for h in header]
    body_cells = [[Paragraph(c, styles["Cell"]) for c in row] for row in rows]
    data = [header_cells] + body_cells
    t = Table(data, colWidths=col_widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1a3d6d")),
        ("TEXTCOLOR",  (0, 0), (-1, 0), colors.white),
        ("VALIGN",     (0, 0), (-1, -1), "TOP"),
        ("GRID",       (0, 0), (-1, -1), 0.4, colors.HexColor("#b8c6d6")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
            [colors.white, colors.HexColor("#f4f7fb")]),
        ("LEFTPADDING",   (0, 0), (-1, -1), 5),
        ("RIGHTPADDING",  (0, 0), (-1, -1), 5),
        ("TOPPADDING",    (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    parts = [t]
    if caption:
        parts.append(Paragraph(caption, styles["Caption"]))
    return parts

# Usable width on A4 with 1-inch margins = 451 pt
W = 451
def cw(*fracs):
    return [W * f for f in fracs]

# ---------------------------------------------------------------------------
# Footer with page numbers
# ---------------------------------------------------------------------------
def add_page_number(canv, doc):
    canv.saveState()
    canv.setFont("Helvetica", 8)
    canv.setFillColor(colors.HexColor("#777777"))
    canv.drawString(1 * inch, 0.6 * inch,
                    "Early Violence Detection - Proposed Model Solution")
    canv.drawRightString(A4[0] - 1 * inch, 0.6 * inch,
                         "Page %d" % doc.page)
    canv.setStrokeColor(colors.HexColor("#cccccc"))
    canv.setLineWidth(0.4)
    canv.line(1 * inch, 0.75 * inch,
              A4[0] - 1 * inch, 0.75 * inch)
    canv.restoreState()

# ---------------------------------------------------------------------------
# Document content
# ---------------------------------------------------------------------------
story = []

# ---- Title block ----
story.append(Spacer(1, 30))
story.append(Paragraph(
    "Early Violence Detection:<br/>A Defensible Model Solution",
    styles["TitleBig"]))
story.append(Paragraph(
    "Visibility-Aware Interaction Forecasting with Causal Evidence "
    "and Event-Level Evaluation",
    styles["Subtitle"]))
story.append(Spacer(1, 10))
story.append(Paragraph(
    "Prepared for K. H. Dissanayake (IT23423992)", styles["Meta"]))
story.append(Paragraph(
    "Group J26-DS-320, Data Science", styles["Meta"]))
story.append(Paragraph(
    "Early Aggression and Violence Detection", styles["Meta"]))
story.append(Paragraph("9 December 2026", styles["Meta"]))
story.append(Spacer(1, 18))

# ---- Abstract ----
story.append(Paragraph(
    "<b>Abstract.</b> This document specifies a proper solution for early "
    "physical-fight detection: warn 1-3 seconds before first physical contact "
    "using only past video, while controlling false alarms and explicitly "
    "representing partial visibility. The proposed model is a Visibility-Aware "
    "Interaction Forecaster (VAIF). It combines causal pose geometry for tracked "
    "person pairs, frozen whole-frame RGB features, explicit observed/estimated/"
    "missing masks, a small temporal head, an optional future-geometry auxiliary "
    "loss, and a quality-based abstention policy. The solution is constrained by "
    "the project evidence: whole-scene GRU pilots failed to generalize, ST-GCN "
    "operating points did not justify replacement, and the best exploratory trial "
    "(5/26 timely warnings) used repeatedly inspected Re-DID data. Therefore the "
    "contribution is not a new architecture alone; it is a frozen, source-grouped, "
    "event-level protocol combined with a visibility-aware interaction model. "
    "No new model training or full regression suite was performed to create this "
    "document, and no deployment promotion is claimed.",
    styles["AbstractBox"]))

# ---- Contents ----
story.append(Paragraph("Contents", styles["H1"]))
contents = [
    "1. Executive summary",
    "2. Problem definition and constraints",
    "3. Proposed model: Visibility-Aware Interaction Forecaster",
    "4. Data and label strategy",
    "5. Evaluation protocol",
    "6. Implementation sequence",
    "7. What this solution does not claim",
    "8. Technologies and research foundations",
    "9. Datasets and next data options",
    "10. Conclusion and safe progress statement",
    "References",
]
for c in contents:
    story.append(Paragraph(c, styles["SolutionBullet"]))
story.append(PageBreak())

# =========================================================================
# 1. Executive summary
# =========================================================================
story.append(Paragraph("1. Executive summary", styles["H1"]))
story.append(Paragraph(
    "The project goal is to use only video observed so far to warn of an "
    "impending physical fight 1-3 seconds before first physical contact, while "
    "limiting false alarms. An integrated prototype exists: YOLO11n-Pose, "
    "ByteTrack, causal pose processing, ST-GCN baselines, CPU V-JEPA feature "
    "experiments, recurrent-model trials, and event-level evaluation tools. "
    "However, reliable generalization is not established. The strongest observed "
    "exploratory trial gives timely warnings for 5 of 26 Re-DID diagnostic "
    "recordings (19.23%), with one alarm on 1,032 seconds of weak no-fight "
    "controls. That trial is not the development-selected model.",
    styles["Body"]))
story.append(Paragraph(
    "The proper solution is a <b>visibility-aware, interaction-centered causal "
    "forecasting model</b> trained on explicit pre-incident labels and evaluated "
    "on a fresh, source-grouped protocol. It must report timely event recall, "
    "lead-time distribution, false alarms per hour, and pose-quality coverage "
    "jointly. It must not rely on repeatedly inspected Re-DID scores for model "
    "selection, and it must not promote weak fight labels to semantic precursor "
    "labels.",
    styles["Body"]))

# =========================================================================
# 2. Problem definition
# =========================================================================
story.append(Paragraph("2. Problem definition and constraints", styles["H1"]))

story.append(Paragraph("2.1 Task definition", styles["H2"]))
story.append(bullets([
    "<b>Target:</b> physical fights between people only. Shootings and other "
    "anomaly classes are excluded.",
    "<b>Decision horizon:</b> a warning is timely if it occurs in "
    "[contact - 3 s, contact - 1 s].",
    "<b>Input causality:</b> only frames available at decision time. No centered "
    "windows, no future filling, no future observations.",
    "<b>Output:</b> a risk flag for human review, not a claim about intent.",
    "<b>Abstention:</b> when pose evidence is insufficient, the system abstains "
    "rather than forcing a prediction.",
]))

story.append(Paragraph("2.2 Evidence-based constraints", styles["H2"]))
story.append(bullets([
    "The default ST-GCN checkpoint remains "
    "<font face='Courier' size='8.5'>baseline_weak_onset_guarded_v1.pt</font>; "
    "no deployment promotion was justified.",
    "The recurrent pilot failed to improve held-source early warning. All three "
    "tested models gave 0/26 timely Re-DID diagnostic warnings.",
    "Re-DID is useful for first-contact timing diagnostics but has been repeatedly "
    "inspected; it must not be used for further model selection.",
    "UBI-Fights publisher frame-level fight labels are weak proxies for 1-3 s "
    "future-onset targets; they do not verify threatening cues or first contact.",
    "The strict local readiness view has zero verified precursor-positive sources, "
    "zero verified negative sources, and zero confirmed first-contact sources.",
]))

# =========================================================================
# 3. Proposed model
# =========================================================================
story.append(Paragraph(
    "3. Proposed model: Visibility-Aware Interaction Forecaster",
    styles["H1"]))
story.append(Paragraph(
    "The proposed model is a lightweight, CPU-feasible, two-stream architecture. "
    "The design principle is: <i>do not model violence directly; model observable "
    "escalation of risk between interacting people while explicitly representing "
    "what the model can and cannot see.</i>",
    styles["Body"]))

story.append(Paragraph("3.1 Input streams", styles["H2"]))
for f in make_table(
    ["Stream", "Input", "Rationale"],
    [
        ["Interaction geometry",
         "For each tracked person pair: hip-centered, scale-normalized COCO-17 "
         "skeletons, per-joint confidence, relative torso displacement.",
         "Coarse interaction geometry is auditable and can be competitive with "
         "richer pose descriptors under a fixed pipeline. Start simple."],
        ["Appearance context",
         "Frozen V-JEPA 2.1 features from whole-frame crops around the "
         "interacting pair (not tight person crops).",
         "Whole-frame context has been observed to exceed tight person-crop "
         "appearance on larger splits. Treat interaction-only vs whole-scene as "
         "an ablation, not an assumption."],
    ],
    cw(0.20, 0.40, 0.40),
    "Table 1. Two causal input streams for VAIF."
):
    story.append(f)

story.append(Paragraph("3.2 Visibility-aware evidence representation", styles["H2"]))
story.append(Paragraph(
    "For every joint and person pair, carry three explicit masks through the "
    "entire model:", styles["Body"]))
story.append(bullets([
    "<b>Observed:</b> detector confidence above threshold.",
    "<b>Estimated:</b> bounded, past-only, same-track temporal fill.",
    "<b>Missing:</b> abstain; do not impute.",
]))
story.append(Paragraph(
    "These masks are concatenated as channels alongside geometric features. The "
    "temporal head must learn to down-weight estimated evidence and abstain when "
    "missing evidence dominates. This extends the existing causal pose pipeline, "
    "which already supports confidence filtering, observed/estimated/missing "
    "masks, bounded same-track filling, and scene/identity resets.",
    styles["Body"]))

story.append(Paragraph("3.3 Temporal head and future auxiliary loss", styles["H2"]))
story.append(Paragraph(
    "Use a small shared two-layer MLP over per-pair features, followed by a "
    "causal temporal aggregation layer (1D convolution or a very small GRU over "
    "a fixed past window). Train with two heads:", styles["Body"]))
story.append(numbered([
    "<b>Risk head:</b> binary early-risk score for the decision window.",
    "<b>Future-state auxiliary head:</b> predict next-step relative geometry "
    "(displacement, velocity change) from current evidence.",
]))
story.append(Paragraph(
    "The future loss must respect masks: do not compute future loss for joints "
    "that are missing or estimated with low confidence. This is an AVT-style "
    "future-loss idea applied to interaction geometry, not whole-scene "
    "appearance. The previous whole-scene GRU with future loss failed; this "
    "version is more constrained and interaction-focused.",
    styles["Body"]))

story.append(Paragraph("3.4 Abstention and alarm policy", styles["H2"]))
story.append(Paragraph(
    "At each decision point the model outputs a risk score, evidence coverage "
    "(fraction of pair-relevant joints observed), and uncertainty (variance "
    "across fixed seeds or ensemble disagreement). A predefined quality gate is "
    "applied: if coverage falls below a development-selected threshold, the "
    "system abstains and emits no alarm. The alarm policy must freeze smoothing, "
    "confirmation, cooldown, and threshold search before final evaluation. "
    "Research candidates are not operational alerts.",
    styles["Body"]))

# =========================================================================
# 4. Data strategy
# =========================================================================
story.append(Paragraph("4. Data and label strategy", styles["H1"]))
story.append(Paragraph(
    "The model will not work without the right labels. No matching publicly "
    "obtainable explicit pre-incident annotation release was verified in the "
    "project's bounded audits. Therefore, use a three-tier label strategy and "
    "keep tiers strictly separate.", styles["Body"]))

for f in make_table(
    ["Tier", "Data role", "Rule"],
    [
        ["Tier A: explicit pre-incident risk",
         "Primary training target. Closest match is the published 443-example "
         "pre-incident set from the 'Can We Anticipate Violence?' work, if terms "
         "and mapping are obtainable.",
         "Use for fitting and primary evaluation. If unobtainable, document the "
         "blocker honestly; do not silently substitute weak labels."],
        ["Tier B: first-contact timing diagnostics",
         "Re-DID. Publisher interaction boundaries start at first contact.",
         "Evaluation only, never fitting. Do not use for repeated model "
         "selection. Freeze behind a one-time evaluation gate."],
        ["Tier C: weak fight / no-fight pretraining",
         "UBI-Fights and audited RWF-2000 negatives.",
         "Representation initialization only. Publisher binary fight labels are "
         "not precursor labels. Do not report Tier C numbers as early-warning "
         "performance."],
    ],
    cw(0.22, 0.39, 0.39),
    "Table 2. Three-tier label strategy."
):
    story.append(f)

story.append(Paragraph("4.1 Grouping and leakage control", styles["H2"]))
story.append(Paragraph(
    "Group all clips from the same original video, scene, and event into the same "
    "split. If the 443-example set uses source-level separation, preserve it. If "
    "assembling a new set, freeze grouping before any model fitting. Overlapping "
    "windows from one video are correlated; window counts are not independent "
    "sample counts.", styles["Body"]))

# =========================================================================
# 5. Evaluation protocol
# =========================================================================
story.append(Paragraph("5. Evaluation protocol", styles["H1"]))
story.append(Paragraph(
    "The evaluation must be frozen before the final run. Report coverage "
    "alongside recall.", styles["Body"]))

story.append(Paragraph("5.1 Primary endpoints", styles["H2"]))
story.append(bullets([
    "<b>Timely event recall:</b> eligible contact events with a warning in "
    "[contact - 3 s, contact - 1 s], divided by all eligible events. Pose "
    "abstentions remain misses in the end-to-end denominator.",
    "<b>Lead time:</b> contact timestamp minus warning timestamp, using one "
    "frozen event-matching rule. Report median and interquartile range, not only "
    "the best example.",
    "<b>False alarms per hour:</b> unmatched warning episodes on scoped benign "
    "footage divided by benign hours. Fix episode merging and cooldown in "
    "advance; disclose exposure and source count.",
    "<b>Secondary measures:</b> window precision, recall, F1, AUROC, AP, "
    "trapezoidal PR-AUC, observed/estimated/missing-joint coverage, abstention "
    "rate, CPU latency, and inference continuity.",
]))

story.append(Paragraph("5.2 Required comparisons and controls", styles["H2"]))
for f in make_table(
    ["Control", "Purpose"],
    [
        ["Matched ST-GCN and frozen-RGB linear readout on identical sources",
         "Show that any gain is not just a stronger backbone."],
        ["Interaction-only versus whole-scene",
         "Test whether interaction focus actually helps. Do not assume it does."],
        ["Visibility masks on/off",
         "Isolate the contribution of abstention and evidence separation."],
        ["Future loss on/off",
         "Isolate the contribution of forecasting."],
        ["Pre-onset-only scoring with sequence-length control",
         "Screen for provenance artifacts such as title cards, watermarks, and "
         "source-specific shortcuts."],
        ["Cluster-bootstrap intervals over source groups",
         "Avoid point estimates on overlapping windows."],
    ],
    cw(0.44, 0.56),
    "Table 3. Required controls for a defensible claim."
):
    story.append(f)

# =========================================================================
# 6. Implementation sequence
# =========================================================================
story.append(Paragraph("6. Implementation sequence", styles["H1"]))
story.append(numbered([
    "<b>Freeze the protocol first.</b> Write label mapping, source grouping, "
    "endpoint definitions, threshold-search space, abstention rule, smoothing, "
    "confirmation, and cooldown before touching the model.",
    "<b>Build the pair-feature cache.</b> Reuse YOLO11n-Pose, ByteTrack, and "
    "causal masks. For each decision window, emit pair geometry, confidence "
    "masks, and frozen V-JEPA whole-frame features. Do not compute new features "
    "on the fly during fitting.",
    "<b>Train one matched linear baseline first.</b> Logistic regression on pair "
    "geometry + masks + appearance features. If this is at chance on development "
    "groups, a GRU will not save it.",
    "<b>Add the temporal head with future loss as an ablation.</b> Compare "
    "linear, temporal classification-only, and temporal + future loss. Use three "
    "fixed seeds.",
    "<b>Apply the frozen quality gate and alarm policy on development only.</b> "
    "Never tune the gate on Re-DID.",
    "<b>Run final evaluation once on the fresh cohort.</b> Preserve all outputs, "
    "including failed runs and abstentions. If timely recall is 0, report it "
    "with the coverage breakdown.",
]))

# =========================================================================
# 7. What this does not claim
# =========================================================================
story.append(Paragraph("7. What this solution does not claim", styles["H1"]))
story.append(bullets([
    "It does not claim that interaction focus will outperform whole-scene "
    "context. That is an ablation.",
    "It does not claim novelty from adding audio or a transformer. Multimodal "
    "pre-incident risk is already studied.",
    "It does not treat higher AUROC on reused validation data as deployment "
    "justification. The readout candidate already showed AUROC can improve while "
    "recall/F1 do not beat the baseline.",
    "It does not promote the 5/26 pairwise trial to a deployed model. That trial "
    "is an exploratory diagnostic.",
    "It does not silently promote weak publisher fight labels to explicit "
    "precursor labels.",
]))

# =========================================================================
# 8. Technologies
# =========================================================================
story.append(Paragraph("8. Technologies and research foundations", styles["H1"]))
for f in make_table(
    ["Technology / paper", "Role in the solution"],
    [
        ["ST-GCN [1]",
         "Skeleton baseline. Its action-recognition formulation does not by "
         "itself establish pre-contact anticipation; needs causal boundaries and "
         "a separate anticipation target."],
        ["ByteTrack [2]",
         "Tracking stage under imperfect visibility. Not cross-camera identity "
         "recognition; track IDs do not prove identity under overlap."],
        ["UBI-Fights [3]",
         "Main weak-label training and development foundation. Publisher "
         "frame-level fight labels are weak proxies for future-onset targets."],
        ["BEHAVE [4]",
         "Acted interaction categories and activity ranges; auxiliary fitting "
         "and hard-negative activities. Ordinary release does not establish "
         "separate pre-fight labels."],
        ["RWF-2000 [5]",
         "Surveillance fight/nonfight clips; audited training-negative subset "
         "only. Clip classification is not first-contact timing."],
        ["Blunsden and Fisher pre-fight [6]",
         "Establishes pre-fight recognition is not new. Its continuous method "
         "uses a centered window; this project must use past-only inputs."],
        ["Anticipative Video Transformer [8]",
         "Motivates causal action anticipation with future-feature prediction. "
         "The small CPU future-feature GRU pilot is not an AVT reproduction."],
        ["Penchala et al. [9]",
         "Closest prior work on pre-incident risk with facial appearance, "
         "aligned audio, and pose-derived motion. Neither multimodal anticipation "
         "nor pose-plus-audio alone should be claimed as new."],
        ["XD-Violence [12]",
         "Weakly supervised audio-visual violence detection; motivates a future "
         "audio comparison. Original violence labels are not explicit "
         "pre-incident cue labels."],
        ["Holmes-VAU [13]",
         "Long-video anomaly understanding with hierarchical annotations; "
         "screened related method and possible contextual data resource."],
        ["V-JEPA 2.1 [10]",
         "Frozen RGB feature extractor for CPU-feasible experiments. CPU-adapted "
         "use is not full encoder fine-tuning or an official full-resolution "
         "benchmark."],
        ["Ultralytics pose [11]",
         "COCO-17 landmark output for YOLO11n-Pose."],
    ],
    cw(0.32, 0.68),
    "Table 4. Research papers and technologies relevant to the solution."
):
    story.append(f)

# =========================================================================
# 9. Datasets
# =========================================================================
story.append(Paragraph("9. Datasets and next data options", styles["H1"]))
for f in make_table(
    ["Dataset / source", "Possible role", "Decision / condition"],
    [
        ["Published 443-example pre-incident task [9]",
         "Closest semantic match for risk training.",
         "Priority: obtain existing risk labels, source offsets, split mapping, "
         "and usable terms. The paper alone does not supply an obtainable "
         "release."],
        ["2009 extra pre-fight labels [6]",
         "Acted precursor benchmark / proof of concept.",
         "Request or locate actual additional label files. Ordinary BEHAVE "
         "markup cannot substitute. Keep acted-domain claims separate."],
        ["Re-DID [7]",
         "Publisher first-contact timing diagnostics.",
         "Already used. Useful for timing; not enough for explicit precursor "
         "training or a fresh independent claim. Evaluation only."],
        ["XD-Violence [12]",
         "Audio-visual representation or detection pretraining.",
         "Useful subject to release terms and grouped deduplication. Original "
         "weak labels do not satisfy explicit precursor scope."],
        ["UBI-Fights [3]",
         "Weak-label pretraining and development foundation.",
         "Weak publisher labels only; do not promote to precursor labels."],
        ["BEHAVE [4]",
         "Acted interaction transfer and hard negatives.",
         "Auxiliary fitting only; ordinary release is not a pre-fight label "
         "set."],
        ["RWF-2000 [5]",
         "Audited training negatives.",
         "Binary clip labels only; no invented positive onset timestamps."],
        ["NTU CCTV-Fights [16]",
         "Additional detection-domain diversity.",
         "Institutional request and approval required. Fight intervals do not "
         "establish explicit precursor labels."],
        ["Xentim synthetic skeleton [14]",
         "Possible synthetic phase/contact transfer.",
         "Gated files; card says internal evaluation only. Exact labels and "
         "publication permissions need clarification. Not a real CCTV result."],
        ["Simuletic pose sample [15]",
         "Optional pose robustness testing.",
         "Audited 103 images / 103 labels / zero videos; COCO-17 person poses, "
         "not temporal precursor labels."],
        ["SCFD, Violence-Cap, VA30, SynthBanshee [17-20]",
         "Screened sources.",
         "Do not currently establish an obtainable, explicit, verified "
         "pre-incident training release. VA30 onset corrections are AI-produced, "
         "not human review."],
    ],
    cw(0.24, 0.30, 0.46),
    "Table 5. Datasets and data options."
):
    story.append(f)

# =========================================================================
# 10. Conclusion
# =========================================================================
story.append(Paragraph(
    "10. Conclusion and safe progress statement", styles["H1"]))
story.append(Paragraph(
    "The proper solution is a visibility-aware interaction forecaster with "
    "explicit evidence masks, a small causal temporal head, an optional "
    "future-geometry auxiliary loss, a frozen abstention and alarm policy, and a "
    "source-grouped event-level evaluation protocol. Its primary training target "
    "must be explicit pre-incident risk labels. Re-DID remains a diagnostic "
    "timing set only. Weak UBI/RWF labels may initialize representations but "
    "must not be reported as early-warning ground truth. No model should be "
    "promoted until a meaningful, reproducible independent gain is demonstrated "
    "at an acceptable alarm budget.",
    styles["Body"]))
story.append(Paragraph(
    "<b>Safe progress statement.</b> \"I have specified a causal, "
    "visibility-aware interaction-forecasting architecture with explicit "
    "evidence masks, a frozen abstention policy, and a source-grouped evaluation "
    "protocol. The next evidence needed is one matched-data training run on an "
    "explicit pre-incident label set, evaluated once on a fresh cohort with "
    "false alarms per hour and coverage reported jointly. Until that run is "
    "complete, no promotion is justified.\"",
    styles["Callout"]))

# =========================================================================
# References
# =========================================================================
story.append(PageBreak())
story.append(Paragraph("References", styles["H1"]))

refs = [
    "S. Yan, Y. Xiong and D. Lin. Spatial Temporal Graph Convolutional Networks "
    "for Skeleton-Based Action Recognition. AAAI, 2018. "
    "https://arxiv.org/abs/1801.07455",

    "Y. Zhang et al. ByteTrack: Multi-Object Tracking by Associating Every "
    "Detection Box. ECCV, 2022. https://arxiv.org/abs/2110.06864",

    "B. Degardin and H. Proenca. Human Activity Analysis: Iterative "
    "Weak/Self-Supervised Learning Frameworks for Detecting Abnormal Events. "
    "IJCB, 2020. Dataset: https://socia-lab.di.ubi.pt/EventDetection/",

    "S. J. Blunsden and R. B. Fisher. The BEHAVE video dataset: ground truthed "
    "video for multi-person behavior classification. Annals of the BMVA, "
    "2010(4), 1-12. "
    "https://groups.inf.ed.ac.uk/vision/DATASETS/BEHAVEDATA/INTERACTIONS/index.html",

    "M. Cheng, K. Cai and M. Li. RWF-2000: An Open Large Scale Video Database "
    "for Violence Detection. ICPR 2020; arXiv version, 2020. "
    "https://arxiv.org/abs/1911.05913",

    "S. J. Blunsden and R. B. Fisher. Pre-Fight Detection: Classification of "
    "Fighting Situations Using Hierarchical AdaBoost. VISAPP, 2009. "
    "https://homepages.inf.ed.ac.uk/rbf/PAPERS/sbvisapp09.pdf",

    "Re-DID: Real-life Events Dyadic Interaction Dataset. Official publisher, "
    "data description, first-contact annotation rule and downloads. "
    "https://loki.disi.unitn.it/~ReDID/",

    "R. Girdhar and K. Grauman. Anticipative Video Transformer. ICCV, 2021. "
    "https://arxiv.org/abs/2106.02036",

    "S. Penchala, M. Y. Mujawar, N. A. Golilarz, S. Mittal and S. Rahimi. "
    "Can We Anticipate Violence? Multimodal Learning from Pre-Incident "
    "Behavioral Cues. arXiv:2609.40014v1, 30 September 2026. Preprint. "
    "https://arxiv.org/html/2609.40014v1",

    "Meta / facebookresearch. V-JEPA 2 and 2.1 official code and model "
    "repository. Technical source. https://github.com/facebookresearch/vjepa2",

    "Ultralytics. Pose estimation documentation. Technical reference. "
    "https://docs.ultralytics.com/tasks/pose/",

    "P. Wu et al. Not only Look, but also Listen: Learning Multimodal Violence "
    "Detection under Weak Supervision. ECCV, 2020. "
    "https://arxiv.org/abs/2007.04687",

    "H. Zhang et al. Holmes-VAU: Towards Long-term Video Anomaly Understanding "
    "at Any Granularity. CVPR, 2025. "
    "https://github.com/pipixin321/HolmesVAU",

    "Xentim. Violence Detection Dataset v1.1 sample card. Synthetic; gated; "
    "access and terms unresolved. "
    "https://huggingface.co/datasets/xentim/violence-detection-sample",

    "Simuletic. CCTV Aggressive Poses & Fight Detection Dataset. Public "
    "synthetic pose-image sample card. "
    "https://huggingface.co/datasets/Simuletic/CCTV_Aggressive_Poses_Fight_Detection_Dataset",

    "NTU ROSE Lab. CCTV-Fights dataset access page. Registration/approval "
    "required. https://rose1.ntu.edu.sg/dataset/cctvFights/",

    "VA30 / violence_anticipation project. Derived targets and AI-origin onset "
    "corrections; not a verified human precursor release. "
    "https://github.com/nathangamache/violence_anticipation",

    "Surveillance Camera Fight Dataset. Publisher repository; short binary "
    "fight/nonfight clips. "
    "https://github.com/seymanurakti/fight-detection-surv-dataset",

    "Violence-Cap. Dataset card; captions/frame labels, not established "
    "explicit precursor labels. "
    "https://huggingface.co/datasets/bart-khalid/Violence-Cap",

    "SynthBanshee. Synthetic audio-generation software; not a matched real CCTV "
    "precursor benchmark. https://github.com/DataHackIL/SynthBanshee",
]

for i, r in enumerate(refs, 1):
    story.append(Paragraph("[%d] %s" % (i, r), styles["RefItem"]))

# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------
doc = SimpleDocTemplate(
    OUTPUT,
    pagesize=A4,
    leftMargin=1 * inch, rightMargin=1 * inch,
    topMargin=0.9 * inch, bottomMargin=0.9 * inch,
    title="Early Violence Detection - A Defensible Model Solution",
    author="K. H. Dissanayake (IT23423992)",
    subject="Early Aggression and Violence Detection - Proposed Model Solution",
)
doc.build(story, onFirstPage=add_page_number, onLaterPages=add_page_number)
print("Created:", OUTPUT)