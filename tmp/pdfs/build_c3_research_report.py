"""Build an evidence-based C3 report without modifying project research artifacts."""
from pathlib import Path
from html import escape
import hashlib
import json

from reportlab.pdfgen import canvas
from reportlab.platypus import (
    BaseDocTemplate, PageTemplate, Frame, Paragraph, Spacer, Table, TableStyle,
    PageBreak, KeepTogether,
)
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_LEFT
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[2]
C3 = ROOT / 'components/c3_aggression_detection'
OUT = ROOT / 'output/pdf'
OUT.mkdir(parents=True, exist_ok=True)
TARGET = OUT / 'Component_03_Research_Progress_and_Methodology.pdf'
SOURCE = OUT / 'Component_03_Research_Progress_and_Methodology.md'
FONT = Path('C:/Windows/Fonts')
for name, file in [('Arial', 'arial.ttf'), ('Arial-Bold', 'arialbd.ttf'), ('Arial-Italic', 'ariali.ttf')]:
    pdfmetrics.registerFont(TTFont(name, str(FONT / file)))
pdfmetrics.registerFontFamily('Arial', normal='Arial', bold='Arial-Bold', italic='Arial-Italic', boldItalic='Arial-Bold')

NAVY = colors.HexColor('#172D4D')
TEAL = colors.HexColor('#007F86')
INK = colors.HexColor('#24364A')
MUTED = colors.HexColor('#56677A')
PALE = colors.HexColor('#EEF4F8')
LINE = colors.HexColor('#D8E2EA')
AMBER = colors.HexColor('#FFF3DC')
WIDTH, HEIGHT = 595.276, 841.890
LEFT, RIGHT = 47, 47
CONTENT = WIDTH - LEFT - RIGHT

styles = {
    'body': ParagraphStyle('body', fontName='Arial', fontSize=10.1, leading=14.6, textColor=INK, spaceAfter=8),
    'small': ParagraphStyle('small', fontName='Arial', fontSize=8.9, leading=12.4, textColor=MUTED, spaceAfter=6),
    'cell': ParagraphStyle('cell', fontName='Arial', fontSize=9.2, leading=12.5, textColor=INK),
    'headcell': ParagraphStyle('headcell', fontName='Arial-Bold', fontSize=9.2, leading=12.4, textColor=colors.white),
    'h1': ParagraphStyle('h1', fontName='Arial-Bold', fontSize=23, leading=28, textColor=NAVY, spaceAfter=16),
    'h2': ParagraphStyle('h2', fontName='Arial-Bold', fontSize=12.2, leading=16, textColor=TEAL, spaceBefore=8, spaceAfter=7),
    'hero': ParagraphStyle('hero', fontName='Arial-Bold', fontSize=31, leading=37, textColor=NAVY, spaceAfter=17),
    'kicker': ParagraphStyle('kicker', fontName='Arial-Bold', fontSize=10, leading=14, textColor=TEAL, spaceAfter=12),
    'ref': ParagraphStyle('ref', fontName='Arial', fontSize=9.1, leading=12.8, textColor=INK, spaceAfter=10),
    'code': ParagraphStyle('code', fontName='Courier', fontSize=8.0, leading=11.4, textColor=INK, spaceAfter=7),
}
story = []
md = ['# Component 03 - Research Progress and Proposed Methodology', '', 'Evidence reviewed: 9 December 2026.', '']
pages = []

def p(text, style='body'):
    story.append(Paragraph(text, styles[style]))
    md.extend([text.replace('<b>', '**').replace('</b>', '**').replace('<br/>', '\n'), ''])

def h(text):
    story.append(Paragraph(escape(text), styles['h2']))
    md.extend(['### ' + text, ''])

def page(title, label):
    if pages:
        story.append(PageBreak())
    pages.append(title)
    p(label.upper(), 'kicker')
    p(title, 'h1')
    md.extend(['---', ''])

def bullets(items):
    for item in items:
        story.append(Paragraph('&#8226; ' + item, styles['body']))
        md.extend(['- ' + item, ''])

def table(headers, rows, widths):
    data = [[Paragraph(escape(str(t)), styles['headcell']) for t in headers]]
    data += [[Paragraph(str(t), styles['cell']) for t in row] for row in rows]
    tb = Table(data, colWidths=[CONTENT * x for x in widths], repeatRows=1, hAlign='LEFT')
    tb.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), NAVY),
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ('LEFTPADDING', (0, 0), (-1, -1), 9),
        ('RIGHTPADDING', (0, 0), (-1, -1), 9),
        ('TOPPADDING', (0, 0), (-1, -1), 8),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, PALE]),
        ('LINEBELOW', (0, 0), (-1, -1), .4, LINE),
    ]))
    story.extend([tb, Spacer(1, 10)])
    md.append('| ' + ' | '.join(headers) + ' |')
    md.append('| ' + ' | '.join(['---'] * len(headers)) + ' |')
    md.extend('| ' + ' | '.join(str(t).replace('<br/>', '; ') for t in r) + ' |' for r in rows)
    md.append('')

def box(text, caution=False):
    tb = Table([[Paragraph(text, styles['body'])]], colWidths=[CONTENT])
    tb.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), AMBER if caution else PALE),
        ('BOX', (0, 0), (-1, -1), .5, LINE),
        ('LEFTPADDING', (0, 0), (-1, -1), 13),
        ('RIGHTPADDING', (0, 0), (-1, -1), 13),
        ('TOPPADDING', (0, 0), (-1, -1), 12),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
    ]))
    story.extend([tb, Spacer(1, 10)])
    md.extend(['> ' + text, ''])

def ref(n, text, url):
    p(f'<b>[{n}]</b> {escape(text)}<br/><link href="{escape(url, quote=True)}" color="#007F86">{escape(url)}</link>', 'ref')

page('Research progress and\nproposed methodology', 'Component 03 | Evidence review')
p('Early Aggression and<br/>Violence Detection', 'hero')
p('<b>K. H. Dissanayake | IT23423992</b><br/>Group J26-DS-320 | Data Science<br/>Evidence snapshot: 9 December 2026')
box('<b>Research goal:</b> Use only video observed so far to warn of an impending physical fight 1-3 seconds before first physical contact, while limiting false alarms. This goal has not yet been reliably achieved.')
h('What has been completed')
p('An integrated visual prototype, causal pose processing, ST-GCN baselines, CPU V-JEPA feature experiments, recurrent-model trials, dataset/provenance audits and event-level evaluation tools are available. The original team dashboard supports video results, evidence and operator review.')
h('What the evidence currently supports')
p('The strongest observed experimental trial gives timely warnings for <b>5 of 26 Re-DID diagnostic recordings (19.23%)</b>, with one alarm on 1,032 seconds of weak no-fight controls. It is an exploratory trial, not the development-selected or deployed model. These repeatedly inspected data cannot establish independent generalization.')
h('What this document contains')
p('Completed work; actual dataset use; measured successes and failures; relevant papers and technical references; usable and blocked dataset options; a defensible proposed research gap, novelty and methodology; and the next evidence needed.')
p('Status key: <b>Implemented</b> = located in the project; <b>measured</b> = reported by a saved experiment; <b>proposed</b> = a future hypothesis or design. This is a project evidence review, not an exhaustive systematic literature review.', 'small')

page('Completed implementation', '01 | Working system')
box('<b>Existing dashboard path</b><br/>Recorded CCTV video -&gt; YOLO11n-Pose -&gt; ByteTrack -&gt; causal pose-quality processing -&gt; ST-GCN scores -&gt; guarded research candidate -&gt; operator review.')
table(['Area', 'Implemented work and practical limits'], [
    ['Detection and tracking', 'YOLO11n-Pose extracts COCO-17 landmarks; ByteTrack maintains within-camera track hypotheses. Identity continuity under heavy overlap is not guaranteed. [1, 2, 11]'],
    ['Causal skeleton processing', 'Confidence filtering; observed, estimated and missing masks; bounded past-only, same-track filling; scene/identity resets; rejection of insufficient current pose evidence.'],
    ['Model and alert policy', 'Baseline and experimental ST-GCN paths; score smoothing, confirmation, cooldown and quality abstention. Scores are uncalibrated. Research candidates are not operational alerts.'],
    ['Dashboard and evidence', 'Original dashboard/backend and dashboard/frontend integration; upload, annotated video, score graphs, timestamped evidence, saved operator decisions and ZIP export. Authentic recorded-result replay is labelled.'],
    ['Research infrastructure', 'Reusable pose/embedding caches, source-separated fitting/development, locked-test guards, weak/verified evaluation, provisional proposals and reproducible saved-model replay.'],
], [.25, .75])
h('Partial occlusion: what was actually established')
p('An opt-in guarded processor and constrained short-gap motion estimates were tested on native caches and eight dropout/overlap/identity scenarios. Observed joints render green; estimated joints are hollow amber; missing joints are omitted. KNN and anatomical hidden-joint reconstruction are <b>not implemented</b>.')
p('Native usable decisions stayed at 421/640 across default, guarded and motion modes. Changes in model metrics were small and inconsistent; the original preprocessing remains the default. Detector-coordinate dropout tests are proxy tests, not ground truth for truly hidden joints.')
p('Evidence: PP1_MODEL_PROGRESS.md; SKELETON_OCCLUSION_REVIEW.md. Audio fusion, synchronized cross-camera tracking and the newer RGB/GRU experiments are not claimed as deployed dashboard features.', 'small')

page('Datasets actually used', '02 | Data provenance')
table(['Dataset', 'Actual project role', 'Label meaning / limitation'], [
    ['UBI-Fights [3]', 'Main training/development foundation. Locked source split: 791 train, 141 validation, 68 test. Recent RGB fitting: 115 groups, 242 positive / 328 negative windows.', 'Publisher frame-level fight labels. Project 1-3 s future-onset targets are weak proxies; they do not verify threatening cues or first contact.'],
    ['Re-DID [7]', 'All 30 publisher clips obtained; 26 eligible recordings in the existing contact-time diagnostic protocol. Four lack sufficient prehistory.', 'Publisher interaction boundaries start at first contact. Used for diagnostic timing, not fitting. Not a verified precursor-cue training set or an untouched test.'],
    ['BEHAVE [4]', 'Auxiliary fitting only. Four AVIs inspected; one excluded for a frame-count mismatch. Six fight-proxy and eight benign contexts, one session group.', 'Acted activity intervals: 30 weak positive / 166 negative windows. Ordinary markup is not the extra pre-fight label set from the 2009 paper.'],
    ['RWF-2000 [5]', 'Twelve existing training NonFight clips, 120 added negative windows; transfer trials rejected on development performance.', 'Binary clip labels only. No positive onset or precursor timestamp was invented.'],
    ['UBI no-fight controls', '42 diagnostic clips: 192 + 480 + 360 = 1,032 seconds (17 min 12 s).', 'Weak publisher no-fight class. Observed alarms are not independently adjudicated false positives.'],
], [.19, .42, .39])
h('Independent sources matter more than window counts')
p('Overlapping windows from one video are correlated. BEHAVE subclips remain in one session group. The latest recurrent pilot used 32 fitting groups, not 823 independent videos. Exact hashes and sparse frame screening help identify overlap but do not prove exhaustive cross-dataset deduplication.')
p('XD-Violence and RLVS were considered/available in existing project work, but are not counted as training data for the specific recent CPU anticipation experiments above. No locked UBI test video was opened for their fitting or tuning.', 'small')

page('Historical ST-GCN validation', '03 | Fight detection is not anticipation')
p('The PP1 comparison uses <b>224 weak-label windows from 13 represented sources</b>: 51 active-fight positives and 173 negatives. It is a small, reused validation archive, not the whole UBI validation population. Metrics below concern <b>ongoing active fighting</b>.')
table(['Model', 'Threshold', 'AUROC / PR-AUC', 'Precision / Recall / F1'], [
    ['Baseline', '0.611068', '0.5341 / 0.3664', '42.31% / 21.57% / 28.57%'],
    ['Headwise candidate', '0.590869', '0.6723 / 0.3824', '60.00% / 5.88% / 10.71%'],
    ['Readout candidate', '0.669162', '0.6961 / 0.4009', '47.37% / 17.65% / 25.71%'],
], [.24, .17, .23, .36])
table(['Model', 'TP', 'FP', 'TN', 'FN'], [
    ['Baseline', '11', '15', '158', '40'],
    ['Headwise', '3', '2', '171', '48'],
    ['Readout', '9', '10', '163', '42'],
], [.36, .16, .16, .16, .16])
p('<b>Interpretation:</b> Readout ranking improves, but Recall and F1 do not beat the baseline at the stored operating points. Its thresholds were previously explored on reused validation data, so these are exploratory operating-point diagnostics. A higher AUROC alone did not justify replacing the default.')
h('Pose coverage and missed detection')
p('The archive materializes 224/320 candidate cutoffs (70%). A separate, denser runtime replay retains 421/640 decisions (65.78%); it must not be merged into the archive table. Pose abstentions are unknown outputs, not automatically negative labels.')
h('F_9: a documented limitation')
p('The original cached context has 35/40 usable decisions, 16 observed track IDs and nine selected-identity changes. Peak baseline onset/active scores of 0.5556/0.5759 remain below their reference thresholds; active-fight candidate eligibility is disabled. The default produces no candidate. No F_9-specific thresholds or model changes were made.')
p('AUROC measures ranking across thresholds; PR-AUC summarizes precision/recall trade-offs. Neither is classification accuracy, event recall, a calibrated probability, or proof of a 1-3 s warning. AP and trapezoidal PR-AUC are reported separately in the original records.', 'small')

page('CPU early-warning experiments', '04 | Event-level evidence')
p('Recent experiments use frozen V-JEPA 2.1 RGB features, a CPU-adapted 128-pixel crop and lightweight fitted heads. This is not full encoder fine-tuning or an official full-resolution V-JEPA benchmark. Features contain current/past observations only. [10]')
table(['Model / experiment', 'Timely warnings / 26', 'Control alarms / 1,032 s', 'Observed alarms/h'], [
    ['Default ST-GCN', '0 / 26 (0%)', '25', '87.21'],
    ['UBI mean-ranking head', '3 / 26 (11.54%)', '1', '3.49'],
    ['UBI + BEHAVE head', '4 / 26 (15.38%)', '4', '13.95'],
    ['Pairwise weight 0.3 trial', '5 / 26 (19.23%)', '1', '3.49'],
], [.39, .23, .22, .16])
box('<b>Critical selection distinction:</b> Development selection retained the mean-ranking control. The 5/26 pairwise head is the best observed exploratory diagnostic trial, not the selected model. All external trials were reported; their diagnostic scores did not replace the development selection.', True)
h('How the best observed trial works')
p('A linear head uses 768 current embedding features, 768 past-change features and one history-availability mask. Training combines source/class-balanced binary cross-entropy, regularization, training-only hard-negative weighting and same-source, same-scene temporal pairwise ranking. The ranking audit contains 43 eligible context/scene groups and 1,036 comparisons.')
p('At threshold 0.77, five warnings precede published contact by 1.28-2.50 seconds; median lead is 2.48 seconds. The same trial also gives four off-window warnings on fight recordings. These are reported separately from alarms on no-fight footage.')
h('What the comparison does not prove')
p('Re-DID has been repeatedly inspected; the controls total only 17 minutes 12 seconds. One alarm becomes 3.49/h by scaling this short exposure, not by observing a full independent hour. The comparison does not establish an operational rate, statistically reliable superiority or verified semantic precursor recognition.')
p('Evidence: CPU_TEMPORAL_RANKING_RESULTS.md; FROZEN_CONTROL_VALIDATION_RESULTS.md; outputs/published_preincident_audit_v1/comparison.json. The later reproduced reference is the same result, not a new improvement.', 'small')

page('The recurrent AI pilot and safeguards', '05 | Negative results also inform the research')
box('<b>Implemented experimental path</b><br/>Past video -&gt; frozen V-JEPA features -&gt; causal GRU -&gt; predicted future features + weak early-risk score. The recurrent pilot failed to improve held-source early warning.')
p('Dense fitting inputs contain 823 real decision windows from 32 fitting groups: 79 weak positives, 536 weak negatives and 208 unlabeled windows excluded from classification loss. Of the embeddings, 239 were authenticated cache reuses and 584 were newly computed on CPU. Three fixed seeds were averaged.')
table(['Full-feature model', 'Fit AUROC', 'Dev AUROC', 'Dev AP', 'Dev timely hits / 18'], [
    ['Matched linear', '0.9865', '0.4617', '0.1662', '1'],
    ['Causal GRU', '1.0000', '0.4774', '0.1603', '0'],
    ['GRU + future loss', '1.0000', '0.4236', '0.1495', '0'],
], [.33, .15, .16, .15, .21])
p('All three give 0/26 timely Re-DID diagnostic warnings. Both GRUs fail the development alert constraints and receive the explicit disabled threshold 1.000001. Their zero alarms therefore do not demonstrate useful detection. The large fit/development gap indicates poor generalization in this pilot.')
h('Verified evidence remains unavailable')
p('The strict local readiness view has zero verified precursor-positive sources, zero verified negative sources and zero confirmed first-contact sources. The earlier 1,060-record canonical document contains 1,000 weak, 20 provisional AI-review, 21 provisional single-review and 19 unreviewed records. These statuses are not interchangeable with ground truth.')
h('Recorded software verification')
p('The recurrent stage records <b>338 tests plus 65 subtests passed</b>; a later diagnostics-only change records <b>nine relevant tests passed</b>. The PP1 stage records 13 frontend tests and a successful production build. These are historical stage results, not new full-suite runs for this PDF.')
p('The default ST-GCN checkpoint remains baseline_weak_onset_guarded_v1.pt; its recorded SHA256 starts 954559460c10b85c. No deployment promotion was justified. This report creation does not train a model, alter annotations, or change the dashboard.', 'small')

page('Papers and technical foundations', '06 | Literature reviewed - part 1')
p('The references below explain the implemented choices and dataset limits. A reviewed paper is not automatically an implemented method; published benchmark results are not this project\'s results.')
h('[1] ST-GCN - Yan, Xiong and Lin, AAAI 2018')
p('<b>Spatial Temporal Graph Convolutional Networks for Skeleton-Based Action Recognition.</b> Learns spatial and temporal structure from skeleton sequences. It supports the skeleton-model baseline. Its action-recognition formulation does not by itself establish pre-contact anticipation. The project needs causal input boundaries and a separate anticipation target/evaluation.')
h('[2] ByteTrack - Zhang et al., ECCV 2022')
p('<b>Multi-Object Tracking by Associating Every Detection Box.</b> Associates low-score detections with tracklets to reduce missing trajectories. It motivates the tracking stage under imperfect visibility. It is not cross-camera identity recognition, and track IDs do not prove identity when people overlap.')
h('[3] UBI study - Degardin and Proenca, IJCB 2020')
p('<b>Human Activity Analysis: Iterative Weak/Self-Supervised Learning Frameworks for Detecting Abnormal Events.</b> Studies iterative weak/self-supervised anomaly learning and introduces the fight data used here. The project distinguishes publisher binary fight frames from semantic threatening-cue labels; AI proposals remain provisional.')
h('[4] BEHAVE - Blunsden and Fisher, Annals of BMVA 2010')
p('<b>The BEHAVE video dataset: ground truthed video for multi-person behavior classification.</b> Supplies acted interaction categories and activity ranges. It is useful for interaction transfer and hard-negative activities, but its ordinary release does not establish the separate pre-fight labels used by the 2009 study.')
h('[5] RWF-2000 - Cheng, Cai and Li, ICPR 2020')
p('<b>An Open Large Scale Video Database for Violence Detection.</b> Provides surveillance fight/nonfight clips and a detection baseline. The project used only an audited training-negative subset in the recent transfer study. Clip classification is not a first-contact timing task.')
p('Technical implementation reference [11]: Ultralytics pose documentation for COCO landmark output. Architecture and tool names above identify reused technologies; using them together is not sufficient evidence of algorithmic novelty.', 'small')

page('Papers closest to anticipation', '07 | Literature reviewed - part 2')
h('[6] Blunsden and Fisher - Pre-Fight Detection, VISAPP 2009')
p('Studies Normal, Pre-Fight, Fight and Post-Fight categories using hierarchical AdaBoost on BEHAVE/CAVIAR. It establishes that pre-fight recognition is not a new problem. Its continuous method uses a centered temporal window, which can include future observations. The project must use past-only inputs. A public release of its additional pre-fight label files was not verified.')
h('[8] Anticipative Video Transformer - Girdhar and Grauman, ICCV 2021')
p('Combines causal action anticipation with future-feature prediction. It motivated the small CPU future-feature GRU pilot, but that pilot is not an AVT reproduction. Learning predictable future appearance alone did not improve this project\'s held-source early-fight performance.')
h('[9] Penchala et al. - Can We Anticipate Violence?, 2026 preprint')
p('The paper studies pre-incident risk using facial appearance, aligned audio and pose-derived motion, with 443 curated XD-Violence examples and source-separated partitions. Incident footage is excluded from inputs. It is closely related prior work; therefore, neither multimodal anticipation nor pose-plus-audio alone should be claimed as new. Its curated label/media mapping was not verified as publicly downloadable, and clip risk classification differs from continuous 1-3 s event recall and alarms/hour.')
h('[12] Wu et al. - Not only Look, but also Listen, ECCV 2020')
p('Introduces XD-Violence and weakly supervised audio-visual violence detection. It motivates a future audio comparison. The current C3 prototype has not implemented or validated audio-based early warning. Original violence labels cannot be silently promoted to explicit pre-incident cue labels.')
h('[13] Holmes-VAU - Zhang et al., CVPR 2025')
p('Explores long-video anomaly understanding with hierarchical annotations/instructions. It is a screened related method and possible contextual data resource, not an implemented C3 model. Captions and event boundaries are not automatically verified precursors or first physical contact.')
box('<b>Research lesson:</b> A defensible contribution must improve a clearly specified causal task and evaluation protocol. It cannot rely on claiming that existing work only detects fights, or that adding a transformer/audio makes anticipation novel.')

page('Datasets that could be used next', '08 | Suitability and access audit')
table(['Candidate', 'Possible role', 'Current decision / condition'], [
    ['Published 443-example pre-incident task [9]', 'Closest semantic match for risk training.', 'Priority: obtain existing risk labels, source offsets, split mapping and usable terms. The paper alone does not supply an obtainable release.'],
    ['2009 extra pre-fight labels [6]', 'Acted precursor benchmark / proof of concept.', 'Request or locate actual additional label files. Ordinary BEHAVE markup cannot substitute. Keep acted-domain claims separate.'],
    ['Re-DID [7]', 'Publisher first-contact timing diagnostics.', 'Already used. Useful for timing; not enough for explicit precursor training or a fresh independent claim.'],
    ['XD-Violence [12]', 'Audio-visual representation or detection pretraining.', 'Useful subject to release terms and grouped deduplication. Original weak labels do not satisfy the requested explicit precursor scope.'],
    ['Xentim synthetic skeleton sample [14]', 'Possible synthetic phase/contact transfer.', 'Gated files; card says internal evaluation only. Exact labels and training/publication permissions need clarification. Not a real CCTV result.'],
    ['Simuletic pose sample [15]', 'Optional pose robustness testing.', 'Audited 103 images / 103 labels / zero videos; COCO-17 person poses, not temporal precursor labels. Cannot train 1-3 s anticipation from this schema.'],
    ['NTU CCTV-Fights [16]', 'Additional detection-domain diversity.', 'Institutional request and approval required. Fight intervals do not establish explicit precursor labels.'],
], [.25, .28, .47])
p('Other screened sources include SCFD short binary fight clips, Violence-Cap frame/caption data, VA30 derived anticipation targets and SynthBanshee synthetic-audio tooling. They do not currently establish an obtainable, explicit, verified pre-incident training release for this study. VA30 onset corrections are identified as AI-produced, not human review. [17-20]', 'small')
box('<b>Current blocker:</b> No matching publicly obtainable explicit pre-incident annotation release was verified in the bounded audits. This is not proof that none exists. The user\'s explicit-label scope is retained; new onset-derived proxy targets are not substituted.', True)

page('Research gap and proposed novelty', '09 | Defensible contribution statement')
h('Proposed research gap')
box('In the reviewed work, violence detection, pre-segmented pre-fight classification and multimodal pre-incident risk recognition are already studied. The gap to investigate is <b>source-generalizable, continuous, past-only physical-fight anticipation at a 1-3 second horizon, evaluated jointly with false alarms per hour and pose-quality coverage under partial visibility</b>.')
p('This is a scoped research opportunity, not a proven claim that no paper addresses these issues. A formal publication should expand the literature search and compare the same task definitions before claiming a first-of-its-kind contribution.')
h('Proposed novelty / hypothesis')
p('<b>Visibility-aware, person-interaction-centered causal forecasting with uncertainty-based abstention and provenance-aware event evaluation.</b> Test whether focusing on changes between interacting people, while separating observed and estimated evidence, improves timely warnings at a fixed alarm budget compared with ST-GCN and whole-scene RGB readouts.')
table(['Already implemented evidence', 'Proposed work requiring validation'], [
    ['Causal pose masks, bounded same-track estimates, quality abstention, grouped splits and separate weak/provisional evaluation.', 'Learned interaction-focused RGB/pose forecasting and quality-aware fusion; not merely a manually chosen proximity threshold.'],
    ['Frozen RGB readouts, temporal ranking, a tested but unsuccessful whole-scene GRU pilot, event replay and control exposure accounting.', 'A new model must beat matched-data baselines on fresh source groups at a fixed development-selected alarm budget.'],
], [.5, .5])
h('Research questions')
bullets([
    '<b>RQ1:</b> Does interaction-centered causal forecasting improve 1-3 s timely recall at the same false-alarm constraint?',
    '<b>RQ2:</b> How do partial visibility and abstention change recall, coverage and inference continuity?',
    '<b>RQ3:</b> Does any gain persist across unseen source/camera domains after leakage and background shortcuts are controlled?',
])
p('Neither a validated novel architecture nor successful early prediction has been established yet. Negative results, transparent label provenance and reproducible engineering support the research, but do not replace a demonstrated contribution.', 'small')

page('Methodology to test the hypothesis', '10 | Proposed next research protocol')
table(['Stage', 'Procedure and evidence gate'], [
    ['1. Fix the task', 'Physical fights between people only. Exclude shootings and other anomaly classes. Early warning is a risk flag for human review, not a claim about intent.'],
    ['2. Obtain eligible data', 'Acquire existing published explicit pre-incident labels, source mapping and terms. Confirm cue/risk definitions, contact times where available, prehistory and benign coverage. Preserve weak/provisional/uncertain labels separately.'],
    ['3. Freeze grouped splits', 'Group original recordings, scenes and views of the same event together; check duplicates. Fit only on train, choose thresholds on development, reserve a genuinely fresh final cohort. Keep the existing locked UBI test untouched.'],
    ['4. Reuse causal inputs', 'Use existing YOLO11n-Pose, ByteTrack, masks and caches. Proposed person-pair crops and relative-motion streams must contain only frames available by decision time. Reset on identity/scene gaps; never fill from another person or the future.'],
    ['5. Learn and ablate', 'Start with frozen embeddings and a CPU-sized temporal head. Compare RGB-only, pose-only and interaction fusion using the same sources. Test a future-state objective against classification-only; the previous whole-scene GRU failure is a required comparator.'],
    ['6. Choose a policy', 'Predefine the threshold search, alarm budget, smoothing, confirmation and cooldown. Select on development only, include quality abstentions in reporting and use fixed multiple seeds.'],
    ['7. Freeze and evaluate', 'Replay continuously on fresh positives and long benign footage. Report timely event recall, lead time, alarm rate, coverage and secondary window metrics; preserve failed runs and full per-source outputs.'],
], [.23, .77])
p('<b>CPU feasibility:</b> Reuse frozen RGB embeddings and pose caches; train only a small head first. A larger encoder or GPU is not a substitute for valid labels and independent evaluation. Do not continue selecting variants against repeatedly viewed Re-DID scores.')
p('<b>Audio and multiple cameras:</b> Future extensions only. Audio needs aligned real recordings and a missing-audio baseline. Multi-view data require synchronization and event-grouped splits; cross-camera re-identification needs its own evaluation. Multi-camera person tracking is not implemented or validated here.', 'small')

page('Evaluation plan and immediate next steps', '11 | What is needed for a research claim')
h('Primary endpoint definitions')
bullets([
    '<b>Timely event recall:</b> eligible contact events with a warning in [contact - 3 s, contact - 1 s], divided by all eligible events. Pose abstentions remain misses in the end-to-end denominator.',
    '<b>Lead time:</b> contact timestamp minus warning timestamp, using one frozen event-matching rule. Report its distribution, not only the best example.',
    '<b>False alarms per hour:</b> unmatched warning episodes on scoped benign footage divided by benign hours. Fix episode merging/cooldown in advance and disclose exposure and source count.',
    '<b>Secondary measures:</b> window Precision, Recall, F1, AUROC, AP and trapezoidal PR-AUC; observed/estimated/missing-joint coverage; abstention rate; CPU latency and inference continuity.',
])
h('Required comparisons and controls')
p('Use identical eligible sources for ST-GCN, a frozen RGB linear readout and each new temporal model. Separate strict explicit-label evaluation from historical weak-label results. Test interaction crops versus whole scene, future loss on/off, quality policy on/off and RGB versus RGB-plus-pose. Include source-group uncertainty estimates and background/temporal shortcut controls.')
h('Next actions in order')
p('<b>1.</b> Obtain the existing published pre-incident annotation release and terms, beginning with the closest matching study [9]. A request draft exists locally and has not been sent.<br/><b>2.</b> Audit labels/media mapping and freeze a fresh source-separated protocol.<br/><b>3.</b> Reuse the CPU pipeline for one justified, matched-data experiment.<br/><b>4.</b> Promote a model only after meaningful, reproducible independent gains at an acceptable alarm budget. Keep the current default unchanged meanwhile.')
box('<b>Safe progress statement:</b> "I have implemented a causal visual prototype and compared skeleton, frozen RGB and recurrent approaches. The best exploratory diagnostic trial warns 5 of 26 events early, but reliable generalization is not established. My next contribution is to test interaction-focused, visibility-aware forecasting using explicit pre-incident labels and continuous event evaluation."')
p('This PDF was prepared from existing project evidence and primary references. No model training or new full regression suite was performed to create it. Existing datasets, annotations, checkpoints, dashboards and teammate components are preserved.', 'small')

page('References', '12 | Primary papers and technical sources')
ref(1, 'S. Yan, Y. Xiong and D. Lin. Spatial Temporal Graph Convolutional Networks for Skeleton-Based Action Recognition. AAAI, 2018.', 'https://arxiv.org/abs/1801.07455')
ref(2, 'Y. Zhang et al. ByteTrack: Multi-Object Tracking by Associating Every Detection Box. ECCV, 2022.', 'https://arxiv.org/abs/2110.06864')
ref(3, 'B. Degardin and H. Proenca. Human Activity Analysis: Iterative Weak/Self-Supervised Learning Frameworks for Detecting Abnormal Events. IJCB, 2020. Dataset publisher and paper:', 'https://socia-lab.di.ubi.pt/EventDetection/')
ref(4, 'S. J. Blunsden and R. B. Fisher. The BEHAVE video dataset: ground truthed video for multi-person behavior classification. Annals of the BMVA, 2010(4), 1-12. Publisher:', 'https://groups.inf.ed.ac.uk/vision/DATASETS/BEHAVEDATA/INTERACTIONS/index.html')
ref(5, 'M. Cheng, K. Cai and M. Li. RWF-2000: An Open Large Scale Video Database for Violence Detection. ICPR 2020; arXiv version, 2020.', 'https://arxiv.org/abs/1911.05913')
ref(6, 'S. J. Blunsden and R. B. Fisher. Pre-Fight Detection: Classification of Fighting Situations Using Hierarchical AdaBoost. VISAPP, 2009.', 'https://homepages.inf.ed.ac.uk/rbf/PAPERS/sbvisapp09.pdf')
ref(7, 'Re-DID: Real-life Events Dyadic Interaction Dataset. Official publisher, data description, first-contact annotation rule and downloads.', 'https://loki.disi.unitn.it/~ReDID/')
ref(8, 'R. Girdhar and K. Grauman. Anticipative Video Transformer. ICCV, 2021.', 'https://arxiv.org/abs/2106.02036')
ref(9, 'S. Penchala, M. Y. Mujawar, N. A. Golilarz, S. Mittal and S. Rahimi. Can We Anticipate Violence? Multimodal Learning from Pre-Incident Behavioral Cues. arXiv:2609.40014v1, 30 September 2026. Preprint.', 'https://arxiv.org/html/2609.40014v1')
ref(10, 'Meta / facebookresearch. V-JEPA 2 and 2.1 official code and model repository. Technical source; CPU-adapted use is documented in local experiment receipts.', 'https://github.com/facebookresearch/vjepa2')
p('Primary URLs checked for this report on 9 December 2026. Local experiment results are cited separately on the next page. The bibliography distinguishes research papers from software and dataset cards.', 'small')

page('References and local evidence', '13 | Traceability')
ref(11, 'Ultralytics. Pose estimation documentation. Technical reference.', 'https://docs.ultralytics.com/tasks/pose/')
ref(12, 'P. Wu et al. Not only Look, but also Listen: Learning Multimodal Violence Detection under Weak Supervision. ECCV, 2020.', 'https://arxiv.org/abs/2007.04687')
ref(13, 'H. Zhang et al. Holmes-VAU: Towards Long-term Video Anomaly Understanding at Any Granularity. CVPR, 2025. Official implementation/data description:', 'https://github.com/pipixin321/HolmesVAU')
ref(14, 'Xentim. Violence Detection Dataset v1.1 sample card. Synthetic; gated; access and terms unresolved.', 'https://huggingface.co/datasets/xentim/violence-detection-sample')
ref(15, 'Simuletic. CCTV Aggressive Poses & Fight Detection Dataset. Public synthetic pose-image sample card.', 'https://huggingface.co/datasets/Simuletic/CCTV_Aggressive_Poses_Fight_Detection_Dataset')
ref(16, 'NTU ROSE Lab. CCTV-Fights dataset access page. Registration/approval required.', 'https://rose1.ntu.edu.sg/dataset/cctvFights/')
ref(17, 'VA30 / violence_anticipation project. Derived targets and AI-origin onset corrections; not a verified human precursor release.', 'https://github.com/nathangamache/violence_anticipation')
ref(18, 'Surveillance Camera Fight Dataset. Publisher repository; short binary fight/nonfight clips.', 'https://github.com/seymanurakti/fight-detection-surv-dataset')
ref(19, 'Violence-Cap. Dataset card; captions/frame labels, not established explicit precursor labels.', 'https://huggingface.co/datasets/bart-khalid/Violence-Cap')
ref(20, 'SynthBanshee. Synthetic audio-generation software; not a matched real CCTV precursor benchmark.', 'https://github.com/DataHackIL/SynthBanshee')
h('Local project evidence - relative to components/c3_aggression_detection')
p('PP1_MODEL_PROGRESS.md; SKELETON_OCCLUSION_REVIEW.md; DATA_QUALITY_READINESS.md; MODEL_OPTIMIZATION_RESULTS.md; ADDITIONAL_DATASET_RESULTS.md; CPU_TEMPORAL_RANKING_RESULTS.md; CAUSAL_AI_APPROACH_RESULTS.md; PUBLISHED_PREINCIDENT_DATA_AUDIT.md; PUBLIC_PREINCIDENT_FOLLOWUP.md; outputs/published_preincident_audit_v1/comparison.json.', 'small')

class ReportCanvas(canvas.Canvas):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.states = []
    def showPage(self):
        self.states.append(dict(self.__dict__))
        self._startPage()
    def save(self):
        count = len(self.states)
        for state in self.states:
            self.__dict__.update(state)
            self.saveState()
            self.setFillColor(MUTED)
            self.setFont('Arial', 8)
            self.drawString(LEFT, 30, 'C3 | Research evidence and proposed methodology | 09 Dec 2026')
            self.drawRightString(WIDTH-RIGHT, 30, f'{self._pageNumber} / {count}')
            self.restoreState()
            super().showPage()
        super().save()

def decor(c, doc):
    c.saveState()
    c.setFillColor(NAVY)
    c.rect(0, HEIGHT-12, WIDTH, 12, fill=1, stroke=0)
    c.setStrokeColor(LINE)
    c.line(LEFT, 47, WIDTH-RIGHT, 47)
    c.restoreState()

class ResearchDoc(BaseDocTemplate):
    def afterFlowable(self, f):
        if isinstance(f, Paragraph) and f.style.name == 'h1':
            key = f'section-{len(self._bookmarks)}'
            self.canv.bookmarkPage(key)
            self.canv.addOutlineEntry(f.getPlainText(), key, 0, False)
            self._bookmarks.append(key)

doc = ResearchDoc(str(TARGET), pagesize=(WIDTH, HEIGHT), title='Component 03 - Research Progress and Proposed Methodology', author='K. H. Dissanayake | IT23423992', subject='Evidence-based project progress, datasets, literature, proposed research gap and methodology', leftMargin=LEFT, rightMargin=RIGHT, topMargin=45, bottomMargin=60)
doc._bookmarks = []
doc.addPageTemplates(PageTemplate(id='report', frames=Frame(LEFT, 60, CONTENT, HEIGHT-105, leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0), onPage=decor))
doc.build(story, canvasmaker=ReportCanvas)
SOURCE.write_text('\n'.join(md), encoding='utf-8')
reader = PdfReader(TARGET)
extracted = '\n'.join(page.extract_text() for page in reader.pages)
checks = ['19.23%', '1,032', '338 tests', '5 / 26', 'proposed novelty', 'Pre-Fight Detection', '0.6961', 'not yet been reliably achieved']
for value in checks:
    assert value.lower() in extracted.lower(), value
assert len(reader.pages) == len(pages), (len(reader.pages), len(pages))
links = sum(1 for pg in reader.pages for a in pg.get('/Annots', []) if a.get_object().get('/A', {}).get('/S') == '/URI')
assert links >= 20, links
receipt = {
    'pdf': str(TARGET), 'page_count': len(reader.pages), 'planned_page_count': len(pages),
    'link_count': links, 'bytes': TARGET.stat().st_size,
    'sha256': hashlib.sha256(TARGET.read_bytes()).hexdigest(),
    'text_checks_passed': checks, 'new_training_performed': False,
    'report_date': '2026-12-09',
}
(OUT / 'Component_03_Report_QA.json').write_text(json.dumps(receipt, indent=2), encoding='utf-8')
print(json.dumps(receipt, indent=2))
