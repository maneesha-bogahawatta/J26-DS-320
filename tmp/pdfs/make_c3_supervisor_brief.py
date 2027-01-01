from pathlib import Path
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.units import mm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, KeepTogether

out=Path('output/pdf/Component_03_Supervisor_Progress_Brief.pdf')
out.parent.mkdir(parents=True,exist_ok=True)
navy=colors.HexColor('#182451'); teal=colors.HexColor('#147d87'); grey=colors.HexColor('#435065')
styles=getSampleStyleSheet()
styles.add(ParagraphStyle(name='TitleCustom',parent=styles['Title'],fontName='Helvetica-Bold',fontSize=16,leading=19,textColor=navy,spaceAfter=8))
styles.add(ParagraphStyle(name='SubCustom',parent=styles['Normal'],fontName='Helvetica',fontSize=9,leading=13,textColor=grey,spaceAfter=10))
styles.add(ParagraphStyle(name='HeadCustom',parent=styles['Heading2'],fontSize=10.5,leading=13,textColor=teal,spaceBefore=9,spaceAfter=4))
styles.add(ParagraphStyle(name='BodyCustom',parent=styles['BodyText'],fontSize=9,leading=13,spaceAfter=5))
styles.add(ParagraphStyle(name='SmallCustom',parent=styles['Normal'],fontSize=7.4,leading=10,spaceAfter=3))
P=lambda t,style='BodyCustom':Paragraph(t,styles[style])
story=[P('Component 03: Early Aggression and Violence Detection','TitleCustom'),
       P('Concise research progress brief for supervisor discussion | 12 December 2026','SubCustom'),
       P('<b>Research aim.</b> Warn 1-3 seconds before first physical contact in person-to-person fights using CCTV video, while limiting false alarms. The current prototype remains a research system; that early-warning goal has not yet been demonstrated.'),
       P('Work completed','HeadCustom'),
       P('Built recorded-video inference and a shared-dashboard workflow with pose tracking, model scores, annotated evidence and operator review. Tested ST-GCN, an observed-pose interaction model, improved pose extraction, and a causal RGB model using frozen V-JEPA 2.1 video features. Preserved source-separated fitting/development data and the existing default checkpoint.'),
       P('Measured evidence','HeadCustom')]
data=[[P('<b>Experiment</b>','SmallCustom'),P('<b>1-3s warning</b>','SmallCustom'),P('<b>False alarms on 0.52h no-fight video</b>','SmallCustom')],
      [P('Retrained pose interaction model','SmallCustom'),P('0/5 fights','SmallCustom'),P('0 (17.63% usable pose decisions)','SmallCustom')],
      [P('Current ST-GCN on recovered poses','SmallCustom'),P('0/5 fights','SmallCustom'),P('12','SmallCustom')],
      [P('New causal RGB scene-relative probe','SmallCustom'),P('0/5 fights','SmallCustom'),P('0; selected threshold suppresses all warnings','SmallCustom')]]
t=Table(data,colWidths=[62*mm,36*mm,72*mm],repeatRows=1,hAlign='LEFT')
t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e9f0f4')),('GRID',(0,0),(-1,-1),.4,colors.HexColor('#cbd5de')),('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),6),('RIGHTPADDING',(0,0),(-1,-1),6),('TOPPADDING',(0,0),(-1,-1),6),('BOTTOMPADDING',(0,0),(-1,-1),6)]))
story.extend([t,Spacer(1,3*mm),P('The five fight recordings are previously used full-recording diagnostics, not an independent test. Development labels are weak onset proxies, not verified pre-contact aggression cues. Zero RGB alarms resulted from a threshold above 1.0, so they do not indicate a useful detector.','SmallCustom'),
 P('Why progress is limited','HeadCustom'),
 P('People are often occluded or not tracked together near contact. The interaction model scored only 17.63% of benign decisions. RGB increased score coverage, but its score did not distinguish imminent contact under the development false-alarm constraints. A within-video check also found no consistent rise in the existing pose score before contact.'),
 P('New research direction','HeadCustom'),
 P('Test <b>within-scene escalation</b>: compare the current video signal with an earlier calm baseline from the same camera. Combine RGB evidence with pose only when pose quality is sufficient, and compare against a video-age baseline to rule out source/setting shortcuts. Use explicit pre-incident cue labels before claiming early aggression recognition.'),
 P('Dataset and immediate next step','HeadCustom'),
 P('PETS2014 ARENA is a promising multi-camera dataset with acted attacks, track-level threat labels and per-second activity labels. Its current download access and exact first-contact timestamps still need verification. VA30 publishes anticipation onset metadata but requires separately obtained videos; its AI-reviewed onset labels are not verified aggression-cue labels. Next: obtain and audit one suitable dataset, then run source-separated within-video evaluation of 1-3s recall, false alarms/hour and coverage.'),
 P('Selected sources','HeadCustom'),
 P('VA30: github.com/nathangamache/violence_anticipation | PETS2014: centaur.reading.ac.uk/47390/ | ARENA threat study: publications.tno.nl/publication/34610211/jZ4Oor/burghouts-2014-instantaneous.pdf','SmallCustom')])

doc=SimpleDocTemplate(str(out),pagesize=A4,rightMargin=19*mm,leftMargin=19*mm,topMargin=18*mm,bottomMargin=18*mm)
doc.build(story)
print(out.resolve())
