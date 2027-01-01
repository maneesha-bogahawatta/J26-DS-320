"""Render only a measured replay that passed both intervention and timing checks."""
from src import alarm_replay as player, intervention_evidence as evidence
from src.foundation_io import read_csv,sha256


def run():
    evidence.run()
    root=evidence.OUT
    source=player.read(player.ann.ROOT/'download.json')['members']
    for r in read_csv(root/'evidence.csv'):
        if r['status']!='specific_loss' or r['both_timely']!='True':
            continue
        folder=root/r['key']/'original'
        rec,trace=evidence.verified(folder)
        matches=[m for m in source if m['sha256']==rec['video']]
        if len(matches)!=1 or not rec['last']['branch'] or any(v['branch'] for v in trace[:-1]):
            raise ValueError('Unverified first decision')
        path=player.ann.ROOT/matches[0]['file']
        if sha256(path)!=rec['video']:
            raise ValueError('Source drift')
        stop=matches[0]['first_contact_frame']
        cap=player.cv2.VideoCapture(str(path))
        fps=cap.get(5)
        cap.release()
        last=rec['last']
        if not fps or abs(stop/fps-last['elapsed']-float(r['repeat_lead']))>1e-6:
            raise ValueError('Boundary mismatch')
        player.render(folder,path,stop,last['t'],last['elapsed'])


if __name__=='__main__':
    run()
