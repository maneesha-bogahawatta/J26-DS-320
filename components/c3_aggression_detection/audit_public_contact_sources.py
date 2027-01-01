import urllib.request as u, json,zipfile,io,hashlib,re
from concurrent.futures import ThreadPoolExecutor
def check(n):
 a=json.load(u.urlopen('https://zenodo.org/api/records/'+str(n),timeout=20))
 for f in a['files']:
  k=f['key']
  if not ('VideoAnnotations' in k or k.endswith('.pdf')) or f['size']>10000000: continue
  b=u.urlopen(f['links']['self'],timeout=30).read()
  assert 'md5:'+hashlib.md5(b).hexdigest()==f['checksum']
  print(k,len(b),f['checksum'])
  if k.endswith('pdf'):
   from pypdf import PdfReader
   t=' '.join(' '.join(p.extract_text() for p in PdfReader(io.BytesIO(b)).pages).split())
   pos=t.index('For FA and RA, the beginning')
   print(t[pos+740:pos+1850].encode('ascii','replace'))
  else:
   z=zipfile.ZipFile(io.BytesIO(b));print(len(z.namelist()),z.namelist()[:4])
   data=[z.read(i) for i in z.namelist() if not i.endswith('/') and '__MACOSX' not in i]
   rows=[json.loads(d) for d in data]
   print(len(rows),sorted({k for r in rows for k in r}),sorted({k for r in rows for o in r['visualObj'] for k in o}))
   print(sorted({o['category'] for r in rows for o in r['visualObj']}))
   print('Possible matches',sum(bool(re.search(rb'fight|contact|aggress|punch|bagarre|coup|agress',d,re.I)) for d in data))
if __name__ == '__main__':
 with ThreadPoolExecutor(2) as pool:list(pool.map(check,[3697806,19171396]))
