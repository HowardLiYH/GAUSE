"""Read-only public dataset inventory/HTTP/ZIP-directory intake; no fitting."""
import hashlib,io,json,struct,time,urllib.request,urllib.parse,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parent
REPO='elvishelvis6/CLEAR-Continual_Learning_Benchmark'
LOG=[]
def request(url,start=None,end=None):
 headers={'User-Agent':'GAUSE-Stage9A-research-intake/1.0'}
 if start is not None:headers['Range']=f'bytes={start}-{end}'
 began=time.time()
 try:
  with urllib.request.urlopen(urllib.request.Request(url,headers=headers),timeout=45) as r:
   # Avoid unintended entire archive download when Range is ignored.
   if start is not None and r.status!=206:raise RuntimeError(f'Range request returned HTTP {r.status}')
   body=r.read(16*1024*1024+1)
   if len(body)>16*1024*1024:raise RuntimeError('Small-intake response exceeds 16 MiB')
   LOG.append(dict(url=url,status=r.status,range=[start,end],content_range=r.headers.get('Content-Range'),bytes=len(body),sha256=hashlib.sha256(body).hexdigest(),final_host=urllib.parse.urlparse(r.url).hostname,wall_seconds=time.time()-began))
   return body
 except Exception as e:
  LOG.append(dict(url=url,range=[start,end],error=f'{type(e).__name__}: {e}',wall_seconds=time.time()-began));raise

def main():
 inventory_path=ROOT/'intake/huggingface_inventory.json'
 if inventory_path.exists():
  frozen=json.loads(inventory_path.read_text());rev=frozen['revision'];card=frozen['card_data']
 else:
  info=json.loads(request(f'https://huggingface.co/api/datasets/{REPO}'));rev=info['sha'];card=info.get('cardData')
 tree=json.loads(request(f'https://huggingface.co/api/datasets/{REPO}/tree/{rev}'))
 inventory_path.write_text(json.dumps({'repository':REPO,'revision':rev,'card_data':card,'files':tree},indent=2)+'\n')
 results=[]
 for name in ['clear10-train.zip','clear10-test.zip']:
  f=next(x for x in tree if x['path']==name);size=f['size'];url=f'https://huggingface.co/datasets/{REPO}/resolve/{rev}/{name}'
  row=dict(name=name,url=url,archive_bytes=size,publisher_lfs_sha256=f.get('lfs',{}).get('oid'),actual_full_archive_sha256=None)
  results.append(row)
  try:
   tail=request(url,max(0,size-65557),size-1)
   e=tail.rfind(b'PK\x05\x06');assert e>=0,'No ZIP end record'
   fields=struct.unpack_from('<4s4H2LH',tail,e);entries=fields[4];cd_size=fields[5];cd_offset=fields[6]
   assert cd_size<16*1024*1024 and cd_offset!=0xffffffff,'Unsupported oversized/ZIP64 directory'
   directory=request(url,cd_offset,cd_offset+cd_size-1)
   names=[];at=0
   while at<len(directory):
    assert directory[at:at+4]==b'PK\x01\x02'
    h=struct.unpack_from('<4s6H3L5H2L',directory,at);n,x,c=h[10:13]
    filename=directory[at+46:at+46+n].decode('utf-8')
    names.append(dict(path=filename,compressed_bytes=h[8],uncompressed_bytes=h[9],crc32=h[7],local_header_offset=h[-1],compression=h[4]));at+=46+n+x+c
   assert len(names)==entries,(len(names),entries)
   (ROOT/f'intake/{name}.directory.json').write_text(json.dumps(names,indent=2)+'\n')
   row.update(entries=entries,central_directory_sha256=hashlib.sha256(directory).hexdigest(),feature_members=[n['path'] for n in names if 'moco_b0' in n['path']],metadata_members=[n['path'] for n in names if n['path'].endswith(('class_names.txt','labeled_metadata.json','LICENSE','README.md'))])
  except Exception as e:row['inspection_error']=f'{type(e).__name__}: {e}'
 (ROOT/'intake/archive_availability.json').write_text(json.dumps(results,indent=2)+'\n')
 print(json.dumps([{k:v for k,v in x.items() if k!='feature_members'}|{'feature_members_count':len(x.get('feature_members',[]))} for x in results],indent=2))

if __name__=='__main__':
 try:main()
 finally:(ROOT/'intake/http_requests.json').write_text(json.dumps(LOG,indent=2)+'\n')
