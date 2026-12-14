"""Reproduce the fixed PHerc0814 public crop. No training or inference."""
import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
import threading
import xml.etree.ElementTree as ET

import numpy as np
import requests
import zarr

HERE = Path(__file__).resolve().parent
BASE = 'https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/'
CASE = 'PHerc0814'
SEG = 'PHerc0814/segments/20260226000000-46527_2um_try2/'
CT = SEG+'surface-volumes/2.399um-0.22m-78keV-volume-20260309142202.zarr/'
LABELS = SEG+'ink-labels/2.399um-volume-20260309142202/20260918/'
LIMIT = 125*1024**2
SIDE = 1024
TILE = 128
DEPTH = 109

def require(ok, message):
    if not ok:
        raise ValueError(message)

def sha(b):
    return hashlib.sha256(b).hexdigest()

def write_json(path, value):
    path.write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+'\n')

class Data:
    def __init__(self, path, fetch=False):
        self.path=Path(path)
        self.fetch=fetch
        self.lock=threading.Lock()
        self.transfer=0
        self.record={}
        self.path.mkdir(exist_ok=True,parents=True)
        self.expected=json.loads((HERE/'payloads.json').read_text())

    def fetch_key(self,key,cap=8192,query=None):
        require((key.startswith(SEG) or key.startswith('lists/PHerc0814/')) and '..' not in key,key)
        path=self.path/'raw'/key
        if not path.is_file():
            require(self.fetch,'Missing file '+key)
            url=BASE if query else BASE+key
            with self.lock:
                require(self.transfer+cap<=LIMIT,'Transfer cap')
                self.transfer+=cap
            with requests.get(url,params=query,timeout=60,stream=True,allow_redirects=False) as resp:
                require(resp.status_code==200,'HTTP '+str(resp.status_code)+' '+key)
                n=int(resp.headers.get('Content-Length',cap))
                require(n<=cap,'Oversized object '+key)
                b=resp.raw.read(cap+1)
                require(len(b)<=cap and ('Content-Length' not in resp.headers or n==len(b)),key)
            with self.lock:
                self.transfer+=len(b)-cap
                with (self.path/'transfer.tsv').open('a') as f:
                    f.write(str(len(b))+'\t'+key+'\n')
            path.parent.mkdir(exist_ok=True,parents=True)
            if self.expected and not query:
                require(self.expected.get(key)==dict(size=len(b),sha256=sha(b)),'Upstream file changed '+key)
            path.write_bytes(b)
        else:
            b=path.read_bytes()
        record=dict(size=len(b),sha256=sha(b))
        if self.expected and not query:
            require(self.expected.get(key)==record,'Payload drift '+key)
        self.record[key]=record
        return path

    def metadata(self,key):
        return json.loads(self.fetch_key(key).read_bytes())

def geometry(data):
    attrs=data.metadata(CT+'.zattrs')
    group,=attrs['multiscales']
    require(attrs['source_group']==0 and attrs['slice_step']==1 and attrs['num_slices']==109,'Depth')
    require([a['name'] for a in group['axes']]==list('zyx'),'Axes')
    require(group['metadata']['downsampling_method']=='mean','Pooling')
    for level,shape in [(0,[109,8520,13820]),(2,[109,2130,3455])]:
        meta=data.metadata(CT+str(level)+'/.zarray')
        require(meta['shape']==shape and meta['chunks']==[109,128,128],'CT shape or tiling')
        require(meta['dtype']=='|u1' and meta['order']=='C' and meta['compressor'] is None and
                meta['filters'] is None and meta['dimension_separator']=='/','CT encoding')
        dataset=group['datasets'][level]
        expected=[2.399,2.399*2**level,2.399*2**level]
        require(dataset['path']==str(level) and
                dataset['coordinateTransformations'][0]['scale']==expected and
                dataset['coordinateTransformations'][1]['translation']==[0.,0.,0.],'CT geometry')

def raster(data,asset):
    prefix=LABELS+asset+'.zarr/'
    root=data.metadata(prefix+'zarr.json')['attributes']
    ref=root['ink_republish']
    require(ref['asset']==asset and ref['source_entry']=='814/814_46527_2um_try2'
            and ref['atlas_sample']==CASE and ref['atlas_segment']==SEG.split('/')[2],'Label registration')
    require(ref['resolution_um']==2.399 and ref['canvas_offset_yx']==[-21.14,-19.73]
            and ref['package_commit']=='bfef6abe073510ee8b595da390ed1d639316abc8-dirty','Label release')
    scale=root['ome']['multiscales'][0]['datasets'][0]['coordinateTransformations']
    require(scale==[{'type':'scale','scale':[2.399,2.399]}],'Label geometry')
    m=data.metadata(prefix+'0/zarr.json')
    require(m['shape']==[8520,13820] and m['dimension_names']==['y','x'] and m['data_type']=='uint8','Raster encoding')
    require(all(a>=b for a,b in zip(m['chunk_grid']['configuration']['chunk_shape'],m['shape'])),'Expected one label shard')
    key=prefix+'0/c/0/0'
    shard=data.fetch_key(key,5*2**20)
    return zarr.open_array(str(shard.parents[2]),mode='r')

def available(data):
    query={'list-type':2,'prefix':CT+'2/'}
    raw=data.fetch_key('lists/PHerc0814/ct.xml',2**20,query)
    listing=ET.fromstring(raw.read_bytes())
    require(listing.findtext('{*}IsTruncated')=='false','Truncated chunk list')
    present=set()
    for item in listing.findall('{*}Contents'):
        key=item.findtext('{*}Key')
        if key.startswith(CT+'2/0/'):
            require(int(item.findtext('{*}Size'))==109*128**2,'Chunk size')
            present.add(tuple(map(int,key.split('/')[-2:])))
    return present

def choose(data):
    """Match the original kit. No ink values, predictions or validation labels enter this step."""
    geometry(data)
    present=available(data)
    sup=raster(data,'supervision')
    h,w=np.array(sup.shape)//512
    counts=np.zeros((h,w),np.int64)
    for i in range(h):
        strip=np.asarray(sup[i*512:(i+1)*512,:w*512])
        require(np.isin(strip,[0,1,255]).all(),'Supervision encoding')
        counts[i]=((strip>0).reshape(128,4,w,128,4).sum((1,4))==16).sum((0,2))
    candidates=[]
    for i in range(h-7):
        for j in range(w-7):
            if all((y,x) in present for y in range(i,i+8) for x in range(j,j+8)):
                score=int(counts[i+1:i+7,j+1:j+7].sum())
                candidates.append((-score,i,j))
    require(candidates,'No covered crop')
    neg,i,j=min(candidates)
    require(neg<0,'No supervised core')
    return dict(case=CASE,source=CT,label_root=LABELS,
                origin_yx_l2=[128*i,128*j],origin_yx_l0=[512*i,512*j],source_depth=109,
                source_z_half_open=[4,100],shape_zyx=[24,1024,1024],cell_um=9.596,
                available_chunks=len(present),eligible_locations=len(candidates),
                core_fully_supervised_before_signal=-neg,
                method='Max fully supervised interior pixels among complete 8x8 L2 tile squares. Margin 128. Ties by y then x.')

def build(data):
    zarr.config.set({'async.concurrency':1,'threading.max_workers':1})
    chosen=choose(data)
    lock=HERE/'selection.json'
    require(sha(lock.read_bytes().replace(b'\r\n',b'\n'))=='d29eec977ec7b1668f1787b0a5f5adb8935731660c27a1fab5db133548f427d8',
            'Unexpected selection record')
    require(chosen==json.loads(lock.read_bytes()),'Crop selection changed')
    y,x=chosen['origin_yx_l2']
    start,end=chosen['source_z_half_open']
    native=np.empty((DEPTH,SIDE,SIDE),dtype=np.uint8)
    def job(coord):
        i,j=coord
        key=CT+'2/0/'+str(y//TILE+i)+'/'+str(x//TILE+j)
        path=data.fetch_key(key,DEPTH*TILE*TILE)
        require(path.stat().st_size==DEPTH*TILE*TILE,'Incomplete CT')
        native[:,i*TILE:(i+1)*TILE,j*TILE:(j+1)*TILE]=np.fromfile(path,np.uint8).reshape(DEPTH,TILE,TILE)
    with concurrent.futures.ThreadPoolExecutor(6) as pool:
        list(pool.map(job,[(i,j) for i in range(8) for j in range(8)]))
    pooled=np.rint(native[start:end].reshape(24,4,SIDE,SIDE).mean(1)).astype(np.uint8)
    totals=pooled.sum((1,2))
    require((totals>0).all() and len(set(totals.tolist()))==24,'Empty or repeated CT plane')
    arrays={'native':native,'pooled':pooled}
    for asset,threshold in [('supervision',16),('validation',1),('inklabels',8)]:
        src=raster(data,asset)
        tile=src[4*y:4*(y+SIDE),4*x:4*(x+SIDE)]
        require(tile.shape==(4096,4096) and np.isin(tile,[0,1,255]).all(),asset)
        count=(tile>0).reshape(SIDE,4,SIDE,4).sum((1,3))
        arrays[asset]=(count>=threshold).astype(np.uint8)*255
    valid=pooled[4:21].any(0)
    supervised=arrays['supervision']!=0
    validation=arrays['validation']!=0
    core=np.s_[128:-128,128:-128]
    require(int(supervised[core].sum())==chosen['core_fully_supervised_before_signal'],'Registration check')
    checks=dict(supervision=int(supervised.sum()),validation=int(validation.sum()),
                supervised_validation=int((supervised&validation).sum()),
                nonempty_ct=int(valid.sum()),supervised_nonempty_ct=int((supervised&valid).sum()),
                supervised_core=int(supervised[core].sum()),
                supervised_nonempty_core=int((supervised&valid)[core].sum()),
                supervised_validation_core=int((supervised&valid&validation)[core].sum()),
                supervised_outside_validation=int((supervised&valid&~validation).sum()))
    result={k:sha(a.tobytes(order='C')) for k,a in arrays.items()}
    files={}; dest=data.path/'inputs'/CASE
    dest.mkdir(exist_ok=True,parents=True)
    for k,a in arrays.items():
        name=k+'.npy'
        where=dest/name
        if not where.is_file():
            np.save(where,a,allow_pickle=False)
        b=np.load(where,allow_pickle=False)
        require(b.dtype==np.uint8 and b.shape==a.shape and np.array_equal(a,b),'Output differs '+name)
        files[name]=sha(where.read_bytes())
    spec={k:chosen[k] for k in ('source','label_root','origin_yx_l2','source_depth','source_z_half_open')}
    spec['checksums']={'native':result['native'],'stack.npy':result['pooled']}
    spec['checksums'].update({'labels/'+k+'.png':result[k] for k in ('supervision','validation','inklabels')})
    outputs={'inputs.json':{CASE:spec},'hashes.json':{CASE:result},'file_hashes.json':{CASE:files},'coverage.json':checks}
    for name,value in outputs.items():
        expected=HERE/name
        if expected.exists():
            require(json.loads(expected.read_bytes())==value,'Digest mismatch '+name)
        write_json(data.path/name,value)
    payloads={k:r for k,r in data.record.items() if not k.startswith('lists/')}
    if data.expected:
        require(payloads==data.expected,'Upstream file manifest changed')
    write_json(data.path/'payloads.json',payloads)
    print(CASE,'origin YX L2',y,x,'pooled shape',pooled.shape,flush=True)
    print('Coverage',checks,flush=True)
    print('Input hashes',result,flush=True)
    print('S3 object bytes excluding directory listing',sum(v['size'] for v in payloads.values()))
    print('Downloaded bytes this run',data.transfer)
    return arrays

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work',type=Path)
    parser.add_argument('--fetch',action='store_true',help='Allow missing public anonymous S3 reads, up to 125 MiB')
    args=parser.parse_args()
    build(Data(args.work,args.fetch))
