#!/usr/bin/env python3
"""MobileRUA RobotAgentBench: audited native execution projection, no reupload.

Source: MobileRUA/MobileRUA-Dataset, Copyright (c) 2026 MobileRUA Authors, MIT.
Preserves actual public tool arguments/results and recorded primitive code. The
OpenAI-style wrapper is a projection, not the unavailable original API wire
transcript. Never execute recorded robot code. No synthetic reasoning is added.
"""
# MIT License
# 
# Copyright (c) 2026 MobileRUA Authors
# 
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
# 
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
# 
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

from __future__ import annotations
import argparse
import collections
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import tarfile
import urllib.request

REPO = 'MobileRUA/MobileRUA-Dataset'
REV = '88db72880a9cd36203ae972e388152e51e101b08'
BASE = f'https://huggingface.co/datasets/{REPO}/resolve/{REV}/'
INDEX = 'robotagentbench/metadata/episodes.jsonl'
MANUAL = 'robotagentbench/shared/general.md'
CAMERAS = ('head', 'left', 'right', 'navigation')
SAMPLE = ('ep010', 'ep021', 'ep059', 'ep072', 'ep097')
TOOLS = [
    {'type':'function','function':{'name':'public_tool','description':'Recorded read-only/perception tool invocation in the MobileRUA public API; name and arguments are exact source values. This wrapper is a representation, not an executable API.','parameters':{'type':'object','properties':{'name':{'type':'string'},'arguments':{'type':'object'}},'required':['name','arguments']}}},
    {'type':'function','function':{'name':'execute_primitive','description':'Recorded single robo.* primitive command; code is inert text, not executed by the converter.','parameters':{'type':'object','properties':{'code':{'type':'string'}},'required':['code']}}}
]

def sha(data): return hashlib.sha256(data).hexdigest()
def encode(obj): return json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(',',':'))
def readlines(data): return [json.loads(s) for s in data.decode('utf-8').splitlines() if s.strip()]
def require(condition, message):
    if not condition: raise ValueError(message)

def local_or_download(rel, root, offline=False):
    path = root / rel
    if not path.exists():
        require(not offline, f'missing offline file {rel}')
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix+'.part')
        with urllib.request.urlopen(BASE+rel, timeout=180) as response, tmp.open('wb') as f:
            shutil.copyfileobj(response, f)
        tmp.replace(path)
    return path

def archive_files(path, entry):
    require(path.stat().st_size == entry['trajectory_bytes'], 'archive length mismatch')
    digest=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''): digest.update(chunk)
    require(digest.hexdigest() == entry['trajectory_sha256'], 'archive SHA mismatch')
    eid=entry['episode_id']
    with tarfile.open(path,'r:gz') as tf:
        entries={}
        for m in tf.getmembers():
            pp=PurePosixPath(m.name)
            require(not pp.is_absolute() and '..' not in pp.parts and pp.parts[0]==eid, 'unsafe archive path')
            if m.isdir(): continue
            require(m.isfile() and m.name not in entries, 'non-file or duplicate tar member')
            entries[m.name]=m
        manifest=json.load(tf.extractfile(entries[f'{eid}/manifest.json']))
        declared={q['path']:q for q in manifest['files']}
        require(len(declared)==len(manifest['files'])==manifest['file_count'], 'manifest duplicate/count mismatch')
        require(set(declared)==set(entries)-{f'{eid}/manifest.json'}, 'manifest membership mismatch')
        data={}
        for name, q in declared.items():
            raw=tf.extractfile(entries[name]).read()
            require(len(raw)==q['size'] and sha(raw)==q['sha256'], f'file SHA/size mismatch {name}')
            data[name.split('/',1)[1]]=raw
        return data

def convert(entry, data, manual, out):
    eid=entry['episode_id']
    official=json.loads(data['official_result.json'])
    require(official['success'] is True and entry['native_success'] is True and official['evaluation_valid'] is not False and entry['evaluation_valid'] is not False and official['score']==official['maximum_score']==entry['score']==entry['maximum_score'], f'{eid}: not strictly full-score success')
    ep=json.loads(data['episode.json'])
    require(ep['episode_id']==eid and ep['task_name']==entry['task_name'], 'episode identity mismatch')
    require(sha(manual)==ep['shared_asset_sha256s']['shared/general.md'], 'manual SHA mismatch')
    calls=readlines(data['agent/calls.jsonl'])
    prim=readlines(data['primitives/calls.jsonl'])
    public=readlines(data['agent/public_tools.jsonl'])
    observations=readlines(data['observations/index.jsonl'])
    require(len(calls)==len(prim)==entry['primitive_calls']>=2, 'primitive/call count mismatch')
    require(len(public)==entry['public_tool_calls'], 'public call count mismatch')
    rank={c['observation_id']:i for i,c in enumerate(calls)}
    require(len(rank)==len(calls), 'ambiguous repeated decision observation; refusing to assign public calls')
    obs={o['observation_id']:o for o in observations if o['observation_id'] is not None}
    req={}
    for name,raw in data.items():
        if name.startswith('agent/requests/') and name.endswith('.json'):
            q=json.loads(raw)
            require(q['observation_id'] not in req, 'ambiguous request')
            req[q['observation_id']]=q
    require(set(rank)==set(req) and set(rank)<=set(obs), 'request/observation identity mismatch')
    order=[rank[x['observation_id']] for x in public]
    require(order==sorted(order), 'nonmonotone public calls')
    require(len({x['call_id'] for x in public})==len(public), 'duplicate public call IDs')
    grouped=collections.defaultdict(list)
    for x in public: grouped[x['observation_id']].append(x)
    messages=[{'role':'system','content':'MobileRUA public skill manual (as released):\n'+manual.decode('utf-8')+'\nTask instruction and context (as released):\n'+data['prompt.txt'].decode('utf-8')}]
    supervise=[]; images=0; masked=0
    def pair(name,cid,args,result,ok):
        nonlocal masked
        idx=len(messages)
        messages.append({'role':'assistant','content':'','tool_calls':[{'id':cid,'type':'function','function':{'name':name,'arguments':encode(args)}}]})
        messages.append({'role':'tool','tool_call_id':cid,'name':name,'content':encode(result)})
        if ok: supervise.append(idx)
        else: masked+=1
    for i,(c,p) in enumerate(zip(calls,prim)):
        oid=c['observation_id']; o=obs[oid]; q=req[oid]
        require(c['status']=='completed' and c['response']==p['code'] and p['observation_id']==oid and p['step']==o['step'], f'{eid}: decision/primitive mismatch')
        require(q['image_sha256']==c['image_sha256'], 'request/call image hash mismatch')
        require(set(q['images'])==set(q['image_sha256']) and set(CAMERAS[:3])<=set(q['images'])<=set(CAMERAS), 'unexpected camera set')
        blocks=[]; used=[]
        for cam in CAMERAS:
            if cam not in q['images']: continue
            ref=q['images'][cam]
            require(ref==o['images'][cam]['path'], 'request/observation image path mismatch')
            raw=data[ref]
            require(sha(raw)==q['image_sha256'][cam]==o['images'][cam]['sha256'], 'decision RGB SHA mismatch')
            rel=f'frames/{eid}/turn_{i:04d}_{cam}.png'; dest=out/rel; dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(raw)
            blocks.append({'type':'image','image':rel});used.append(cam);images+=1
        # The recorded request is the only policy-facing state text used here.
        blocks.append({'type':'text','text':f'Camera order: {used}. Recorded decision-time request:\n'+q['prompt']})
        messages.append({'role':'user','content':blocks})
        for x in grouped[oid]:
            pair('public_tool',x['call_id'],{'name':x['tool'],'arguments':x['arguments']},x['result'],x['success'] is True)
        target=json.loads(data[f"primitives/{p['index']}/request.json"])
        receipt=json.loads(data[f"primitives/{p['index']}/result.json"])
        require(target['code']==p['code'] and target['observation_id']==oid and target['step']==o['step'], 'primitive request mismatch')
        require(receipt['step_before']==o['step'] and receipt['actual_steps']==p['actual_steps'] and receipt['ok']==p['ok'], 'primitive receipt mismatch')
        pair('execute_primitive',f'{eid}_primitive_{p["index"]}',{'code':p['code']},receipt,receipt['ok'] is True)
    require(supervise,'no valid supervised calls')
    return {'uid':'mobilerua_rab_'+eid,'tools':TOOLS,'messages':messages,'supervise':supervise,'meta':{
        'episode_id':eid,'benchmark':'custom_robotagentbench','suite_or_task':entry['task_name'],
        'layout_id':f"{entry['task_name']}/saved_episode_{entry['saved_episode']}",
        'split':'eval','success':True,'success_evidence':f"official_result.json: native success; {entry['score']}/{entry['maximum_score']}; evaluation_valid={entry['evaluation_valid']}",
        'dimension':entry['dimension'],'source_archive':entry['trajectory_path'],'source_revision':REV,'source_archive_sha256':entry['trajectory_sha256'],
        'primitive_calls':len(prim),'public_tool_calls':len(public),'masked_calls':masked,'verified_images':images}}

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',required=True,type=Path)
    ap.add_argument('--source-dir',type=Path,default=Path('/tmp/mobilerua-rab-cache'))
    ap.add_argument('--offline',action='store_true')
    ap.add_argument('--limit',type=int,default=5,choices=range(1,6))
    args=ap.parse_args(); out=args.out;out.mkdir(parents=True,exist_ok=True)
    idx=readlines(local_or_download(INDEX,args.source_dir,args.offline).read_bytes())
    require(len(idx)==100 and len({x['episode_id'] for x in idx})==100,'index drift')
    index={x['episode_id']:x for x in idx}
    manual=local_or_download(MANUAL,args.source_dir,args.offline).read_bytes()
    rows=[]
    for eid in SAMPLE[:args.limit]:
        e=index[eid]; a=local_or_download(e['trajectory_path'],args.source_dir,args.offline)
        row=convert(e,archive_files(a,e),manual,out);rows.append(row)
        print(eid, row['meta'])
    (out/'rollouts.jsonl').write_text(''.join(encode(x)+'\n' for x in rows),encoding='utf-8')
    for f in ('contract.json','submission.json'):
        origin=Path(__file__).resolve().parent/f
        if origin.exists() and origin.resolve()!=(out/f).resolve(): shutil.copyfile(origin,out/f)
    print('Converted',len(rows),'episodes; supervised',sum(len(x['supervise']) for x in rows))
if __name__=='__main__':main()
