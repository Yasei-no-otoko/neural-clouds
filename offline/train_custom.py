"""Common 194-parameter training workload for native Vulkan and PyTorch ROCm.

No GPU is touched by prepare/evaluate. All user-local datasets/weights remain under data.
"""
import argparse,json,hashlib,math,time,subprocess,os
from pathlib import Path
import numpy as np
DIR=Path('data/original')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def forward(x,w):
    a=np.maximum(0,x@w[:96].reshape(8,12).T+w[96:104])
    b=np.maximum(0,a@w[104:168].reshape(8,8).T+w[168:176])
    return np.maximum(0,b@w[176:192].reshape(2,8).T+w[192:])**2
def metrics(x,y,w):
    z=forward(x,w);err=z-y;s=err.sum(1)
    return dict(channel_mae=np.abs(err).mean(0).tolist(),two_channel_mae=float(np.abs(err).mean()),sum_mae=float(np.abs(s).mean()),sum_rmse=float(np.sqrt(np.mean(s*s))),target_mean=y.mean(0).tolist(),finite=bool(np.isfinite(z).all()))
def write_json(p,obj):
    p.write_text(json.dumps(obj,indent=2)+'\n')
def prepare(n,epochs,batch):
    DIR.mkdir(exist_ok=True,parents=True)
    groups=[np.fromfile(f'data/train-sample{i}.bin',np.float32).reshape(-1,14) for i in range(4)]
    if any(len(g)!=n or not np.isfinite(g).all() or (g[:,12:]<0).any() for g in groups):raise ValueError('invalid teacher')
    # Deterministically stratify each sun; held-out points never enter fitting/statistics.
    nh=max(1,n//8);r=np.random.default_rng(493);tr=[];te=[]
    for g in groups:
        per=r.permutation(n);te.append(g[per[:nh]]);tr.append(g[per[nh:]])
    tr=np.concatenate(tr);te=np.concatenate(te);nt,nv=len(tr),len(te)
    mu=tr[:,:12].mean(0,dtype=np.float64);sd=np.maximum(tr[:,:12].std(0,dtype=np.float64,ddof=1),.001)
    a=np.concatenate([tr,te]).astype(np.float32);a[:,:12]=((a[:,:12]-mu)/sd).astype(np.float32)
    init=np.empty(194,np.float32)
    for l,h,b in [(0,104,1/math.sqrt(12)),(104,194,1/math.sqrt(8))]:init[l:h]=r.uniform(-b,b,h-l)
    # Same shuffle for each backend, not same contiguous order every epoch.
    orders=np.stack([r.permutation(nt).astype(np.uint32) for _ in range(epochs)])
    for fn,z in [('normalized.bin',a),('init.bin',init),('orders.bin',orders)]:z.tofile(DIR/fn)
    meta=dict(points_per_sun=n,train=nt,holdout=nv,epochs=epochs,batch=batch,paths_per_point=2048,total_paths=n*4*2048,mu=mu.tolist(),sd=sd.tolist(),hashes={fn:sha(DIR/fn) for fn in ('normalized.bin','init.bin','orders.bin')},teacher_hashes=[sha(f'data/train-sample{i}.bin') for i in range(4)],initial_train=metrics(a[:nt,:12],a[:nt,12:],init),initial_holdout=metrics(a[nt:,:12],a[nt:,12:],init))
    write_json(DIR/'metadata.json',meta);print(json.dumps(meta,indent=2))
def load():
    m=json.loads((DIR/'metadata.json').read_text());a=np.fromfile(DIR/'normalized.bin',np.float32).reshape(-1,14);w=np.fromfile(DIR/'init.bin',np.float32);return m,a,w
def eval_weights(path):
    m,a,w=load();w=np.fromfile(path,np.float32);nt=m['train'];nv=m['holdout'];nh=nv//4
    if w.shape!=(194,) or not np.isfinite(w).all():raise ValueError('invalid weights')
    return dict(train=metrics(a[:nt,:12],a[:nt,12:],w),holdout=metrics(a[nt:,:12],a[nt:,12:],w),by_sun=[metrics(a[nt+i*nh:nt+(i+1)*nh,:12],a[nt+i*nh:nt+(i+1)*nh,12:],w) for i in range(4)],weights_sha256=sha(path))
def native(rep):
    m,a,w=load();gen=Path(os.environ.get('NEURAL_CLOUDS_GENERATOR','data/bin/cloud-vulkan.exe')).resolve();out=[]
    for i in range(rep):
        target=DIR/f'vulkan-{i}.bin'
        start=time.perf_counter();r=subprocess.run([str(gen),'train-custom',str(DIR/'normalized.bin'),str(DIR/'init.bin'),str(DIR/'orders.bin'),str(m['train']),str(m['holdout']),str(m['epochs']),str(m['batch']),str(target)],capture_output=True,text=True,check=True)
        full=time.perf_counter()-start;print(r.stdout,flush=True)
        stats=json.loads(next(x.removeprefix('TRAIN_CUSTOM ') for x in r.stdout.splitlines() if x.startswith('TRAIN_CUSTOM ')))
        out.append(dict(**stats,process_wall_seconds=full,quality=eval_weights(target)))
    write_json(DIR/'vulkan-results.json',out);print(json.dumps(out,indent=2))
def hip(rep):
    import torch
    if not torch.cuda.is_available() or not torch.version.hip:raise RuntimeError('actual HIP GPU required (no CPU fallback)')
    torch.set_num_threads(4);m,a,w=load();nt=m['train'];batch=m['batch'];order=np.fromfile(DIR/'orders.bin',np.uint32).astype(np.int64).reshape(m['epochs'],nt);out=[]
    for i in range(rep):
        target=DIR/f'hip-{i}.bin'
        if target.exists():raise FileExistsError(target)
        torch.cuda.synchronize();st=time.perf_counter()
        inp=torch.from_numpy(a).to('cuda');oi=torch.from_numpy(order).to('cuda');p=torch.nn.Parameter(torch.from_numpy(w.copy()).to('cuda'))
        opt=torch.optim.AdamW([p],lr=.008,weight_decay=1e-5,betas=(.9,.999),eps=1e-8)
        torch.cuda.synchronize();setup=time.perf_counter()-st
        start_evt=torch.cuda.Event(enable_timing=True);end_evt=torch.cuda.Event(enable_timing=True)
        st=time.perf_counter();start_evt.record();steps=0
        for epoch in range(m['epochs']):
            if epoch in (70,98,112):opt.param_groups[0]['lr']*=.35
            for idx in oi[epoch].split(batch):
                x=inp[idx,:12];target_y=inp[idx,12:].sqrt()
                h=torch.nn.functional.linear(x,p[:96].reshape(8,12),p[96:104]).relu()
                h=torch.nn.functional.linear(h,p[104:168].reshape(8,8),p[168:176]).relu()
                d=torch.nn.functional.linear(h,p[176:192].reshape(2,8),p[192:])-target_y
                opt.zero_grad(set_to_none=True);loss=(d[:,0].square()+2*d[:,1].square()).mean();loss.backward();opt.step();steps+=1
        end_evt.record();torch.cuda.synchronize();wall=time.perf_counter()-st;gpu_span=start_evt.elapsed_time(end_evt)/1000
        p.detach().cpu().numpy().tofile(target)
        out.append(dict(train=nt,holdout=m['holdout'],epochs=m['epochs'],batch_size=batch,updates=steps,setup_seconds=setup,training_wall_seconds=wall,gpu_event_span_seconds=gpu_span,torch=torch.__version__,hip=torch.version.hip,device=torch.cuda.get_device_name(0),quality=eval_weights(target)))
        print(json.dumps(out[-1]),flush=True)
    write_json(DIR/'hip-results.json',out)
def export(path):
    m,a,w=load();w=np.fromfile(path,np.float32);mu=np.array(m['mu'],np.float32);sd=np.array(m['sd'],np.float32)
    h=w[:96].reshape(8,12).copy()/sd;b=w[96:104]-h@mu
    weights=[h,b,w[104:168].reshape(8,8),w[168:176],w[176:192].reshape(2,8),w[192:]]
    def pack(name,arr):return name+'('+', '.join(f'{v:.9g}'+('.0' if '.' not in f'{v:.9g}' and 'e' not in f'{v:.9g}' else '') for v in arr.flatten())+')'
    lines=['// Original trained 12->8->8->2; normalization folded into first layer.','vec2 indirect(vec4 f0, vec4 f1, vec4 f2) {']
    for stage in range(2):
        W,B=weights[2*stage:2*stage+2];prev,curr=('f','a') if stage==0 else ('a','b')
        for j in range(len(B)//4):
            idx=slice(4*j,4*j+4);terms=[pack('vec4',B[idx])]+[pack('mat4',W[idx,4*k:4*k+4].T)+' * '+prev+str(k) for k in range(W.shape[1]//4)]
            lines.append('    vec4 '+curr+str(j)+' = max(vec4(0.), '+' + '.join(terms)+');')
    W,B=weights[-2:];lines+=['    vec2 s = max(vec2(0.), '+pack('vec2',B)+' + '+pack('mat4x2',W[:,:4].T)+' * b0 + '+pack('mat4x2',W[:,4:].T)+' * b1);','    return s*s;','}']
    (DIR/'network.glsl').write_text('\n'.join(lines)+'\n')
    write_json(DIR/'export-provenance.json',dict(weights_sha256=sha(path),shader_sha256=sha(DIR/'network.glsl'),quality=eval_weights(path)))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','vulkan','hip','eval','export']);p.add_argument('--points',type=int,default=8192);p.add_argument('--epochs',type=int,default=120);p.add_argument('--batch',type=int,default=2048);p.add_argument('--rep',type=int,default=3);p.add_argument('--weights',type=Path)
    a=p.parse_args()
    if a.mode in ('vulkan','hip') and os.environ.get('NC_GPU_EXCLUSIVE')!='YES':raise RuntimeError('Explicit GPU authorization required')
    if a.mode=='prepare':prepare(a.points,a.epochs,a.batch)
    elif a.mode=='vulkan':native(a.rep)
    elif a.mode=='hip':hip(a.rep)
    elif a.mode=='eval':print(json.dumps(eval_weights(a.weights),indent=2))
    else:export(a.weights)
