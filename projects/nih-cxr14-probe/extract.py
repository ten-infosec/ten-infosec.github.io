import io, glob, os, time, numpy as np, pyarrow.parquet as pq, torch, torchvision
from PIL import Image
torch.set_num_threads(2)
m = torchvision.models.densenet121(weights=torchvision.models.DenseNet121_Weights.IMAGENET1K_V1).eval()
mean = torch.tensor([0.485,0.456,0.406]).view(1,3,1,1); std = torch.tensor([0.229,0.224,0.225]).view(1,3,1,1)
def feats(x):
    with torch.no_grad():
        f = m.features(x); f = torch.relu(f); return torch.nn.functional.adaptive_avg_pool2d(f,1).flatten(1).numpy()
for p in sorted(glob.glob('/home/claude/nih/data/*.parquet')):
    out = '/home/claude/nih/feat/' + os.path.basename(p).replace('.parquet','.npz')
    if os.path.exists(out): continue
    t0=time.time(); pf = pq.ParquetFile(p); F=[]; meta={k:[] for k in ['image_id','patient_id','follow_up','patient_age','patient_sex','view_position','labels']}
    for rg in range(pf.num_row_groups):
        tb = pf.read_row_group(rg).to_pydict(); batch=[]
        for i,img in enumerate(tb['image']):
            im = Image.open(io.BytesIO(img['bytes'])).convert('L').resize((224,224), Image.BILINEAR)
            batch.append(np.asarray(im,dtype=np.float32)/255.)
            for k in meta: meta[k].append(tb[k][i] if k!='labels' else list(tb[k][i]))
            if len(batch)==32 or i==len(tb['image'])-1:
                x = torch.from_numpy(np.stack(batch))[:,None].repeat(1,3,1,1); x=(x-mean)/std
                F.append(feats(x)); batch=[]
    Y=np.zeros((len(meta['labels']),15),dtype=np.int8)
    for i,l in enumerate(meta['labels']):
        for j in l: Y[i,j]=1
    np.savez_compressed(out, X=np.concatenate(F).astype(np.float16), Y=Y, **{k:np.array(v) for k,v in meta.items() if k!='labels'})
    print(os.path.basename(p), len(Y), round(time.time()-t0), 's', flush=True)
