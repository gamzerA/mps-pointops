"""Local-only MPS direct vs tiled comparison. Run from the clean integration checkout."""
from pathlib import Path
import argparse, hashlib, json, os, platform, sys
from datetime import datetime, timezone
from types import SimpleNamespace
import torch
import h5py

root = Path.cwd()
sys.path.insert(0, str(root))
from tools import dgcnn_modelnet40 as dg
from mps_pointops.feature_knn import tiled_knn
from mps_pointops import knn
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
git = lambda *args: dg.pinned._git(root, *args)
dims = (3, 64, 64, 128)
batch = 8
parser = argparse.ArgumentParser()
parser.add_argument("--upstream", type=Path, required=True)
parser.add_argument("--data", type=Path, required=True)
parser.add_argument("--limit", type=int, default=dg.TOTAL)
parser.add_argument("--out", type=Path, required=True)
a = parser.parse_args()
assert not git("status", "--porcelain") and not a.out.exists()
fast = os.environ["PYTORCH_MPS_FAST_MATH"]
assert fast in ("0","1") and os.environ["PYTORCH_ENABLE_MPS_FALLBACK"]=="0"
paths=[root/"tools"/name for name in ("dgcnn_upstream_parity.py","dgcnn_modelnet40.py")]
paths += sorted((root/"mps_pointops").rglob("*.py")) + sorted((root/"mps_pointops/kernels").glob("*.metal"))
record = {
    "source": {"commit":git("rev-parse","HEAD"),"tree":git("rev-parse","HEAD^{tree}"),
               "parents":git("show","-s","--format=%P","HEAD").split(),"dirty":False,
               "files":{str(p.relative_to(root)):sha(p) for p in paths},
               "harness_sha256":sha(Path(__file__))},
    "data": {"name":"Mirrored ModelNet40 HDF5 test", "shards":dg.SHARDS,"samples":a.limit,
             "sampling":"first 1024 points per shape in test file and row order"},
    "upstream": {"commit":dg.pinned.UPSTREAM_COMMIT,"checkpoint_sha256":dg.CHECKPOINT,
                 "model_sha256":dg.pinned.UPSTREAM_MODEL_SHA256,"license_sha256":dg.pinned.UPSTREAM_LICENSE_SHA256},
    "device": {"chip":torch.backends.mps.get_name(),"torch":str(torch.__version__),
              "python":platform.python_version(),"macOS":platform.mac_ver()[0],"h5py":h5py.__version__,
              "mps_fast_math":int(fast),"mps_fallback":0},
    "settings": {"mode":"eval", "batch":batch,"k":dg.K,"emb_dims":1024,
                 "direct":"mps_pointops.knn for all stages",
                 "tiled":"mps_pointops.knn for D=3, mps_pointops.feature_knn.tiled_knn for D=64 and D=128"},
    "started": datetime.now(timezone.utc).isoformat(),
}
u=dg.pinned._upstream(a.upstream)
m=u.DGCNN(SimpleNamespace(k=dg.K,emb_dims=1024,dropout=0.5),output_channels=dg.CLASSES)
dg.load_weights(m,a.upstream/"pytorch/pretrained/model.1024.t7",dg.CHECKPOINT)
m=m.eval().to("mps")
points,labels=dg.read_test(a.data,a.limit)
stages=[dict(dimension=dim, path=("tiled" if dim!=3 else "direct"),batches=0,slots=0,
             mismatched_ids=0,mismatched_distances=0,max_abs_distance_difference=0.) for dim in dims]
pred=[[],[]]
logit_diff=0.
logit_count=0
total_logits=0
def run(x,tiled):
    outputs=[]
    def search(features,k):
        assert k==20 and tuple(features.shape)==(len(x),dims[len(outputs)],1024)
        rows=features.transpose(1,2)
        path=tiled_knn if tiled and rows.shape[-1]!=3 else knn
        d,i=path(rows,rows,k)
        outputs.append((d,i))
        return i
    original=u.knn
    try:
        u.knn=search
        logits=m(x).cpu()
    finally:
        u.knn=original
    assert len(outputs)==4 and bool(torch.isfinite(logits).all())
    return logits,outputs

with torch.inference_mode():
    for start in range(0,len(labels),batch):
        x=points[start:start+batch].permute(0,2,1).to("mps")
        direct,rows=run(x,False)
        tiled,other=run(x,True)
        for stage,(d,i),(dd,ii) in zip(stages,rows,other):
            d,i,dd,ii=d.cpu(),i.cpu(),dd.cpu(),ii.cpu()
            assert d.shape==i.shape==dd.shape==ii.shape==(len(x),1024,20)
            assert bool(torch.isfinite(d).all()) and bool(torch.isfinite(dd).all())
            assert min(int(i.min()),int(ii.min()))>=0 and max(int(i.max()),int(ii.max()))<1024
            stage["batches"]+=1
            stage["slots"]+=i.numel()
            stage["mismatched_ids"]+=int((i!=ii).sum())
            stage["mismatched_distances"]+=int((d!=dd).sum())
            stage["max_abs_distance_difference"]=max(stage["max_abs_distance_difference"],float((d-dd).abs().max()))
        logit_diff=max(logit_diff,float((direct-tiled).abs().max()))
        logit_count+=int((direct!=tiled).sum())
        total_logits+=direct.numel()
        pred[0].extend(direct.argmax(1).tolist())
        pred[1].extend(tiled.argmax(1).tolist())
        if start%400==0:print("processed",len(pred[0]),flush=True)
assert git("rev-parse","HEAD")==record['source']['commit'] and not git('status','--porcelain')
record.update({"stages":stages,"direct":dg.metrics(labels,pred[0]),"tiled":dg.metrics(labels,pred[1]),
    "logits":total_logits, "logit_mismatches":logit_count,"max_abs_logit_difference":logit_diff,
    "prediction_disagreements":sum(x!=y for x,y in zip(*pred)),
    "finished":datetime.now(timezone.utc).isoformat()})
with a.out.open("x") as f:f.write(json.dumps(record,indent=2,allow_nan=False)+"\n")
print(stages,logit_diff,logit_count,record["prediction_disagreements"],record["direct"]["accuracy"],record["tiled"]["accuracy"])
