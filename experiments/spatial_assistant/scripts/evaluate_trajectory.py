"""Rigid SE(3), no scale fitting, translational ATE against TUM ground truth."""
import argparse
import json
from pathlib import Path
import numpy as np


def evaluate(estimated,ground_truth,max_dt=.02):
    est=np.loadtxt(estimated,ndmin=2)
    gt=np.loadtxt(ground_truth,ndmin=2)
    pairs=[]
    used=set()
    for row in est:
        i=int(np.argmin(np.abs(gt[:,0]-row[0])))
        if abs(gt[i,0]-row[0])<=max_dt and i not in used:
            pairs.append((row[1:4],gt[i,1:4]))
            used.add(i)
    if len(pairs)<3:
        raise ValueError("At least 3 timestamp associations required")
    a,b=np.array(pairs).transpose(1,0,2)
    ac,bc=a-a.mean(0),b-b.mean(0)
    u,_,vt=np.linalg.svd(ac.T @ bc)
    correction=np.eye(3)
    correction[-1,-1]=np.linalg.det(vt.T @ u.T)
    R=vt.T @ correction @ u.T
    aligned=ac @ R.T+b.mean(0)
    errors=np.linalg.norm(aligned-b,axis=1)
    return {"associated_poses":len(pairs),"estimated_poses":len(est),
            "alignment":"rigid SE3, no scale fitting","max_association_dt_s":max_dt,
            "translation_ate_rmse_m":float(np.sqrt(np.mean(errors**2))),
            "translation_ate_median_m":float(np.median(errors)),
            "translation_ate_max_m":float(errors.max())}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("estimated",type=Path);p.add_argument("ground_truth",type=Path)
    p.add_argument("--out",type=Path)
    args=p.parse_args()
    report=json.dumps(evaluate(args.estimated,args.ground_truth),indent=2)
    print(report)
    if args.out: args.out.write_text(report+"\n")
