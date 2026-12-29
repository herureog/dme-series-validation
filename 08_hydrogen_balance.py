"""Hydrogen balance of the neural network: H/C ratio of outlet and feed for the hydrogen-lean feed and for the training data (Section 3.4)."""
import numpy as np, ann, reactor as rx
Y=rx.observed; net=ann.tuned("series",np.arange(240),Y,np.random.default_rng(5))
def bal(o,i): r=i[:,2]/(i[:,1]+i[:,2]); C=o[:,1]+o[:,2]+2*o[:,3]; W=(1+r)*C-(o[:,1]+2*o[:,2]+o[:,3]); return (2*o[:,0]+6*o[:,3]+2*W)/C
Bf=np.array([[14.,12.3,3.2]]*2); Q=np.c_[[250.1,259.3],[5,5],[1,1],Bf]; o=net(Q); print("lean feed H/C in",2*14/15.5,"ANN out",bal(o,Bf),o.round(2))
i=rx.raw[:,7:10]; m=rx.mixed; h=2*i[:,0]/(i[:,1]+i[:,2]); a=bal(net(ann.X),i); y=bal(Y,i)
print("training mixed: H/C in",h[m].min(),h[m].max()," ANN out median ratio to feed",np.median((a/h)[m]),np.percentile((a/h)[m],[2.5,97.5]),"measured",np.median((y/h)[m]))
