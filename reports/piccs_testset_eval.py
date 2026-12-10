import pickle,numpy as np,sys,os
sys.path.insert(0,'.'); from src.utils.util import get_psnr_3d,get_ssim_3d
O='D:/ReNAF_runs/piccs/'; R='D:/ReNAF_runs/'
P=[('P107','S304'),('P108','S305'),('P109','S305'),('P110','S306'),('P111','S304'),('P112','S306'),('P116','S303'),('P117','S308')]
for v in (10,5):
    a=[]
    for p,t in P:
        gt=pickle.load(open(f'data/4dlung_{p}_{t}_50.pickle','rb'))['image']
        x=np.clip(pickle.load(open(f'{O}test_{p}_{t}_v{v}_r0.8.pkl','rb'))['prior_recon'],0,1)
        y=np.load(f'{R}lung4d_{p}_{t}_renaf_rigu_cw_v{v}/eval/epoch_03000/image_pred.npy').reshape(gt.shape)
        z=np.load(f'{R}lung4d_{p}_{t}_renaf_asdunit_v{v}/eval/epoch_03000/image_pred.npy').reshape(gt.shape)
        a.append([get_psnr_3d(x,gt),get_ssim_3d(x,gt),get_psnr_3d(y,gt),get_psnr_3d(z,gt)])
        print(p,v,' '.join(f'{q:.3f}' if i==1 else f'{q:.2f}' for i,q in enumerate(a[-1])))
    a=np.array(a); print(f'MEAN v{v}: PICCS {a[:,0].mean():.2f}/{a[:,1].mean():.3f}  ReNAF2.0 {a[:,2].mean():.2f}  ReNAF-ASD {a[:,3].mean():.2f}  ReNAF2.0 wins {int((a[:,2]>a[:,0]).sum())}/8  PICCS>ReNAF-ASD {int((a[:,0]>a[:,3]).sum())}/8')
