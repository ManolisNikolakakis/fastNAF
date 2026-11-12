"""Write NAF-format pickles whose train split keeps only the views ReNAF uses for a given
projection_percentage (same index rule as src/trainer.py: torch.linspace(0, n-1, int(n*p/100)).long()).
Val split / GT volume are unchanged. Used to feed external baselines (SAX-NeRF, R2-Gaussian) exactly the
same views. Usage: python dataGenerator/make_view_subsets.py data/chest_50.pickle D:/ReNAF_data/subsets 50 20 10"""
import os, sys, pickle, torch

src, out, pcts = sys.argv[1], sys.argv[2], [float(p) for p in sys.argv[3:]]
data = pickle.load(open(src, 'rb'))
n = len(data['train']['projections'])
name = os.path.basename(src).replace('_50.pickle', '')
os.makedirs(out, exist_ok=True)
for p in pcts:
    k = max(1, int(n * p / 100))
    idx = torch.linspace(0, n - 1, k, dtype=torch.long).numpy()
    d = dict(data)
    d['train'] = {key: v[idx] for key, v in data['train'].items()}
    d['numTrain'] = k
    f = os.path.join(out, f'{name}_{k}v.pickle')
    pickle.dump(d, open(f, 'wb'), protocol=4)
    print(f, 'views', idx.tolist())
