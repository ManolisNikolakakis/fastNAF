import pickle
import numpy as np

def normalize(vol):
    return (vol - vol.min()) / (vol.max() - vol.min())

def psnr(arr1, arr2):
    mse = np.mean((arr1 - arr2) ** 2)
    return 100.0 if mse == 0 else 20 * np.log10(1.0 / np.sqrt(mse))

with open('asdpocs_result.pkl', 'rb') as f:
    data1 = pickle.load(f)

with open('../../data/chest_50.pickle', 'rb') as f:
    data2 = pickle.load(f)

prior_recon = normalize(data1['prior_recon'])
volume = normalize(data2['image'])

print(f"PSNR: {psnr(prior_recon, volume):.4f} dB")