import pickle
import numpy as np

# Load the input
with open('chest_50.pickle', 'rb') as f:
    data = pickle.load(f)

# Get the ground truth volume
reconstruction = data['image']

# Save in the required format
result = {
    'prior_recon': reconstruction,
    'shape': reconstruction.shape,
    'dtype': str(reconstruction.dtype)
}

with open('chest_50_gt_prior.pkl', 'wb') as f:
    pickle.dump(result, f)

print(f"✓ Saved chest_50_prior.pkl")
print(f"  Shape: {reconstruction.shape}")
print(f"  Dtype: {reconstruction.dtype}")
print(f"  Range: [{reconstruction.min():.3f}, {reconstruction.max():.3f}]")