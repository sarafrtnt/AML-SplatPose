"""
These functions apply synthetic defects to a 3D Gaussian Splatting model. 
Each one return (modified_model, idx):
-modified_model: a structured NumPy array where each row is a Gaussian of the model with the defect applied; 
-idx: a boolean Numpy array that marks the defective Gaussian used to render the ground-truth mask. 
For stain and burr, idx refers to modified_model but, for missing, it refers to healthy model because
those Gaussians have been removed.

"""
import numpy as np #needed to manage the .ply table
import torch
from plyfile import PlyData, PlyElement

#Costant of the degree-0 spherical harmonic: rgb = 0.5 + SH_C0 * f_dc
SH_C0 = 0.2821

#Utility functions

def load_ply(path):
    """Read a .ply file and return its table."""
    return PlyData.read(path)["vertex"].data #Each "vertex" is a Gaussian

def save_ply(model,path):
    """Write the table back to a .ply file."""
    PlyData([PlyElement.describe(model,"vertex")]).write(path)

def positions(model):
    """Positions of all Gaussians as an array of shape (N,3)."""
    return np.stack([model["x"],model["y"],model["z"]],axis=1)

def distances_from(model, center):
    """Euclidean distance of every Gaussian from a point."""
    xyz = torch.from_numpy(positions(model)) #(N,3)
    center = torch.as_tensor(center,dtype=torch.float32) #(3,)
    return torch.linalg.norm(xyz-center, dim=1)
    
def box_selection(model,center,sides):
    """Boolean array: Gaussians inside a Lego brick"""
    xyz = torch.from_numpy(positions(model))
    center = torch.as_tensor(center,dtype=torch.float32)
    half = torch.as_tensor(sides, dtype=torch.float32)/2
    return ((xyz-center).abs()<=half).all(dim=1).numpy()

def outward_direction(model,center,patch=0.08):
    """Unit normal to the surface at 'center'."""
    center = np.asarray(center,dtype=np.float32)
    solid = positions(model)[model["opacity"]>0] #visible Gaussians
    
    #PCA on the neighbours
    near = solid[np.linalg.norm(solid-center,axis=1)<patch]
    normal = np.linalg.eigh(np.cov(near.T))[1][:,0] #eigenvalues are ascending
    
    #The normal should point away from the object's center
    outward = center-solid.mean(axis=0)
    return normal if normal @ outward >=0 else -normal
    
#Defects functions

def stain(model,center,radius,rgb):
    """Change the color of the Gaussians near a point called 'center'."""
    idx = (distances_from(model,center)<float(radius)).numpy()
    f_dc = (torch.tensor(rgb,dtype=torch.float32)-0.5)/SH_C0
    modified = model.copy() #no modify the healthy model
    for c in range(3): #red,green,blue
        modified[f"f_dc_{c}"][idx]=f_dc[c].item()
    return modified,idx

def missing(model,idx):
    """Remove the Gaussians selected by 'idx'."""
    return model[~idx].copy(),idx

def burr(model,center,radius,steps,step_length):
    """Add a small protrusion by copying surface Gaussian outwards."""
    direction=outward_direction(model,center)
    base = model[(distances_from(model,center)<float(radius)).numpy()] #Gaussians to be copied
    new = np.tile(base,steps)
    offsets=np.repeat(np.arange(1,steps+1)*step_length,len(base))
    for axis,name in enumerate(["x","y","z"]):
        new[name] += offsets*direction[axis]
    modified = np.concatenate([model,new])
    idx = np.arange(len(modified))>=len(model)
    return modified,idx