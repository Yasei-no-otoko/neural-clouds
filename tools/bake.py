"""Build a periodic cumulus field, its light probes, and the training set."""
from pathlib import Path
import subprocess
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter

root = Path("data")
volumes = root / "volumes"
volumes.mkdir(exist_ok=True, parents=True)
generator = root / "bin/cloud"
rng = np.random.default_rng(790)
puffs = []

def bank(x, z, height, width, drift=0.22):
    # Overlapping thermal plumes, broken up further in the 3D density shader.
    floor = rng.uniform(600, 780)
    def plume(cx, cz, h, r):
        n = max(2, int(h / (0.66*r)))
        for t in np.linspace(0.15, 0.85, n):
            rr = min(r, h*.48) * rng.uniform(.73, 1.13) * (1.07-.21*t)
            y = floor+h*t
            ry = min(rr*1.12, max(120, h*.26))
            xx = cx+drift*t*h+r*rng.normal(0,.15)
            zz = cz+.10*t*h+r*rng.normal(0,.16)
            puffs.append([xx, y, zz, rr, ry, rr*rng.uniform(.83, 1.17)])
            for _ in range(7):
                d = rng.normal(size=3)
                d = d / np.linalg.norm(d)
                rad = rr*rng.uniform(.22,.55)
                puffs.append([xx+d[0]*rr*.85, y+d[1]*ry*.92, zz+d[2]*rr*.85,
                              rad, min(ry*.65, rad*1.1), rad])
    plume(x, z, height, width*.56)
    for _ in range(8):
        a = rng.uniform(0, np.pi*2)
        d = rng.uniform(.42, 1.1)
        plume(x+np.cos(a)*width*d, z+np.sin(a)*width*d*.78,
              height*rng.uniform(.45, 1.1)*(1.15-.54*d), width*rng.uniform(.28,.5))

# Leave a flyable channel between the two largest banks.
for args in [(6520,5300,2620,1210), (7510,4260,1130,760),
             (5450,4490,1030,620), (8600,5780,1370,800),
             (1940,4280,2080,1190), (2660,5810,1040,650),
             (11400,2660,890,850), (8700,1460,790,770),
             (1210,8400,2510,1320), (4170,9120,1610,880),
             (6690,11100,2180,1150), (9730,8610,2780,1200),
             (10840,10020,950,1020), (2900,11600,560,590)]:
    bank(*args)
for _ in range(58):
    x,z=rng.uniform(0,12288,2)
    if 2800 < x < 7300 and z < 4400: continue
    r=rng.uniform(100,410)
    for _ in range(5):
        puffs.append([x+rng.normal()*r*.76, rng.uniform(670,910),z+rng.normal()*r*.48,
                      r, r*rng.uniform(.34,.8),r*.86])

np.asarray(puffs, np.float32).tofile(root/"puffs.bin")
subprocess.run([generator, "density"], check=True)
shape = (384,128,384)  # z, altitude, x
rho = np.fromfile(volumes/"cloud.bin", np.uint8).reshape(shape)
# Distance to occupied blocks, periodic across the two horizontal boundaries.
occupied = rho.reshape(192,2,64,2,192,2).max((1,3,5)) > 0
pad = 20
def distance(mask):
    d = distance_transform_edt(np.pad(mask, ((pad,pad),(0,0),(pad,pad)), mode='wrap'))
    return d[pad:-pad,:,pad:-pad]
dist = (distance(occupied) - distance(~occupied)) * 64.
dist -= np.sign(dist)*32
print('Cloud fraction', (rho>0).mean(), 'peak', rho.max(), flush=True)
for i in [0,1]:
    subprocess.run([generator,"depth",str(i)], check=True)
    # Direct-light visibility is blurred at two scales to give the net context
    # about adjacent lit regions. No multi-bounce radiance is stored here.
    tau = np.fromfile(root/"depth.bin", np.float32).reshape(shape)
    vis = np.exp(-.55*tau).reshape(192,2,64,2,192,2).mean((1,3,5))
    def smooth(radius):
        return gaussian_filter(vis, radius/64, mode=('wrap','nearest','wrap'))
    aux = np.stack([.625+dist/2048, np.sqrt(tau.reshape(192,2,64,2,192,2).mean((1,3,5))/36),
                    smooth(120), smooth(490)], axis=-1)
    # Constant values beyond the region queried by the shader compress well.
    aux[...,1:][dist < -620] = 0
    aux[...,2:][dist < -180] = 0
    np.rint(255*aux.clip(0,1)).astype(np.uint8).tofile(volumes/f'probes{i}.bin')
    subprocess.run([generator, "trace", str(i)], check=True)
for path in volumes.glob('*.bin'):
    subprocess.run(["pigz", "-n", "-9", "-kf", path], check=True)
