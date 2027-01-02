"""Small CPU-only test for shared split and shader folding, no GPU or user data."""
import contextlib, tempfile, os, importlib.util, json
from pathlib import Path
import numpy as np
spec=importlib.util.spec_from_file_location('train_custom',Path(__file__).with_name('train_custom.py'))
mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
rng=np.random.default_rng(1)
with tempfile.TemporaryDirectory() as t:
    old=Path.cwd()
    try:
        os.chdir(t);Path('data').mkdir()
        for i in range(4):
            a=rng.normal(size=(32,14)).astype(np.float32);a[:,12:]=abs(a[:,12:]);a.tofile(f'data/train-sample{i}.bin')
        mod.prepare(32,3,8)
        m,a,w=mod.load();assert m['train']==112 and m['holdout']==16
        o=np.fromfile(mod.DIR/'orders.bin',np.uint32).reshape(3,112)
        assert all(np.array_equal(np.sort(x),np.arange(112)) for x in o)
        assert np.isfinite(a).all()
        mod.export(mod.DIR/'init.bin')
        prov=json.loads((mod.DIR/'export-provenance.json').read_text())
        assert prov['shader_sha256']==mod.sha(mod.DIR/'network.glsl')
        mu=np.array(m['mu']);sd=np.array(m['sd']);orig=a[:,:12]*sd+mu
        weights=w.copy();weights[:96]=(weights[:96].reshape(8,12)/sd).flatten();weights[96:104]-=weights[:96].reshape(8,12)@mu
        delta=np.max(np.abs(mod.forward(a[:,:12],w)-mod.forward(orig,weights)))
        assert delta<1e-6,delta
        print('CPU split/permutation/export fold pass; max absolute',delta)
    finally:os.chdir(old)
