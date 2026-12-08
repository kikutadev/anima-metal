"""Optional DiT comparison with MFlux/MLX. Run on an otherwise idle Apple Silicon Mac."""
import argparse
import ctypes
import gc
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

def footprint():
    # macOS rusage_info_v4: 16-byte UUID followed by 28 uint64 fields
    # before ri_lifetime_max_phys_footprint (offset 240).
    buf = (ctypes.c_ubyte * 512)()
    lib = ctypes.CDLL('/usr/lib/libSystem.B.dylib')
    fn = lib.proc_pid_rusage
    fn.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    fn.restype = ctypes.c_int
    if fn(os.getpid(), 4, ctypes.byref(buf)):
        raise OSError('proc_pid_rusage failed')
    return {'peak_physical_footprint_bytes': int.from_bytes(bytes(buf[240:248]), 'little'),
            'peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}

def mlx_run(args):
    from dataclasses import replace
    import mlx.core as mx
    import numpy as np
    from mflux.models.anima.model.anima_transformer.anima_transformer import AnimaTransformer
    from mflux.models.anima.weights.anima_weight_definition import AnimaWeightDefinition as W
    from mflux.models.common.weights.loading.weight_loader import WeightLoader
    from mflux.models.common.compute_precision import ComputePrecision
    mx.set_cache_limit(1024*2**20)
    start = time.monotonic()
    # Load the same explicit checkpoint, excluding unused text adapter.
    # The source snapshot layout is split_files/diffusion_models/<file>.
    path = Path(args[0]).absolute()
    assert path.parent.name == 'diffusion_models' and path.parent.parent.name == 'split_files'
    component = replace(W.source_transformer('anima-turbo'), weight_files=[path.name])
    pending = WeightLoader.load_single_local(component, path.parents[2]).components['transformer']
    pending.pop('llm_adapter', None)
    model = AnimaTransformer()
    model.llm_adapter = None
    model.update(pending, strict=False)
    del pending
    model.apply_compute_precision(ComputePrecision(mx.float16))
    mx.eval(model.parameters())
    gc.collect()
    mx.clear_cache()
    w, h, steps = map(int, args[3:6])
    ctx = mx.array(np.fromfile(args[1], dtype='<u2').reshape(1, -1, 1024)).view(mx.bfloat16)
    x = mx.array(np.fromfile(args[2], dtype='<f4').reshape(1, 16, h//8, w//8))
    sigmas = np.asarray([(1000-i*1000//steps)/1000 for i in range(steps)], dtype=np.float32)
    sigmas = np.append(3*sigmas/(1+2*sigmas), np.float32(0))
    mx.eval(x, ctx)
    setup = time.monotonic()-start
    mx.reset_peak_memory()
    start = time.monotonic()
    trace = []
    for i in range(steps):
        t = time.monotonic()
        v = model(x, mx.array([sigmas[i]], dtype=mx.float32), ctx).astype(mx.float32)
        x = x + mx.array(sigmas[i+1]-sigmas[i], dtype=mx.float32)*v
        mx.eval(x)
        trace.append(time.monotonic()-t)
    elapsed = time.monotonic()-start
    mem = footprint()
    np.asarray(x).astype('<f4').tofile(args[6])
    print(json.dumps({'setup_seconds':setup,'denoise_seconds':elapsed,'memory':mem,
                      'peak_mlx_bytes':mx.get_peak_memory(),'step_seconds':trace}))

def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def run(args):
    import numpy as np
    from PIL import Image
    a=argparse.ArgumentParser(description=__doc__)
    for name in ('exe','qwen','dit','vae','qwen_tokenizer','t5_tokenizer','prompt','output'):
        a.add_argument(name,type=Path)
    a.add_argument('--width',type=int,default=1024)
    a.add_argument('--height',type=int,default=1280)
    a.add_argument('--steps',type=int,default=8)
    a.add_argument('--repeats',type=int,default=2)
    p=a.parse_args(args)
    if p.repeats<2 or not (16<=p.width<=4096 and 16<=p.height<=4096 and 1<=p.steps<=100) or p.width%16 or p.height%16: a.error('at least two repeats; dimensions divisible by 16')
    p.output.mkdir()
    # Exclude inherited tuning settings from both backends.
    env={k:v for k,v in os.environ.items() if not k.startswith('ANIMA_')}
    def call(label, cmd):
        print(label, file=sys.stderr, flush=True)
        start=time.monotonic()
        r=subprocess.run([str(x) for x in cmd], env=env, check=True, stdout=subprocess.PIPE, text=True)
        data=json.loads(r.stdout)
        data['process_wall_seconds']=time.monotonic()-start
        return data
    o=p.output
    context=o/'context.bf16'
    noise=o/'noise.f32'
    np.random.default_rng(42117).standard_normal((16,p.height//8,p.width//8),dtype=np.float32).tofile(noise)
    call('encode shared context',[p.exe,'encode',p.qwen,p.dit,p.qwen_tokenizer,p.t5_tokenizer,p.prompt,context])
    runs=[]
    for repeat in range(p.repeats):
        for name in (('rust','mlx') if repeat%2==0 else ('mlx','rust')):
            path=o/f'{name}-{repeat}.f32'
            if name=='rust':
                cmd=[p.exe,'denoise',p.dit,context,p.width,p.height,p.steps,42117,path,noise,'--preset=exact','--block-chunk=1','--mlp-rows=4096']
            else:
                cmd=[sys.executable,__file__,'_mlx',p.dit,context,noise,p.width,p.height,p.steps,path]
            r=call(f'{name} repeat {repeat+1}',cmd)
            runs.append({'backend':name,'repeat':repeat,'denoise_seconds':r['denoise_seconds'],'setup_seconds':r['setup_seconds'],'process_wall_seconds':r['process_wall_seconds'],'memory':r['memory']})
    for name in ('rust','mlx'):
        call('common decoder '+name,[p.exe,'decode',p.vae,o/f'{name}-0.f32',p.width,p.height,o/f'{name}.png'])
    x=np.asarray(Image.open(o/'rust.png'),dtype=np.float32);y=np.asarray(Image.open(o/'mlx.png'),dtype=np.float32)
    result={'device':subprocess.check_output(['sysctl','-n','machdep.cpu.brand_string'],text=True).strip(),
            'system_memory_bytes':int(subprocess.check_output(['sysctl','-n','hw.memsize'])),
            'model':p.dit.name,'checkpoint_sha256':digest(p.dit),
            'native_binary_sha256':digest(p.exe),'prompt_sha256':digest(p.prompt),
            'width':p.width,'height':p.height,'steps':p.steps,'reference':'MFlux stock DiT, FP16 compute',
            'mlx_cache_limit_bytes':1024*2**20,'mlx_version':importlib.metadata.version('mlx'),'mflux_version':importlib.metadata.version('mflux'),
            'context_sha256':hashlib.sha256(context.read_bytes()).hexdigest(),
            'noise_sha256':hashlib.sha256(noise.read_bytes()).hexdigest(),'runs':runs,
            'common_decoder_rgb_mae':float(np.abs(x-y).mean()),
            'images':{name:digest(o/f'{name}.png') for name in ('rust','mlx')}}
    (o/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))

if __name__=='__main__':
    if sys.argv[1:2]==['_mlx']: mlx_run(sys.argv[2:])
    else: run(sys.argv[1:])
