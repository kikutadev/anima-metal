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
    from mlx import nn
    from mlx.utils import tree_flatten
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
    expected = set(k for k,_ in tree_flatten(model.parameters()))
    supplied = set(k for k,_ in tree_flatten(pending))
    if not expected <= supplied:
        raise ValueError(f'Missing DiT weights: {sorted(expected-supplied)[:12]}')
    model.update(pending, strict=False)
    del pending
    model.apply_compute_precision(ComputePrecision(mx.float16))
    bits=int(args[7]) if len(args)>7 else 16
    quantized=[]
    if bits!=16:
        def predicate(name,module):
            parts=name.split('.')
            if len(parts)!=4 or parts[0]!='blocks' or parts[2]!='mlp' or parts[3] not in ('layer1','layer2'):
                return False
            return {'bits':8 if bits==4 and int(parts[1]) in (0,1,26,27) else bits,'group_size':64,'mode':'affine'}
        nn.quantize(model,group_size=64,bits=bits,class_predicate=predicate)
        quantized=[(k,m.bits) for k,m in model.named_modules() if isinstance(m,nn.QuantizedLinear)]
        if len(quantized)!=56:
            raise ValueError(f'Expected 56 MLP projections: {quantized}')
    mx.eval(model.parameters())
    gc.collect()
    mx.clear_cache()
    w, h, steps = map(int, args[3:6])
    ctx = mx.array(np.fromfile(args[1], dtype='<u2').reshape(1, -1, 1024)).view(mx.bfloat16)
    x = mx.array(np.fromfile(args[2], dtype='<f4').reshape(1, 16, h//8, w//8))
    sigmas=np.asarray(json.loads(Path(args[8]).read_text()),dtype=np.float32)
    assert len(sigmas)==steps+1
    mx.eval(x, ctx)
    setup = time.monotonic()-start
    mx.reset_peak_memory()
    start = time.monotonic()
    trace = []
    for i in range(steps):
        t = time.monotonic()
        v = model(x, mx.array([float(sigmas[i])], dtype=mx.float32), ctx).astype(mx.float32)
        x = x + mx.array(float(sigmas[i+1]-sigmas[i]), dtype=mx.float32)*v
        mx.eval(x)
        trace.append(time.monotonic()-t)
    elapsed = time.monotonic()-start
    mem = footprint()
    np.asarray(x).astype('<f4').tofile(args[6])
    print(json.dumps({'setup_seconds':setup,'denoise_seconds':elapsed,'memory':mem,
                      'peak_mlx_bytes':mx.get_peak_memory(),'step_seconds':trace,'quantized_projections':quantized}))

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
    a.add_argument('--precisions',type=int,nargs='+',choices=(16,8,4),default=[16,8,4])
    a.add_argument('--adaptive',action='store_true')
    a.add_argument('--native-only',action='store_true')
    p=a.parse_args(args)
    if p.repeats<1 or not (16<=p.width<=4096 and 16<=p.height<=4096 and 1<=p.steps<=100) or p.width%16 or p.height%16: a.error('positive repeats; dimensions divisible by 16')
    if len(set(p.precisions))!=len(p.precisions): a.error('duplicate precisions')
    p.output.mkdir()
    # Exclude inherited tuning settings from both backends.
    env={k:v for k,v in os.environ.items() if not k.startswith('ANIMA_')}
    def call(label, cmd):
        print(label, file=sys.stderr, flush=True)
        start=time.monotonic()
        with (p.output/f'{label.replace(" ","-")}.stderr').open('w') as err:
            r=subprocess.run([str(x) for x in cmd],env=env,check=True,stdout=subprocess.PIPE,stderr=err,text=True)
        data=json.loads(r.stdout)
        data['process_wall_seconds']=time.monotonic()-start
        return data
    o=p.output
    context=o/'context.bf16'
    noise=o/'noise.f32'
    np.random.default_rng(42117).standard_normal((16,p.height//8,p.width//8),dtype=np.float32).tofile(noise)
    call('encode shared context',[p.exe,'encode',p.qwen,p.dit,p.qwen_tokenizer,p.t5_tokenizer,p.prompt,context])
    plan=call('plan',[p.exe,'plan',p.width,p.height,p.steps,'--preset=exact'])
    sigmas=[r['sigma'] for r in plan['trace']]+[plan['trace'][-1]['next_sigma']]
    schedule=o/'schedule.json'
    schedule.write_text(json.dumps(sigmas))
    configs=[]
    for bits in p.precisions:
        configs.append(('rust',bits,False))
        if p.adaptive and bits!=16: configs.append(('rust',bits,True))
        if not p.native_only: configs.append(('mlx',bits,False))
    result={'device':subprocess.check_output(['sysctl','-n','machdep.cpu.brand_string'],text=True).strip(),
            'system_memory_bytes':int(subprocess.check_output(['sysctl','-n','hw.memsize'])),
            'model':p.dit.name,'checkpoint_sha256':digest(p.dit),
            'native_binary_sha256':digest(p.exe),'prompt_sha256':digest(p.prompt),
            'width':p.width,'height':p.height,'steps':p.steps,
            'reference':'MLX standard kernels, FP16 attention/MLP, BF16 residual; MLP-only group-64 quantization with same protected blocks; quantizer formats and attention arithmetic differ',
            'mlx_cache_limit_bytes':1024*2**20,'mlx_version':importlib.metadata.version('mlx'),'mflux_version':importlib.metadata.version('mflux'),
            'context_sha256':digest(context),'noise_sha256':digest(noise),'sigma_schedule':sigmas,
            'memory_metric':'macOS proc_pid_rusage lifetime physical footprint for both DiT processes',
            'runs':[],'images':{}}
    def save():
        (o/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    def label_for(name,bits,adaptive):
        return f'{name}-{bits}'+('-adaptive' if adaptive else '')
    for repeat in range(p.repeats):
        order=configs if repeat%2==0 else list(reversed(configs))
        for name,bits,adaptive in order:
            label=label_for(name,bits,adaptive)
            path=o/f'{label}-{repeat}.f32'
            if name=='rust':
                cmd=[p.exe,'denoise',p.dit,context,p.width,p.height,p.steps,42117,path,noise,'--preset=exact',f'--mlp-bits={bits}']
                if adaptive: cmd.append('--quant-adaptive')
                if max(p.width,p.height)>=2048: cmd.extend(['--block-chunk=1','--mlp-rows=4096'])
            else:
                cmd=[sys.executable,__file__,'_mlx',p.dit,context,noise,p.width,p.height,p.steps,path,bits,schedule]
            r=call(f'{label}-{repeat}',cmd)
            if name=='rust':
                assert r['mlp_bits']==bits and r['quant_adaptive']==adaptive and r['self_attention_pv']=='fp32'
            assert r['memory']['peak_physical_footprint_bytes']
            latent=np.fromfile(path,dtype='<f4')
            assert latent.size==p.width*p.height//4 and np.isfinite(latent).all()
            row={'backend':name,'bits':bits,'adaptive':adaptive,'repeat':repeat,'denoise_seconds':r['denoise_seconds'],
                 'setup_seconds':r['setup_seconds'],'process_wall_seconds':r['process_wall_seconds'],
                 'memory':r['memory'],'latent_sha256':digest(path)}
            if name=='rust':
                row.update(quant_scratch_bytes=r['quant_scratch_bytes'],execution_metrics=r['execution_metrics'],
                           effective_settings={k:r[k] for k in ('block_chunk','mlp_rows','fused_gelu','fused_residual','direct_attention','large_mlp_tiles','reuse_encoder','self_attention_pv','sampler')})
            else: row['quantized_projections']=r['quantized_projections']
            result['runs'].append(row)
            save()
            print(json.dumps(row),flush=True)
    for name,bits,adaptive in configs:
        label=label_for(name,bits,adaptive)
        call(f'decode-{label}',[p.exe,'decode',p.vae,o/f'{label}-0.f32',p.width,p.height,o/f'{label}.png'])
        result['images'][label]=digest(o/f'{label}.png')
    def pixels(label):
        return np.asarray(Image.open(o/f'{label}.png').convert('RGB'),dtype=np.float32)
    result['common_decoder_rgb_mae']={}
    for name,bits,adaptive in configs:
        label=label_for(name,bits,adaptive)
        ref=label_for(name,16,False)
        if ref in result['images']: result['common_decoder_rgb_mae'][label]=float(np.abs(pixels(label)-pixels(ref)).mean())
        if adaptive: result['common_decoder_rgb_mae'][label+'_vs_tile']=float(np.abs(pixels(label)-pixels(label_for(name,bits,False))).mean())
    save()
    print(json.dumps(result,indent=2))

if __name__=='__main__':
    if sys.argv[1:2]==['_mlx']: mlx_run(sys.argv[2:])
    else: run(sys.argv[1:])
