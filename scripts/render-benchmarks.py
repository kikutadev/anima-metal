"""Render README SVGs from checked-in measurements (standard library only)."""
from pathlib import Path
import json
import shutil
import subprocess
from html import escape
from decimal import Decimal, ROUND_HALF_UP

def mean_wall(a,b):
    return float(((Decimal(str(a))+Decimal(str(b)))/2).quantize(Decimal('0.01'),rounding=ROUND_HALF_UP))

ROOT=Path(__file__).resolve().parents[1]
def read(name):
    return json.loads((ROOT/'benchmarks'/f'{name}.json').read_text())
def chart(file,title,subtitle,labels,values,unit,footer):
    w,h=960,162+62*len(values)
    x=250; scale=530/max(values)
    a=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 '+str(h)+'" role="img" aria-label="'+escape(title)+'">',
       f'<rect width="960" height="{h}" rx="16" fill="#101b29"/>',
       '<g font-family="system-ui, -apple-system, sans-serif" fill="#f0f4f8">',
       f'<text x="28" y="42" font-size="27" font-weight="700">{escape(title)}</text>',
       f'<text x="28" y="72" font-size="17" fill="#bdcddd">{escape(subtitle)}</text>']
    for i,(label,value) in enumerate(zip(labels,values)):
        y=103+i*62
        a.extend([f'<text x="28" y="{y+26}" font-size="21">{escape(label)}</text>',
                  f'<rect x="{x}" y="{y}" width="530" height="38" rx="5" fill="#29384a"/>',
                  f'<rect x="{x}" y="{y}" width="{value*scale:.2f}" height="38" rx="5" fill="{["#8295ad","#55c8b3","#e5ad65"][i%3]}"/>',
                  f'<text x="930" y="{y+27}" text-anchor="end" font-size="23" font-weight="700">{value:.2f} {unit}</text>'])
    a.extend([f'<text x="28" y="{h-34}" font-size="17" fill="#bdcddd">{escape(footer)}</text>','</g></svg>'])
    (ROOT/'assets'/file).write_text('\n'.join(a)+'\n')
r=read('exact-optimization')['runs']
control=next(x for x in r if x['mode']=='large-control')
exact=next(x for x in r if x['mode']=='large-retry')
chart('time.svg','Generation time','1024 × 1280 · Turbo v1.2 · 8 steps · M1 Max',
      ['Dense control','Exact preset'],[control['total_seconds'],exact['total_seconds']],'s',
      'Same PNG, byte for byte · Historical single pair')
r=read('vae-memory')['decodes']
stock=next(x for x in r if x['mode']=='stock')
reuse=next(x for x in r if x['mode']=='reuse')
chart('memory.svg','2K decoder memory','2048 × 2048 · identical latent · M1 Max',
      ['Before reuse','Buffer reuse'],[stock['memory']['peak_physical_footprint_bytes']/2**30,reuse['memory']['peak_physical_footprint_bytes']/2**30],'GiB',
      '25% lower decoder physical footprint · Identical PNG')

r=read('mlp-precision')['runs']
chart('mlp-memory.svg','DiT memory by MLP precision','768 × 960 · Turbo v1.2 · 8 steps · M1 Max',
      ['16-bit','8-bit','Selective 4-bit'],[x['memory']['peak_physical_footprint_bytes']/2**30 for x in r],'GiB',
      'Lower memory changes image detail; 4-bit is slower.')
def mlx_chart():
    rows=read('mlx-reference')['sizes']
    peak=max(r['rust_denoise']['denoise_seconds'] for r in rows)
    a=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 400" role="img" aria-label="Historical DiT timing comparison">',
       '<rect width="960" height="400" rx="16" fill="#101b29"/>',
       '<g font-family="system-ui, -apple-system, sans-serif" fill="#f0f4f8">',
       '<text x="28" y="43" font-size="28" font-weight="700">Historical DiT time</text>',
       '<text x="28" y="73" font-size="18" fill="#bdcddd">Initial Rust implementation vs MLX · M1 Max · 8 steps</text>',
       '<rect x="28" y="92" width="20" height="20" fill="#8295ad"/><text x="57" y="108" font-size="18">Rust (initial)</text>',
       '<rect x="220" y="92" width="20" height="20" fill="#55c8b3"/><text x="249" y="108" font-size="18">MLX</text>']
    for i,r in enumerate(rows):
        y=131+i*80
        a.append(f'<text x="28" y="{y+28}" font-size="21">{r["size"].replace("x"," × ")}</text>')
        for j,key in enumerate(('rust_denoise','mlx_denoise')):
            v=r[key]['denoise_seconds'];z=y+j*30
            a.append(f'<rect x="245" y="{z}" width="{v/peak*540:.2f}" height="25" rx="3" fill="{["#8295ad","#55c8b3"][j]}"/>')
            a.append(f'<text x="930" y="{z+20}" text-anchor="end" font-size="20" font-weight="600">{v:.2f} s</text>')
    a.append('<text x="28" y="374" font-size="17" fill="#bdcddd">Fixed context and noise · Predates later Metal optimizations</text></g></svg>')
    (ROOT/'assets/mlx-historical.svg').write_text('\n'.join(a)+'\n')
mlx_chart()

# End-to-end comparison, generated from the public raw reports.
def stock_chart():
    pairs=[('1024 × 1280',read('stock-mlx-v11')),('2048 × 2048',read('stock-mlx-2k-v11'))]
    a=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 450" role="img" aria-label="Anima Metal versus MFlux MLX memory and time">','<rect width="960" height="450" rx="16" fill="#101c2a"/>','<g font-family="system-ui,sans-serif" fill="#f5f7fa">','<text x="28" y="40" font-size="26" font-weight="700">Anima Metal vs MFlux / MLX</text>','<text x="28" y="67" font-size="17" fill="#b8c8d9">M1 Max · Turbo v1.1 · 8 steps · no quantization</text>','<rect x="28" y="86" width="14" height="14" rx="3" fill="#8998aa"/><text x="50" y="98" font-size="16">MLX (default)</text>','<rect x="210" y="86" width="14" height="14" rx="3" fill="#43b79c"/><text x="232" y="98" font-size="16">Anima Metal (Exact)</text>']
    repeat={r['backend']:r for r in read('stock-mlx-repeat-v11')['runs']}
    for col,(title,unit,maximum) in enumerate([('Peak physical memory','GiB',32),('End-to-end time','s',230)]):
        x=28+col*465
        a.append(f'<text x="{x}" y="143" font-size="21" font-weight="600">{title}</text>')
        for i,(size,r) in enumerate(pairs):
            y=175+i*118
            if col==0:
                vals=[r['mlx']['os_time']['time_peak_footprint_bytes']/2**30,r['rust']['pipeline_report']['peak_stage_physical_footprint_bytes']/2**30]
            else:
                vals=[r[n]['os_time']['wall_seconds'] for n in ('mlx','rust')]
            if i==0:
                key='peak_physical_footprint_bytes' if col==0 else 'wall_seconds'
                vals=[(v+repeat[n][key]/2**30)/2 if col==0 else mean_wall(v,repeat[n][key]) for n,v in zip(('mlx','rust'),vals)]
            a.append(f'<text x="{x}" y="{y}" font-size="17">{size}</text>')
            for j,v in enumerate(vals):
                yy=y+13+j*29
                a.append(f'<rect x="{x}" y="{yy}" width="{v/maximum*318:.2f}" height="23" rx="4" fill="{["#8998aa","#43b79c"][j]}"/>')
                a.append(f'<text x="{x+431}" y="{yy+18}" text-anchor="end" font-size="17">{v:.2f} {unit}</text>')
            a.append(f'<text x="{x+431}" y="{y+88}" text-anchor="end" font-size="16" font-weight="600" fill="#77dabb">−{(1-vals[1]/vals[0])*100:.1f}%</text>')
    a.append('<text x="28" y="424" font-size="15" fill="#b8c8d9">1024×1280: mean of two runs · 2048²: one run · peak process footprint</text></g></svg>')
    (ROOT/'assets'/'stock-mlx.svg').write_text('\n'.join(a)+'\n')
stock_chart()

def quant_chart():
    runs=read('stock-native-v11')['runs']
    a=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 346" role="img" aria-label="Generation time and peak physical memory for Anima Metal and stock MLX">',
       '<rect width="960" height="346" rx="12" fill="#101c2a"/>',
       '<g font-family="system-ui,sans-serif" fill="#f5f7fa">',
       '<text x="24" y="34" font-size="18" fill="#b8c8d9">M1 Max · 1024 × 1280 · Turbo v1.1 · 8 steps</text>',
       '<rect x="24" y="48" width="13" height="13" rx="2" fill="#43b79c"/><text x="45" y="60" font-size="17">Anima Metal</text>',
       '<rect x="200" y="48" width="13" height="13" rx="2" fill="#8998aa"/><text x="221" y="60" font-size="17">MLX (stock)</text>',
       '<text x="168" y="90" font-size="19" font-weight="600">Peak memory (GiB)</text>',
       '<text x="558" y="90" font-size="19" font-weight="600">Generation time (s)</text>']
    for i,bits in enumerate((16,8,4)):
        y=106+i*67
        label='Dense' if bits==16 else f'{bits}-bit'
        a.append(f'<text x="24" y="{y+27}" font-size="19" font-weight="600">{label}</text>')
        for j,(backend,color) in enumerate((('rust','#43b79c'),('mlx','#8998aa'))):
            r=next(r for r in runs if r['backend']==backend and r['bits']==bits)
            yy=y+j*26
            for x,v,maxval in ((168,r['peak_physical_footprint_bytes']/2**30,25),(558,r['wall_seconds'],70)):
                a.append(f'<rect x="{x}" y="{yy}" width="{v/maxval*275:.2f}" height="20" rx="3" fill="{color}"/>')
                a.append(f'<text x="{x+362}" y="{yy+16}" text-anchor="end" font-size="18">{v:.2f}</text>')
    a.append('<text x="24" y="326" font-size="15" fill="#b8c8d9">One run per configuration · different quantization coverage · includes loading and PNG save</text></g></svg>')
    svg=ROOT/'assets'/'stock-quant.svg'
    svg.write_text('\n'.join(a)+'\n')
    # Regenerate the README PNG on macOS using the native SVG renderer.
    if shutil.which('sips'):
        subprocess.run(['sips','-s','format','png','-z','692','1920',str(svg),'--out',str(svg.with_suffix('.png'))],check=True,stdout=subprocess.DEVNULL)
quant_chart()

def controlled_chart():
    runs=read('controlled-precision-v11')['runs']
    a=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 440" role="img" aria-label="Controlled DiT time and memory">','<rect width="960" height="440" rx="16" fill="#101c2a"/>','<g font-family="system-ui,sans-serif" fill="#f5f7fa">','<text x="28" y="40" font-size="26" font-weight="700">Controlled DiT comparison</text>','<text x="28" y="68" font-size="16" fill="#b8c8d9">1024 × 1280 · Turbo v1.1 · 8 steps · M1 Max</text>','<text x="260" y="111" font-size="19" font-weight="600">Peak memory (GiB)</text>','<text x="610" y="111" font-size="19" font-weight="600">DiT time (s)</text>']
    for i,bits in enumerate((16,8,4)):
        for j,(backend,name,color) in enumerate((('mlx','MLX','#8998aa'),('rust','Anima Metal','#43b79c'))):
            r=next(r for r in runs if r['backend']==backend and r['bits']==bits and not r['adaptive'])
            y=134+i*86+j*34
            label=f'{name} '+('16-bit' if bits==16 else f'INT{bits}')
            a.append(f'<text x="28" y="{y+18}" font-size="17">{label}</text>')
            for x,v,maxval in ((260,r['memory']['peak_physical_footprint_bytes']/2**30,5),(610,r['denoise_seconds'],40)):
                a.append(f'<rect x="{x}" y="{y}" width="{v/maxval*245:.2f}" height="24" rx="4" fill="{color}"/>')
                a.append(f'<text x="{x+310}" y="{y+18}" text-anchor="end" font-size="17">{v:.2f}</text>')
    a.append('<text x="28" y="422" font-size="15" fill="#b8c8d9">Shared context/noise/schedule · FP16 compute · MLP-only quantization · single runs</text></g></svg>')
    (ROOT/'assets'/'controlled-precision.svg').write_text('\n'.join(a)+'\n')
controlled_chart()
