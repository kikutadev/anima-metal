"""Render README SVGs from checked-in measurements (standard library only)."""
from pathlib import Path
import json
from html import escape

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
