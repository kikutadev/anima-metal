"""Render README SVGs from checked-in measurements (standard library only)."""
from pathlib import Path
import json
from html import escape

ROOT=Path(__file__).resolve().parents[1]
def read(name):
    return json.loads((ROOT/'benchmarks'/f'{name}.json').read_text())
def chart(file,title,subtitle,labels,values,unit,footer):
    w,h=960,286
    x=250; scale=530/max(values)
    a=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 286" role="img" aria-label="'+escape(title)+'">',
       '<rect width="960" height="286" rx="16" fill="#101b29"/>',
       '<g font-family="system-ui, -apple-system, sans-serif" fill="#f0f4f8">',
       f'<text x="28" y="42" font-size="27" font-weight="700">{escape(title)}</text>',
       f'<text x="28" y="72" font-size="17" fill="#bdcddd">{escape(subtitle)}</text>']
    for i,(label,value) in enumerate(zip(labels,values)):
        y=103+i*62
        a.extend([f'<text x="28" y="{y+26}" font-size="21">{escape(label)}</text>',
                  f'<rect x="{x}" y="{y}" width="530" height="38" rx="5" fill="#29384a"/>',
                  f'<rect x="{x}" y="{y}" width="{value*scale:.2f}" height="38" rx="5" fill="{["#8295ad","#55c8b3"][i]}"/>',
                  f'<text x="930" y="{y+27}" text-anchor="end" font-size="23" font-weight="700">{value:.2f} {unit}</text>'])
    a.extend([f'<text x="28" y="252" font-size="17" fill="#bdcddd">{escape(footer)}</text>','</g></svg>'])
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
