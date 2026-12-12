"""Generate compact SVG summaries directly from saved machine-readable results."""
from pathlib import Path
import csv,json

R=Path(__file__).resolve().parents[1]/'results'
COL={'raw_residual':'#8da0cb','linearized_residual_only':'#fc8d62','linearized_boundary_aware':'#66c2a5'}
LABEL={'raw_residual':'Raw residual','linearized_residual_only':'Local correction, zero BC','linearized_boundary_aware':'Local correction, boundary-aware'}
def bar(x,y,w,h,color,label,value):
 return f'<text x="{x}" y="{y+15}" font-family="Arial" font-size="12">{label}</text><rect x="{x+190}" y="{y}" width="{max(0,w*value):.1f}" height="20" rx="3" fill="{color}"/><text x="{x+195+w*value}" y="{y+15}" font-family="Arial" font-size="12">{value:.3f}</text>'
def main():
 e5=json.loads((R/'random_feature_multimode.json').read_text()); e6dev=list(csv.DictReader((R/'allen_cahn_random_features.csv').open())); e6hold=list(csv.DictReader((R/'allen_cahn_random_features_seed500.csv').open()))
 s=['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="720" viewBox="0 0 1000 720">','<rect width="100%" height="100%" fill="white"/>','<text x="30" y="32" font-family="Arial" font-size="21" font-weight="bold">Error-map ranking and estimator scale failures</text>','<text x="30" y="55" font-family="Arial" font-size="13" fill="#444">Exploratory manufactured tests; random-feature PINNs, not public benchmark results</text>']
 s += ['<text x="30" y="94" font-family="Arial" font-size="17" font-weight="bold">E005: Burgers, multi-frequency solution — mean Spearman</text>']
 y=120
 for p in ('0.1','1.0','10.0'):
  s.append(f'<text x="30" y="{y+15}" font-family="Arial" font-size="13">Boundary penalty {p}</text>'); y+=26
  for method in ('raw_residual','linearized_residual_only','linearized_boundary_aware'):
   val=e5['groups'][p][method]['spearman']['mean']; s.append(bar(50,y,550,20,COL[method],LABEL[method],val)); y+=23
  y+=8
 s += ['<line x1="240" y1="118" x2="790" y2="118" stroke="#888"/>','<text x="235" y="113" font-family="Arial" font-size="10">Spearman 0</text>','<text x="760" y="113" font-family="Arial" font-size="10">1.0</text>','<text x="30" y="405" font-family="Arial" font-size="17" font-weight="bold">E006: Allen–Cahn, penalty 1 — false reassurance among converged fits</text>']
 s.append('<text x="30" y="430" font-family="Arial" font-size="12" fill="#444">False reassurance: relative solution L2 &gt; 0.05 and correction norm &lt; half the true error norm</text>')
 for i,(name,rows,color) in enumerate((('Development seeds 400–429',e6dev,'#e78ac3'),('Holdout seeds 500–529',e6hold,'#a6d854'))):
  q=[r for r in rows if r['bc_penalty']=='1.0' and r['method']=='linearized_boundary_aware' and r['converged']=='1']; n=len(q); rate=sum(r['false_reassurance']=='1' for r in q)/n; y=470+i*72
  s.append(f'<text x="30" y="{y+16}" font-family="Arial" font-size="14">{name} (n={n})</text><rect x="250" y="{y}" width="{420*rate:.1f}" height="30" fill="{color}"/><text x="{260+420*rate:.1f}" y="{y+20}" font-family="Arial" font-size="14">{rate:.1%}</text>')
 s.append('<text x="30" y="635" font-family="Arial" font-size="12" fill="#555">Allen–Cahn estimator failure replicated; ranking advantage was not consistent across seed ranges.</text>')
 s.append('</svg>'); (R/'estimator_reliability_summary.svg').write_text('\n'.join(s),encoding='utf-8')
if __name__=='__main__':main()
