"""Typeset mathematical displays for the research manuscript."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'output/paper/equations'
OUT.mkdir(parents=True,exist_ok=True)
formulas=[
 r'\tilde{x}_c(t)=x_c(t)-\frac{1}{C}\sum_{j=1}^{C}x_j(t)',
 r'z_c(t)=\frac{\mathcal{F}\{\tilde{x}_c(t)\}-\mu_{c,T}}{\max(\sigma_{c,T},10^{-6})}',
 r'e_{bkc}=\log\left[\frac{1}{|I_{bk}|}\sum_{n\in I_{bk}}w_{bc}[n]^2+10^{-8}\right]',
 r'\mathrm{Attention}(Q,K,V)=\mathrm{softmax}\left(\frac{QK^{\mathsf{T}}}{\sqrt{d_k}}\right)V',
 r'p(y\mid X)=\mathrm{softmax}\left[\frac{1}{5}\sum_{i=1}^{5}g_i(X)\right]',
 r'\mathrm{BA}_s=\frac{1}{4}\sum_{c=1}^{4}\frac{\mathrm{TP}_{sc}}{\mathrm{TP}_{sc}+\mathrm{FN}_{sc}}',
 r'\overline{\mathrm{BA}}=\frac{1}{9}\sum_{s=1}^{9}\mathrm{BA}_s',
 r'\mathrm{Coverage}(\tau)=\frac{1}{N}\sum_i\mathbf{1}\!\left[\max_c p_{ic}\geq\tau\right]',
 r'\mathrm{Acc}_{\mathrm{accept}}(\tau)=\frac{\sum_i a_i\mathbf{1}[\hat{y}_i=y_i]}{\sum_i a_i}',
]
plt.rcParams.update({'mathtext.fontset':'stix','font.family':'STIXGeneral'})
for number,formula in enumerate(formulas,1):
    fig=plt.figure(figsize=(4.0,.65))
    fig.text(.5,.5,'$'+formula+'$',ha='center',va='center',fontsize=11)
    fig.savefig(OUT/f'eq-{number:02d}.png',dpi=350,bbox_inches='tight',pad_inches=.025)
    fig.savefig(OUT/f'eq-{number:02d}.svg',bbox_inches='tight',pad_inches=.025)
    plt.close(fig)
print(f'{len(formulas)} mathematical displays generated')
