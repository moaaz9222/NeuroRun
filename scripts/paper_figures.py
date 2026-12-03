"""Scientific figures and descriptive statistics from immutable NeuroRun artifacts.

No model fitting, checkpoint changes, or frontend screenshots occur here.
Run with the project Python environment.
"""
from pathlib import Path
import json
import hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Rectangle
from matplotlib.font_manager import FontProperties
from scipy.signal import welch, butter, sosfreqz
from neurorun.models.fusion import read_epochs, prepare_epochs, FusionNormalizer, wavelet_features

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'output/paper'
FIG = OUT / 'figures'
FIG.mkdir(parents=True, exist_ok=True)
MODELS = ROOT / 'artifacts/models/fusion_v2'
report = json.loads((MODELS/'bnci_fusion_evaluation.json').read_text())
atc = json.loads((ROOT/'reports/v3/bnci4_evaluation.json').read_text())
registry = json.loads((MODELS/'bnci_fusion_registry.json').read_text())
BLUE, PURPLE, TEAL, ORANGE = '#255a87', '#7656a0', '#2f7d75', '#b66b28'
GRAY = '#5d626a'
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':9,'axes.labelsize':9,
                     'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':7.4,
                     'axes.spines.top':False,'axes.spines.right':False,
                     'svg.fonttype':'none','savefig.facecolor':'white'})
manifest = []

def save(fig, name, kind='measured', origin='local experiment artifacts'):
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    for patch,label in getattr(fig,'_paper_boxes',[]):
        bounds=patch.get_window_extent(renderer)
        text_bounds=label.get_window_extent(renderer)
        if not (bounds.x0 <= text_bounds.x0 and text_bounds.x1 <= bounds.x1
                and bounds.y0 <= text_bounds.y0 and text_bounds.y1 <= bounds.y1):
            raise ValueError(f'Text outside diagram box in {name}: {label.get_text()}')
    fig.savefig(FIG/(name+'.png'), dpi=300, bbox_inches='tight', pad_inches=.06)
    fig.savefig(FIG/(name+'.svg'), bbox_inches='tight', pad_inches=.06)
    plt.close(fig)
    manifest.append({'name':name,'kind':kind,'origin':origin,
                     'png':f'figures/{name}.png','svg':f'figures/{name}.svg'})

def canvas(size=(4.2,3.0)):
    fig, ax=plt.subplots(figsize=size)
    ax.set(xlim=(0,100), ylim=(0,100)); ax.axis('off')
    return fig, ax

def box(ax,x,y,w,h,label,color=BLUE,fs=8.5):
    patch=FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.5,rounding_size=1.5',
        edgecolor=color,facecolor=color+'10',linewidth=1.0)
    ax.add_patch(patch)
    renderer=ax.figure.canvas.get_renderer()
    available=ax.transData.transform((x+w-2,y+h-1.8))-ax.transData.transform((x+2,y+1.8))
    wrapped=[]
    font=FontProperties(family='DejaVu Serif',size=fs)
    for line in label.splitlines():
        current=''
        for word in line.split():
            test=(current+' '+word).strip()
            width=renderer.get_text_width_height_descent(test,font,False)[0]
            if width>available[0] and current:
                wrapped.append(current);current=word
            else:current=test
        wrapped.append(current)
    actual='\n'.join(wrapped)
    text=ax.text(x+w/2,y+h/2,actual,ha='center',va='center',fontsize=fs,color='#1c2229',linespacing=1.18)
    while text.get_window_extent(renderer).height>available[1] and fs>6.8:
        fs-=.2;text.set_fontsize(fs)
    if not hasattr(ax.figure,'_paper_boxes'):ax.figure._paper_boxes=[]
    ax.figure._paper_boxes.append((patch,text))

def arrow(ax,a,b,color=GRAY,style='-'):
    ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=9,linewidth=1,
                               linestyle=style,color=color,shrinkA=2,shrinkB=2))

def vertical(name, labels, colors=None, size=(4.2,3.4)):
    fig,ax=canvas(size); n=len(labels); h=min(17, 82/n); gap=(90-n*h)/(n-1) if n>1 else 0
    for i,label in enumerate(labels):
        y=95-h-i*(h+gap)
        box(ax,10,y,80,h,label,(colors or [BLUE]*n)[i])
        if i<n-1: arrow(ax,(50,y),(50,y-gap))
    save(fig,name,'schematic','original diagram from implemented processing flow')

vertical('01_system', ['Recorded EEG + event timing','Dataset-specific input adapter',
 'Four-class model\nATCNet or NeuroWaveFusion','Four-class probability vector',
 'All-trial evaluation + command policy'],size=(4.2,3.35))

fig,ax=canvas((4.2,3.0))
box(ax,30,80,40,17,'MI-EEG decoding',BLUE)
for x,label,c in [(1,'Spatial statistics\nCSP / Riemannian',TEAL),(35,'Compact CNN\nEEGNet / fusion',PURPLE),(69,'Sequence models\nATCNet / TCN',ORANGE)]:
    box(ax,x,36,30,27,label,c,8);arrow(ax,(50,80),(x+15,63))
box(ax,12,1,76,17,'Shared comparison\nData, split, metric, provenance',GRAY,8)
for x in [16,50,84]:arrow(ax,(x,36),(x,18))
save(fig,'02_families','schematic','original synthesis of cited model families')

channels=['Fz','FC3','FC1','FCz','FC2','FC4','C5','C3','C1','Cz','C2','C4','C6',
          'CP3','CP1','CPz','CP2','CP4','P1','Pz','P2','POz']
positions={'Fz':(0,.75),'POz':(0,-.90)}
for names,y in [(['FC3','FC1','FCz','FC2','FC4'],.40),
               (['C5','C3','C1','Cz','C2','C4','C6'],0),
               (['CP3','CP1','CPz','CP2','CP4'],-.40),
               (['P1','Pz','P2'],-.66)]:
    span=.84 if len(names)==7 else .58 if len(names)==5 else .28
    for name,x in zip(names,np.linspace(-span,span,len(names))):positions[name]=(x,y)
fig,ax=plt.subplots(figsize=(4.2,3.55));ax.set_aspect('equal');ax.axis('off')
ax.add_patch(Circle((0,0),1.03,fill=False,color=GRAY,lw=1.2))
ax.plot([-.12,0,.12],[1.02,1.18,1.02],color=GRAY)
for c,(x,y) in positions.items():
    col=PURPLE if c in ('C3','Cz','C4') else BLUE
    ax.add_patch(Circle((x,y),.097,facecolor=col+'18',edgecolor=col,lw=.8))
    ax.text(x,y,c,ha='center',va='center',fontsize=8)
ax.set(xlim=(-1.25,1.25),ylim=(-1.13,1.28))
save(fig,'03_montage','schematic','implemented 22-channel order; schematic positions, not measured coordinates')

fig,ax=plt.subplots(figsize=(4.2,2.1))
ax.broken_barh([(0,2)],(20,12),facecolors='#dfe6ee')
ax.broken_barh([(2,4)],(20,12),facecolors=BLUE)
ax.broken_barh([(1.504,4.5)],(2,12),facecolors=PURPLE)
ax.text(1,26,'Fixation',ha='center',va='center',fontsize=8)
ax.text(4,26,'Cued imagery',ha='center',va='center',color='white',fontsize=8)
ax.text(3.754,8,'1,125 samples / 4.5 s',ha='center',va='center',color='white',fontsize=8)
ax.axvline(2,color=GRAY,ls='--',lw=.8); ax.text(2,36,'Cue',ha='center',fontsize=8)
ax.set(xlim=(-.15,6.5),ylim=(0,43),yticks=[8,26],yticklabels=['Model window','Paradigm'],xlabel='Seconds from fixation marker')
ax.spines['left'].set_visible(False);ax.tick_params(axis='y',length=0)
fig.tight_layout();save(fig,'04_timing','schematic','official task timeline plus exact implemented MAT indexing')

fig,ax=canvas((4.2,3.45))
box(ax,24,82,52,15,'BNCI IV-2a: 9 participants')
box(ax,1,53,46,18,'Session T\n2,592 trials',TEAL);box(ax,53,53,46,18,'Session E\n2,592 trials',PURPLE)
arrow(ax,(50,82),(24,71));arrow(ax,(50,82),(76,71))
box(ax,1,23,46,18,'Per participant\n6 runs x 48 trials',TEAL)
box(ax,53,23,46,18,'Per participant\n72 trials x 4 classes',PURPLE)
arrow(ax,(24,53),(24,41));arrow(ax,(76,53),(76,41))
ax.text(50,7,'5,184 unique trials across both sessions',ha='center',fontsize=9)
save(fig,'05_corpus','schematic','counts verified from all original BNCI session files')

vertical('06_classical',['Native-rate EEG: 160 or 250 Hz','Causal 4-40 Hz + nine subbands',
 'CSP / FBCSP / Wavelet-CSP / covariance','Run-wise selection: LDA or logistic regression',
 'Participant-specific binary prediction'],[BLUE,BLUE,TEAL,TEAL,PURPLE])

x,y,groups,ids,source_hash=read_epochs(ROOT/'data/raw/bnci2014_001',1,'T')
filtered=prepare_epochs(x[:1])[0]
t=np.arange(1125)/250-.496
fig,axes=plt.subplots(3,1,figsize=(4.2,3.8),sharex=True,layout='constrained')
for ax,c in zip(axes,['C3','Cz','C4']):
    idx=channels.index(c)
    ax.plot(t,x[0,idx],color='#a8afb8',lw=.65,label='Source')
    ax.plot(t,filtered[idx],color=BLUE,lw=.7,label='CAR + 4-40 Hz')
    ax.axvline(0,color=ORANGE,ls=':',lw=.8);ax.set_ylabel(c+' (uV)');ax.grid(alpha=.15)
axes[0].legend(ncol=2,loc='upper right');axes[-1].set_xlabel('Time relative to cue (s)')
save(fig,'07_eeg_trace',origin=ids[0]+'; first T trial, not performance-selected')

fig,ax=plt.subplots(figsize=(4.2,2.8),layout='constrained')
for signal,color,label in [(x[0,channels.index('C3')],'#8e99a7','Source C3'),(filtered[channels.index('C3')],BLUE,'CAR + 4-40 Hz')]:
    f,p=welch(signal,fs=250,nperseg=250,noverlap=125)
    ax.semilogy(f,p,color=color,lw=1.2,label=label)
ax.axvspan(8,13,color=PURPLE,alpha=.09);ax.axvspan(13,30,color=TEAL,alpha=.09)
ax.set(xlim=(0,70),xlabel='Frequency (Hz)',ylabel='PSD (uV²/Hz)');ax.legend();ax.grid(alpha=.2)
save(fig,'08_psd',origin=ids[0]+'; Welch PSD, 250-sample Hann windows')

fig,ax=canvas((4.2,3.45))
box(ax,2,78,32,17,'Normalized EEG')
for i in range(5):
    yy=76-i*16
    box(ax,49,yy,21,13,'A'+str(i+1),BLUE,8)
    box(ax,78,yy,21,13,'D'+str(i+1),PURPLE,8)
    if i==0:arrow(ax,(34,86),(49,82));arrow(ax,(34,86),(78,82))
    else:arrow(ax,(59,yy+16),(59,yy+13));arrow(ax,(69,yy+22),(78,yy+7))
ax.text(23,48,'db4 analysis filters\n+ downsampling\nat each level',ha='center',va='center',fontsize=8.2)
ax.text(50,2,'Retained: A5, D5, D4, D3, D2, D1',ha='center',fontsize=9)
save(fig,'09_wavelet_tree','schematic','five-level implemented DWT; filter-bank abstraction')

normalizer=FusionNormalizer.load(MODELS/'fusion_A01_fusion_normalization.npz')
feature=normalizer.transform(x[:1])['wavelet'][0]
fig,ax=plt.subplots(figsize=(4.2,2.5),layout='constrained')
im=ax.imshow(feature[:,:,channels.index('C3')],aspect='auto',cmap='RdBu_r',vmin=-3,vmax=3)
ax.set(yticks=range(6),yticklabels=['A5','D5','D4','D3','D2','D1'],xticks=range(8),xticklabels=range(1,9),xlabel='Coefficient-time bin',ylabel='DWT component')
fig.colorbar(im,ax=ax,label='T-normalized log energy',shrink=.92)
save(fig,'10_wavelet_map',origin=ids[0]+' C3; fixed T-refit normalizer')

vertical('11_atcnet',['EEG tensor: 1 x 22 x 1,125','Convolutional encoder: 20 x 32',
 'Five overlapping windows: each 16 x 32','Per window: MHA -> residual TCN',
 'Last time-step -> Dense(4) logits','Mean logits -> four-class softmax'],
 [BLUE,BLUE,PURPLE,PURPLE,TEAL,TEAL],(4.2,4.2))

fig,ax=canvas((4.2,3.6))
box(ax,25,82,50,14,'Window features: 16 x 32')
box(ax,25,60,50,14,'Layer normalization',BLUE)
arrow(ax,(50,82),(50,74))
for xx,lab in [(2,'Q'),(37,'K'),(72,'V')]:
    box(ax,xx,39,26,12,lab,PURPLE);arrow(ax,(50,60),(xx+13,51))
box(ax,12,17,76,13,'Two heads: softmax(QK^T / sqrt(8)) V',PURPLE,8)
for xx in [15,50,85]:arrow(ax,(xx,39),(xx,30))
box(ax,25,0,50,12,'Projection + dropout\nResidual addition',TEAL,7.8)
arrow(ax,(50,17),(50,12))
ax.plot([25,0,0,24],[89,89,6,6],color=GRAY,lw=.8);arrow(ax,(0,6),(25,6))
save(fig,'12_attention','schematic','local ATCNet mha_block defaults: 2 heads, key_dim 8')

fig,ax=canvas((4.2,3.5))
box(ax,15,83,70,13,'Attention output: 16 time steps')
box(ax,15,57,70,17,'Residual block 1\n2 x causal Conv1D: k=4, dilation=1',PURPLE,8)
box(ax,15,28,70,17,'Residual block 2\n2 x causal Conv1D: k=4, dilation=2',TEAL,8)
box(ax,15,0,70,15,'Final time step -> 32 features')
for a,b in [((50,83),(50,74)),((50,57),(50,53.5)),((50,48.5),(50,45)),((50,28),(50,25.5)),((50,20.5),(50,15))]:arrow(ax,a,b)
for top,bottom in [(79,51),(47,23)]:
    ax.plot([50,4,4,44],[top,top,bottom,bottom],lw=.9,color=GRAY)
    ax.add_patch(Circle((50,bottom),2.5,facecolor='white',edgecolor=GRAY,lw=.8))
    ax.text(50,bottom,'+',ha='center',va='center',fontsize=8)
    arrow(ax,(44,bottom),(47.5,bottom))
save(fig,'13_tcn','schematic','ATCNet residual temporal blocks; BN, ELU and dropout inside each block')

fig,ax=plt.subplots(figsize=(4.2,2.4),layout='constrained')
for i in range(5):
    ax.broken_barh([(i,16)],(4-i-.32,.64),facecolors=[BLUE,PURPLE,TEAL,ORANGE,'#667687'][i])
    ax.text(i+8,4-i,f'Window {i+1}: tokens {i+1}-{i+16}',ha='center',va='center',color='white',fontsize=8)
ax.set(xlim=(0,20),ylim=(-.6,4.7),xticks=range(0,21,4),yticks=[],xlabel='Compressed feature-sequence position')
ax.spines['left'].set_visible(False)
save(fig,'14_windows','schematic','20 encoder tokens; exact 5-window source slicing')

fig,ax=canvas((4.2,4.1))
box(ax,21,84,58,13,'EEG: 22 x 1,125\nCAR + 4-40 Hz',BLUE,8.3)
box(ax,1,60,46,16,'Temporal input\n22 x 1,125 x 1',BLUE)
box(ax,53,60,46,16,'db4 log-energy input\n6 x 8 x 22',PURPLE)
arrow(ax,(50,84),(24,76));arrow(ax,(50,84),(76,76))
box(ax,1,35,46,18,'Temporal + spatial +\nseparable convolutions',BLUE,8)
box(ax,53,35,46,18,'Conv2D(8) + pool\n+ dense projection',PURPLE,8)
arrow(ax,(24,60),(24,53));arrow(ax,(76,60),(76,53))
box(ax,1,17,46,11,'16-feature vector',BLUE,8);box(ax,53,17,46,11,'16-feature vector',PURPLE,8)
arrow(ax,(24,35),(24,28));arrow(ax,(76,35),(76,28))
box(ax,16,0,68,10,'Concat(32) -> Dense(16) -> Softmax(4)',TEAL,7.6)
arrow(ax,(24,17),(32,10));arrow(ax,(76,17),(68,10))
save(fig,'15_fusion','schematic','NeuroWaveFusion-v2 frozen source, 15,812 parameters')

vertical('16_protocol',['T runs 1-5: 240 training trials','T run 6: 48 validation trials',
 'Select epoch + learning-rate schedule','Fresh initialization; refit on all 288 T trials',
 'Freeze all 27 models + normalizers + hashes','Evaluate all E trials once per frozen bundle'],
 [BLUE,BLUE,PURPLE,PURPLE,TEAL,ORANGE],(4.2,4.0))

fig,axes=plt.subplots(3,3,figsize=(7.4,5.0),sharex=False,sharey=True,layout='constrained')
for subject,ax in enumerate(axes.ravel(),1):
    progress=json.loads((MODELS/f'training/fusion_A{subject:02d}_fusion/selection/progress.json').read_text())
    hist=progress['history']
    ax.plot([v['epoch'] for v in hist],[100*v['val_balanced_accuracy'] for v in hist],color=PURPLE,lw=1)
    ax.axvline(progress['best_epoch'],color=ORANGE,ls='--',lw=.8)
    ax.axhline(25,color=GRAY,ls=':',lw=.7);ax.set_title(f'A{subject:02d}',fontsize=9)
    ax.set_ylim(0,100);ax.grid(alpha=.15)
for ax in axes[-1,:]:ax.set_xlabel('Epoch')
for ax in axes[:,0]:ax.set_ylabel('T validation BA (%)')
save(fig,'17_learning_curves',origin='all nine fusion selection/progress.json files; no E training curves')

subjects=range(1,10)
def rows_for(variant):return sorted(report['by_variant'][variant]['per_subject'],key=lambda r:r['subject'])
fusion_rows=rows_for('fusion');temporal_rows=rows_for('temporal');wavelet_rows=rows_for('wavelet')
atc_rows=sorted(atc['per_subject'],key=lambda r:r['subject'])
fig,ax=plt.subplots(figsize=(4.2,3.15),layout='constrained')
for shift,rows,col,label in [(-.18,fusion_rows,PURPLE,'Fusion: trained here'),(.18,atc_rows,BLUE,'ATCNet: published weights')]:
    ax.bar(np.arange(9)+shift,[r['balanced_accuracy']*100 for r in rows],width=.35,color=col,label=label)
ax.axhline(25,color=GRAY,ls=':',lw=.9)
ax.set(xticks=np.arange(9),xticklabels=[f'A{s:02d}' for s in subjects],ylim=(0,105),ylabel='E balanced accuracy (%)')
ax.tick_params(axis='x',labelsize=7);ax.legend(loc='upper left',fontsize=7);ax.grid(axis='y',alpha=.15)
save(fig,'18_participants')

rng=np.random.default_rng(20261011); sample_indices=rng.integers(0,9,size=(20000,9))
stats={}
for variant,rows in [('fusion',fusion_rows),('temporal',temporal_rows),('wavelet',wavelet_rows),('atcnet',atc_rows)]:
    vals=np.array([r['balanced_accuracy'] for r in rows]);cm=np.sum([r['confusion_matrix'] for r in rows],axis=0)
    ci=np.quantile(vals[sample_indices].mean(axis=1),[.025,.975])
    stats[variant]={'mean':float(vals.mean()),'sd':float(vals.std(ddof=1)),'median':float(np.median(vals)),
        'participant_bootstrap_95_ci':ci.tolist(),'cm':cm.tolist(),'recall':(cm.diagonal()/cm.sum(axis=1)).tolist(),
        'mean_macro_f1':float(np.mean([r['macro_f1'] for r in rows])),
        'pooled_kappa':float((np.trace(cm)/cm.sum()-.25)/.75),
        'coverage':float(np.mean([r['coverage'] for r in rows]))}
difference=np.array([f['balanced_accuracy']-t['balanced_accuracy'] for f,t in zip(fusion_rows,temporal_rows)])
stats['paired_fusion_minus_temporal']={'mean':float(difference.mean()),
    'participant_bootstrap_95_ci':np.quantile(difference[sample_indices].mean(axis=1),[.025,.975]).tolist(),
    'per_subject':difference.tolist()}
stats['bootstrap']={'seed':20261011,'replicates':20000,'unit':'participant; paired for model differences','type':'descriptive percentile interval'}
stats['parameters']={v:next(m['parameter_count'] for m in registry['bundles'] if m['variant']==v) for v in ['fusion','temporal','wavelet']}
fig,ax=plt.subplots(figsize=(4.2,2.7),layout='constrained')
for i,(v,col) in enumerate([('temporal',BLUE),('fusion',PURPLE),('wavelet',TEAL)]):
    mean=stats[v]['mean']*100; lo,hi=np.array(stats[v]['participant_bootstrap_95_ci'])*100
    ax.bar(i,mean,color=col,width=.6);ax.errorbar(i,mean,yerr=[[mean-lo],[hi-mean]],color='black',capsize=4,lw=.9)
    ax.text(i,hi+2,f'{mean:.2f}%',ha='center',fontsize=9)
ax.axhline(25,color=GRAY,ls=':',lw=.8)
ax.set(xticks=range(3),xticklabels=['Temporal','Fusion','Wavelet'],ylim=(0,83),ylabel='E balanced accuracy (%)');ax.grid(axis='y',alpha=.15)
save(fig,'19_ablation',origin='all 2,592 E trials per variant; participant-bootstrap percentile intervals')

for name,key,title,cmap in [('20_confusion_fusion','fusion','NeuroWaveFusion','Purples'),('21_confusion_atcnet','atcnet','ATCNet checkpoints','Blues')]:
    cm=np.array(stats[key]['cm']);fig,ax=plt.subplots(figsize=(4.2,3.5),layout='constrained')
    ax.imshow(cm/648,vmin=0,vmax=1,cmap=cmap)
    for rr in range(4):
        for cc in range(4):
            p=cm[rr,cc]/648
            ax.text(cc,rr,f'{cm[rr,cc]}\n{100*p:.1f}%',ha='center',va='center',fontsize=9,color='white' if p>.55 else '#19212b')
    ax.set(xticks=range(4),yticks=range(4),xticklabels=['Left','Right','Feet','Tongue'],yticklabels=['Left','Right','Feet','Tongue'],xlabel='Predicted class',ylabel='True class')
    save(fig,name,origin='pooled predictions; each true-class row contains 648 trials')

fig,ax=plt.subplots(figsize=(4.2,2.7),layout='constrained')
for i,(key,col,label) in enumerate([('fusion',PURPLE,'Fusion'),('temporal',TEAL,'Temporal'),('atcnet',BLUE,'ATCNet')]):
    ax.plot(range(4),np.array(stats[key]['recall'])*100,marker=['o','s','^'][i],color=col,label=label)
ax.set(xticks=range(4),xticklabels=['Left','Right','Feet','Tongue'],ylim=(0,100),ylabel='Recall (%)');ax.legend(ncol=3);ax.grid(alpha=.2)
save(fig,'22_class_recall')

fig,ax=plt.subplots(figsize=(4.2,2.65),layout='constrained')
colors=[TEAL if v>=0 else ORANGE for v in difference]
ax.bar(np.arange(9),difference*100,color=colors,width=.65)
ax.axhline(0,color=GRAY,lw=.8);ax.set(xticks=np.arange(9),xticklabels=[f'A{s:02d}' for s in subjects],ylabel='Fusion - temporal (pp)')
ax.tick_params(axis='x',labelsize=7);ax.grid(axis='y',alpha=.2)
save(fig,'23_paired_difference')

pred=[r for r in report['predictions'] if r['variant']=='fusion']
confidence=np.array([max(r['probabilities']) for r in pred]);correct=np.array([r['true_class']==r['predicted_class'] for r in pred])
thresholds=np.linspace(.25,.95,29);curve=[]
fig,axes=plt.subplots(2,1,figsize=(4.2,3.3),sharex=True,layout='constrained')
for threshold in thresholds:
    accepted=confidence>=threshold
    curve.append({'threshold':float(threshold),'coverage':float(accepted.mean()),'accepted_accuracy':float(correct[accepted].mean()) if accepted.any() else None})
axes[0].plot(thresholds,[100*r['coverage'] for r in curve],color=BLUE,label='Coverage')
axes[1].plot(thresholds,[100*r['accepted_accuracy'] if r['accepted_accuracy'] is not None else np.nan for r in curve],color=PURPLE)
for ax in axes:ax.axvline(.4,color=ORANGE,ls='--',lw=1);ax.grid(alpha=.2);ax.set_ylim(0,100)
axes[0].set_ylabel('Coverage (%)');axes[1].set_ylabel('Accepted accuracy (%)');axes[1].set_xlabel('Confidence threshold (post-hoc diagnostic)')
save(fig,'24_selective',origin='frozen E probabilities; descriptive threshold sweep, not model selection')
accepted=confidence>=.4
stats['fusion_at_threshold_040']={'coverage':float(accepted.mean()),'accepted_accuracy':float(correct[accepted].mean()),'accepted_trials':int(accepted.sum()),'all_trials':len(pred)}

vertical('25_reproducibility',['Source EEG + SHA-256 + trial identifiers','Frozen preprocessing + T normalization',
 'Initial/final parameter hashes + epoch logs','27 frozen checkpoints -> 7,776 predictions',
 'Windows parity + 432 replay windows','Independent metrics + paper figures'],
 [BLUE,BLUE,PURPLE,PURPLE,TEAL,TEAL],(4.2,3.65))

fig,ax=canvas((4.2,2.9))
box(ax,9,73,82,18,'Completed 4.5 s EEG window\nends 4.004 s after the cue',BLUE,8.5)
box(ax,9,38,82,20,'Features + inference + command\nmeasured p95: 104.2 ms',PURPLE,8.5)
box(ax,9,4,82,18,'Consumer receives class probabilities\nno ground-truth labels in decision path',TEAL,8)
arrow(ax,(50,73),(50,58));arrow(ax,(50,38),(50,22))
save(fig,'26_latency','schematic','measured replay timing boundaries; inference excludes signal acquisition')

fig,ax=plt.subplots(figsize=(4.2,2.7),layout='constrained')
f,h=sosfreqz(butter(4,(4,40),btype='bandpass',fs=250,output='sos'),worN=2048,fs=250)
ax.plot(f,20*np.log10(np.maximum(abs(h),1e-8)),color=GRAY,label='Single pass')
ax.plot(f,40*np.log10(np.maximum(abs(h),1e-8)),color=BLUE,label='Forward-backward')
ax.axvline(4,color=ORANGE,ls=':',lw=.8);ax.axvline(40,color=ORANGE,ls=':',lw=.8)
ax.set(xlim=(0,70),ylim=(-80,3),xlabel='Frequency (Hz)',ylabel='Amplitude response (dB)');ax.legend();ax.grid(alpha=.2)
save(fig,'27_filter_response','computed','exact SciPy SOS coefficients; ideal steady-state magnitude, excluding finite-window edges')

stats['source_example']={'trial_id':ids[0],'class_id':int(y[0]),'source_sha256':source_hash}
stats['per_subject']=[{'subject':s,**{v:next(r['balanced_accuracy'] for r in rows if r['subject']==s) for v,rows in [('fusion',fusion_rows),('temporal',temporal_rows),('wavelet',wavelet_rows),('atcnet',atc_rows)]},
 'validation':next(r['validation_ba'] for r in fusion_rows if r['subject']==s),
 'selected_epochs':next(r['selected_epochs'] for r in registry['bundles'] if r['subject']==s and r['variant']=='fusion')} for s in subjects]
(OUT/'scientific_statistics.json').write_text(json.dumps(stats,indent=2),encoding='utf-8')
(OUT/'figure_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
(OUT/'confidence_diagnostic.json').write_text(json.dumps(curve,indent=2),encoding='utf-8')
print(json.dumps({'figures':len(manifest),'statistics':stats},indent=2))
