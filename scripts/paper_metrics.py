"""Recompute classification and probability metrics from frozen trial predictions.

No training, threshold selection, model mutation, or exclusion of predictions.
Run with the NeuroRun project environment. Document assets need no raw EEG.
"""
from pathlib import Path
import csv
import hashlib
import json
import math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
    confusion_matrix, precision_recall_fscore_support, matthews_corrcoef,
    cohen_kappa_score, roc_auc_score, average_precision_score, log_loss, roc_curve)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'output/paper'
MET = OUT / 'metrics'
MET.mkdir(parents=True, exist_ok=True)
FIG = OUT / 'figures'
PATHS = {
    'local': ROOT / 'artifacts/models/fusion_v2/bnci_fusion_evaluation.json',
    'atcnet': ROOT / 'reports/v3/bnci4_evaluation.json',
    'bnci_binary': ROOT / 'reports/v2/bnci_evaluation.json',
    'physionet_binary': ROOT / 'reports/v2/physionet_evaluation.json',
}
reports = {key: json.loads(path.read_text()) for key, path in PATHS.items()}
NAMES = {'atcnet':'ATCNet checkpoints', 'fusion':'NeuroWaveFusion',
         'temporal':'Temporal-only', 'wavelet':'Wavelet-only',
         'bnci_binary':'BNCI binary', 'physionet_binary':'PhysioNet binary'}
MAIN = ['atcnet', 'fusion', 'temporal', 'wavelet']
CLASSES = ['Left hand', 'Right hand', 'Feet', 'Tongue']
records = {key: reports[key]['predictions'] for key in ['atcnet','bnci_binary','physionet_binary']}
records.update({key: [r for r in reports['local']['predictions'] if r['variant']==key]
                for key in ['fusion','temporal','wavelet']})


def get_arrays(rows):
    truth = np.array([r.get('true_class', r.get('class_id')) for r in rows], dtype=int)
    pred = np.array([r['predicted_class'] for r in rows], dtype=int)
    probabilities = np.array([r['probabilities'] for r in rows], dtype=np.float64)
    subjects = np.array([r.get('subject', r.get('subject_id')) for r in rows], dtype=int)
    assert np.isfinite(probabilities).all()
    assert probabilities.min() >= 0 and probabilities.max() <= 1
    max_sum_error = float(np.max(np.abs(probabilities.sum(axis=1)-1)))
    assert max_sum_error < 1e-5
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    assert np.array_equal(probabilities.argmax(axis=1), pred)
    assert set(truth) == set(range(probabilities.shape[1]))
    assert len({(int(s), r['trial_id']) for s,r in zip(subjects, rows)}) == len(rows)
    return truth, pred, probabilities, subjects, max_sum_error


def safe_divide(a, b):
    return np.divide(a,b,out=np.zeros_like(a,dtype=float),where=b!=0)


def measure(truth, pred, probabilities):
    n, k = probabilities.shape
    labels = np.arange(k)
    cm = confusion_matrix(truth, pred, labels=labels)
    tp = cm.diagonal()
    support = cm.sum(axis=1)
    fp, fn = cm.sum(axis=0)-tp, support-tp
    tn = n-tp-fp-fn
    prec, rec, f1, _ = precision_recall_fscore_support(truth,pred,labels=labels,zero_division=0)
    specificity = safe_divide(tn,tn+fp)
    npv = safe_divide(tn,tn+fn)
    onehot = np.eye(k)[truth]
    auc = np.array([roc_auc_score(onehot[:,c], probabilities[:,c]) for c in labels])
    ap = np.array([average_precision_score(onehot[:,c], probabilities[:,c]) for c in labels])
    assert np.allclose(prec,safe_divide(tp,tp+fp))
    assert np.allclose(rec,safe_divide(tp,tp+fn))
    assert np.allclose(f1,safe_divide(2*tp,2*tp+fp+fn))
    confidence = probabilities.max(axis=1)
    correct = (truth==pred).astype(float)
    bins = np.minimum((confidence*10).astype(int),9)
    calibration=[]
    for b in range(10):
        mask = bins==b
        calibration.append({'lower':b/10,'upper':(b+1)/10,'count':int(mask.sum()),
            'mean_confidence':float(confidence[mask].mean()) if mask.any() else None,
            'accuracy':float(correct[mask].mean()) if mask.any() else None})
    ece = sum(row['count']/n*abs(row['mean_confidence']-row['accuracy'])
              for row in calibration if row['count'])
    aggregate={'accuracy':float(accuracy_score(truth,pred)),
        'balanced_accuracy':float(balanced_accuracy_score(truth,pred)),
        'error_rate':float(1-correct.mean()), 'specificity_macro':float(specificity.mean()),
        'npv_macro':float(npv.mean()), 'false_positive_rate_macro':float((1-specificity).mean()),
        'false_negative_rate_macro':float((1-rec).mean()),
        'mcc':float(matthews_corrcoef(truth,pred)), 'kappa':float(cohen_kappa_score(truth,pred)),
        'roc_auc_ovr_macro':float(auc.mean()), 'average_precision_ovr_macro':float(ap.mean()),
        'log_loss_nats':float(log_loss(truth,probabilities,labels=labels)),
        'brier_multiclass_sum':float(np.mean(np.sum((probabilities-onehot)**2,axis=1))),
        'ece_10_bins':float(ece)}
    for avg in ['macro','weighted','micro']:
        p,r,f,_ = precision_recall_fscore_support(truth,pred,labels=labels,average=avg,zero_division=0)
        aggregate.update({f'precision_{avg}':float(p),f'recall_{avg}':float(r),f'f1_{avg}':float(f)})
    classes=[]
    for c in labels:
        classes.append({'class_id':int(c),'class':CLASSES[c],'support':int(support[c]),
            'tp':int(tp[c]),'fp':int(fp[c]),'fn':int(fn[c]),'tn':int(tn[c]),
            'precision':float(prec[c]),'recall':float(rec[c]),'f1':float(f1[c]),
            'specificity':float(specificity[c]),'npv':float(npv[c]),
            'false_positive_rate':float(1-specificity[c]),'false_negative_rate':float(1-rec[c]),
            'roc_auc_ovr':float(auc[c]),'average_precision_ovr':float(ap[c])})
    return {'trials':n,'confusion_matrix':cm.tolist(),'aggregate':aggregate,
            'per_class':classes,'calibration_bins':calibration}


results = {}
arrays = {}
for key, rows in records.items():
    y, pred, prob, subject, sum_error = get_arrays(rows)
    arrays[key]=(y,pred,prob,subject)
    result = measure(y,pred,prob)
    per_subject=[]
    for sid in sorted(set(subject)):
        mask=subject==sid
        per_subject.append({'subject':int(sid),**measure(y[mask],pred[mask],prob[mask])})
    result.update({'model':NAMES[key], 'participants':len(per_subject),
        'per_subject':per_subject, 'max_original_probability_sum_error':sum_error,
        'participant_mean':{metric:float(np.mean([r['aggregate'][metric] for r in per_subject]))
                            for metric in result['aggregate']}})
    source=reports['local']['by_variant'][key] if key in ['fusion','temporal','wavelet'] else reports[key]
    assert result['trials']==source['trials']
    assert math.isclose(result['participant_mean']['balanced_accuracy'],source['mean_balanced_accuracy'],abs_tol=1e-12)
    original_cm=np.sum([r['confusion_matrix'] for r in source['per_subject']],axis=0)
    assert np.array_equal(result['confusion_matrix'],original_cm)
    for old, new in zip(sorted(source['per_subject'],key=lambda r:r['subject']),per_subject):
        assert old['subject']==new['subject']
        assert math.isclose(old['macro_f1'],new['aggregate']['f1_macro'],abs_tol=1e-12)
    results[key]=result

identities = [{(r['subject'],r['trial_id']):r['true_class'] for r in records[key]} for key in MAIN]
assert all(mapping==identities[0] for mapping in identities)
metadata={'source_sha256':{key:hashlib.sha256(path.read_bytes()).hexdigest() for key,path in PATHS.items()},
    'policy':'all saved eligible trials; stored argmax predictions; no confidence or quality exclusion',
    'aggregation':'aggregate pools trials; participant_mean averages each metric computed within each participant',
    'probability_normalization':'float64 row renormalization of rounding-level probability-sum errors',
    'class_order':CLASSES, 'specificity':'one versus all other classes',
    'roc_auc':'mean of class-wise one-versus-rest ROC AUC; not an operating-point accuracy',
    'average_precision':'non-interpolated step-weighted precision-recall summary; not trapezoidal PR area',
    'brier':'mean over trials of sum over classes of squared probability error; range 0 to 2',
    'ece':'top-label expected calibration error; 10 equal-width confidence bins [a,b), final bin includes 1',
    'log_loss':'natural logarithm; scikit-learn float64 machine-epsilon clipping',
    'undefined_precision_policy':'zero_division=0',
    'validation':'all stored confusion matrices, participant macro-F1 and mean BA match; all predicted classes equal argmax',
    'notes':'pooled probability metrics describe outputs from participant-specific models; binary tasks remain separate'}
(MET/'comprehensive_metrics.json').write_text(json.dumps({'metadata':metadata,'models':results},indent=2),encoding='utf-8')


def csv_write(name, rows):
    with (MET/name).open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


csv_write('summary_metrics.csv',[{'model':key,'aggregation':level,'trials':r['trials'],
    'participants':r['participants'],**r[level]} for key,r in results.items() for level in ['aggregate','participant_mean']])
csv_write('per_class_metrics.csv',[{'model':key,**row} for key,r in results.items() for row in r['per_class']])
csv_write('per_participant_metrics.csv',[{'model':key,'subject':s['subject'],'trials':s['trials'],**s['aggregate']}
    for key,r in results.items() for s in r['per_subject']])

plt.rcParams.update({'font.family':'DejaVu Serif','font.size':9,'axes.labelsize':9,
    'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':7.4,
    'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','savefig.facecolor':'white'})
new_figures=[]


def save(fig,key,origin):
    fig.savefig(FIG/f'{key}.png',dpi=300,bbox_inches='tight',pad_inches=.06)
    fig.savefig(FIG/f'{key}.svg',bbox_inches='tight',pad_inches=.06)
    plt.close(fig)
    new_figures.append({'name':key,'kind':'measured','origin':origin,
                        'png':f'figures/{key}.png','svg':f'figures/{key}.svg'})


fig,axes=plt.subplots(2,1,figsize=(4.2,4.4),layout='constrained')
for ax,key in zip(axes,['atcnet','fusion']):
    matrix=np.array([[r[m]*100 for m in ['precision','recall','f1']] for r in results[key]['per_class']])
    ax.imshow(matrix,vmin=0,vmax=100,cmap='Blues',aspect='auto')
    for c in range(4):
        for m in range(3):
            ax.text(m,c,f'{matrix[c,m]:.2f}',ha='center',va='center',fontsize=9,
                    color='white' if matrix[c,m]>60 else '#19212b')
    ax.set(xticks=range(3),xticklabels=['Precision','Recall','F1'],yticks=range(4),
           yticklabels=['Left','Right','Feet','Tongue'],title=NAMES[key])
save(fig,'28_precision_recall_f1','all 2,592 frozen E predictions per model; class-wise precision, recall and F1 percentages')

fig,axes=plt.subplots(2,1,figsize=(4.2,5.0),layout='constrained')
colors=['#255a87','#7656a0','#2f7d75','#b66b28']
for ax,key in zip(axes,['atcnet','fusion']):
    y,pred,prob,_=arrays[key]
    for c,color in enumerate(colors):
        fpr,tpr,_=roc_curve((y==c).astype(int),prob[:,c])
        ax.plot(fpr,tpr,color=color,lw=1.2,label=f'{CLASSES[c]}: {results[key]["per_class"][c]["roc_auc_ovr"]:.3f}')
    ax.plot([0,1],[0,1],ls=':',color='#777777',lw=.8)
    ax.set(xlim=(0,1),ylim=(0,1.02),xlabel='False-positive rate',ylabel='True-positive rate',title=NAMES[key])
    ax.legend(loc='lower right',fontsize=7);ax.grid(alpha=.15)
save(fig,'29_roc_curves','pooled frozen E probabilities; one-versus-rest curves; thresholds descriptive only')
manifest=json.loads((OUT/'figure_manifest.json').read_text())
manifest=[r for r in manifest if r['name'] not in {f['name'] for f in new_figures}]+new_figures
(OUT/'figure_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')


def table(title, headers, rows):
    return '\n'.join([':::table '+title,'| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+
                     ['| '+' | '.join(row)+' |' for row in rows])


def pct(value):return f'{100*value:.2f}'


methods='''### D. Precision, recall, and extended classification measures

For each class, a one-versus-rest confusion table defines TP (correct predictions of that class), FP (other classes predicted as that class), FN (that class predicted as another), and TN (all remaining correct negatives). Support is TP + FN. All extended classification measures below use the frozen argmax decision on every eligible trial; no confidence threshold removes errors. Recall is also called sensitivity or true-positive rate, and precision is also called positive predictive value.

'''+table('Class-wise metric definitions',['Measure','Definition'],[
    ['Precision / PPV','TP / (TP + FP)'],['Recall / sensitivity','TP / (TP + FN)'],
    ['F1-score','2 TP / (2 TP + FP + FN)'],['Specificity / TNR','TN / (TN + FP)'],
    ['Negative predictive value','TN / (TN + FN)'],['False-positive rate','FP / (FP + TN)'],
    ['False-negative rate','FN / (FN + TP)'],['Support','TP + FN']])+'''

Macro averages give every class equal weight; weighted averages use true-class support; micro averages pool the underlying counts. In this single-label task, micro precision, recall, and F1 equal ordinary accuracy. Because the four classes each have 648 trials, pooled macro and support-weighted precision, recall, and F1 are also equal. These identities do not imply that precision, recall, and F1 themselves are equal. The macro-F1 is the mean of class F1-scores, not the harmonic mean of macro precision and macro recall.

We distinguish pooling all trials from first computing a metric within each participant and then averaging the nine values. F1, precision, ROC AUC, and other nonlinear summaries generally differ under these two operations. The previously reported mean participant macro-F1 is retained; the extended tables explicitly identify pooled summaries. Supplemental files provide both aggregation levels, per-class TP/FP/FN/TN counts, and every participant's metrics. Matthews correlation coefficient (MCC) summarizes multiclass agreement using all confusion-matrix margins, while Cohen's kappa corrects observed agreement for the agreement expected from the true and predicted class frequencies [@sklearn].

### E. Probability ranking and calibration diagnostics

ROC AUC is computed for each class against the other classes using its saved probability, then averaged across classes. Average precision (AP) is the non-interpolated precision-recall summary that weights precision by successive increases in recall; it is not a trapezoidal PR-curve area. Both evaluate probability ranking across thresholds and do not represent classification accuracy at a selected threshold. Pooled curves combine outputs from the participant-specific models; participant-level values are provided separately.

Log loss is the mean negative natural logarithm of the true-class probability. The multiclass Brier score is the mean, over trials, of the sum of squared differences between all predicted probabilities and the one-hot label. This summed convention ranges from zero to two; uniform four-class probabilities produce Brier 0.75 and log loss ln(4), approximately 1.386 nats. Lower values are better. Top-label expected calibration error (ECE) uses ten equal-width confidence bins and weights each bin's absolute confidence-accuracy gap by its trial fraction. Its value depends on the binning and is a descriptive diagnostic rather than proof of calibration [@calibration].

Probability rows are converted to float64 and renormalized only to remove rounding-level deviations from a unit sum; argmax predictions remain unchanged. Log loss uses machine-epsilon clipping. No calibration model is fitted on E. The metric script verifies every saved confusion matrix, participant macro-F1 and mean balanced accuracy against the original reports before producing the new tables and scientific plots.
'''
(MET/'methods_insert.md').write_text(methods,encoding='utf-8')

sections=['### E. Extended classification results on all trials',
'''The pooled precision, recall and F1 summaries characterize different error patterns at the fixed argmax operating point. Values below are percentages unless explicitly reported as dimensionless coefficients. Every four-class table uses the same 2,592 E trials; each class has support 648. The binary tasks are reported separately.''',
table('Pooled four-class accuracy, macro precision, recall and F1 (%)',
      ['Model','Acc. / BA','P macro','R macro','F1 macro'],
      [[NAMES[k]]+[pct(results[k]['aggregate'][m]) for m in ['accuracy','precision_macro','recall_macro','f1_macro']] for k in MAIN]),
table('Complementary pooled four-class metrics; specificity and NPV in percent',
      ['Model','Spec.','NPV','MCC','Kappa'],
      [[NAMES[k],pct(results[k]['aggregate']['specificity_macro']),pct(results[k]['aggregate']['npv_macro']),
        f"{results[k]['aggregate']['mcc']:.3f}",f"{results[k]['aggregate']['kappa']:.3f}"] for k in MAIN]),
'''Specificity is averaged over one-versus-rest tasks. Each class has three times as many negative as positive examples, so specificity can be high while four-class accuracy remains moderate. In this balanced dataset, macro specificity equals 1 - (1 - accuracy)/3, and therefore adds no independent ranking of these models. NPV likewise depends on the class prevalence. These diagnostic summaries should be interpreted alongside recall and the confusion matrices.''']
for key in MAIN:
    sections.append(table(f'{NAMES[key]} class-wise precision, recall, F1 and specificity (%); support 648 per class',
        ['Class','P','R','F1','Spec.'],[[row['class']]+[pct(row[m]) for m in ['precision','recall','f1','specificity']]
        for row in results[key]['per_class']]))
for key in ['atcnet','fusion']:
    sections.append(table(f'{NAMES[key]} one-versus-rest counts on all 2,592 E trials',
        ['Class','TP','FP','FN','TN'],[[row['class']]+[str(row[m]) for m in ['tp','fp','fn','tn']]
        for row in results[key]['per_class']]))
sections.append('''The count tables make the percentage calculations directly inspectable. For example, NeuroWaveFusion produces 420 true-positive left-hand predictions, 384 false positives, 228 false negatives and 1,560 true negatives. Its left-hand precision is 420/(420 + 384) = 52.24%, recall is 420/(420 + 228) = 64.81%, and F1 is 840/(840 + 384 + 228) = 57.85%. Specificity is 1,560/(1,560 + 384) = 80.25%. Each trial participates in four one-versus-rest tables, so summing their TN counts does not produce the number of correct multiclass predictions. The multiclass correct count is the trace of the original four-by-four confusion matrix.''')
sections.append(':::figure 28_precision_recall_f1 | Class-wise precision, recall, and F1 percentages for the reproduced ATCNet checkpoints and locally trained NeuroWaveFusion. Every entry is computed from all E trials; both panels share the same 0-100% color scale.')
a=results['atcnet']['aggregate'];f=results['fusion']['aggregate']
sections.append(f'''For ATCNet, pooled macro precision is {pct(a['precision_macro'])}%, macro recall is {pct(a['recall_macro'])}%, and macro-F1 is {pct(a['f1_macro'])}%. For NeuroWaveFusion, the corresponding values are {pct(f['precision_macro'])}%, {pct(f['recall_macro'])}%, and {pct(f['f1_macro'])}%. The pooled fusion macro-F1 of {f['f1_macro']:.4f} differs from the mean participant macro-F1 of {results['fusion']['participant_mean']['f1_macro']:.4f} because pooling changes the denominators before the nonlinear F1 calculation. Both describe the same stored predictions at different aggregation levels.''')
sections.append(table('Probability ranking on all four-class E trials; dimensionless scores',
    ['Model','Macro ROC AUC','Macro AP'],[[NAMES[k],f"{results[k]['aggregate']['roc_auc_ovr_macro']:.4f}",
    f"{results[k]['aggregate']['average_precision_ovr_macro']:.4f}"] for k in MAIN]))
sections.append(table('Probability quality on all four-class E trials; lower is better',
    ['Model','Log loss (nats)','Brier sum','ECE (%)'],[[NAMES[k],
    f"{results[k]['aggregate']['log_loss_nats']:.4f}",f"{results[k]['aggregate']['brier_multiclass_sum']:.4f}",
    pct(results[k]['aggregate']['ece_10_bins'])] for k in MAIN]))
sections.append(':::figure 29_roc_curves | One-versus-rest ROC curves from the frozen ATCNet and NeuroWaveFusion E probabilities. Legend values are class ROC AUCs; the diagonal is the chance-ranking reference. The plot describes discrimination over thresholds and is not used to select an E-set decision threshold.')
sections.append('''ROC AUC and AP assess ranking, whereas log loss and Brier score also penalize the probability assigned to the observed outcome. Their scales are different and should not be presented as interchangeable percentages of correct decisions. ECE is reported with a fixed ten-bin definition; no inference of clinical reliability or unseen-user calibration is drawn from this small retrospective cohort.''')
sections.append(table('Pooled binary classification metrics (%); separate tasks',
    ['Task','Accuracy','P macro','R macro','F1 macro'],[[NAMES[k]]+
    [pct(results[k]['aggregate'][m]) for m in ['accuracy','precision_macro','recall_macro','f1_macro']]
    for k in ['bnci_binary','physionet_binary']]))
b=results['physionet_binary']
sections.append(f'''The PhysioNet pooled ordinary accuracy is {pct(b['aggregate']['accuracy'])}%, pooled balanced accuracy (macro recall) is {pct(b['aggregate']['balanced_accuracy'])}%, and mean participant balanced accuracy remains {pct(b['participant_mean']['balanced_accuracy'])}%. Unlike the four-class cohort, its participant class counts are not exactly balanced; these quantities need not coincide. The binary supplements also include specificity, NPV, MCC, kappa, ROC AUC, AP, probability diagnostics, and class counts. They retain the original benchmark status and are not merged with four-class performance.''')
(MET/'results_insert.md').write_text('\n\n'.join(sections)+'\n',encoding='utf-8')

arabic=['# مقاييس NeuroRun المحسوبة من التجارب المحفوظة',
'كل الأرقام هنا محسوبة من التوقعات الأصلية، من غير إعادة تدريب أو استبعاد المحاولات ضعيفة الثقة.',
'## المقارنة الرباعية: 2,592 محاولة لكل موديل',
'Precision وRecall وF1 في الجدول متوسط Macro على الفئات بعد تجميع المحاولات. الأرقام نسب مئوية.',
'| الموديل | Accuracy | Precision | Recall | F1 |',
'|---|---:|---:|---:|---:|']
for k in MAIN:
    arabic.append('| '+NAMES[k]+' | '+' | '.join(pct(results[k]['aggregate'][m]) for m in
                  ['accuracy','precision_macro','recall_macro','f1_macro'])+' |')
arabic+=['','## معنى المقاييس',
'- Precision: لما الموديل يتوقع حركة معينة، كام بالمئة من توقعاته دي صح؟',
'- Recall / Sensitivity: من كل المحاولات اللي كانت الحركة دي فعلًا، اكتشف كام بالمئة؟',
'- F1: المتوسط التوافقي بين Precision وRecall لكل فئة، ثم نأخذ متوسط الفئات للـMacro F1.',
'- Specificity: من المحاولات اللي ليست الحركة دي، كام بالمئة لم يصنفها على أنها الحركة دي؟',
'- NPV: لما الموديل يقول إن المحاولة ليست الحركة دي، كام بالمئة بيكون صح؟',
'- MCC وCohen’s Kappa: معاملات اتفاق، والقيمة الأكبر أفضل. ليست نسب Accuracy.',
'- ROC-AUC: جودة ترتيب احتمالات الفئة مقابل باقي الفئات عبر thresholds مختلفة؛ ليست دقة تصنيف.',
'- Average Precision: ملخص للـPrecision–Recall مبني على ترتيب الاحتمالات.',
'- Log Loss وBrier: يقيسان جودة الاحتمالات؛ الأقل أفضل.',
'- ECE: الفرق بين الثقة والدقة داخل 10 مجموعات ثقة؛ الأقل أفضل وفق هذا التقسيم.',
'- Support وTP / FP / FN / TN: أعداد المحاولات التي تدخل في الحساب.',
'','## فروق مهمة عند الشرح',
'- ATCNet يستخدم الأوزان المنشورة؛ NeuroWaveFusion والفرعان تم تدريبهم محليًا.',
'- في الداتا الرباعية الفئات متوازنة؛ Accuracy = Balanced Accuracy = Macro Recall.',
'- Micro Precision / Recall / F1 تساوي Accuracy في مهمة التصنيف ذات الفئة الواحدة.',
'- Macro وWeighted متساويان هنا لأن كل فئة لها 648 محاولة.',
'- متوسط F1 على الأشخاص يختلف عن F1 بعد تجميع محاولاتهم؛ ملف JSON وCSV فيهما الطريقتان.',
'- Specificity أعلى طبيعيًا في مقارنة فئة واحدة بثلاث فئات أخرى، فلا نستبدل بها Accuracy.',
'- نتائج المصدرين الثنائيين منفصلة عن التصنيف الرباعي.',
'','## الملفات',
'- comprehensive_metrics.json: كل النتائج والتعريفات وبصمات ملفات المصدر.',
'- summary_metrics.csv: جميع المقاييس المجمعة ومتوسطات الأشخاص.',
'- per_class_metrics.csv: كل حركة، الدعم، والأعداد الأربعة والمقاييس.',
'- per_participant_metrics.csv: مقاييس كل مشارك وكل موديل.',
'- scripts/paper_metrics.py: كود الحساب والتحقق والرسوم.']
(MET/'METRICS_AR.md').write_text('\n\n'.join(arabic[:4])+'\n\n'+'\n'.join(arabic[4:])+'\n',encoding='utf-8')
print(json.dumps({key:{'trials':r['trials'],'pooled':r['aggregate'],
    'mean_participant_f1':r['participant_mean']['f1_macro']} for key,r in results.items()},indent=2))
