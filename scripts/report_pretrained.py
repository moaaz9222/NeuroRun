"""Arabic presentation brief from measured checkpoint evaluation and browser QA."""
import json

import matplotlib
import numpy as np

from neurorun.common import ROOT

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

out = ROOT / "reports/v3"
report = json.loads((out / "bnci4_evaluation.json").read_text(encoding="utf-8"))
qa = json.loads((out / "browser_check.json").read_text(encoding="utf-8"))
matrix = np.sum([row["confusion_matrix"] for row in report["per_subject"]], axis=0)
fig, ax = plt.subplots(figsize=(5, 3.3), layout="constrained")
ax.imshow(matrix / matrix.sum(axis=1, keepdims=True), vmin=0, vmax=1, cmap="Purples")
labels = ["Left hand", "Right hand", "Feet", "Tongue"]
ax.set_xticks(range(4), labels, fontsize=8)
ax.set_yticks(range(4), labels, fontsize=8)
ax.set_xlabel("Predicted class", fontsize=9)
ax.set_ylabel("Recorded class", fontsize=9)
for i in range(4):
    for j in range(4):
        ax.text(j, i, str(matrix[i, j]), ha="center", va="center", fontsize=10,
                color="white" if matrix[i, j] / matrix[i].sum() > .5 else "#342645")
fig.savefig(out / "confusion_matrix.png", dpi=180)
plt.close(fig)
rows = "".join(
    f"<tr><td>A{r['subject']:02d}</td><td>{r['balanced_accuracy']*100:.2f}%</td>"
    f"<td>{r['trials']}</td><td>{r['coverage']*100:.1f}%</td></tr>"
    for r in report["per_subject"]
)
score = report["mean_balanced_accuracy"] * 100
fps = qa["measured_fps"]
html = f'''<!doctype html><html lang="ar" dir="rtl"><meta charset="utf-8">
<title>NeuroRun - عرض الأربع حركات</title><style>
@page{{size:A4;margin:0}}*{{box-sizing:border-box}}body{{margin:0;font:13px "Segoe UI",Arial,sans-serif;color:#29253a;background:#fff}}.page{{height:297mm;padding:17mm 17mm 15mm;page-break-after:always;position:relative;overflow:hidden}}.page:last-child{{page-break-after:auto}}.eyebrow{{color:#735be8;font-size:11px;letter-spacing:1px}}h1{{font-size:39px;line-height:1.3;margin:12px 0}}h2{{font-size:23px;margin:12px 0 18px}}h3{{font-size:16px;margin:13px 0 7px}}p{{line-height:1.9;margin:8px 0}}.sub{{color:#857b93}}.pill{{display:inline-block;border-radius:7px;padding:6px 11px;background:#f0ecfc;color:#735be8;font-size:11px}}.metrics{{display:flex;gap:12px;margin:18px 0}}.metric{{flex:1;background:#f5f2fc;border-radius:12px;padding:17px}}.metric b{{display:block;font-size:30px;color:#735be8;direction:ltr;text-align:right}}.metric small{{color:#887a98;font-size:11px}}.game{{width:100%;height:90mm;object-fit:contain;background:#17102c;border:1px solid #ece7f4;border-radius:12px}}.mapping{{display:flex;gap:8px;margin:15px 0}}.mapping>div{{flex:1;padding:12px 7px;text-align:center;border:1px solid #e9e3f4;border-radius:9px}}.mapping b{{display:block;margin-bottom:6px;color:#735be8}}.note{{border-right:3px solid #e5ad5d;background:#fff8eb;padding:10px 14px;margin:13px 0;font-size:12px;line-height:1.9}}.footer{{direction:ltr;position:absolute;bottom:10mm;left:17mm;right:17mm;border-top:1px solid #ece7f4;padding-top:6px;font-size:10px;color:#958a9f;display:flex;justify-content:space-between}}.columns{{display:flex;gap:20px;align-items:start}}.columns>div{{flex:1}}table{{border-collapse:collapse;width:100%;font-size:11px}}th,td{{padding:8px;border-bottom:1px solid #ece7f4;text-align:right}}th{{color:#887299;background:#f7f4fc}}.matrix{{width:100%;margin-top:10px}}.step{{display:flex;gap:13px;align-items:start;margin:17px 0}}.step span{{border-radius:9px;background:#f1ecfc;padding:7px 12px;color:#735be8;font-size:16px}}.step p{{margin:0}}.answer{{margin:12px 0;padding-bottom:10px;border-bottom:1px solid #eee8f4}}a{{color:#735be8}}code{{direction:ltr;display:inline-block;font-family:Consolas;background:#f6f3fb;padding:2px 5px}}.source{{font-size:10px;line-height:1.9;direction:ltr;text-align:left}}
</style><body>
<section class="page"><div class="eyebrow">NEURORUN 3.0 · EEG MOTOR IMAGERY</div>
<h1>من إشارة المخ<br>لأربع حركات في اللعبة</h1><p class="sub">تحليل تسجيلات EEG أصلية باستخدام ATCNet وأوزان منشورة من أصحاب البحث.</p>
<div class="metrics"><div class="metric"><b>{score:.2f}%</b><small>متوسط الدقة المتوازنة للأربع فئات</small></div><div class="metric"><b>2,592</b><small>تجربة تقييم · 9 مشاركين</small></div><div class="metric"><b>{fps:.0f} FPS</b><small>معدل رسم مقاس في المتصفح</small></div></div>
<img class="game" src="screenshots/four-action-canvas.png">
<div class="mapping"><div><b>يد شمال</b>تغيير للمسار الشمال</div><div><b>يد يمين</b>تغيير للمسار اليمين</div><div><b>القدمين</b>قفز فوق حاجز</div><div><b>اللسان</b>انحناء تحت عارضة</div></div>
<div class="note">النتيجة إعادة قياس للأوزان الجاهزة على جلسة E المعروفة في الـbenchmark؛ ليست اختبارًا مستقلًا جديدًا أو قراءة لأفكار المستخدم الحالي. الدقة تشمل كل التجارب، والدقة على الأوامر المقبولة تُعرض منفصلة.</div>
<div class="footer"><span>Recorded EEG · Local inference · Four actions</span><span>1 / 3</span></div></section>
<section class="page"><div class="eyebrow">الموديل والنتائج</div><h2>كود منشور، إدخال مضبوط، ونتيجة مقاسة</h2>
<p><b>ATCNet</b> يجمع استخراج الأنماط بـConvolution، وتركيز Attention، وتحليل زمني بـTemporal Convolution. استخدمنا الكود الرسمي وتسعة ملفات أوزان H5 بدون تغيير، لكل مشارك موديل شخصي.</p>
<p>الإدخال <b>22 قناة EEG × 1125 عينة</b>، بمعدل 250 هرتز ونافذة 4.5 ثانية. نستعيد توحيد الإشارة إحصائيًا من 288 تجربة في جلسة T لكل شخص، بنفس تجهيز أصحاب الأوزان. يستبعد الإدخال قنوات EOG.</p>
<p>الـBalanced Accuracy يساوي متوسط recall الأربع فئات، ثم متوسط الأشخاص بالتساوي. نسبة الصدفة 25%. عتبة الأمر 40% نقطة تشغيل ثابتة للعرض، وليست معايرة للاحتمالات أو جزءًا من حساب الدقة الأساسية.</p>
<div class="columns"><div><h3>كل الأشخاص وكل التجارب</h3><table><thead><tr><th>الشخص</th><th>الدقة</th><th>التجارب</th><th>قبول الأمر</th></tr></thead><tbody>{rows}</tbody></table></div><div><h3>مصفوفة الأخطاء المجمّعة</h3><img class="matrix" src="confusion_matrix.png"><p class="sub">الأرقام عدد التجارب؛ الصف هو التصنيف الأصلي والعمود توقع الموديل.</p><div class="note">نتيجة الثنائية القديمة 80.86% تخص مهمّة يمين/شمال؛ لا نقارنها مباشرة بنتيجة الأربع فئات.</div></div></div>
<h3>إضافة المشروع</h3><p>ربط الإشارة بأوامر اللعبة الأربع، واجهة محلية، حركات Canvas سلسة، عقبات للقفز والانحناء، سجل توقعات قابل للتصدير، وتحليل الإشارة والـWavelet. تصنيفات الإجابة لا تتحكم باللعبة أو بترتيب العقبات.</p>
<p class="source">Upstream: github.com/Altaheri/EEG-ATCNet · Apache-2.0<br>Commit: 65162fb359ea46a2f62c885a9987247ab491ee7a<br>Altaheri et al., IEEE TII 2023 · DOI: 10.1109/TII.2022.3197419</p>
<div class="footer"><span>All nine participants · All 2,592 trials</span><span>2 / 3</span></div></section>
<section class="page"><div class="eyebrow">دليل العرض</div><h2>عرض واضح في 3-5 دقائق</h2>
<div class="step"><span>1</span><p>شغّل <code>run.cmd</code> وافتح <code>http://127.0.0.1:8501</code>.<br>المصدر ATCNet الأربع حركات، المشارك A001، جلسة E، التسجيل Run 01، سرعة 4×.</p></div>
<div class="step"><span>2</span><p>اضغط Start replay وورّي احتمالات الأربع فئات وDecision stream.<br>اشرح mapping اليدين لتغيير المسار والقدمين للقفز واللسان للانحناء.</p></div>
<div class="step"><span>3</span><p>افتح Signal studio لتحليل الإشارة، ثم Model results لنتائج التسعة مشاركين.<br>جرّب Manual باستخدام A/D/W/S أو الأسهم لشرح ميكانيك اللعبة منفصلًا.</p></div>
<h3>إجابات الأسئلة المتوقعة</h3>
<div class="answer"><b>هل أنت درّبت الموديل؟</b><p>الرباعي يستخدم أوزان أصحاب البحث بدون تعديل. جهّزنا الإدخال، وربطنا الاستدلال باللعبة، وأعدنا قياس النتيجة. النسخة الثنائية الأقدم فيها موديلات اتدرّبت عندنا.</p></div>
<div class="answer"><b>فين الهاردوير؟</b><p>نعيد تشغيل تسجيلات EEG حقيقية لاختبار مسار التحليل والتحكم. النظام لا يقيس إشارات الشخص الموجود أمام الشاشة.</p></div>
<div class="answer"><b>هل Wavelet هو مدخل ATCNet؟</b><p>لا. ATCNet يأخذ الإشارة الخام الموحّدة إحصائيًا. Wavelet موجود للتحليل والمقارنة مع المسار التقليدي.</p></div>
<div class="answer"><b>هل اللعبة بتقرأ الإجابة من الداتا؟</b><p>التوقع يعتمد على عينات الإشارة فقط، ويصل للتحكم توقيت النافذة بدون تصنيفها. تصنيفات الإجابة تُستخدم لحساب الدقة خارج مسار اللعب.</p></div>
<div class="answer"><b>لماذا فيه انتظار؟</b><p>الموديل يحتاج نافذة إشارة 4.5 ثانية؛ زمن جمعها منفصل عن زمن حساب التوقع. سرعة إعادة التشغيل تسرّع التسجيل فقط.</p></div>
<div class="footer"><span>Pause → Resume · Stop → Reset · Manual: A / D / W / S</span><span>3 / 3</span></div></section>
</body></html>'''
(out / "PRESENTATION_BRIEF_AR.html").write_text(html, encoding="utf-8")
print("Arabic brief HTML and confusion matrix created")
