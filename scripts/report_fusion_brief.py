"""Create a measured Arabic presentation brief for the locally trained model."""

import json
from pathlib import Path

from neurorun.common import ROOT
from neurorun.models.fusion_bundle import MODELS

report = json.loads((MODELS / "bnci_fusion_evaluation.json").read_text())
registry = json.loads((MODELS / "bnci_fusion_registry.json").read_text())
verification = json.loads((ROOT / "reports/fusion/release_verification.json").read_text())
replay = json.loads((ROOT / "reports/fusion/replay_verification_E.json").read_text())
qa = json.loads((ROOT / "reports/fusion/browser_check.json").read_text())
published = json.loads((ROOT / "reports/v3/bnci4_evaluation.json").read_text())
assert report["participants"] == 9 and verification["frozen_evaluation_and_app_predictions_match"]
out = ROOT / "output/pdf"
out.mkdir(parents=True, exist_ok=True)
own = {m["subject"]: m for m in registry["bundles"] if m["variant"] == "fusion"}
rows = "".join(
    f"<tr><td>A{r['subject']:02d}</td><td>{r['balanced_accuracy']:.2%}</td>"
    f"<td>{own[r['subject']]['validation']['balanced_accuracy']:.2%}</td>"
    f"<td>{own[r['subject']]['selected_epochs']}</td><td>{r['trials']}</td></tr>"
    for r in sorted(report["per_subject"], key=lambda r: r["subject"])
)
branches = "".join(
    f"<tr><td>{variant}</td><td>{result['mean_balanced_accuracy']:.2%}</td></tr>"
    for variant, result in report["by_variant"].items()
)
score = report["mean_balanced_accuracy"] * 100
atc_score = published["mean_balanced_accuracy"] * 100
branch_best = max(report["by_variant"], key=lambda v: report["by_variant"][v]["mean_balanced_accuracy"])
branch_note = (
    "الدمج حقق أعلى متوسط في المقارنة الحالية."
    if branch_best == "fusion" else
    f"الفرع {branch_best} حقق أعلى متوسط؛ التجربة لا تثبت أن الدمج أفضل."
)
game_image = (ROOT / "reports/fusion/screenshots/trained-model-canvas.png").as_uri()
curves_image = (ROOT / "reports/fusion/pilot_T_curve.png").as_uri()
matrix_image = (ROOT / "reports/fusion/confusion_matrix.png").as_uri()
html = f'''<!doctype html><html lang="ar" dir="rtl"><meta charset="utf-8">
<title>NeuroRun - النموذج المتدرّب من الصفر</title><style>
@page{{size:A4;margin:0}}*{{box-sizing:border-box}}body{{margin:0;font:12px "Segoe UI",Arial,sans-serif;color:#29253a;background:#fff}}
.page{{height:297mm;padding:15mm 16mm;page-break-after:always;position:relative;overflow:hidden}}
.page:last-child{{page-break-after:auto}}.eyebrow{{color:#735be8;font-size:11px;letter-spacing:1px}}
h1{{font-size:34px;line-height:1.35;margin:10px 0}}h2{{font-size:24px;margin:10px 0 14px}}h3{{font-size:16px;margin:13px 0 7px}}
p{{line-height:1.85;margin:7px 0}}.sub{{color:#857b93}}.metrics{{display:flex;gap:10px;margin:15px 0}}
.metric{{flex:1;background:#f5f2fc;border-radius:10px;padding:14px}}.metric b{{display:block;font-size:28px;color:#735be8;direction:ltr;text-align:right}}
.metric small{{color:#887a98;font-size:10px}}.pipeline{{display:flex;gap:8px;margin:14px 0}}.pipeline>div{{flex:1;padding:12px 8px;border:1px solid #e7e0f3;border-radius:8px;text-align:center;line-height:1.8}}
.pipeline b{{display:block;color:#735be8}}.note{{border-right:3px solid #d7a365;background:#fff8ed;padding:9px 12px;margin:11px 0;line-height:1.85;font-size:11px}}
.footer{{direction:ltr;position:absolute;bottom:9mm;left:16mm;right:16mm;border-top:1px solid #ece7f4;padding-top:5px;font-size:9px;color:#958a9f;display:flex;justify-content:space-between}}
.columns{{display:flex;gap:17px;align-items:start}}.columns>div{{flex:1}}table{{border-collapse:collapse;width:100%;font-size:11px}}
th,td{{padding:6px;border-bottom:1px solid #ece7f4;text-align:right}}th{{color:#887299;background:#f7f4fc}}
.matrix{{width:100%;margin-top:8px}}.curves{{display:block;width:100%;height:64mm;object-fit:contain}}
.game{{width:100%;height:66mm;object-fit:contain;border:1px solid #eee8f4;border-radius:10px;margin:5px 0}}
.step{{display:flex;gap:12px;margin:12px 0;align-items:start}}.step span{{border-radius:8px;background:#f1ecfc;padding:6px 10px;color:#735be8;font-size:15px}}
.step p{{margin:0}}.answer{{margin:10px 0;padding-bottom:7px;border-bottom:1px solid #eee8f4}}
code{{direction:ltr;display:inline-block;font-family:Consolas;background:#f6f3fb;padding:2px 4px}}.source{{font-size:9px;line-height:1.8;direction:ltr;text-align:left}}a{{color:#735be8}}
</style><body>
<section class="page"><div class="eyebrow">NEURORUN / TRAINED FROM RANDOM INITIALIZATION</div>
<h1>صمّمنا ودرّبنا نموذجًا<br>للتحكم بأربع حركات من EEG</h1>
<p class="sub">NeuroWaveFusion: دمج خصائص زمنية مع خصائص Wavelet، وتقييم على جلسة مختلفة لنفس الأشخاص.</p>
<div class="metrics"><div class="metric"><b>{score:.2f}%</b><small>متوسط الدقة المتوازنة للأربع فئات على E</small></div><div class="metric"><b>2,592</b><small>تجربة اختبار / 9 مشاركين</small></div><div class="metric"><b>15,812</b><small>معاملًا / أوزان عشوائية عند البداية</small></div></div>
<h3>الموديل الذي نفّذناه</h3><div class="pipeline"><div><b>فرع الزمن</b>Temporal + Spatial CNN<br>مستوحى من EEGNet</div><div><b>فرع Wavelet</b>db4 / خمسة مستويات<br>طاقة في 8 أقسام زمنية</div><div><b>دمج الخصائص</b>Concatenate + Dense<br>Softmax لأربع فئات</div></div>
<p>الإدخال 22 قناة EEG بمعدل 250 هرتز، ونافذة 1125 عينة (4.5 ثانية). نستبعد EOG.
نطبق مرجع المتوسط المشترك وفلترًا ثابتًا 4-40 هرتز داخل النافذة المكتملة، ثم تطبيعًا يتعلم من T فقط.</p>
<h3>كيف درّبناه واختبرناه؟</h3><p>لكل مشارك نموذج شخصي: التسجيلات 1-5 من T للتدريب (240 تجربة)، والتسجيل 6 للتحقق (48).
نختار عدد epochs من تحقق T، ثم نبدأ من أوزان عشوائية جديدة بنفس البذرة ونعيد التدريب على كل 288 تجربة T.
نجمّد النماذج قبل تقييم جميع تجارب E. مقارنتنا تشمل fusion وtemporal وwavelet: إجمالي 27 نموذجًا.</p>
<img class="curves" src="{curves_image}">
<p class="sub">مثال A01 من تحقق T فقط؛ الخط الرأسي يحدد epoch المختارة، والصدفة 25%. منحنيات التسعة محفوظة في التقرير التفصيلي.</p>
<div class="note">التصميم يجمع تقنيات معروفة، ولا ندّعي ابتكارًا بحثيًا غير مسبوق. نتائج E لموديلات سابقة كانت معروفة؛
هذه دراسة benchmark لاحقة باختيار يعتمد على T فقط، وليست اختبارًا أعمى جديدًا. التدريب والتحقق والأوزان محفوظة.</div>
<div class="footer"><span>Random weights / T-only selection / Separate E evaluation</span><span>1 / 3</span></div></section>
<section class="page"><div class="eyebrow">النتائج والمقارنة</div><h2>النتيجة تخص كل الأشخاص وكل التجارب</h2>
<p>الدقة المتوازنة لكل شخص هي متوسط recall الفئات الأربع، ثم نأخذ متوسط التسعة أشخاص بالتساوي.
الفئات متوازنة: 72 تجربة لكل فئة ولكل شخص. النتيجة تشمل التوقعات منخفضة الثقة.</p>
<div class="columns"><div><h3>مقارنة الفروع</h3><table><thead><tr><th>الفرع</th><th>متوسط دقة E</th></tr></thead><tbody>{branches}</tbody></table>
<p>{branch_note} النتيجة الأساسية المعروضة تخص fusion كما حددنا قبل التقييم.</p>
<h3>نتائج الموديل المدمج</h3><table><thead><tr><th>الشخص</th><th>دقة E</th><th>تحقق T</th><th>epochs</th><th>E</th></tr></thead><tbody>{rows}</tbody></table></div>
<div><h3>مصفوفة الأخطاء المجمّعة</h3><img class="matrix" src="{matrix_image}">
<p class="sub">الصف: الفئة الأصلية. العمود: توقع الموديل. الأرقام أعداد التجارب.</p>
<div class="note">الموديلات شخصية: التدريب من جلسة للشخص نفسه والاختبار من جلسة أخرى.
لا تثبت هذه النتيجة التعميم على شخص لم يدخل التدريب.</div>
<h3>المقارنة المنشورة</h3><p>أوزان ATCNet الرسمية الموجودة في المشروع حققت <b>{atc_score:.2f}%</b>
عند إعادة القياس على المهمة الرباعية نفسها. هذه أوزان أصحاب البحث؛ نتيجتها منفصلة عن نتيجة تدريبنا الجديد.</p></div></div>
<h3>تحققنا من الاستخدام داخل اللعبة</h3><p>طابقنا 7776 توقعًا للفروع الثلاثة بين تقييم Linux واستخدام الأوزان في Windows،
وتحققنا من replay لـ432 نافذة. تغيير تصنيفات الإجابة لم يغيّر أوامر اللعب.
زمن تجهيز النافذة وحساب الأمر عند المئين 95: {replay['p95_feature_inference_command_ms']:.1f} ms؛
زمن جمع الإشارة 4.5 ثانية منفصل. رسم المتصفح المقاس: {qa['measured_fps']:.1f} FPS.</p>
<p>التدريب الفعلي: {verification['gpu_trained_models']} نموذجًا على Quadro P3200 داخل WSL،
و{verification['cpu_trained_models']} على CPU. اجتاز المشروع 32 اختبارًا.</p>
<p class="source">EEGNet: arxiv.org/abs/1611.08024<br>ATCNet comparison: github.com/Altaheri/EEG-ATCNet / Apache-2.0<br>
Data: BNCI 2014-001 / BCI Competition IV 2a. See THIRD_PARTY_NOTICES.md.</p>
<div class="footer"><span>9 participants / 288 E trials each / Four-class chance: 25%</span><span>2 / 3</span></div></section>
<section class="page"><div class="eyebrow">دليل العرض</div><h2>عرض المشروع في 3-5 دقائق</h2>
<div class="step"><span>1</span><p>شغّل <code>run.cmd</code> وافتح <code>http://127.0.0.1:8501</code>.
اختار NeuroWaveFusion، المشارك A001، جلسة E، التسجيل Run 01، وسرعة 4×.</p></div>
<div class="step"><span>2</span><p>اضغط Start replay: اليد الشمال للمسار الشمال، اليد اليمين للمسار اليمين،
القدمين للقفز، واللسان للانحناء. الاحتمالات والسجل من الإشارة؛ التصنيفات الأصلية لا تتحكم باللعبة.</p></div>
<div class="step"><span>3</span><p>افتح Signal studio لشرح الفلاتر وWavelet، ثم Model results لعرض دقة E
ومقارنة الفروع. استخدم Manual مع الأسهم لشرح حركة اللعبة.</p></div><img class="game" src="{game_image}">
<div class="answer"><b>هل درّبت الموديل؟</b><p>نعم، NeuroWaveFusion بدأ بأوزان عشوائية وتدرّب هنا على جلسة T؛
الكود والأوزان وسجلات كل epoch موجودة. ATCNet خيار مقارنة منفصل بأوزان منشورة.</p></div>
<div class="answer"><b>ما الجديد في مشروعك؟</b><p>نفّذنا نموذجًا يجمع فرعًا زمنيًا وفرع Wavelet، وقارنّا المدمج بكل فرع منفرد،
وربطنا التوقعات بلعبة رباعية وتحليل للإشارة وتقييم يمكن إعادة تشغيله. التقنيات الأساسية لها مراجع سابقة.</p></div>
<div class="answer"><b>هل Wavelet داخل الموديل؟</b><p>نعم، في نموذجنا هو فرع يستقبل طاقة معاملات db4 عبر الزمن والقنوات.
في ATCNet المنشور، الرسوم الخاصة بـWavelet في التطبيق للتحليل فقط.</p></div>
<div class="answer"><b>أين جهاز EEG؟</b><p>لا يوجد هاردوير؛ نعيد تشغيل تسجيلات EEG أصلية لمحاكاة مسار التحكم.
النظام لا يقيس أفكار الشخص الموجود أمام الشاشة، ونقاط اللعبة ليست مقياس الدقة.</p></div>
<div class="footer"><span>Locally trained model / Recorded EEG / Reproducible results</span><span>3 / 3</span></div></section>
</body></html>'''
(out / "NeuroRun_From_Scratch_AR.html").write_text(html, encoding="utf-8")
print(f"Measured Arabic brief ready: {Path(out / 'NeuroRun_From_Scratch_AR.html')}")
