"""Produce the current report from frozen results, without fitting or selecting models."""
# Long literal HTML paragraphs are intentional; Python statements use the normal limit.
# ruff: noqa: E501

from __future__ import annotations

import html
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from neurorun.common import ROOT

OUT = ROOT / "reports/v2"


def load(name):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def percent(value):
    return f"{value * 100:.2f}%"


def table(headers, rows):
    return (
        "<table><thead><tr>"
        + "".join(f"<th>{html.escape(h)}</th>" for h in headers)
        + (
            "</tr></thead><tbody>"
            + "".join(
                "<tr>" + "".join(f"<td>{html.escape(str(v))}</td>" for v in row) + "</tr>"
                for row in rows
            )
            + "</tbody></table>"
        )
    )


def main():
    bnci, physio = load("bnci_evaluation.json"), load("physionet_evaluation.json")
    matched_old = load("physionet_v1_all_trials_comparison.json")
    old = json.loads((ROOT / "reports/final_evaluation.json").read_text())
    first10 = physio["per_subject"][:10]
    comparison = sum(p["balanced_accuracy"] for p in first10) / 10
    fig, ax = plt.subplots(figsize=(8.2, 2.6), dpi=180)
    values = [p["balanced_accuracy"] * 100 for p in bnci["per_subject"]]
    ax.bar(range(1, 10), values, color="#9b83d5", width=0.55)
    ax.axhline(50, color="#b8adc8", ls="--", lw=1)
    ax.axhline(80, color="#6f54bd", ls=":", lw=1)
    for i, v in enumerate(values, 1):
        ax.text(i, v + 1.5, f"{v:.1f}", ha="center", fontsize=8, color="#746182")
    ax.set(ylim=(0, 108), xticks=range(1, 10), xlabel="Participant", ylabel="Balanced accuracy (%)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.1)
    fig.tight_layout()
    fig.savefig(OUT / "bnci_scores.png")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8.2, 2.3), dpi=180)
    ax.hist(
        [p["balanced_accuracy"] * 100 for p in physio["per_subject"]],
        bins=np.arange(20, 106, 5),
        color="#b7a3dc",
        edgecolor="white",
    )
    ax.axvline(50, color="#b8adc8", ls="--", lw=1)
    ax.axvline(physio["mean_balanced_accuracy"] * 100, color="#6f54bd", lw=1.5)
    ax.set(xlabel="Participant balanced accuracy (%)", ylabel="Participants", xlim=(20, 105))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "physionet_distribution.png")
    plt.close(fig)
    results_table = table(
        ["المصدر / المقارنة", "الدقة المتوازنة", "الأفراد", "الاختبار"],
        [
            ["PhysioNet v1 - المعلن سابقًا", "53.13%", 10, "149 بعد فحص الجودة"],
            [
                "PhysioNet v1 - تعريف موحّد",
                percent(matched_old["mean_balanced_accuracy"]),
                10,
                "150 محاولة",
            ],
            ["PhysioNet v2 - نفس الأفراد", percent(comparison), 10, "150 محاولة"],
            [
                "PhysioNet v2 - المجموعة الكاملة",
                percent(physio["mean_balanced_accuracy"]),
                106,
                "1590 محاولة",
            ],
            ["BCI Competition IV 2a v2", percent(bnci["mean_balanced_accuracy"]), 9, "1296 محاولة"],
        ],
    )
    bnci_table = table(
        ["المشارك", "النموذج", "اختبار BA", "تغطية الأوامر", "دقة المقبول"],
        [
            [
                f"A{p['subject']:02d}",
                p["candidate"]["kind"] + " + " + p["candidate"]["classifier"].upper(),
                percent(p["balanced_accuracy"]),
                percent(p["coverage"]),
                percent(p["accepted_accuracy"]),
            ]
            for p in bnci["per_subject"]
        ],
    )
    # Extract old per-person scores by source schema; the saved comparison is untouched.
    old_scores = {
        int(r["subject_id"]): r["balanced_accuracy"]
        for r in old["models"]
        if r["protocol"] == "personal"
    }
    comparison_table = table(
        ["المشارك", "PhysioNet v1", "PhysioNet v2", "نوع المقارنة"],
        [
            [
                f"S{p['subject']:03d}",
                percent(old_scores[p["subject"]]),
                percent(p["balanced_accuracy"]),
                "لاحقة / retrospective",
            ]
            for p in first10
        ],
    )
    try:
        browser = load("browser_check.json")
        fps = f"{browser['measured_fps']:.1f}"
        frame = f"{browser['performance']['p95FrameMs']:.1f}"
    except FileNotFoundError:
        fps, frame = "غير متاح", "غير متاح"
    pages = [
        f"""
    <div class="tag">NEURORUN / VERSION 2.0</div><h1>من EEG إلى لعبة سلسة</h1>
    <p class="lead">تحسين فكّ تخيّل حركة اليدين، واجهة محلية جديدة، واختبار مستقل على مصدر ثانٍ للبيانات.</p>
    <div class="hero-number">{percent(bnci["mean_balanced_accuracy"])}<span>متوسط الدقة المتوازنة - BCI Competition IV 2a</span></div>
    {results_table}
    <img class="screenshot" src="screenshots/playground-running.png">
    <p class="caption">الواجهة الحالية: الإشارة والاحتمالات واللعبة وسجل القرارات في شاشة واحدة.</p>
    <div class="note">80.86% نتيجة المصدر الجديد، وليست نتيجة PhysioNet. على نفس عشرة أفراد PhysioNet تحسّنت الدقة من 53.13% إلى {percent(comparison)}.</div>
    """,
        f"""
    <div class="tag">01 / SCIENTIFIC PROTOCOL</div><h2>البيانات وحدود الفصل</h2>
    {
            table(
                ["المصدر", "البيانات", "التطوير", "التقييم"],
                [
                    [
                        "PhysioNet",
                        "327 EDF / 106 فردًا مؤهلًا / 160Hz",
                        "R04 + R08",
                        "R12 - مقارنة لاحقة",
                    ],
                    [
                        "BNCI2014-001",
                        "18 MAT / 9 أفراد / 250Hz",
                        "جلسة T - ستة recording runs",
                        "جلسة E - 1296 محاولة",
                    ],
                ],
            )
        }
    <p>تستخدم النسخة الحالية 21 قناة من المنطقة الحركية على PhysioNet، و22 قناة EEG على BNCI. قنوات EOG الثلاث لا تدخل التصنيف. فئتا اليد اليسرى واليمنى فقط ضمن المهمة؛ القدم واللسان خارج التقييم الثنائي. وحدات MAT الأصلية ميكروفولت وتُحوّل إلى فولت.</p>
    <h3>معالجة قابلة للتشغيل أثناء إعادة التسجيل</h3>
    <p>مرشحات Butterworth SOS سببية، معامل الرتبة 4، نطاق رئيسي 4-40Hz وتسعة نطاقات بعرض 4Hz. تُصفّر الحالة بين recording runs. نافذة cue+0.5 إلى cue+3.5 تستخدم 3 ثوانٍ ماضية فقط: 480 عينة أو 750 حسب المصدر. في BNCI يبدأ التثبيت عند trial onset وتظهر إشارة التخيّل بعد ثانيتين.</p>
    <h3>تعلم مكاني وتحقق منفصل حسب run</h3>
    <p>تُقارن CSP وFBCSP وwavelet CSP (db4، مستوى 4) وخصائص التغاير tangent، مع shrinkage LDA أو logistic regression. التحويل المكاني وStandardScaler والمصنّف يتعلمون داخل fold التدريب فقط. الاختيار من الدقة المتوازنة ثم macro F1، باستخدام توقعات out-of-run: foldان لـPhysioNet وستة لـBNCI.</p>
    <p>العتبة تُختار من توقعات التطوير خارج fold، مع تغطية تطوير لا تقل عن 50%. حد سعة الإشارة مستمد من التدريب. علامات artifacts الأصلية محفوظة للتوثيق، ولا تُستخدم كخصائص أو لاستبعاد اختبار BNCI.</p>
    <div class="note">تم حفظ جميع نماذج BNCI التسعة وعتباتها قبل تقييم جلسات E. لم تُستخدم النتائج الجديدة لضبط معلمات أو إعادة تدريب. الاختبار القديم لـPhysioNet معروف؛ المقارنة الحالية retrospective.</div>
    <h3>معنى المقياس الرئيسي</h3><p>BA = نصف مجموع recall اليد اليسرى وrecall اليد اليمنى. ثم نحسب متوسط BA للمشاركين بأوزان متساوية. النتيجة تشمل كل المحاولات المؤهلة، بما فيها غير الواثقة. دقة الأوامر المقبولة وتغطيتها مقياسان منفصلان.</p>
    """,
        f"""
    <div class="tag">02 / INDEPENDENT EVALUATION</div><h2>BCI Competition IV 2a - جلسة E</h2>
    <p>جميع المشاركين التسعة، 144 محاولة يمين/يسار لكل فرد. المتوسط {percent(bnci["mean_balanced_accuracy"])} والوسيط {percent(bnci["median_balanced_accuracy"])}. فترة الثقة 95% بعمل bootstrap للمشاركين: {percent(bnci["subject_bootstrap_95_ci"][0])} إلى {percent(bnci["subject_bootstrap_95_ci"][1])}.</p>
    <img class="chart" src="bnci_scores.png">{bnci_table}
    <div class="note">ليس جميع الأفراد عند 80%. المشارك A02 عند 47.92% بينما A08 عند 97.92%. يعرض التطبيق النتيجة لكل فرد؛ لا توجد استبعادات بناء على الأداء.</div>
    <p>احتمال المصنّف وعتبة القرار لا يمثلان إثباتًا لمعايرة الاحتمالات. التغطية في الجدول نسبة المحاولات التي اجتازت فحص الجودة وعتبة الثقة. دقة المقبول تُحسب على تلك المحاولات فقط؛ لا تحل محل BA الرئيسية.</p>
    """,
        f"""
    <div class="tag">03 / RETROSPECTIVE COMPARISON</div><h2>PhysioNet - التحسّن وحدوده</h2>
    <p>على نفس عشرة مشاركين ارتفع المتوسط من الرقم المعلن سابقًا 53.13% إلى {percent(comparison)}. الرقم الأصلي استبعد محاولة بفحص الجودة؛ عند توحيد التقييم على 150 محاولة، تصبح مقارنة النماذج القديمة {percent(matched_old["mean_balanced_accuracy"])} مقابل {percent(comparison)} للجديدة، بزيادة 10.18 نقاط. لا تتحول المقارنة إلى اختبار مستقل لأن نتائج v1 كانت قد فُتحت.</p>
    {comparison_table}
    <img class="chart short" src="physionet_distribution.png">
    <p>المجموعة الموسعة تضم 106 مشاركين و1590 محاولة اختبار، بمتوسط {percent(physio["mean_balanced_accuracy"])}، وفترة bootstrap للمشاركين {percent(physio["subject_bootstrap_95_ci"][0])} إلى {percent(physio["subject_bootstrap_95_ci"][1])}. ملفات المصدر الثلاثة ذات 128Hz مستبعدة لاختلاف sampling rate؛ لم يُستبعد أي مشارك بسبب انخفاض الدقة.</p>
    <div class="note">تحسين القنوات والتمثيل المكاني نفع عددًا من المشاركين، لكن PhysioNet لم يصل إلى هدف 70-80% كمتوسط جماعي. اختلاف المصدر والجلسات وجودة الإشارة مهم عند تفسير النتائج.</div>
    """,
        f"""
    <div class="tag">04 / INTERACTION AND VERIFICATION</div><h2>واجهة جديدة ولعبة عند معدل الشاشة</h2>
    <p>FastAPI يخدم واجهة HTML/CSS/JavaScript محلية. شاشة Playground تجمع اللعبة والإشارة والتحكم. Signal studio لتحليل نفس العينات الماضية، وModel results للنتائج الكاملة، وManual للأزرار ولوحة المفاتيح.</p>
    {
            table(
                ["الفحص", "النتيجة"],
                [
                    ["معدل الإطارات المقاس في Edge", fps + " FPS"],
                    ["فاصل الإطار p95", frame + " ms"],
                    ["الوصول إلى المصدرين", "تشغيل تسجيل BNCI وتسجيل PhysioNet"],
                    ["التحكم", "Start / Pause / Resume / Stop / Reset / Manual"],
                    ["توقف الزمن عند Pause", "ثبات الزمن الخلفي أثناء الاختبار"],
                    ["الموبايل", "لا يوجد overflow أفقي في العرض المختبر"],
                ],
            )
        }
    <p>Python يرسل الحالة المعتمدة حتى 25 مرة في الثانية؛ Canvas يرسم عبر requestAnimationFrame ويستكمل حركة العوائق بصريًا بين الحالات. انتقال المسار ناعم. تغيير سرعة EEG إلى 8x لا يغيّر سرعة الطريق بالزمن الحقيقي.</p>
    <h3>حدود الديمو</h3><p>البيانات مسجّلة مسبقًا. اللعبة لا تعرف الفئة الصحيحة ولا تغيّر الجدول بناء على التوقعات. عند ضعف الثقة يبقى المسار ثابتًا. الأمر واحد لكل trial. نتيجة اللعبة عدد عوائق تم تجنبها، وليست accuracy. نافذة EEG ثلاث ثوانٍ والقرار عند cue+3.5؛ زمن الحوسبة وحده لا يعبّر عن زمن التحكم الكلي.</p>
    <h3>التشغيل والتوثيق</h3><p>شغّل run.cmd وافتح <b dir="ltr">http://127.0.0.1:8501</b>. ملفات النتائج والبروتوكول وتثبيت النماذج داخل reports/v2 وconfigs/v2_protocol.json. المصدر الأصلي المجمد مؤرشف، وتغييرات تنسيق Python فقط تُفحص بتطابق AST. متطلبات البيئة مقفلة عند 73 إصدارًا، والاختبارات تُعاد في بيئة مستقلة.</p>
    <h3>مراجع البيانات</h3><p class="sources" dir="ltr">PhysioNet EEGMMIDB: https://physionet.org/content/eegmmidb/1.0.0/<br>BNCI Horizon: https://bnci-horizon-2020.eu/database/data-sets<br>Brunner et al., BCI Competition IV, dataset 2a description:<br>https://www.bbci.de/competition/iv/desc_2a.pdf</p>
    """,
    ]
    css = """@page{size:A4;margin:0}*{box-sizing:border-box}body{margin:0;background:#fff;
    color:#40374d;font:14px 'Segoe UI',Tahoma,sans-serif;direction:rtl;line-height:1.8}
    .page{padding:18mm 20mm 17mm;page-break-after:always;min-height:297mm}
    .page:last-child{page-break-after:auto}.tag{font:10px 'Segoe UI';letter-spacing:2px;
    color:#9580ba;direction:ltr;text-align:right;border-bottom:1px solid #eae4f2;padding-bottom:9px}
    h1{font-size:32px;line-height:1.4;margin:15px 0 7px;color:#594476}
    h2{font-size:25px;line-height:1.5;margin:18px 0 15px;color:#594476}
    h3{font-size:16px;margin:16px 0 5px}p{margin:10px 0}.lead{color:#a094ad;font-size:15px}
    table{width:100%;border-collapse:collapse;font-size:11px;line-height:1.7;margin:14px 0}
    th{background:#f0ebf7;color:#867198}th,td{text-align:right;padding:7px;border-bottom:1px solid #ebe5f1}
    tr:nth-child(even){background:#faf8fd}.hero-number{color:#8667b7;font:48px 'Segoe UI';
    text-align:center;padding:18px 0}.hero-number span{display:block;font:12px 'Segoe UI';margin-top:3px}
    .screenshot{display:block;width:100%;height:95mm;object-fit:contain;margin:12px 0 0}
    .caption{font-size:10px;color:#a49aaf;text-align:center;margin:4px 0 13px}
    .note{font-size:12px;border-right:3px solid #a38bc8;background:#f7f3fc;padding:12px 15px;margin:14px 0}
    .chart{width:100%;display:block;margin:8px 0}.chart.short{margin:18px 0 6px}
    .sources{font-size:10px;line-height:1.9;text-align:left;color:#9a8cab}b{font-weight:600}
    """
    document = '<!doctype html><html lang="ar"><meta charset="utf-8"><title>NeuroRun 2.0</title>'
    document += (
        "<style>"
        + css
        + "</style><body>"
        + "".join('<section class="page">' + p + "</section>" for p in pages)
        + "</body></html>"
    )
    (OUT / "ACADEMIC_REPORT_AR.html").write_text(document, encoding="utf-8")
    (OUT / "MODEL_CARD.md").write_text(
        f"""# NeuroRun 2.0 model card

115 local personal models; CSP, FBCSP, wavelet CSP or tangent covariance features
with LDA/LR. Native 160 Hz (21 motor EEG channels) or 250 Hz (22 EEG channels).

BNCI independent session E: {percent(bnci["mean_balanced_accuracy"])} mean participant BA,
9 participants / 1296 binary imagery trials, 95% participant-bootstrap interval
{percent(bnci["subject_bootstrap_95_ci"][0])}-{percent(bnci["subject_bootstrap_95_ci"][1])}.
Individual performance varies from 47.92% to 97.92%.

PhysioNet first ten: v1 53.13%, v2 {percent(comparison)}. Expanded 106-person cohort:
{percent(physio["mean_balanced_accuracy"])}. Retrospective follow-up; old tests already opened.

All headline scores include low-confidence and quality-rejected trial predictions.
Confidence/quality affects game commands, with coverage reported separately.
Selected-model OOF confidence thresholds are not evidence of calibrated probabilities.
No external pretrained weights. No EOG features. No expert artifact test exclusions.

Intended use: local educational recorded EEG replay. Not live thought reading or a
medical product. The current player's thoughts are not measured without hardware.
Personal models require the same participant and source. New population models were
not trained; the original population baseline remains a v1 experiment.

All BNCI bundles frozen before E scoring; no test-feedback refitting. Frozen sources
archived under references/releases/v2, formatting equivalence verified by AST.
Reconstruction and all windows use past samples. One command per trial; hold on
abstention. Game obstacles use independent randomness. FPS is browser/machine-specific.
""",
        encoding="utf-8",
    )
    print("Generated Arabic HTML report and current model card.")


if __name__ == "__main__":
    main()
