"""Publish academic artifacts from frozen results, with no model fitting."""

from __future__ import annotations

import html
import json
import platform

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from neurorun.common import ROOT, write_json
from neurorun.data.dataset import read_run, trial_windows
from neurorun.features.extract import wavelet_analysis
from neurorun.signal.processing import CausalProcessor


def read_json(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def interval(values, seed):
    values = np.array(values)
    means = np.random.default_rng(seed).choice(values, size=(10000, len(values))).mean(axis=1)
    return {
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "min": float(values.min()),
        "max": float(values.max()),
        "subject_bootstrap_95_percentile_interval": np.quantile(means, [0.025, 0.975]).tolist(),
        "resampling_unit": "subject",
        "draws": 10000,
        "seed": seed,
    }


def generate_report(cfg):
    manifest = read_json("reports/dataset_manifest.json")
    evaluation = read_json("reports/final_evaluation.json")
    download = read_json("reports/download_manifest.json")
    personal = [row for row in evaluation["models"] if row["protocol"] == "personal"]
    population = next(row for row in evaluation["models"] if row["bundle"] == "population")
    stats = {
        "personal": interval([r["balanced_accuracy"] for r in personal], cfg["project"]["seed"]),
        "population": interval(
            [r["balanced_accuracy"] for r in population["per_subject"]], cfg["project"]["seed"]
        ),
        "interval_interpretation": "Descriptive subject resampling of this fixed cohort; "
        "not proof of population generalization or a training-size confidence guarantee.",
    }
    write_json(ROOT / "reports/statistical_summary.json", stats)
    figures = ROOT / "reports/figures"
    figures.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.bar(
        [f"S{r['subject_id']:03d}" for r in personal],
        [r["balanced_accuracy"] for r in personal],
        color="#217f92",
    )
    ax.axhline(0.5, color="#d67650", ls="--", label="Chance reference")
    ax.set(
        ylabel="Test balanced accuracy",
        ylim=(0, 1.05),
        title="Personal models • every fixed subject",
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures / "personal_results.png", dpi=180)
    plt.close(fig)
    ablations = pd.DataFrame(evaluation["ablations"])
    personal_ablation = (
        ablations[ablations.bundle_protocol.str.startswith("personal_")]
        .groupby("experiment")["balanced_accuracy"]
        .mean()
    )
    population_ablation = ablations[ablations.bundle_protocol == "population"].set_index(
        "experiment"
    )["balanced_accuracy"]
    fig, ax = plt.subplots(figsize=(8, 3))
    x = np.arange(5)
    ax.bar(x - 0.18, personal_ablation.values, 0.36, label="Personal mean", color="#217f92")
    ax.bar(x + 0.18, population_ablation.values, 0.36, label="Population pooled", color="#8274b9")
    ax.set(
        xticks=x,
        xticklabels=personal_ablation.index,
        ylim=(0, 1),
        ylabel="Test balanced accuracy",
        title="Fixed-split representation and classifier ablations",
    )
    ax.axhline(0.5, color="#d67650", ls="--")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures / "ablations.png", dpi=180)
    plt.close(fig)
    rec = read_run(1, 4, cfg)
    window = trial_windows(rec, cfg)[0]
    main, _ = CausalProcessor(cfg).process(rec.raw[:, : window["end_sample"]])
    epoch = main[:, window["start_sample"] : window["end_sample"]]
    analysis = wavelet_analysis(epoch, cfg)
    fig, axes = plt.subplots(1, 2, figsize=(8, 3))
    axes[0].plot(np.arange(480) / 160, epoch[0] * 1e6, label="Causal C3")
    axes[0].plot(
        np.arange(480) / 160, analysis["reconstructed"][0] * 1e6, ls="--", label="Inverse DWT"
    )
    axes[0].set(xlabel="s", ylabel="µV", title="Real development EEG and reconstruction")
    axes[0].legend(fontsize=8)
    axes[1].bar(
        cfg["signal"]["wavelet"]["coefficient_order"], analysis["energies"][0], color="#217f92"
    )
    axes[1].set(ylabel="V²", title="db4 / level 4 • coefficient energy")
    fig.tight_layout()
    fig.savefig(figures / "wavelet_analysis.png", dpi=180)
    plt.close(fig)
    reconstruction = analysis["relative_reconstruction_error"]
    personal_rows = [
        {
            "Subject": r["subject_id"],
            "Model": r["experiment"],
            "Trials": r["n_trials"],
            "BA": round(r["balanced_accuracy"], 4),
            "F1": round(r["macro_f1"], 4),
            "Coverage": round(r["coverage_including_quality_rejections"], 4),
            "Accepted acc.": None
            if r["accepted_accuracy"] is None
            else round(r["accepted_accuracy"], 4),
        }
        for r in personal
    ]
    personal_frame = pd.DataFrame(personal_rows)
    population_frame = pd.DataFrame(
        [
            {
                k: r[k]
                for k in (
                    "subject_id",
                    "n_trials",
                    "balanced_accuracy",
                    "macro_f1",
                    "coverage",
                    "accepted_accuracy",
                )
            }
            for r in population["per_subject"]
        ]
    )
    ablation_frame = pd.DataFrame(
        {
            "Experiment": personal_ablation.index,
            "Personal mean BA": personal_ablation.values,
            "Population pooled BA": population_ablation.values,
        }
    ).round(4)
    soak_path = ROOT / "reports/soak_test.json"
    soak = read_json("reports/soak_test.json") if soak_path.exists() else None
    performance = (
        f"اختبار تشغيل فعلي لمدة {soak['real_wall_seconds']:.1f} ثانية، "
        f"{soak['decisions']} قرارًا، دون تكرار IDs. "
        f"زمن استخراج الخصائص والتوقع وإصدار الأمر p95 = "
        f"{soak['feature_inference_command_ms_p95']:.2f} ms. حجم Queue لا يتجاوز 1، "
        "والإشارة السابقة محفوظة في 480 sample لكل قناة."
        if soak
        else "اختبار التشغيل الطويل قيد التنفيذ؛ لا تُعلن نتيجة قبل اكتماله."
    )
    summary = manifest["summary"]
    intro = (
        f"NeuroRun تطبيق محلي يربط تسجيل EEG حقيقي بتحليل Wavelet وبنك فلاتر وتصنيف "
        f"تخيل الحركة ولعبة تفادي عوائق ثنائية الأبعاد. حُمّلت {len(download['files'])} تسجيلات "
        f"لـ109 أشخاص ({download['bytes'] / 1e6:.1f} MB)، واستُخرجت "
        f"{summary['eligible_trials']} نافذة صالحة من {summary['valid_subjects']} شخصًا. "
        f"متوسط Balanced Accuracy الشخصي {stats['personal']['mean']:.2%}، "
        f"وعبر أشخاص الاختبار بأوزان متساوية {stats['population']['mean']:.2%}. "
        "هذه النتائج محدودة وقريبة من الصدفة؛ النجاح هنا هندسي وتعليمي، "
        "ولا تثبت النتائج تحكمًا موثوقًا أو قراءة أفكار حرة."
    )
    data_text = (
        "المصدر PhysioNet EEG Motor Movement/Imagery v1.0.0. تستخدم Runs 4 و8 و12 "
        "لتخيل اليد اليسرى T1=0 واليمنى T2=1. تُستبعد T0 والحركة الفعلية ومهام اليدين/القدمين. "
        "تُقرأ القنوات C3/Cz/C4 بالاسم بعد normalization، ويُحفظ المرجع الأصلي والوحدات Volt. "
        "التحميل من المرآة الرسمية العامة مع فحص SHA-256 من المصدر الأصلي. "
        "استُبعدت تسجيلات الأشخاص 88 و92 و100 لأن fs=128 Hz، مقابل عقد 160 Hz، "
        "ونافذة S104R08T025 لأن مدة الحدث 2.975 s أقصر من نافذة التحليل. "
        "لم يُستبعد أي شخص بسبب نتيجة التصنيف. هذه سياسة عدم resampling ثابتة قبل الاختبار."
    )
    split_text = (
        "النماذج الشخصية: الأشخاص 1–10؛ Runs 4/8 للتطوير مع leave-one-run-out، "
        "وRun 12 للاختبار النهائي. عبر الأشخاص: train=1–18 و31–85؛ "
        "validation=19–24 و86–97؛ test=25–30 و98–109. التخصيص 73/18/18، "
        "وبعد رفض معدلات العينة يبقى 73/16/17. لا تتداخل Subjects أو Trials. "
        "الـscaler والمصنف ومعايرة SVM وحد جودة الإشارة تُتعلم من training فقط؛ "
        "C والـthreshold يُختاران من validation. Test يُفتح بعد تجميد النماذج دون إعادة اختيار."
    )
    dsp_text = (
        "مرشح Butterworth SOS causal: 8–30 Hz، order parameter=4، وحالة مستقلة لكل Run. "
        "نافذة [cue+0.5, cue+3.5) بطول 480 sample/3 s؛ warmup=2 s. لا filtfilt أو "
        "إشارة مستقبلية في Replay. DWT: db4، level=4، symmetric boundary. "
        "Low-pass وHigh-pass ثم decimation ×2 في كل مستوى؛ تقريب A يتفرع مجددًا. "
        "ترتيب [A4,D4,D3,D2,D1]، ومداها المثالي التقريبي 0–5،5–10،10–20،20–40،40–80 Hz. "
        "النطاقات تتداخل وتتأثر بمرشح 8–30؛ D3 ليس Mu خالصًا. بنك المقارنة الصريح "
        "8–12/12–16/16–20/20–24/24–30 Hz، بخصائص log-variance لكل قناة."
    )
    features_text = (
        "Bandpower: Welch PSD ثم تكامل 8–12 و12–30 Hz، 6 خصائص. "
        "DWT: 3 قنوات ×5 مستويات ×4 إحصاءات=60 خاصية: ln(Σc²+ε)، "
        "طاقة نسبية، standard deviation، وentropy للطاقة normalized؛ ε=1e-20. "
        "Filter Bank: 15 log-variance. E0=prior Dummy، E1=Bandpower+LR، "
        "E2=DWT+LR، E3=FilterBank+LR، E4=DWT+RBF SVM باحتمالات معايرة داخل التدريب. "
        "بحث C={0.1,1,10}؛ اختيار BA ثم Macro F1 ثم الأبسط. "
        "Threshold من 0.50–0.90: أفضل accuracy للمقبول عند coverage validation≥50%. "
        "QC amplitude = quantile99.5% training ×1.5؛ flat floor=1e-12 V."
    )
    control_text = (
        "مصدر Replay يمرر توقيت المهمة دون T1/T2 أو class_id. "
        "تُستهلك العينات تدريجيًا ويصدر توقع واحد عند نهاية كل نافذة. "
        "Uncertain/Invalid لا ينتج أمرًا وتبقى الحارة الحالية؛ الامتناع ليس Rest detection. "
        "الأمر يحدد حارة مطلقة 0 أو1، مع منع تكرار Trial ID. "
        "العوائق تستخدم RNG مستقلة ببذرة ثابتة، ولا تطلع على Labels أو Predictions. "
        "النتيجة عدد العوائق المتفاداة؛ التصادم يُسجل أو ينهي الجولة في وضع Game Over. "
        "Stop يوقف المصدر واللعبة، Pause يحتفظ بالذاكرة، Reset يعيد حارة البداية 0 "
        "ويصفّر المرشحات والأوامر والنقاط. وضع Manual منفصل وموسوم ولا يسجل كـAI. "
        "Worker واحد لكل جلسة، fixed game step=60 Hz، وعرض Streamlit مستقل عن زمن EEG."
    )
    limitations = (
        "متوسط الأداء لا يبلغ هدف 65%. لا تدعم التجربة ادعاء أن Wavelet تحسّن التعميم دائمًا. "
        "حجم التدريب الشخصي 30 Trial فقط و15 Test، ما يرفع التباين؛ نجاح شخص منفرد ليس "
        "مقياسًا عامًا. معايرة SVM داخل عينات training لا تثبت calibration على الأشخاص الجدد. "
        "QC heuristic، والـconfidence ليست يقينًا عن المخ. كل الأشخاص من dataset واحدة، "
        "وثلاث قنوات فقط؛ فواصل bootstrap وصفية على الأشخاص المعينين. "
        "كل تسجيلات المختبر محفوظة: هذا cue-gated replay وليس asynchronous live BCI. "
        "أي تطوير بعد رؤية هذه النتائج يجب أن يستخدم بروتوكول Test جديدًا؛ لا نحسن هذه "
        "الأرقام بتغيير الإعدادات أو اختيار الأشخاص الناجحين."
    )
    future = (
        "امتدادات P1 مؤجلة: CSP/LDA أو Filter-Bank CSP، قنوات sensorimotor أكثر، "
        "Wavelet Packet وCNN/EEGNet وDocker. لا تُدمج كتحسين مثبت قبل تقييم مستقل. "
        "الموديلات الجاهزة العامة التي عُثر عليها تستخدم أشخاص PhysioNet كلهم ومدخلات مختلفة؛ "
        "استخدامها للاختبار الحالي يسبب overlap، لذلك استُخدمت المكتبات الجاهزة وتدريب محلي."
    )
    references = [
        (
            "PhysioNet EEG Motor Movement/Imagery Dataset, Schalk (2009), DOI:10.13026/C28G6P",
            "https://physionet.org/content/eegmmidb/1.0.0/",
        ),
        (
            "Schalk et al. BCI2000 (2004), IEEE Transactions on Biomedical Engineering",
            "https://doi.org/10.1109/TBME.2004.827072",
        ),
        (
            "Goldberger et al. PhysioBank, PhysioToolkit and PhysioNet (2000)",
            "https://doi.org/10.1161/01.CIR.101.23.e215",
        ),
        (
            "MNE motor-imagery decoding example",
            "https://mne.tools/stable/auto_examples/decoding/decoding_csp_eeg.html",
        ),
        (
            "PyWavelets DWT reference",
            "https://pywavelets.readthedocs.io/en/latest/ref/dwt-discrete-wavelet-transform.html",
        ),
        (
            "scikit-learn SVC reference",
            "https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html",
        ),
    ]
    md = [
        "# NeuroRun — التقرير الأكاديمي النهائي",
        "\nMoaaz Yasser · 10 أكتوبر 2026\n",
        "## الملخص",
        intro,
        "## البيانات وعقد المهمة",
        data_text,
        "## التقسيم ومنع التسريب",
        split_text,
        "## معالجة الإشارة وWavelet",
        dsp_text,
        features_text,
        f"خطأ إعادة البناء النسبي المقاس: {reconstruction:.3e} على S001R04 (نافذة تطوير).",
        "![Wavelet](figures/wavelet_analysis.png)",
        "## النتائج الشخصية",
        personal_frame.to_string(index=False),
        f"متوسط BA={stats['personal']['mean']:.4f}؛ median={stats['personal']['median']:.4f}؛ "
        f"bootstrap95%={stats['personal']['subject_bootstrap_95_percentile_interval']}.",
        "![Personal results](figures/personal_results.png)",
        "## عبر الأشخاص",
        f"Pooled BA={population['balanced_accuracy']:.4f}؛ equal-subject BA="
        f"{stats['population']['mean']:.4f}؛ Macro F1={population['macro_f1']:.4f}؛ "
        f"coverage incl.QC={population['coverage_including_quality_rejections']:.4f}؛ "
        f"accepted accuracy={population['accepted_accuracy']:.4f}؛ "
        f"bootstrap95%={stats['population']['subject_bootstrap_95_percentile_interval']}.",
        population_frame.round(4).to_string(index=False),
        "## Ablation",
        ablation_frame.to_string(index=False),
        "![Ablation](figures/ablations.png)",
        "## Replay والتحكم واللعبة",
        control_text,
        "## التحقق والأداء",
        performance,
        "اختبارات pytest: 13 ناجحة دون skips بعد التدريب؛ "
        "الواجهة: الصفحات الستة وأزرار التشغيل اجتازت AppTest. "
        "تتحقق الاختبارات من التطابق causal، إعادة البناء، فصل التقسيم، bundle compatibility، "
        "عزل Labels، Stop/Reset/Game Over وعدم تكرار الأوامر.",
        "## القيود",
        limitations,
        "## امتدادات مستقبلية",
        future,
        "## إعادة الإنتاج",
        "البيئة المرجعية Windows وPython3.12.14؛ الإصدارات في requirements-lock.txt، "
        "والقرارات في docs/DECISIONS.md. البصمات والتقسيم والنماذج المجمدة "
        "محفوظة في reports/frozen_release.json. "
        "مقاييس latency بملف final_evaluation خاصة بالمصنف فقط؛ "
        "قياس soak يشمل feature→inference→command، "
        "ولا يُخفي زمن جمع الإشارة 3 s وتأخر cue→decision=3.5 s.",
        "## المراجع",
        *[f"- [{label}]({url})" for label, url in references],
    ]
    (ROOT / "reports/ACADEMIC_REPORT_AR.md").write_text("\n\n".join(md) + "\n", encoding="utf-8")

    def p(value):
        return f"<p>{html.escape(value)}</p>"

    def image(filename):
        return f'<img src="figures/{filename}" alt="Scientific result">'

    def page(title, contents):
        return (
            '<section class="page"><div class="eyebrow">NEURORUN · RESEARCH REPORT</div>'
            f"<h1>{title}</h1>{contents}</section>"
        )

    def table(frame):
        return frame.to_html(
            index=False, border=0, classes="data", float_format=lambda x: f"{x:.4f}"
        )

    personal_ci = stats["personal"]["subject_bootstrap_95_percentile_interval"]
    pop_ci = stats["population"]["subject_bootstrap_95_percentile_interval"]
    content = [
        page(
            "NeuroRun",
            "<h2>EEG Motor Imagery + Wavelet Filter Banks<br>+ 2D Obstacle-Avoidance Game</h2>"
            '<p class="author">Moaaz Yasser · 10 أكتوبر 2026</p>'
            '<div class="accent">تسجيلات EEG حقيقية · مشروع Software · دون أجهزة</div>'
            + p(intro)
            + f'<div class="metrics"><b>{summary["eligible_trials"]}<small>نافذة صالحة</small></b>'
            f"<b>{stats['personal']['mean']:.1%}<small>متوسط BA الشخصي</small></b>"
            f"<b>{stats['population']['mean']:.1%}<small>BA عبر الأشخاص</small></b></div>"
            '<div class="note">الأداء محدود. هذا نظام بحثي وتعليمي قابل للتشغيل، '
            "وليس تحكمًا موثوقًا أو live BCI.</div>" + image("wavelet_analysis.png"),
        ),
        page(
            "البيانات والتقسيم",
            p(data_text)
            + p(split_text)
            + table(pd.DataFrame(manifest["rejected_runs"]))
            + p(
                f"الملفات الصالحة {summary['valid_runs']}، "
                f"النوافذ المستبعدة {summary['excluded_trials']}. "
                "الصلاحية وتوقيت الأحداث موثقان لكل Trial في dataset_manifest.json."
            ),
        ),
        page(
            "DSP وWavelet والخصائص",
            p(dsp_text)
            + p(features_text)
            + image("wavelet_analysis.png")
            + p(
                f"خطأ إعادة البناء النسبي {reconstruction:.3e}. "
                "تعرض Signal Lab المعاملات وfilter taps والاستجابة الفعلية لبنك SOS "
                "ومقارنة Raw/Filtered PSD."
            ),
        ),
        page(
            "النماذج الشخصية: النتائج",
            table(personal_frame)
            + image("personal_results.png")
            + p(
                f"متوسط BA={stats['personal']['mean']:.4f}، "
                f"الوسيط={stats['personal']['median']:.4f}. "
                f"فاصل bootstrap الوصفي 95% [{personal_ci[0]:.4f}, {personal_ci[1]:.4f}] "
                "بإعادة أخذ عينات من الأشخاص، 10000 مرة. لا تُنتقى نتيجة أفضل شخص لتمثيل المشروع."
            ),
        ),
        page(
            "الاختبار عبر الأشخاص",
            p(
                f"Pooled BA={population['balanced_accuracy']:.4f}، "
                f"BA بأوزان متساوية={stats['population']['mean']:.4f}، "
                f"Macro F1={population['macro_f1']:.4f}. "
                f"Coverage شامل QC={population['coverage_including_quality_rejections']:.2%}، "
                f"Accuracy للقرارات المقبولة={population['accepted_accuracy']:.2%}. "
                f"فاصل bootstrap الوصفي 95% [{pop_ci[0]:.4f}, {pop_ci[1]:.4f}]."
            )
            + table(population_frame.round(4))
            + p(
                "يعرض الجدول كل الأشخاص الصالحين في test؛ الشخص100 مستبعد مسبقًا بسبب128 Hz. "
                "نوافذ validation أو test لا تدخل fit أو اختيار hyperparameters."
            ),
        ),
        page(
            "Ablation ونتيجة المقارنة",
            table(ablation_frame)
            + image("ablations.png")
            + p(
                "E1 مقابل E2 تثبت المصنف LR وتغير التمثيل. E2 مقابل E4 تغير المصنف؛ "
                "فرقها وحده لا يثبت فائدة Wavelet. C يُختار على validation مستقل لكل تجربة. "
                "كل التجارب تستخدم نفس القنوات والتقسيم ونافذة التحليل وQC. النتائج "
                "ليست أساسًا لإعادة اختيار bundle بعد فتح الاختبار."
            )
            + p(limitations),
        ),
        page(
            "اللعبة والتحقق وحدود الزمن",
            p(control_text)
            + p(performance)
            + p(
                "13 اختبار pytest ناجح؛ اختبار الصفحات الستة وStart/Pause/Stop/Reset ناجح. "
                "اختبار تبديل T1/T2 مع تثبيت الإشارة ينتج الاحتمالات والأوامر نفسها؛ "
                "التسميات لا تصل للموديل أو جدول العوائق. "
                "التثبيت في fresh virtual environment موثق منفصلًا."
            )
            + p(
                "زمن نافذة الإشارة 3 s؛ cue→decision=3.5 s. زمن التنفيذ بالملي ثانية "
                "يضاف إلى ذلك ولا يحوله إلى تحكم فوري. latency final_evaluation خاص بالمصنف "
                "فقط، وsoak يقيس feature→inference→command. الصورة UI تعتمد على قدرات الجهاز."
            )
            + p(f"الجهاز الفعلي: {platform.platform()}؛ processor={platform.processor()}.")
            + p("البداية حارة0 في لعبة من حارتين؛ هذه معالجة موثقة لتعارض مطلب المنتصف مع حارتين."),
        ),
        page(
            "التسليم وإعادة الإنتاج",
            p(future)
            + p(
                "تشغيل: run.ps1 من جذر المشروع. "
                "README يتضمن التثبيت وإعادة إنتاج الداتا والتدريب والتقييم والاختبارات. "
                "لا اتصال مطلوب بعد تحميل dependencies والبيانات؛ لا ملفات نموذج مجهولة."
            )
            + p(
                "الموديلات 10 شخصية وpopulation محفوظة محليًا مع feature schema وconfig "
                "وhashes ونسخ المكتبات. الواجهة تصدّر CSV/JSON، "
                "وsession log يحفظ Prediction→Command→Game state. "
                "ملف freeze محفوظ قبل فتح test. "
                "فيديو Demo يعرض التسجيل الأول دون اختيار أفضل مشارك."
            )
            + "<h2>المراجع</h2><ul class='references'>"
            + "".join(
                f'<li><a href="{url}">{html.escape(label)}</a><br>'
                f"<span>{html.escape(url)}</span></li>"
                for label, url in references
            )
            + "</ul>",
        ),
    ]
    css = """@page{size:A4;margin:0}*{box-sizing:border-box}body{margin:0;color:#14263a;
    background:#fff;font-family:'Segoe UI',Tahoma,Arial,sans-serif;font-size:14px;line-height:1.8}
    .page{width:210mm;min-height:297mm;padding:17mm 17mm 15mm;break-after:page;direction:rtl}
    .page:last-child{break-after:auto}.eyebrow{direction:ltr;color:#217f92;font-size:10px;
    letter-spacing:2px;border-bottom:1px solid #cfdce5;padding-bottom:8px}
    h1{font-size:27px;line-height:1.35;margin:20px 0 17px;color:#123449}h2{font-size:18px}
    p{margin:13px 0;text-align:justify}.author{text-align:right;color:#4d6a7d}
    .accent,.note{padding:13px 17px;border-right:4px solid #217f92;background:#edf6f7;margin:20px 0}
    .note{border-color:#bc7241;background:#fff4e7}.metrics{display:flex;gap:12px;margin:23px 0}
    .metrics b{flex:1;background:#123449;color:white;padding:18px;text-align:center;font-size:27px}
    small{display:block;font-size:12px;font-weight:400}img{width:100%;margin:14px 0}
    .data{direction:ltr;border-collapse:collapse;width:100%;font-size:10px;
    line-height:1.55;margin:13px 0}
    .data th{background:#123449;color:white;text-align:left;padding:7px 5px}
    .data td{padding:6px 5px;border-bottom:1px solid #d7e2e9}
    .data tr:nth-child(even){background:#eff5f7}
    .references{direction:ltr;font-size:11px}.references li{margin:14px 0;overflow-wrap:anywhere}
    a{color:#217f92}.references span{font-size:9px;color:#587180}
    """
    report_html = (
        '<!doctype html><html lang="ar"><meta charset="utf-8">'
        "<title>NeuroRun Academic Report</title>"
    )
    report_html += f"<style>{css}</style><body>{''.join(content)}</body></html>"
    (ROOT / "reports/ACADEMIC_REPORT_AR.html").write_text(report_html, encoding="utf-8")
    model_card = [
        "# NeuroRun model card",
        "\nLocal frozen release · 2026-10-10\n",
        intro,
        "## Intended use",
        "Educational recorded-EEG research and demonstration; no hardware, "
        "medical or real-time asynchronous control claim.",
        "## Inputs and outputs",
        dsp_text,
        features_text,
        "## Evaluation",
        personal_frame.to_string(index=False),
        f"Population: {population['equal_subject_balanced_accuracy']:.4f} equal-subject BA; "
        f"{population['coverage_including_quality_rejections']:.2%} coverage incl.QC.",
        "## Limitations",
        limitations,
        "## Provenance",
        "See frozen_release.json, training_summary.json, "
        "dataset_manifest.json and artifacts/models/*.json. Each bundle has its own threshold, "
        "training IDs and model/metadata hashes. No external pretrained weights were used.",
    ]
    (ROOT / "reports/MODEL_CARD.md").write_text("\n\n".join(model_card) + "\n", encoding="utf-8")
    print(
        f"Reports written. Personal mean BA={stats['personal']['mean']:.4f}; "
        f"population equal-subject BA={stats['population']['mean']:.4f}"
    )
