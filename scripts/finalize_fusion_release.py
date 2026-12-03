"""Write the release record and model card from completed, verified artifacts."""

import json
import xml.etree.ElementTree as ET
from datetime import datetime, timezone

from neurorun.common import ROOT
from neurorun.models.fusion import save_json, sha256
from neurorun.models.fusion_bundle import MODELS

out = ROOT / "reports/fusion"
report = json.loads((MODELS / "bnci_fusion_evaluation.json").read_text())
verification = json.loads((out / "release_verification.json").read_text())
replay = json.loads((out / "replay_verification_E.json").read_text())
browser = json.loads((out / "browser_check.json").read_text())
status = json.loads((MODELS / "job_status.json").read_text())
suites = list(ET.parse(out / "tests.xml").getroot().iter("testsuite"))
test_count = sum(int(s.attrib["tests"]) for s in suites)
assert all(int(s.attrib["failures"]) == int(s.attrib["errors"]) == 0 for s in suites)
assert status["state"] == "complete"
assert verification["frozen_evaluation_and_app_predictions_match"]
assert not browser["errors"] and not browser["horizontalOverflow"]
assert browser["pausedClockStable"] and browser["allThreePriorSourcesTested"]
assert replay["changing_labels_did_not_change_commands"]
result = {
    "completed_at": datetime.now(timezone.utc).isoformat(),
    "architecture": report["architecture"],
    "source": report["source"],
    "participants": report["participants"],
    "e_trials": report["trials"],
    "from_scratch": True,
    "branch_scores": {
        variant: row["mean_balanced_accuracy"] for variant, row in report["by_variant"].items()
    },
    "gpu_trained_models": verification["gpu_trained_models"],
    "cpu_trained_models": verification["cpu_trained_models"],
    "tests_passed": test_count,
    "all_7776_predictions_verified_in_windows": True,
    "replay_windows_verified": sum(row["trials"] for row in replay["subjects"]),
    "p95_feature_inference_command_ms": replay["p95_feature_inference_command_ms"],
    "measured_browser_fps": browser["measured_fps"],
    "model_source_sha256": sha256(ROOT / "src/neurorun/models/fusion.py"),
    "model_registry_sha256": report["registry_sha256"],
    "e_report_sha256": sha256(MODELS / "bnci_fusion_evaluation.json"),
}
save_json(out / "release_status.json", result)
lines = [
    "# بطاقة NeuroWaveFusion",
    "",
    f"متوسط الدقة المتوازنة: **{report['mean_balanced_accuracy']:.2%}** على 2592 تجربة E،",
    "للتسعة مشاركين، مع تضمين كل التجارب والتوقعات منخفضة الثقة. الصدفة 25%.",
    "",
    "نموذج رباعي شخصي يجمع Temporal/Spatial CNN مستوحى من EEGNet مع طاقة db4",
    "في خمسة مستويات وثمانية أقسام زمنية. الدمج يحتوي على 15,812 معاملًا.",
    "كل الأوزان بدأت عشوائيًا؛ لم يستورد التدريب أي checkpoint منشور.",
    "",
    "البيانات: BNCI 2014-001 الأصلية، 22 قناة EEG، 250 Hz، نافذة 4.5 ثانية.",
    "T runs 1–5: 240 تجربة تدريب؛ T run 6: 48 تجربة تحقق لاختيار epochs.",
    "ثم إعادة التدريب من الصفر على كل T (288 تجربة) بعد تثبيت عدد epochs.",
    "المرجع المتوسط المشترك وفلتر 4–40 Hz ثابتان داخل النافذة؛ التطبيع يتعلم من T فقط.",
    "جُمّدت جميع النماذج الـ27 قبل تقييم E. المقارنة تشمل fusion/temporal/wavelet.",
    "",
    *[
        f"- {v}: {r['mean_balanced_accuracy']:.2%} على نفس 2592 تجربة E."
        for v, r in report["by_variant"].items()
    ],
    "",
    "هذه دراسة benchmark لاحقة: كانت نتائج E لموديلات أخرى معروفة سابقًا.",
    "لا ندّعي اختبارًا أعمى جديدًا أو تعميمًا على أشخاص لم يدخلوا التدريب.",
    "التصميم يجمع تقنيات معروفة؛ لا ندّعي ابتكارًا بحثيًا غير مسبوق.",
    "عتبة الأمر 40% نقطة تشغيل ثابتة وغير معايرة؛ لا تدخل في حساب الدقة الأساسية.",
    "",
    "التطبيق يعيد تشغيل تسجيلات EEG؛ لا يقيس أفكار المستخدم الحالي بدون جهاز EEG.",
    "نقاط تجنّب العقبات ليست مقياسًا لدقة التصنيف. تصنيفات الإجابة لا تدخل قرارات اللعب.",
    "",
    f"اجتاز المشروع {test_count} اختبارًا. طابقنا 7776 توقعًا بين التقييم والتطبيق،",
    f"و{result['replay_windows_verified']} نافذة replay. الأداء الرسومي: "
    f"{browser['measured_fps']:.1f} FPS.",
    f"التدريب: {result['gpu_trained_models']} نموذجًا على GPU و"
    f"{result['cpu_trained_models']} على CPU؛ راجع metadata لكل نموذج.",
    "",
    "راجع RESULTS_AR.md للجدول والمنحنيات، وdocs/FUSION_TRAINING_AR.md لإعادة التشغيل.",
    "ملفات metadata تثبّت حالة الأوزان قبل تقييم E؛ نتيجة E محفوظة في ملف مستقل.",
]
(out / "MODEL_CARD_AR.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
readme = ROOT / "README.md"
text = readme.read_text(encoding="utf-8")
marker = "# NeuroRun — locally trained four-action EEG model\n"
measured = (
    f"\n**Measured from-scratch result: {report['mean_balanced_accuracy']:.2%} four-class "
    "mean balanced accuracy**, all 2,592 E trials across nine participants. "
    "See [actual results and branch comparison](reports/fusion/RESULTS_AR.md), "
    "[model card](reports/fusion/MODEL_CARD_AR.md), and "
    "[Arabic presentation brief](output/pdf/NeuroRun_From_Scratch_AR.pdf).\n"
)
if "**Measured from-scratch result:" not in text:
    readme.write_text(text.replace(marker, marker + measured, 1), encoding="utf-8")
print(json.dumps(result, indent=2))
