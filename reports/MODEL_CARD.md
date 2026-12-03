# NeuroRun model card


Local frozen release · 2026-10-10


NeuroRun تطبيق محلي يربط تسجيل EEG حقيقي بتحليل Wavelet وبنك فلاتر وتصنيف تخيل الحركة ولعبة تفادي عوائق ثنائية الأبعاد. حُمّلت 327 تسجيلات لـ109 أشخاص (833.9 MB)، واستُخرجت 4767 نافذة صالحة من 106 شخصًا. متوسط Balanced Accuracy الشخصي 53.12%، وعبر أشخاص الاختبار بأوزان متساوية 56.17%. هذه النتائج محدودة وقريبة من الصدفة؛ النجاح هنا هندسي وتعليمي، ولا تثبت النتائج تحكمًا موثوقًا أو قراءة أفكار حرة.

## Intended use

Educational recorded-EEG research and demonstration; no hardware, medical or real-time asynchronous control claim.

## Inputs and outputs

مرشح Butterworth SOS causal: 8–30 Hz، order parameter=4، وحالة مستقلة لكل Run. نافذة [cue+0.5, cue+3.5) بطول 480 sample/3 s؛ warmup=2 s. لا filtfilt أو إشارة مستقبلية في Replay. DWT: db4، level=4، symmetric boundary. Low-pass وHigh-pass ثم decimation ×2 في كل مستوى؛ تقريب A يتفرع مجددًا. ترتيب [A4,D4,D3,D2,D1]، ومداها المثالي التقريبي 0–5،5–10،10–20،20–40،40–80 Hz. النطاقات تتداخل وتتأثر بمرشح 8–30؛ D3 ليس Mu خالصًا. بنك المقارنة الصريح 8–12/12–16/16–20/20–24/24–30 Hz، بخصائص log-variance لكل قناة.

Bandpower: Welch PSD ثم تكامل 8–12 و12–30 Hz، 6 خصائص. DWT: 3 قنوات ×5 مستويات ×4 إحصاءات=60 خاصية: ln(Σc²+ε)، طاقة نسبية، standard deviation، وentropy للطاقة normalized؛ ε=1e-20. Filter Bank: 15 log-variance. E0=prior Dummy، E1=Bandpower+LR، E2=DWT+LR، E3=FilterBank+LR، E4=DWT+RBF SVM باحتمالات معايرة داخل التدريب. بحث C={0.1,1,10}؛ اختيار BA ثم Macro F1 ثم الأبسط. Threshold من 0.50–0.90: أفضل accuracy للمقبول عند coverage validation≥50%. QC amplitude = quantile99.5% training ×1.5؛ flat floor=1e-12 V.

## Evaluation

 Subject Model  Trials     BA     F1  Coverage  Accepted acc.
       1    E4      15 0.4821 0.4444    1.0000         0.4667
       2    E2      14 0.5625 0.5625    0.7333         0.7273
       3    E2      15 0.6071 0.5982    0.2667         0.7500
       4    E2      15 0.3839 0.3541    1.0000         0.4000
       5    E3      15 0.4018 0.4000    0.5333         0.2500
       6    E4      15 0.5000 0.3478    1.0000         0.5333
       7    E3      15 1.0000 1.0000    0.6000         1.0000
       8    E4      15 0.3571 0.2500    0.8667         0.3077
       9    E3      15 0.5357 0.5333    0.8000         0.6667
      10    E3      15 0.4821 0.4444    0.8667         0.3846

Population: 0.5617 equal-subject BA; 70.73% coverage incl.QC.

## Limitations

متوسط الأداء لا يبلغ هدف 65%. لا تدعم التجربة ادعاء أن Wavelet تحسّن التعميم دائمًا. حجم التدريب الشخصي 30 Trial فقط و15 Test، ما يرفع التباين؛ نجاح شخص منفرد ليس مقياسًا عامًا. معايرة SVM داخل عينات training لا تثبت calibration على الأشخاص الجدد. QC heuristic، والـconfidence ليست يقينًا عن المخ. كل الأشخاص من dataset واحدة، وثلاث قنوات فقط؛ فواصل bootstrap وصفية على الأشخاص المعينين. كل تسجيلات المختبر محفوظة: هذا cue-gated replay وليس asynchronous live BCI. أي تطوير بعد رؤية هذه النتائج يجب أن يستخدم بروتوكول Test جديدًا؛ لا نحسن هذه الأرقام بتغيير الإعدادات أو اختيار الأشخاص الناجحين.

## Provenance

See frozen_release.json, training_summary.json, dataset_manifest.json and artifacts/models/*.json. Each bundle has its own threshold, training IDs and model/metadata hashes. No external pretrained weights were used.
