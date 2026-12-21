# البدء السريع — NeuSolver 0.2.0

## ما الذي أصبح موحداً؟

- **NeuSolver Core:** واجهة نمذجة MILP عامة للمتغيرات المستمرة والصحيحة والثنائية، مع حل عبر SciPy/HiGHS.
- **NOVA Route:** أول قطاع متخصص، لحل EVRPTW مع عدة مركبات ونوافذ زمنية وقيود بطارية ومحطات شحن.
- **NeuSolver API:** واجهة REST موحدة بنقطتي `/v1/solve_milp` و`/v1/solve_evrp`.
- **Neural Guidance:** نقطة توسعة موثقة؛ لا يوجد نموذج GNN مدرّب مضمّن في هذا الإصدار.

## التثبيت

```bash
python -m venv .venv
source .venv/bin/activate       # Linux/macOS
# .venv\\Scripts\\Activate.ps1 # Windows PowerShell
pip install -e '.[api,dev]'
```

## الاختبار

```bash
pytest -q
```

## تشغيل الخادم

```bash
uvicorn neusolver.api.server:app --reload
```

ثم افتح `http://127.0.0.1:8000/docs`.

## تشغيل مسألة EVRP من ملف

```bash
neusolver-evrp examples/evrptw_demo.json --iterations 600 --seed 17
```

## ملاحظات علمية مهمة

1. محرك EVRP الحالي خوارزمي تقريبي (heuristic)، ولا يثبت الأمثلية.
2. محرك MILP العام يستخدم HiGHS عبر SciPy؛ لم نكتب Branch-and-Bound خاصاً بنا بعد.
3. لا يوجد warm-start فعلي بين EVRP وMILP في هذا الإصدار.
4. لم نفعّل صياغة EVRP المقترحة كـ MILP لأن قيود البطارية والشحن والمسارات تحتاج تدقيقاً رياضياً واختبارات مستقلة قبل استخدامها لإثبات قابلية الحل.
5. طبقة GNN حالياً واجهة توسعة فقط، وليست نموذجاً مدرباً أو ميزة تسريع مثبتة.

هذه الحدود مقصودة: الأفضل إصدار تكامل صغير صحيح وقابل للاختبار من ادعاء تكامل هجين غير مكتمل.
