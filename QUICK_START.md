# 🚀 دليل البدء السريع - Quick Start Guide

## المتطلبات الأولية

قبل البدء، تأكد من:
1. ✅ لديك وصول SSH للخادم apl13
2. ✅ البيانات موجودة (QADI, NADI, Sudanese_txt)
3. ✅ GPU 0 و GPU 1 متاحين (Quadro RTX 8000)

---

## الخطوة 1: نقل المشروع للخادم

```bash
# على جهازك المحلي - نقل المجلد كاملاً
scp -r sudanese_dialect_project/ mohabdal@apl13:~/

# أو باستخدام rsync (أفضل للملفات الكبيرة)
rsync -avz --progress sudanese_dialect_project/ mohabdal@apl13:~/sudanese_dialect_project/
```

---

## الخطوة 2: الاتصال بالخادم وتحضير البيانات

```bash
# الاتصال بالخادم
ssh mohabdal@apl13

# الانتقال لمجلد المشروع
cd ~/sudanese_dialect_project

# إنشاء مجلدات البيانات
mkdir -p data/raw/{QADI,NADI,Sudanese_txt_cleaned_all}

# نسخ البيانات (عدّل المسارات حسب موقع بياناتك)
cp /path/to/your/QADI/*.json data/raw/QADI/
cp /path/to/your/NADI/*.json data/raw/NADI/
cp /path/to/your/Sudanese_txt_cleaned_all/*.txt data/raw/Sudanese_txt_cleaned_all/
```

---

## الخطوة 3: إعداد البيئة

```bash
# جعل الملفات قابلة للتنفيذ
chmod +x scripts/*.sh
chmod +x scripts/*.py

# تشغيل سكربت الإعداد (يستغرق ~15 دقيقة)
./scripts/setup_environment.sh

# تفعيل البيئة
source venv/bin/activate
```

---

## الخطوة 4: التحقق من الإعداد

```bash
# تشغيل سكربت التحقق
python scripts/00_verify_setup.py

# يجب أن ترى:
# ✅ VERIFICATION PASSED - Safe to run experiments
```

إذا ظهرت أخطاء:
- **GPU not found**: تأكد من `nvidia-smi`
- **Package missing**: `pip install <package>`
- **Data not found**: تأكد من نسخ البيانات للمكان الصحيح

---

## الخطوة 5: تشغيل التجارب

### الطريقة 1: تشغيل كل شيء دفعة واحدة

```bash
# يشغل جميع التجارب على GPU 0 و GPU 1
./scripts/run_all_experiments.sh
```

### الطريقة 2: تشغيل مراحل محددة

```bash
# المرحلة 1: تحضير البيانات فقط
./scripts/run_all_experiments.sh --phase 1

# المرحلة 2: ML Baselines فقط
./scripts/run_all_experiments.sh --phase 2

# المرحلة 3: BERT Experiments فقط
./scripts/run_all_experiments.sh --phase 3
```

### الطريقة 3: تشغيل تجربة واحدة يدوياً

```bash
# تجربة SudaBERT على GPU 0
CUDA_VISIBLE_DEVICES=0 python scripts/05_bert_experiments.py \
    --gpu 0 \
    --model sudabert \
    --dataset QADI-Enhanced-Balanced \
    --imbalance class_weights
```

---

## الخطوة 6: متابعة التجارب

### عرض جلسات tmux النشطة

```bash
tmux list-sessions
```

### الدخول لجلسة محددة

```bash
# مثال: الدخول لتجربة SudaBERT
tmux attach -t bert_gpu0_sudabert

# للخروج من الجلسة (بدون إيقافها): Ctrl+B ثم D
```

### مراقبة استخدام GPU

```bash
# تحديث كل 5 ثواني
nvidia-smi -l 5

# أو استخدام watch
watch -n 2 nvidia-smi
```

### عرض السجلات

```bash
# عرض آخر 50 سطر من سجل معين
tail -50 logs/phase3_bert_sudabert_*.log

# متابعة السجل في الوقت الحقيقي
tail -f logs/phase3_bert_sudabert_*.log
```

---

## الخطوة 7: التحقق من النتائج

### بعد انتهاء التجارب

```bash
# توليد التقرير النهائي
./scripts/run_all_experiments.sh --report

# أو تشغيل سكربت التقييم مباشرة
python scripts/07_evaluation.py
```

### عرض النتائج

```bash
# عرض ملخص النتائج
cat reports/evaluation_report.md

# عرض النتائج التفصيلية
cat results/bert_experiments/experiment_summary.json | python -m json.tool
```

---

## 🔄 إعادة التشغيل في حالة الفشل

### إذا توقفت تجربة

```bash
# 1. معرفة أين توقفت
cat logs/*.log | grep -i "error\|fail"

# 2. إعادة تشغيل التجربة المحددة
CUDA_VISIBLE_DEVICES=0 python scripts/05_bert_experiments.py \
    --gpu 0 \
    --model sudabert \
    --dataset QADI-Enhanced-Balanced \
    --imbalance all
```

### إذا أردت البدء من الصفر

```bash
# حذف النتائج السابقة
rm -rf results/* logs/* models/*

# إعادة تشغيل كل شيء
./scripts/run_all_experiments.sh
```

---

## 📊 فهم النتائج

### ملفات النتائج الرئيسية

| الملف | المحتوى |
|-------|---------|
| `results/bert_experiments/experiment_summary.json` | ملخص جميع تجارب BERT |
| `results/ml_baselines/experiment_summary.json` | ملخص ML baselines |
| `reports/evaluation_report.md` | تقرير شامل بالنتائج |
| `reports/all_results.csv` | جميع النتائج بصيغة CSV |

### المقاييس المهمة

- **test_macro_f1**: أهم مقياس للمقارنة
- **sudan_f1**: F1 خاص بالفئة السودانية
- **train_time**: وقت التدريب بالثواني

---

## ⚠️ ملاحظات مهمة

1. **لا تغلق الجلسة**: التجارب تعمل في tmux، يمكنك الخروج بأمان
2. **المساحة**: تأكد من توفر 50+ GB
3. **الوقت**: التجارب الكاملة تحتاج 24-48 ساعة
4. **Token**: لا تشارك HuggingFace token مع أحد

---

## 📞 في حالة المشاكل

### مشاكل شائعة

| المشكلة | الحل |
|---------|------|
| CUDA out of memory | قلل batch_size في config |
| Model not found | تأكد من HF_TOKEN |
| Data not found | تأكد من مسارات البيانات |
| Permission denied | `chmod +x scripts/*.sh` |

### للمساعدة

```bash
# عرض استخدام السكربتات
./scripts/run_all_experiments.sh --help
python scripts/05_bert_experiments.py --help
```

---

*آخر تحديث: 2026-01-16*
