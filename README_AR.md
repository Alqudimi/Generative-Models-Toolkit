# Generative Platform

![Generative Platform Logo](https://via.placeholder.com/150x50?text=Generative+Platform)

منصة شاملة للنماذج التوليدية، مصممة لتسهيل تجربة وبناء وتدريب وتقييم نماذج التعلم العميق التوليدية مثل VAEs و VQ-VAEs. توفر المنصة هيكلية مرنة وقابلة للتوسع، مما يجعلها أداة قوية للباحثين والمطورين في مجال الذكاء الاصطناعي.

## الميزات الرئيسية (Key Features)

- **نماذج توليدية متعددة:** دعم مدمج لـ VAE، Beta-VAE، Conditional VAE، و VQ-VAE.
- **إدارة بيانات مرنة:** نظام قوي لتحميل البيانات، تقسيمها (تدريب/تحقق/اختبار)، وتطبيق تحويلات متقدمة (Data Augmentation).
- **محرك تدريب متقدم:** يدعم KL Annealing، Early Stopping، وحفظ نقاط التفتيش (Checkpoints) تلقائيًا.
- **تقييم شامل:** يتضمن مقاييس متقدمة مثل FID (Fréchet Inception Distance)، IS (Inception Score)، MSE، PSNR، و SSIM لتقييم جودة النماذج المولدة.
- **أدوات تصور غنية:** رسوم بيانية لمنحنيات التدريب، توزيع الفضاء الكامن، وعينات الصور المولدة والمعاد بناؤها.
- **إدارة إعدادات سهلة:** استخدام Hydra لإدارة الإعدادات المعقدة عبر ملفات YAML، مما يسهل تتبع التجارب وإعادة إنتاجها.
- **هيكلية معيارية:** تصميم معياري يسهل إضافة نماذج، مقاييس، أو أدوات جديدة.

## البدء السريع (Getting Started)

### المتطلبات الأساسية (Prerequisites)

- Python 3.8+
- pip (مدير الحزم في Python)
- (اختياري) بطاقة رسومات NVIDIA مع CUDA لتسريع التدريب.

### التثبيت (Installation)

1. **استنساخ المستودع (Clone the Repository):**
   ```bash
   git clone https://github.com/Alqudimi/Generative-Models-Toolkit.git
   cd Generative-Models-Toolkit
   ```
   (إذا كان لديك المجلد المضغوط، قم بفك ضغطه وانتقل إلى المجلد الرئيسي للمشروع.)

2. **إنشاء بيئة افتراضية وتفعيلها (Create and Activate Virtual Environment):**
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **تثبيت التبعيات (Install Dependencies):**
   ```bash
   pip install -r Generative-Models-Toolkit/requirements.txt
   ```
   **ملاحظة:** إذا كنت تخطط لاستخدام GPU، يرجى زيارة [موقع PyTorch الرسمي](https://pytorch.org/get-started/locally/) للحصول على تعليمات التثبيت الصحيحة لـ PyTorch مع دعم CUDA.

## الاستخدام (Usage)

### 1. إعداد البيانات (Data Preparation)

ضع صورك في مجلد، ويمكنك استخدام مجلدات فرعية لتمثيل الفئات إذا كنت تستخدم نماذج شرطية. ثم قم بتحديث `dataset.root_path` في `Generative-Models-Toolkit/configs/base_config.yaml` ليشير إلى مسار مجلد بياناتك.

### 2. التدريب (Training)

لتدريب نموذج، قم بتعديل ملف الإعدادات `Generative-Models-Toolkit/configs/base_config.yaml` حسب الحاجة، ثم قم بتشغيل:

```bash
python Generative-Models-Toolkit/main.py --config-path generative_platform/configs --config-name base_config
```

يمكنك تجاوز الإعدادات من سطر الأوامر:

```bash
python Generative-Models-Toolkit/main.py model.type=Beta-VAE training.epochs=100 dataset.root_path=/path/to/your/data
```

### 3. التقييم (Evaluation)

لتقييم نموذج مدرب:

```bash
python Generative-Models-Toolkit/scripts/evaluate.py \
    --model_path experiments/default_experiment/checkpoints/best_model.pt \
    --model_type VAE \
    --config Generative-Models-Toolkit/configs/base_config.yaml \
    --output_dir evaluation_results
```

### 4. الاستنتاج والتوليد (Inference & Generation)

لتوليد عينات أو إجراء استكمال في الفضاء الكامن:

```bash
python Generative-Models-Toolkit/scripts/inference.py \
    --model_path experiments/default_experiment/checkpoints/best_model.pt \
    --model_type VAE \
    --num_samples 25 \
    --output_dir inference_outputs
```

## هيكلية المشروع (Project Structure)

```
Generative-Models-Toolkit/
├── configs/                 # ملفات إعدادات Hydra
│   └── base_config.yaml
├── datasets/                # إدارة وتحميل البيانات
│   ├── __init__.py
│   └── data_manager.py
├── evaluation/              # مقاييس وأدوات التقييم
│   ├── __init__.py
│   ├── metrics.py
│   └── evaluator.py
├── generation/              # أدوات توليد الصور
│   ├── __init__.py
│   └── generator.py
├── models/                  # تعريفات النماذج
│   ├── __init__.py
│   ├── vae.py
│   ├── advanced_models.py
│   └── losses.py
├── scripts/                 # سكربتات مساعدة (استنتاج، تقييم)
│   ├── inference.py
│   └── evaluate.py
├── training/                # محرك التدريب
│   ├── __init__.py
│   └── trainer.py
├── utils/                   # أدوات مساعدة (تصور)
│   ├── __init__.py
│   └── visualization.py
├── main.py                  # نقطة الدخول الرئيسية للتدريب
├── requirements.txt         # قائمة التبعيات
├── test_system.py           # ملفات الاختبار (تحتاج إلى تطوير)
└── README.md                # هذا الملف
└── docs/                    # مجلد التوثيقات
    ├── architecture.md
    ├── usage.md
    └── api_reference.md
```

## التوثيق (Documentation)

يمكن العثور على توثيق مفصل لكل جزء من المنصة في مجلد `docs/`:

- [هيكلية النظام](docs/architecture.md)
- [دليل الاستخدام والتشغيل](docs/usage.md)
- [مرجع واجهة برمجة التطبيقات (API Reference)](docs/api_reference.md)

## المساهمة (Contributing)

نرحب بالمساهمات! إذا كان لديك أي اقتراحات أو تحسينات، يرجى فتح مشكلة (Issue) أو إرسال طلب سحب (Pull Request).

## الترخيص (License)

هذا المشروع مرخص بموجب ترخيص MIT. انظر ملف `LICENSE` لمزيد من التفاصيل.

## شكر وتقدير (Acknowledgments)

- PyTorch وفريق التطوير.
- Hydra لإدارة الإعدادات.
- المجتمع العلمي الذي ألهم هذا المشروع.

---

**حقوق النشر (c) 2026 Abdulaziz Alqudimi**
