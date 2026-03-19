# دليل الاستخدام والتشغيل (Usage Guide)

يوفر هذا الدليل إرشادات مفصلة حول كيفية إعداد وتشغيل واستخدام منصة النماذج التوليدية (Generative Platform). يغطي الدليل خطوات التثبيت، إعداد البيانات، التدريب، التقييم، والاستنتاج.

## 1. المتطلبات الأساسية (Prerequisites)

تتطلب المنصة بيئة Python 3.8+ و `pip` لإدارة الحزم. يوصى بشدة باستخدام بيئة افتراضية (Virtual Environment) لتجنب تعارض الحزم.

## 2. التثبيت (Installation)

1. **استنساخ المستودع (Clone the Repository):**
   ```bash
   git clone https://github.com/your_username/generative_platform.git
   cd generative_platform
   ```
   (ملاحظة: بما أن المشروع تم تقديمه كمجلد مضغوط، يمكن تخطي هذه الخطوة والبدء من المجلد المستخرج مباشرة).

2. **إنشاء بيئة افتراضية وتفعيلها (Create and Activate Virtual Environment):**
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **تثبيت التبعيات (Install Dependencies):**
   ```bash
   pip install -r generative_platform/requirements.txt
   ```
   **ملاحظة:** إذا كنت تستخدم GPU، تأكد من تثبيت إصدار PyTorch المتوافق مع CUDA الخاص بك. يمكنك زيارة [موقع PyTorch الرسمي](https://pytorch.org/get-started/locally/) للحصول على التعليمات الصحيحة.

## 3. إعداد البيانات (Data Preparation)

يجب تنظيم بيانات الصور الخاصة بك في مجلد واحد أو مجلدات فرعية، حيث يمكن استخدام أسماء المجلدات الفرعية كتسميات للفئات (Labels) إذا كنت تستخدم نماذج شرطية (Conditional Models).

مثال على هيكل البيانات:

```
data/
├── class_a/
│   ├── image1.png
│   ├── image2.jpg
│   └── ...
├── class_b/
│   ├── image3.png
│   └── ...
└── unlabeled_images/
    ├── imageX.png
    └── ...
```

قم بتحديث `dataset.root_path` في ملف الإعدادات `generative_platform/configs/base_config.yaml` ليشير إلى مسار مجلد البيانات الخاص بك.

## 4. التدريب (Training)

للتدريب على نموذج، يمكنك استخدام السكربت الرئيسي `main.py` مع ملف إعدادات Hydra.

1. **تعديل الإعدادات (Modify Configuration):**
   افتح `generative_platform/configs/base_config.yaml` وقم بتعديل المعلمات حسب حاجتك. على سبيل المثال:
   - `model.type`: اختر بين `VAE`, `Beta-VAE`, `CVAE`, `VQ-VAE`.
   - `dataset.root_path`: مسار مجلد بياناتك.
   - `training.epochs`: عدد حقب التدريب.
   - `output_dir`: المجلد الذي سيتم حفظ نتائج التجربة فيه.

2. **بدء التدريب (Start Training):**
   ```bash
   python generative_platform/main.py --config-path generative_platform/configs --config-name base_config
   ```
   يمكنك تجاوز أي معلمة في ملف الإعدادات مباشرة من سطر الأوامر:
   ```bash
   python generative_platform/main.py model.type=Beta-VAE training.epochs=100 dataset.root_path=/path/to/your/data
   ```

   سيتم حفظ نقاط التفتيش (Checkpoints) وسجلات التدريب في المجلد المحدد بواسطة `output_dir`.

## 5. التقييم (Evaluation)

بعد تدريب النموذج، يمكنك تقييم أدائه باستخدام سكربت `evaluate.py`.

```bash
python generative_platform/scripts/evaluate.py \
    --model_path experiments/default_experiment/checkpoints/best_model.pt \
    --model_type VAE \
    --config generative_platform/configs/base_config.yaml \
    --output_dir evaluation_results
```

- `--model_path`: المسار إلى ملف النموذج المدرب (عادةً `best_model.pt`).
- `--model_type`: نوع النموذج الذي تم تدريبه (يجب أن يتطابق مع النوع المستخدم في التدريب).
- `--config`: مسار ملف الإعدادات المستخدم في التدريب.
- `--output_dir`: المجلد الذي سيتم حفظ نتائج التقييم فيه.

سيقوم السكربت بحساب مقاييس مثل MSE, PSNR, FID, IS، وحفظها في ملف JSON.

## 6. الاستنتاج والتوليد (Inference & Generation)

يمكنك استخدام سكربت `inference.py` لتوليد صور جديدة أو إجراء استكمال في الفضاء الكامن.

1. **توليد عينات (Generate Samples):**
   ```bash
   python generative_platform/scripts/inference.py \
       --model_path experiments/default_experiment/checkpoints/best_model.pt \
       --model_type VAE \
       --num_samples 25 \
       --output_dir inference_outputs
   ```

2. **الاستكمال في الفضاء الكامن (Latent Space Interpolation):**
   ```bash
   python generative_platform/scripts/inference.py \
       --model_path experiments/default_experiment/checkpoints/best_model.pt \
       --model_type VAE \
       --num_interpolation_steps 15 \
       --output_dir inference_outputs
   ```

- `--model_path`: المسار إلى ملف النموذج المدرب.
- `--model_type`: نوع النموذج.
- `--num_samples`: عدد الصور العشوائية المراد توليدها.
- `--num_interpolation_steps`: عدد الخطوات للاستكمال.
- `--output_dir`: المجلد الذي سيتم حفظ الصور المولدة فيه.

## 7. التصور (Visualization)

تستخدم المنصة `generative_platform/utils/visualization.py` لإنشاء رسوم بيانية وصور توضيحية. يتم حفظ هذه التصورات تلقائيًا أثناء التدريب والتقييم والاستنتاج في مجلدات المخرجات المحددة.

يمكنك أيضاً استخدام وظائف `Visualizer` مباشرة في سكربتاتك المخصصة لإنشاء تصورات إضافية.))
