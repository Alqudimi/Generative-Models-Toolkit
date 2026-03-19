# مرجع واجهة برمجة التطبيقات (API Reference)

يوفر هذا المستند مرجعًا شاملاً لواجهة برمجة التطبيقات (API) لمنصة النماذج التوليدية، ويصف الكلاسات والدوال الرئيسية المتاحة للاستخدام والتخصيص.

## 1. `generative_platform.models`

### `generative_platform.models.vae`

#### `class BaseVAE(nn.Module)`
النموذج الأساسي للمشفر التلقائي المتغير (Variational Autoencoder).

**المعاملات:**
- `in_channels` (int): عدد قنوات الإدخال (مثل 3 للصور الملونة).
- `latent_dim` (int): أبعاد الفضاء الكامن.
- `hidden_dims` (List[int], اختياري): قائمة بأبعاد الطبقات المخفية في المشفر وفك التشفير. الافتراضي `[32, 64, 128, 256, 512]`.
- `input_size` (int, اختياري): حجم الصورة المدخلة (مثل 128x128). الافتراضي `128`.

**الدوال:**
- `reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor`:
  إعادة البارامترية لأخذ عينات من الفضاء الكامن.
- `forward(x: torch.Tensor) -> List[torch.Tensor]`:
  التمرير الأمامي للنموذج. يعيد `[recon_x, x, mu, log_var]`.
- `sample(num_samples: int, device: torch.device) -> torch.Tensor`:
  يولد عينات عشوائية من الفضاء الكامن.
- `generate(x: torch.Tensor, **kwargs) -> torch.Tensor`:
  يعيد بناء الصور المدخلة.

#### `class Encoder(nn.Module)`
مشفر الصور إلى الفضاء الكامن.

**المعاملات:**
- `in_channels` (int): عدد قنوات الإدخال.
- `hidden_dims` (List[int]): قائمة بأبعاد الطبقات المخفية.
- `latent_dim` (int): أبعاد الفضاء الكامن.
- `input_size` (int, اختياري): حجم الصورة المدخلة. الافتراضي `128`.

**الدوال:**
- `forward(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]`:
  التمرير الأمامي. يعيد `(mu, log_var)`.

#### `class Decoder(nn.Module)`
فك تشفير الفضاء الكامن إلى صور.

**المعاملات:**
- `latent_dim` (int): أبعاد الفضاء الكامن.
- `hidden_dims` (List[int]): قائمة بأبعاد الطبقات المخفية.
- `out_channels` (int): عدد قنوات الإخراج.
- `input_size` (int, اختياري): حجم الصورة المدخلة الأصلي. الافتراضي `128`.

**الدوال:**
- `forward(z: torch.Tensor) -> torch.Tensor`:
  التمرير الأمامي. يعيد الصورة المعاد بناؤها.

### `generative_platform.models.advanced_models`

#### `class BetaVAE(BaseVAE)`
نموذج Beta-VAE: يضيف معامل بيتا (Beta) للتحكم في التفكك (Disentanglement).

**المعاملات:**
- `in_channels` (int): عدد قنوات الإدخال.
- `latent_dim` (int): أبعاد الفضاء الكامن.
- `beta` (float, اختياري): معامل بيتا. الافتراضي `1.0`.
- `hidden_dims` (List[int], اختياري): قائمة بأبعاد الطبقات المخفية.
- `input_size` (int, اختياري): حجم الصورة المدخلة. الافتراضي `128`.

**الدوال:**
- `forward(x: torch.Tensor) -> List[torch.Tensor]`:
  التمرير الأمامي. يعيد `[recon_x, x, mu, log_var, beta]`.

#### `class ConditionalVAE(BaseVAE)`
نموذج Conditional VAE (CVAE): يسمح بتوليد الصور بناءً على فئة معينة (Label).

**المعاملات:**
- `in_channels` (int): عدد قنوات الإدخال.
- `num_classes` (int): عدد الفئات.
- `latent_dim` (int): أبعاد الفضاء الكامن.
- `hidden_dims` (List[int], اختياري): قائمة بأبعاد الطبقات المخفية.
- `input_size` (int, اختياري): حجم الصورة المدخلة. الافتراضي `128`.

**الدوال:**
- `forward(x: torch.Tensor, labels: torch.Tensor) -> List[torch.Tensor]`:
  التمرير الأمامي. يعيد `[recon_x, x, mu, log_var]`.
- `sample_with_label(num_samples: int, label: int, device: torch.device) -> torch.Tensor`:
  يولد عينات بناءً على تسمية معينة.

#### `class VectorQuantizer(nn.Module)`
طبقة التكميم الشعاعي (Vector Quantizer) لنموذج VQ-VAE.

**المعاملات:**
- `num_embeddings` (int): عدد التضمينات في جدول الكود.
- `embedding_dim` (int): أبعاد كل تضمين.
- `commitment_cost` (float): تكلفة الالتزام في دالة الخسارة.

**الدوال:**
- `forward(inputs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]`:
  تطبيق التكميم. يعيد `(quantized, vq_loss, perplexity, encoding_indices)`.

#### `class VQVAE(nn.Module)`
نموذج Vector Quantized VAE (VQ-VAE): يستخدم فضاء كامنًا منفصلاً (Discrete).

**المعاملات:**
- `in_channels` (int): عدد قنوات الإدخال.
- `embedding_dim` (int): أبعاد كل تضمين.
- `num_embeddings` (int): عدد التضمينات في جدول الكود.
- `commitment_cost` (float, اختياري): تكلفة الالتزام. الافتراضي `0.25`.
- `input_size` (int, اختياري): حجم الصورة المدخلة. الافتراضي `128`.

**الدوال:**
- `forward(x: torch.Tensor) -> List[torch.Tensor]`:
  التمرير الأمامي. يعيد `[x_recon, x, vq_loss, perplexity, indices]`.
- `sample(num_samples: int, device: torch.device) -> torch.Tensor`:
  يولد عينات عشوائية من الفضاء الكامن المنفصل.

### `generative_platform.models.losses`

#### `class VAELoss(nn.Module)`
تنفيذ دالة خسارة VAE الكاملة (ELBO).

**المعاملات:**
- `recon_loss_type` (str, اختياري): نوع خسارة إعادة البناء (`'mse'` أو `'bce'`). الافتراضي `'mse'`.
- `beta` (float, اختياري): معامل بيتا لخسارة KL. الافتراضي `1.0`.

**الدوال:**
- `forward(recon_x: torch.Tensor, x: torch.Tensor, mu: torch.Tensor, logvar: torch.Tensor, beta: float = None) -> Dict[str, torch.Tensor]`:
  حساب خسارة إعادة البناء وخسارة تباعد KL.

#### `class PerceptualLoss(nn.Module)`
خسارة الإدراك (Perceptual Loss) باستخدام نموذج VGG16 لتحسين جودة الصور المولدة.

**المعاملات:**
- `device` (torch.device): الجهاز المستخدم (CPU أو GPU).

**الدوال:**
- `forward(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor`:
  حساب خسارة الإدراك.

#### `class KLAnnealer`
مجدول لمعامل بيتا (KL Annealing) لتحسين استقرار التدريب وتجنب انهيار الفضاء الكامن.

**المعاملات:**
- `start_epoch` (int): الحقبة التي يبدأ فيها تفعيل KL Annealing.
- `end_epoch` (int): الحقبة التي يصل فيها بيتا إلى قيمته القصوى.
- `min_beta` (float, اختياري): القيمة الدنيا لبيتا. الافتراضي `0.0`.
- `max_beta` (float, اختياري): القيمة القصوى لبيتا. الافتراضي `1.0`.

**الدوال:**
- `get_beta(current_epoch: int) -> float`:
  يعيد قيمة بيتا للحقبة الحالية.

## 2. `generative_platform.datasets`

### `generative_platform.datasets.data_manager`

#### `class ImageDataset(Dataset)`
مجموعة بيانات صور مخصصة تدعم التنسيقات المتعددة والتحقق من صحة الصور والتسميات.

**المعاملات:**
- `root_path` (str): المسار الأساسي لمجلد الصور.
- `extensions` (List[str]): قائمة بامتدادات ملفات الصور المدعومة.
- `transform` (callable, اختياري): التحويلات التي سيتم تطبيقها على الصور.
- `image_paths` (Optional[List[str]], اختياري): قائمة بمسارات الصور. إذا لم يتم توفيرها، سيتم اكتشافها تلقائيًا.
- `labels` (Optional[List[int]], اختياري): قائمة بالتسميات المقابلة للصور.

**الدوال:**
- `__len__() -> int`:
  يعيد عدد الصور في مجموعة البيانات.
- `__getitem__(idx: int) -> Union[torch.Tensor, Tuple[torch.Tensor, int]]`:
  يعيد الصورة والتسمية (إذا كانت موجودة) للفهرس المحدد.

#### `class DataManager`
مدير البيانات المسؤول عن إنشاء خطوط أنابيب المعالجة ومحملات البيانات.

**المعاملات:**
- `config` (Dict[str, Any]): قاموس الإعدادات.

**الدوال:**
- `get_transforms(is_train: bool = True) -> transforms.Compose`:
  ينشئ سلسلة من التحويلات بناءً على الإعدادات.
- `get_dataloader(is_train: bool = True, split: str = 'train') -> DataLoader`:
  ينشئ محمل بيانات PyTorch عالي الأداء.
- `get_all_dataloaders() -> Dict[str, DataLoader]`:
  يحصل على جميع محملات البيانات (تدريب، تحقق، اختبار).
- `analyze_dataset() -> Dict[str, Any]`:
  يحلل إحصائيات مجموعة البيانات.

## 3. `generative_platform.training`

### `generative_platform.training.trainer`

#### `class EarlyStopping`
آلية الإيقاف المبكر لتجنب الإفراط في التدريب.

**المعاملات:**
- `patience` (int, اختياري): عدد الحقبات التي يجب انتظارها قبل الإيقاف. الافتراضي `10`.
- `min_delta` (float, اختياري): الحد الأدنى للتغير في الخسارة لاعتباره تحسنًا. الافتراضي `0.001`.
- `verbose` (bool, اختياري): طباعة رسائل الإيقاف المبكر. الافتراضي `True`.

**الدوال:**
- `__call__(val_loss: float) -> bool`:
  يتحقق مما إذا كان يجب إيقاف التدريب مبكرًا.

#### `class Trainer`
محرك التدريب الرئيسي لإدارة دورة حياة النموذج.

**المعاملات:**
- `model` (nn.Module): النموذج المراد تدريبه.
- `train_loader` (DataLoader): محمل بيانات التدريب.
- `val_loader` (DataLoader): محمل بيانات التحقق.
- `loss_fn` (nn.Module): دالة الخسارة.
- `optimizer` (torch.optim.Optimizer): المحسن.
- `scheduler` (Any): مجدول معدل التعلم.
- `config` (Dict[str, Any]): قاموس الإعدادات.
- `device` (torch.device): الجهاز المستخدم (CPU أو GPU).

**الدوال:**
- `train_epoch() -> Dict[str, float]`:
  تدريب حقبة واحدة.
- `validate() -> Dict[str, float]`:
  التحقق على مجموعة التحقق.
- `save_checkpoint(filename: str)`:
  حفظ نقطة تفتيش للنموذج.
- `train()`:
  حلقة التدريب الرئيسية.

## 4. `generative_platform.evaluation`

### `generative_platform.evaluation.metrics`

#### `class MetricsCalculator`
حاسبة المقاييس المتقدمة لتقييم نماذج التوليد.

**المعاملات:**
- `device` (torch.device): الجهاز المستخدم.

**الدوال:**
- `calculate_fid(real_images: torch.Tensor, generated_images: torch.Tensor) -> float`:
  حساب Fréchet Inception Distance (FID).
- `calculate_inception_score(generated_images: torch.Tensor, num_splits: int = 10) -> Tuple[float, float]`:
  حساب Inception Score (IS).
- `calculate_mse(real_images: torch.Tensor, generated_images: torch.Tensor) -> float`:
  حساب Mean Squared Error (MSE).
- `calculate_psnr(real_images: torch.Tensor, generated_images: torch.Tensor) -> float`:
  حساب Peak Signal-to-Noise Ratio (PSNR).
- `calculate_ssim(real_images: torch.Tensor, generated_images: torch.Tensor, window_size: int = 11, sigma: float = 1.5) -> float`:
  حساب Structural Similarity Index (SSIM).

#### `class EvaluationMetrics`
فئة شاملة لتتبع ودمج جميع المقاييس.

**المعاملات:**
- `device` (torch.device): الجهاز المستخدم.

**الدوال:**
- `evaluate(real_images: torch.Tensor, generated_images: torch.Tensor, metrics: list = None) -> Dict[str, float]`:
  تقييم شامل باستخدام مقاييس متعددة.
- `log_metrics(epoch: int, metrics: Dict[str, float])`:
  تسجيل المقاييس لفترة زمنية معينة.

### `generative_platform.evaluation.evaluator`

#### `class ModelEvaluator`
فئة شاملة لتقييم نماذج التوليد على مجموعات البيانات المختلفة.

**المعاملات:**
- `model` (nn.Module): النموذج المراد تقييمه.
- `device` (torch.device): الجهاز المستخدم.
- `config` (Dict[str, Any]): قاموس الإعدادات.

**الدوال:**
- `evaluate_reconstruction(dataloader: DataLoader, num_batches: Optional[int] = None) -> Dict[str, float]`:
  تقييم جودة إعادة البناء.
- `evaluate_generation(num_samples: int = 100) -> Dict[str, float]`:
  تقييم جودة الصور المولدة.
- `evaluate_latent_space(dataloader: DataLoader, num_samples: int = 1000) -> Dict[str, Any]`:
  تقييم خصائص الفضاء الكامن.
- `full_evaluation(train_loader: DataLoader, val_loader: DataLoader, test_loader: Optional[DataLoader] = None) -> Dict[str, Any]`:
  تقييم شامل على جميع مجموعات البيانات.
- `print_summary()`:
  طباعة ملخص نتائج التقييم.

## 5. `generative_platform.generation`

### `generative_platform.generation.generator`

#### `class ImageGenerator`
محرك التوليد المسؤول عن استنتاج الصور وتحليل الفضاء الكامن.

**المعاملات:**
- `model` (nn.Module): النموذج المدرب.
- `device` (torch.device): الجهاز المستخدم.
- `output_dir` (str): مجلد حفظ المخرجات.

**الدوال:**
- `generate_samples(num_samples: int = 16, filename: str = "samples.png")`:
  توليد عينات عشوائية من الفضاء الكامن.
- `reconstruct_images(images: torch.Tensor, filename: str = "reconstructions.png")`:
  إعادة بناء الصور المعطاة للمقارنة.
- `interpolate_latent(z1: torch.Tensor, z2: torch.Tensor, steps: int = 10, filename: str = "interpolation.png")`:
  إجراء استكمال داخلي (Interpolation) بين نقطتين في الفضاء الكامن.
- `visualize_latent_space(dataloader: torch.utils.data.DataLoader, num_samples: int = 1000, method: str = 'tsne')`:
  تصور الفضاء الكامن باستخدام تقنيات تقليل الأبعاد.

## 6. `generative_platform.utils`

### `generative_platform.utils.visualization`

#### `class Visualizer`
فئة شاملة لتصور نتائج النماذج والبيانات.

**المعاملات:**
- `output_dir` (str, اختياري): مجلد حفظ التصورات. الافتراضي `'visualizations'`.

**الدوال:**
- `denormalize(tensor: torch.Tensor) -> torch.Tensor`:
  إلغاء التطبيع من الصور.
- `plot_reconstructions(original: torch.Tensor, reconstructed: torch.Tensor, num_samples: int = 8, filename: str = "reconstructions.png")`:
  رسم الصور الأصلية والمعاد بناؤها جنباً إلى جنب.
- `plot_generated_samples(samples: torch.Tensor, num_samples: int = 16, filename: str = "generated_samples.png", nrow: int = 4)`:
  رسم عينات مولدة من النموذج.
- `plot_interpolation(interpolated: torch.Tensor, steps: int = 10, filename: str = "interpolation.png")`:
  رسم عملية الاستكمال بين نقطتين في الفضاء الكامن.
- `plot_latent_distribution(latents: np.ndarray, labels: Optional[np.ndarray] = None, filename: str = "latent_distribution.png")`:
  رسم توزيع الفضاء الكامن.
- `plot_training_curves(train_losses: List[float], val_losses: List[float], filename: str = "training_curves.png")`:
  رسم منحنيات التدريب والتحقق.
- `plot_metrics_comparison(metrics_dict: dict, filename: str = "metrics_comparison.png")`:
  رسم مقارنة المقاييس المختلفة.
- `plot_class_distribution(labels: np.ndarray, filename: str = "class_distribution.png")`:
  رسم توزيع الفئات.
- `create_comparison_grid(images_dict: dict, filename: str = "comparison_grid.png")`:
  إنشاء شبكة مقارنة لصور متعددة.
