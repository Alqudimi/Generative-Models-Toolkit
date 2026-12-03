import os
import glob
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image
import numpy as np
from typing import List, Tuple, Dict, Any, Optional
import logging
from sklearn.model_selection import train_test_split

# Copyright (c) 2026 Abdulaziz Alqudimi

class ImageDataset(Dataset):
    """
    مجموعة بيانات صور مخصصة تدعم التنسيقات المتعددة والتحقق من صحة الصور والتسميات.
    """
    def __init__(self, root_path: str, extensions: List[str], transform=None, 
                 image_paths: Optional[List[str]] = None, labels: Optional[List[int]] = None):
        self.root_path = root_path
        self.transform = transform
        self.image_paths = image_paths if image_paths is not None else []
        self.labels = labels
        self.has_labels = labels is not None
        
        # اكتشاف الصور تلقائيًا إذا لم يتم توفير قائمة
        if not self.image_paths:
            for ext in extensions:
                self.image_paths.extend(glob.glob(os.path.join(root_path, f"**/*.{ext}"), recursive=True))
        
        if not self.image_paths:
            raise ValueError(f"لم يتم العثور على صور في المسار: {root_path}")
            
        logging.info(f"تم العثور على {len(self.image_paths)} صورة.")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        try:
            image = Image.open(img_path).convert('RGB')
            if self.transform:
                image = self.transform(image)
            
            if self.has_labels:
                label = self.labels[idx]
                return image, label
            return image
        except Exception as e:
            logging.warning(f"خطأ في تحميل الصورة {img_path}: {e}")
            # في حالة الخطأ، نعيد عينة عشوائية أخرى
            return self.__getitem__(np.random.randint(0, len(self.image_paths)))


class DataManager:
    """
    مدير البيانات المسؤول عن إنشاء خطوط أنابيب المعالجة ومحملات البيانات.
    يدعم تقسيم البيانات والتسميات والتحويلات المتقدمة.
    """
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.dataset_config = config['dataset']
        self.dataloader_config = config['dataloader']
        self.preprocessing_config = config['preprocessing']
        
        # اكتشاف الصور والتسميات
        self.image_paths = self._discover_images()
        self.labels = self._discover_labels()
        
        # تقسيم البيانات
        self.train_paths, self.val_paths, self.test_paths = self._split_data()
        self.train_labels, self.val_labels, self.test_labels = self._split_labels()

    def _discover_images(self) -> List[str]:
        """
        اكتشاف جميع الصور في مسار البيانات.
        """
        root_path = self.dataset_config['root_path']
        extensions = self.dataset_config['format']
        image_paths = []
        
        for ext in extensions:
            image_paths.extend(glob.glob(os.path.join(root_path, f"**/*.{ext}"), recursive=True))
        
        image_paths.sort()  # ترتيب الصور للاتساق
        logging.info(f"تم اكتشاف {len(image_paths)} صورة")
        return image_paths

    def _discover_labels(self) -> Optional[List[int]]:
        """
        اكتشاف التسميات من أسماء المجلدات أو ملف تسميات.
        """
        # محاولة اكتشاف التسميات من هيكل المجلدات
        labels = []
        label_map = {}
        label_counter = 0
        
        for img_path in self.image_paths:
            # الحصول على اسم المجلد الأب كتسمية
            class_name = os.path.basename(os.path.dirname(img_path))
            
            if class_name not in label_map:
                label_map[class_name] = label_counter
                label_counter += 1
            
            labels.append(label_map[class_name])
        
        if label_counter > 1:
            logging.info(f"تم اكتشاف {label_counter} فئة من التسميات")
            return labels
        
        return None

    @staticmethod
    def _can_stratify(labels: Optional[List[int]], test_size: Any) -> bool:
        """Return whether a split can preserve every class in both partitions."""
        if not labels or len(set(labels)) < 2:
            return False

        class_counts = [labels.count(label) for label in set(labels)]
        sample_count = len(labels)
        if isinstance(test_size, int):
            test_count = test_size
        else:
            test_count = int(np.ceil(float(test_size) * sample_count))
        train_count = sample_count - test_count
        class_count = len(class_counts)

        return (
            min(class_counts) >= 2
            and test_count >= class_count
            and train_count >= class_count
        )

    def _split_data(self) -> Tuple[List[str], List[str], List[str]]:
        """
        Split data into train, validation, and test sets.

        Stratification is used when labels and partition sizes make it valid;
        otherwise, the method falls back to the original random split instead
        of allowing scikit-learn to fail on small or sparse datasets.
        """
        val_split = self.dataset_config.get('validation_split', 0.1)
        test_split = self.dataset_config.get('test_split', 0.1)
        seed = self.config.get('seed', 42)
        path_to_label = dict(zip(self.image_paths, self.labels or []))
        all_labels = (
            [path_to_label[path] for path in self.image_paths]
            if self.labels
            else None
        )

        test_stratify = (
            all_labels if self._can_stratify(all_labels, test_split) else None
        )
        if all_labels and test_stratify is None:
            logging.warning(
                "Falling back to random test split: stratification is not feasible"
            )
        train_val_paths, test_paths = train_test_split(
            self.image_paths,
            test_size=test_split,
            random_state=seed,
            stratify=test_stratify,
        )

        train_val_labels = (
            [path_to_label[path] for path in train_val_paths] if self.labels else None
        )
        val_ratio = val_split / (1 - test_split)
        val_stratify = (
            train_val_labels
            if self._can_stratify(train_val_labels, val_ratio)
            else None
        )
        if train_val_labels and val_stratify is None:
            logging.warning(
                "Falling back to random validation split: stratification is not feasible"
            )
        train_paths, val_paths = train_test_split(
            train_val_paths,
            test_size=val_ratio,
            random_state=seed,
            stratify=val_stratify,
        )

        logging.info(
            f"تقسيم البيانات: Train={len(train_paths)}, Val={len(val_paths)}, "
            f"Test={len(test_paths)}"
        )
        return train_paths, val_paths, test_paths

    def _split_labels(self) -> Tuple[Optional[List[int]], Optional[List[int]], Optional[List[int]]]:
        """
        تقسيم التسميات وفقاً لتقسيم البيانات.
        """
        if self.labels is None:
            return None, None, None
        
        # إنشاء خريطة من المسار إلى الفهرس
        path_to_idx = {path: idx for idx, path in enumerate(self.image_paths)}
        
        train_labels = [self.labels[path_to_idx[p]] for p in self.train_paths]
        val_labels = [self.labels[path_to_idx[p]] for p in self.val_paths]
        test_labels = [self.labels[path_to_idx[p]] for p in self.test_paths]
        
        return train_labels, val_labels, test_labels

    def get_transforms(self, is_train: bool = True) -> transforms.Compose:
        """
        إنشاء سلسلة من التحويلات بناءً على التكوين.
        """
        transform_list = []
        
        # تغيير الحجم والاقتصاص
        size = self.dataset_config['image_size']
        if is_train and self.preprocessing_config.get('augmentation'):
            # إضافة زيادات البيانات للتدريب
            aug_cfg = self.preprocessing_config['augmentation']
            if self.preprocessing_config.get('center_crop'):
                transform_list.append(transforms.Resize(size))
                transform_list.append(transforms.CenterCrop(size))
            else:
                transform_list.append(transforms.RandomResizedCrop(size))
            
            if aug_cfg.get('horizontal_flip'):
                transform_list.append(transforms.RandomHorizontalFlip())
            if aug_cfg.get('random_rotation'):
                transform_list.append(transforms.RandomRotation(aug_cfg['random_rotation']))
            if aug_cfg.get('color_jitter'):
                cj = aug_cfg['color_jitter']
                transform_list.append(transforms.ColorJitter(
                    brightness=cj['brightness'],
                    contrast=cj['contrast'],
                    saturation=cj['saturation'],
                    hue=cj['hue']
                ))
        else:
            # تحويلات بسيطة للتحقق والاختبار
            transform_list.append(transforms.Resize(size))
            transform_list.append(transforms.CenterCrop(size))

        transform_list.append(transforms.ToTensor())
        
        if self.preprocessing_config.get('normalize'):
            transform_list.append(transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)))
            
        return transforms.Compose(transform_list)

    def get_dataloader(self, is_train: bool = True, split: str = 'train') -> DataLoader:
        """
        إنشاء محمل بيانات PyTorch عالي الأداء.
        
        Args:
            is_train: ما إذا كان للتدريب (لتطبيق الزيادات)
            split: نوع التقسيم ('train', 'val', 'test')
        """
        transform = self.get_transforms(is_train)
        
        # اختيار المسارات والتسميات بناءً على التقسيم
        if split == 'train':
            paths = self.train_paths
            labels = self.train_labels
        elif split == 'val':
            paths = self.val_paths
            labels = self.val_labels
        elif split == 'test':
            paths = self.test_paths
            labels = self.test_labels
        else:
            raise ValueError(f"تقسيم غير معروف: {split}")
        
        dataset = ImageDataset(
            root_path=self.dataset_config['root_path'],
            extensions=self.dataset_config['format'],
            transform=transform,
            image_paths=paths,
            labels=labels
        )
        
        return DataLoader(
            dataset,
            batch_size=self.dataloader_config['batch_size'],
            shuffle=self.dataloader_config['shuffle'] if is_train else False,
            num_workers=self.dataloader_config['num_workers'],
            pin_memory=self.dataloader_config['pin_memory'],
            drop_last=self.dataloader_config['drop_last']
        )

    def get_all_dataloaders(self) -> Dict[str, DataLoader]:
        """
        الحصول على جميع محملات البيانات (تدريب، تحقق، اختبار).
        """
        return {
            'train': self.get_dataloader(is_train=True, split='train'),
            'val': self.get_dataloader(is_train=False, split='val'),
            'test': self.get_dataloader(is_train=False, split='test')
        }

    def analyze_dataset(self) -> Dict[str, Any]:
        """
        تحليل إحصائيات مجموعة البيانات.
        """
        stats = {
            'total_images': len(self.image_paths),
            'train_images': len(self.train_paths),
            'val_images': len(self.val_paths),
            'test_images': len(self.test_paths),
            'has_labels': self.has_labels,
            'num_classes': len(set(self.labels)) if self.labels else None
        }
        
        if self.labels:
            from collections import Counter
            label_counts = Counter(self.labels)
            stats['class_distribution'] = dict(label_counts)
        
        return stats

    @property
    def has_labels(self) -> bool:
        """التحقق من وجود التسميات."""
        return self.labels is not None
