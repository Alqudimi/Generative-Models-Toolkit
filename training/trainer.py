import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from typing import Dict, Any, List, Optional
import logging
from torch.utils.tensorboard import SummaryWriter
import json

# Copyright (c) 2026 Abdulaziz Alqudimi

class EarlyStopping:
    """
    آلية الإيقاف المبكر لتجنب الإفراط في التدريب.
    """
    def __init__(self, patience: int = 10, min_delta: float = 0.001, verbose: bool = True):
        self.patience = patience
        self.min_delta = min_delta
        self.verbose = verbose
        self.counter = 0
        self.best_loss = None
        self.early_stop = False
    
    def __call__(self, val_loss: float) -> bool:
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.verbose:
                logging.info(f"EarlyStopping: {self.counter}/{self.patience}")
            if self.counter >= self.patience:
                self.early_stop = True
        
        return self.early_stop


class Trainer:
    """
    محرك التدريب الرئيسي لإدارة دورة حياة النموذج.
    يدعم KL Annealing و Early Stopping والتقييم المتقدم.
    """
    def __init__(self, model: nn.Module, train_loader: DataLoader, val_loader: DataLoader, 
                 loss_fn: nn.Module, optimizer: torch.optim.Optimizer, 
                 scheduler: Any, config: Dict[str, Any], device: torch.device):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.loss_fn = loss_fn
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.config = config
        self.device = device
        
        # إعداد المخرجات والتتبع
        self.exp_name = config['experiment_name']
        self.exp_dir = os.path.join(config['output_dir'], self.exp_name)
        os.makedirs(self.exp_dir, exist_ok=True)
        
        if config['logging'].get('tensorboard'):
            self.writer = SummaryWriter(log_dir=os.path.join(self.exp_dir, 'logs'))
        else:
            self.writer = None
            
        self.best_val_loss = float('inf')
        self.current_epoch = 0
        
        # إعداد KL Annealing
        self.kl_annealer = self._setup_kl_annealer()
        
        # إعداد Early Stopping
        self.early_stopping = self._setup_early_stopping()
        
        # سجل التدريب
        self.training_log = {
            'train_losses': [],
            'val_losses': [],
            'best_epoch': 0,
            'total_epochs': config['training']['epochs']
        }

    def _setup_kl_annealer(self):
        """إعداد مجدول KL Annealing."""
        kl_cfg = self.config['model'].get('kl_annealing', {})
        if kl_cfg.get('enabled', False):
            from generative_platform.models.losses import KLAnnealer
            return KLAnnealer(
                start_epoch=kl_cfg.get('start_epoch', 0),
                end_epoch=kl_cfg.get('end_epoch', 10),
                min_beta=kl_cfg.get('min_beta', 0.0),
                max_beta=kl_cfg.get('max_beta', 1.0)
            )
        return None

    def _setup_early_stopping(self):
        """إعداد آلية الإيقاف المبكر."""
        es_cfg = self.config['training'].get('early_stopping', {})
        if es_cfg.get('enabled', True):
            return EarlyStopping(
                patience=es_cfg.get('patience', 10),
                min_delta=es_cfg.get('min_delta', 0.001)
            )
        return None

    def train_epoch(self) -> Dict[str, float]:
        """تدريب حقبة واحدة."""
        self.model.train()
        total_losses = {'loss': 0, 'reconstruction_loss': 0, 'kld_loss': 0}
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch}")
        for batch_idx, data in enumerate(pbar):
            # التعامل مع البيانات التي قد تحتوي على تسميات
            if isinstance(data, (list, tuple)):
                images = data[0]
                labels = data[1] if len(data) > 1 else None
            else:
                images = data
                labels = None
            
            images = images.to(self.device)
            self.optimizer.zero_grad()
            
            # تمرير البيانات عبر النموذج
            if labels is not None:
                labels = labels.to(self.device)
                outputs = self.model(images, labels)
            else:
                outputs = self.model(images)
            
            # حساب الخسارة
            # المخرجات هي [recon_x, x, mu, logvar, ...]
            
            # الحصول على معامل بيتا من KL Annealer إن وجد
            beta = 1.0
            if self.kl_annealer:
                beta = self.kl_annealer.get_beta(self.current_epoch)
            
            # حساب الخسارة مع معامل بيتا
            if hasattr(self.loss_fn, 'beta'):
                self.loss_fn.beta = beta
            
            loss_dict = self.loss_fn(outputs[0], outputs[1], outputs[2], outputs[3])
            
            # التحسين
            loss_dict['loss'].backward()
            if self.config['training'].get('gradient_clipping'):
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 
                                              self.config['training']['gradient_clipping'])
            self.optimizer.step()
            
            # تحديث الإحصائيات
            for k, v in loss_dict.items():
                total_losses[k] += v.item()
                
            pbar.set_postfix({k: v.item() for k, v in loss_dict.items()})
            
        # المتوسط
        num_batches = len(self.train_loader)
        avg_losses = {f"train_{k}": v / num_batches for k, v in total_losses.items()}
        return avg_losses

    def validate(self) -> Dict[str, float]:
        """التحقق على مجموعة التحقق."""
        self.model.eval()
        total_losses = {'loss': 0, 'reconstruction_loss': 0, 'kld_loss': 0}
        
        with torch.no_grad():
            for data in self.val_loader:
                # التعامل مع البيانات التي قد تحتوي على تسميات
                if isinstance(data, (list, tuple)):
                    images = data[0]
                    labels = data[1] if len(data) > 1 else None
                else:
                    images = data
                    labels = None
                
                images = images.to(self.device)
                
                if labels is not None:
                    labels = labels.to(self.device)
                    outputs = self.model(images, labels)
                else:
                    outputs = self.model(images)
                
                loss_dict = self.loss_fn(outputs[0], outputs[1], outputs[2], outputs[3])
                
                for k, v in loss_dict.items():
                    total_losses[k] += v.item()
                    
        num_batches = len(self.val_loader)
        avg_losses = {f"val_{k}": v / num_batches for k, v in total_losses.items()}
        return avg_losses

    def save_checkpoint(self, filename: str):
        """حفظ نقطة تفتيش للنموذج."""
        checkpoint = {
            'epoch': self.current_epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            'config': self.config,
            'best_val_loss': self.best_val_loss
        }
        path = os.path.join(self.exp_dir, 'checkpoints', filename)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(checkpoint, path)
        logging.info(f"Checkpoint saved: {path}")

    def train(self):
        """حلقة التدريب الرئيسية."""
        logging.info(f"Starting training: {self.exp_name}")
        logging.info(f"Total epochs: {self.config['training']['epochs']}")
        
        for epoch in range(self.config['training']['epochs']):
            self.current_epoch = epoch
            
            # تدريب وتحقق
            train_metrics = self.train_epoch()
            val_metrics = self.validate()
            
            # دمج المقاييس
            metrics = {**train_metrics, **val_metrics}
            
            # تسجيل KL Beta
            if self.kl_annealer:
                beta = self.kl_annealer.get_beta(epoch)
                metrics['kl_beta'] = beta
                logging.info(f"KL Beta: {beta:.4f}")
            
            # تحديث المجدول
            if self.scheduler:
                if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_metrics['val_loss'])
                else:
                    self.scheduler.step()
            
            # تسجيل النتائج
            if self.writer:
                for k, v in metrics.items():
                    self.writer.add_scalar(k, v, epoch)
            
            # تحديث السجل
            self.training_log['train_losses'].append(train_metrics['train_loss'])
            self.training_log['val_losses'].append(val_metrics['val_loss'])
            
            # طباعة النتائج
            logging.info(f"Epoch {epoch}: {metrics}")
            
            # حفظ أفضل نموذج
            if val_metrics['val_loss'] < self.best_val_loss:
                self.best_val_loss = val_metrics['val_loss']
                self.training_log['best_epoch'] = epoch
                self.save_checkpoint('best_model.pt')
                
            # حفظ دوري
            if epoch % self.config['logging']['save_interval'] == 0:
                self.save_checkpoint(f'epoch_{epoch}.pt')
            
            # التحقق من الإيقاف المبكر
            if self.early_stopping:
                if self.early_stopping(val_metrics['val_loss']):
                    logging.info(f"Early stopping at epoch {epoch}")
                    break
        
        logging.info("Training completed.")
        
        # حفظ سجل التدريب
        self._save_training_log()
        
        if self.writer:
            self.writer.close()

    def _save_training_log(self):
        """حفظ سجل التدريب."""
        log_path = os.path.join(self.exp_dir, 'training_log.json')
        with open(log_path, 'w') as f:
            json.dump(self.training_log, f, indent=2)
        logging.info(f"Training log saved: {log_path}")
