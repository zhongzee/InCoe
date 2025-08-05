import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os
import pickle
from typing import Dict, List, Tuple, Optional
import logging
from tqdm import tqdm

class PriorGuidedVisionDebiasing:
    """
    Prior-Guided Vision Debiasing (PVD) Implementation
    
    Core method from the paper: Calibrate multi-layer visual features using 
    pre-computed visual prior statistics to solve granularity bias across layers.
    
    Two-stage approach:
    1. Offline pre-computation: Calculate layer-wise prior statistics {M_p^prior, V_p^prior} 
       from large-scale external images
    2. Online calibration: Apply variance-aware normalization to test visual features
    """
    
    def __init__(self, 
                 device: str = "cuda",
                 layer_names: List[str] = None,
                 cache_dir: str = "./cache/pvd_priors",
                 debug: bool = False):
        """
        Initialize PVD module
        
        Args:
            device: Computing device
            layer_names: List of layer names to process, default ['p3', 'p4', 'p5', 'p6', 'p7']
            cache_dir: Cache directory for prior statistics
            debug: Enable debug mode
        """
        self.device = device
        self.layer_names = layer_names or ['p3', 'p4', 'p5', 'p6', 'p7']
        self.cache_dir = cache_dir
        self.debug = debug
        
        # Prior statistics storage
        self.prior_means = {}  # M_p^prior
        self.prior_variances = {}  # V_p^prior
        self.is_initialized = False
        
        # Create cache directory
        os.makedirs(cache_dir, exist_ok=True)
        
        # Setup logger
        self.logger = self._setup_logger()
        
    def _setup_logger(self):
        """Setup logger"""
        logger = logging.getLogger("PVD")
        logger.setLevel(logging.DEBUG if self.debug else logging.INFO)
        if not logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter('%(name)s - %(levelname)s - %(message)s')
            handler.setFormatter(formatter)
            logger.addHandler(handler)
        return logger
    
    def compute_prior_statistics(self, 
                                model,
                                dataloader,
                                max_samples: int = 10000,
                                save_cache: bool = True) -> Dict[str, Dict[str, torch.Tensor]]:
        """
        Compute prior statistics - Paper Equations (7)-(8)
        
        M_p^prior = (1/N_prior) * Σ(v_p^prior,n)
        V_p^prior = (1/N_prior) * Σ(||v_p^prior,n - M_p^prior||_2^2)
        
        Args:
            model: Detection model for feature extraction
            dataloader: External image dataloader (e.g., OpenImages)
            max_samples: Maximum number of samples
            save_cache: Whether to save cache
            
        Returns:
            Dictionary containing layer-wise prior statistics
        """
        self.logger.info(f"Starting prior statistics computation, max samples: {max_samples}")
        
        # Check cache
        cache_file = os.path.join(self.cache_dir, f"prior_stats_{max_samples}.pkl")
        if os.path.exists(cache_file):
            self.logger.info(f"Loading prior statistics from cache: {cache_file}")
            return self._load_prior_cache(cache_file)
        
        # Initialize accumulators
        feature_accumulators = {layer: [] for layer in self.layer_names}
        sample_count = 0
        
        model.eval()
        with torch.no_grad():
            pbar = tqdm(dataloader, desc="Computing prior statistics", total=min(len(dataloader), max_samples//dataloader.batch_size))
            
            for batch_idx, inputs in enumerate(pbar):
                if sample_count >= max_samples:
                    break
                    
                try:
                    # Extract backbone features
                    images = model.preprocess_image(inputs)
                    backbone_features = model.backbone(images.tensor)
                    
                    # Process each layer features
                    for layer_name in self.layer_names:
                        if layer_name in backbone_features:
                            features = backbone_features[layer_name]
                            
                            # Flatten spatial dimensions: (B, C, H, W) -> (B*H*W, C)
                            B, C, H, W = features.shape
                            flattened = features.permute(0, 2, 3, 1).reshape(-1, C)
                            feature_accumulators[layer_name].append(flattened.cpu())
                            
                    sample_count += len(inputs)
                    pbar.set_postfix({"samples": sample_count})
                    
                except Exception as e:
                    self.logger.warning(f"Error processing batch {batch_idx}: {e}")
                    continue
        
        # Calculate statistics
        prior_stats = {}
        for layer_name in self.layer_names:
            if feature_accumulators[layer_name]:
                # Concatenate all features
                all_features = torch.cat(feature_accumulators[layer_name], dim=0)
                
                # Calculate mean M_p^prior
                mean = torch.mean(all_features, dim=0)
                
                # Calculate variance V_p^prior
                centered = all_features - mean.unsqueeze(0)
                variance = torch.mean(torch.norm(centered, p=2, dim=1)**2)
                
                prior_stats[layer_name] = {
                    'mean': mean.to(self.device),
                    'variance': variance.to(self.device),
                    'feature_dim': all_features.shape[1],
                    'sample_count': all_features.shape[0]
                }
                
                self.logger.info(f"Layer {layer_name}: feature_dim={all_features.shape[1]}, "
                               f"samples={all_features.shape[0]}, "
                               f"variance={variance:.6f}")
        
        # Save cache
        if save_cache:
            self._save_prior_cache(prior_stats, cache_file)
            
        # Update internal state
        self.prior_means = {k: v['mean'] for k, v in prior_stats.items()}
        self.prior_variances = {k: v['variance'] for k, v in prior_stats.items()}
        self.is_initialized = True
        
        return prior_stats
    
    def apply_variance_aware_normalization(self, 
                                         test_features: Dict[str, torch.Tensor],
                                         eps: float = 1e-8) -> Dict[str, torch.Tensor]:
        """
        Apply variance-aware normalization - Paper Equation (9)
        
        F_p^I = (v_p^test - M_p^prior) / sqrt(V_p^prior + ||v_p^test - M_p^prior||_2^2)
        
        Args:
            test_features: Multi-layer feature dictionary from test images
            eps: Small value for numerical stability
            
        Returns:
            Calibrated feature dictionary
        """
        if not self.is_initialized:
            raise RuntimeError("PVD not initialized! Please call load_prior_statistics() or compute_prior_statistics() first")
        
        calibrated_features = {}
        
        for layer_name in self.layer_names:
            if layer_name not in test_features:
                continue
                
            v_test = test_features[layer_name]  # (B, C, H, W)
            M_prior = self.prior_means[layer_name]  # (C,)
            V_prior = self.prior_variances[layer_name]  # scalar
            
            # Handle feature shape
            original_shape = v_test.shape
            B, C, H, W = original_shape
            
            # Flatten: (B, C, H, W) -> (B*H*W, C)
            v_test_flat = v_test.permute(0, 2, 3, 1).reshape(-1, C)
            
            # Calculate numerator: v_test - M_prior
            numerator = v_test_flat - M_prior.unsqueeze(0)  # (B*H*W, C)
            
            # Calculate denominator: sqrt(V_prior + ||v_test - M_prior||_2^2)
            deviation_norm = torch.norm(numerator, p=2, dim=1, keepdim=True)  # (B*H*W, 1)
            denominator = torch.sqrt(V_prior + deviation_norm**2 + eps)  # (B*H*W, 1)
            
            # Apply normalization
            calibrated_flat = numerator / denominator  # (B*H*W, C)
            
            # Restore original shape: (B*H*W, C) -> (B, C, H, W)
            calibrated = calibrated_flat.reshape(B, H, W, C).permute(0, 3, 1, 2)
            
            calibrated_features[layer_name] = calibrated
            
            if self.debug:
                self.logger.debug(f"Layer {layer_name} calibration completed: "
                                f"input_shape={original_shape}, "
                                f"mean_deviation={torch.mean(deviation_norm).item():.6f}")
        
        return calibrated_features
    
    def aggregate_calibrated_features(self, 
                                    calibrated_features: Dict[str, torch.Tensor],
                                    aggregation_method: str = "weighted_sum",
                                    layer_weights: Optional[Dict[str, float]] = None) -> torch.Tensor:
        """
        Aggregate calibrated multi-layer features into final object embedding O_cal
        
        Args:
            calibrated_features: Dictionary of calibrated features
            aggregation_method: Aggregation method ("weighted_sum", "attention", "concat")
            layer_weights: Weight dictionary for each layer
            
        Returns:
            Aggregated object embedding (B, feature_dim)
        """
        if not calibrated_features:
            raise ValueError("Calibrated features dictionary is empty")
        
        if aggregation_method == "weighted_sum":
            return self._weighted_sum_aggregation(calibrated_features, layer_weights)
        elif aggregation_method == "attention":
            return self._attention_aggregation(calibrated_features)
        elif aggregation_method == "concat":
            return self._concat_aggregation(calibrated_features)
        else:
            raise ValueError(f"Unsupported aggregation method: {aggregation_method}")
    
    def _weighted_sum_aggregation(self, 
                                calibrated_features: Dict[str, torch.Tensor],
                                layer_weights: Optional[Dict[str, float]] = None) -> torch.Tensor:
        """Weighted sum aggregation"""
        if layer_weights is None:
            # Default weights: higher layers have larger weights
            layer_weights = {
                'p3': 0.1, 'p4': 0.15, 'p5': 0.2, 'p6': 0.25, 'p7': 0.3
            }
        
        aggregated_features = []
        total_weight = 0
        
        for layer_name, features in calibrated_features.items():
            weight = layer_weights.get(layer_name, 0.2)
            
            # Global average pooling: (B, C, H, W) -> (B, C)
            pooled = F.adaptive_avg_pool2d(features, (1, 1)).squeeze(-1).squeeze(-1)
            weighted_pooled = weight * pooled
            
            aggregated_features.append(weighted_pooled)
            total_weight += weight
        
        # Normalize weights
        final_features = torch.stack(aggregated_features, dim=0).sum(dim=0) / total_weight
        return final_features
    
    def _attention_aggregation(self, calibrated_features: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Attention mechanism aggregation"""
        # Extract and pool features from each layer
        layer_features = []
        for features in calibrated_features.values():
            pooled = F.adaptive_avg_pool2d(features, (1, 1)).squeeze(-1).squeeze(-1)
            layer_features.append(pooled)
        
        stacked_features = torch.stack(layer_features, dim=1)  # (B, num_layers, C)
        
        # Simple attention weight calculation
        attention_weights = F.softmax(torch.mean(stacked_features, dim=-1), dim=1)  # (B, num_layers)
        
        # Weighted aggregation
        weighted_features = torch.sum(stacked_features * attention_weights.unsqueeze(-1), dim=1)
        return weighted_features
    
    def _concat_aggregation(self, calibrated_features: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Concatenation aggregation"""
        pooled_features = []
        for features in calibrated_features.values():
            pooled = F.adaptive_avg_pool2d(features, (1, 1)).squeeze(-1).squeeze(-1)
            pooled_features.append(pooled)
        
        return torch.cat(pooled_features, dim=1)
    
    def forward(self, 
                test_features: Dict[str, torch.Tensor],
                aggregation_method: str = "weighted_sum") -> torch.Tensor:
        """
        PVD forward pass: calibration + aggregation
        
        Args:
            test_features: Multi-layer features from test images
            aggregation_method: Feature aggregation method
            
        Returns:
            Calibrated and aggregated object embedding O_cal
        """
        # Step 1: Variance-aware normalization
        calibrated_features = self.apply_variance_aware_normalization(test_features)
        
        # Step 2: Multi-layer feature aggregation
        object_embedding = self.aggregate_calibrated_features(
            calibrated_features, aggregation_method
        )
        
        return object_embedding
    
    def load_prior_statistics(self, cache_file: str) -> bool:
        """Load pre-computed prior statistics"""
        try:
            prior_stats = self._load_prior_cache(cache_file)
            self.prior_means = {k: v['mean'] for k, v in prior_stats.items()}
            self.prior_variances = {k: v['variance'] for k, v in prior_stats.items()}
            self.is_initialized = True
            self.logger.info(f"Successfully loaded prior statistics: {cache_file}")
            return True
        except Exception as e:
            self.logger.error(f"Failed to load prior statistics: {e}")
            return False
    
    def _save_prior_cache(self, prior_stats: Dict, cache_file: str):
        """Save prior statistics to cache"""
        try:
            with open(cache_file, 'wb') as f:
                pickle.dump(prior_stats, f)
            self.logger.info(f"Prior statistics saved to: {cache_file}")
        except Exception as e:
            self.logger.error(f"Failed to save cache: {e}")
    
    def _load_prior_cache(self, cache_file: str) -> Dict:
        """Load prior statistics from cache"""
        with open(cache_file, 'rb') as f:
            return pickle.load(f)
    
    def get_statistics_summary(self) -> Dict[str, Dict[str, float]]:
        """Get summary of prior statistics"""
        if not self.is_initialized:
            return {}
        
        summary = {}
        for layer_name in self.layer_names:
            if layer_name in self.prior_means:
                summary[layer_name] = {
                    'mean_norm': torch.norm(self.prior_means[layer_name]).item(),
                    'variance': self.prior_variances[layer_name].item(),
                    'feature_dim': self.prior_means[layer_name].shape[0]
                }
        return summary


class PVDWithIntrinsicTextDebiasing:
    """
    Complete CMD module combining Prior-Guided Vision Debiasing and Intrinsic Text Debiasing
    
    Corresponds to Cross-Modal Semantic Debiasing (CMD) in the paper
    """
    
    def __init__(self, 
                 pvd_module: PriorGuidedVisionDebiasing,
                 device: str = "cuda"):
        """
        Initialize joint calibration module
        
        Args:
            pvd_module: PVD module instance
            device: Computing device
        """
        self.pvd = pvd_module
        self.device = device
        
    def intrinsic_text_debiasing(self, 
                                e_star_c: torch.Tensor,
                                mu_k_c: torch.Tensor) -> torch.Tensor:
        """
        Intrinsic text debiasing - Paper Equations (10)-(11)
        
        e_k'^c = e_k^*c - μ_k^c
        F_c^T = e_k'^c / ||e_k'^c||_2
        
        Args:
            e_star_c: Universal features from CCD (from sparse optimization)
            mu_k_c: Granularity-specific bias vector
            
        Returns:
            Calibrated text features F_c^T
        """
        # Remove granularity-specific bias
        e_prime_c = e_star_c - mu_k_c
        
        # L2 normalization
        F_c_T = F.normalize(e_prime_c, p=2, dim=-1)
        
        return F_c_T
    
    def forward(self, 
                test_visual_features: Dict[str, torch.Tensor],
                text_features_dict: Dict[str, torch.Tensor],
                granularity_biases: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Complete CMD module forward pass
        
        Args:
            test_visual_features: Multi-layer visual features from test images
            text_features_dict: Text feature dictionary {category: e_star_c}
            granularity_biases: Granularity bias dictionary {category: mu_k_c}
            
        Returns:
            (calibrated_visual_features, calibrated_text_features)
        """
        # Visual feature calibration (PVD)
        calibrated_visual = self.pvd.forward(test_visual_features)
        
        # Text feature calibration (ITD)
        calibrated_text_list = []
        for category, e_star_c in text_features_dict.items():
            mu_k_c = granularity_biases.get(category, torch.zeros_like(e_star_c))
            F_c_T = self.intrinsic_text_debiasing(e_star_c, mu_k_c)
            calibrated_text_list.append(F_c_T)
        
        calibrated_text = torch.stack(calibrated_text_list, dim=0)
        
        return calibrated_visual, calibrated_text 