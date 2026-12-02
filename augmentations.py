import cv2
import numpy as np
import random
import torch

class AnatomicallyConstrainedAugmentations:
    def __init__(self, is_training=True, clip_limit=2.0, tile_grid_size=(8, 8), max_attempts=10, return_pairs=False):
        self.is_training = is_training
        self.clip_limit = clip_limit
        self.tile_grid_size = tile_grid_size
        self.max_attempts = max_attempts
        self.return_pairs = return_pairs
        self.clahe = cv2.createCLAHE(clipLimit=self.clip_limit, tileGridSize=self.tile_grid_size)

    def apply_clahe(self, img):
        """Applies Contrast-Limited Adaptive Histogram Equalization."""
        return self.clahe.apply(img)

    def get_cardiac_centroid(self, img):
        """Computes the centroid (u_hat, v_hat) of the largest connected component after Otsu thresholding."""
        if len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        else:
            gray = img.copy()

        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(thresh)
        
        if num_labels <= 1:
            h, w = img.shape[:2]
            return w // 2, h // 2

        largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        u_hat, v_hat = centroids[largest_label]
        return int(u_hat), int(v_hat)

    def apply_safe_crop(self, img, u_hat, scale):
        """Applies a crop scaled to [0.6, 1.0] and centered horizontally on the mediastinal midline."""
        h, w = img.shape[:2]
        crop_h = int(h * scale)
        crop_w = int(w * scale)

        half_crop_w = crop_w // 2
        min_center_x = half_crop_w
        max_center_x = w - half_crop_w

        jitter_x = int(0.05 * w) if self.is_training else 0
        target_center_x = u_hat + random.randint(-jitter_x, jitter_x)
        center_x = np.clip(target_center_x, min_center_x, max_center_x)

        center_y = h // 2

        start_x = center_x - half_crop_w
        start_y = center_y - (crop_h // 2)

        cropped = img[start_y:start_y+crop_h, start_x:start_x+crop_w]
        return cv2.resize(cropped, (w, h))

    def apply_micro_rotation(self, img, angle):
        """Applies a small rotation to the image."""
        h, w = img.shape[:2]
        center = (w // 2, h // 2)
        rot_mat = cv2.getRotationMatrix2D(center, angle, 1.0)
        return cv2.warpAffine(img, rot_mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    def apply_gaussian_blur(self, img):
        """Applies a mild Gaussian blur with probability 0.4."""
        if random.random() < 0.4:
            kernel_size = 9
            sigma = random.uniform(0.1, 2.0)
            return cv2.GaussianBlur(img, (kernel_size, kernel_size), sigma)
        return img

    def augment_single(self, img):
        """Generates a single augmented view satisfying the anatomical validity criterion."""
        h, w = img.shape[:2]
        
        if len(img.shape) == 3:
            img_gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        else:
            img_gray = img.copy()

        clahe_img = self.apply_clahe(img_gray)

        if not self.is_training:
            u_hat, _ = self.get_cardiac_centroid(clahe_img)
            cropped = self.apply_safe_crop(clahe_img, u_hat, 0.8)
            return cropped

        for attempt in range(self.max_attempts):
            u_hat, _ = self.get_cardiac_centroid(clahe_img)

            scale = random.uniform(0.6, 1.0)
            cropped = self.apply_safe_crop(clahe_img, u_hat, scale)

            angle = random.uniform(-15.0, 15.0)
            rotated = self.apply_micro_rotation(cropped, angle)

            blurred = self.apply_gaussian_blur(rotated)

            _, v_hat = self.get_cardiac_centroid(blurred)
            v_ratio = v_hat / h

            if 0.20 <= v_ratio <= 0.90:
                return blurred

        return clahe_img

    def __call__(self, img):
        """Supports single or double augmented view generation based on config."""
        if not isinstance(img, np.ndarray):
            img = np.array(img)
            
        if self.is_training and self.return_pairs:
            view_1 = self.augment_single(img)
            view_2 = self.augment_single(img)
            return view_1, view_2
        else:
            return self.augment_single(img)
