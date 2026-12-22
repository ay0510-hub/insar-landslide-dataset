import torch
import torch.nn.functional as F

from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils import RANK
from ultralytics.utils.loss import E2ELoss

# 惩罚项的设置。train_one.py 在训练开始前按 run_manifest.csv 的一行写入本字典；
# 不写入时即为原稿设置（三个分量全开，λ=0.05，τ=0.45），计算过程与改动前逐位一致。
CONFIG = dict(lam=0.05, tau=0.45, use_iso=True, use_color=True, use_protect=True)


class NICSLoss(E2ELoss):
    """对白底 RGB InSAR 图施加背景孤立响应惩罚，保留原生检测监督与权重调度。"""

    def __init__(self, model, lambda_grad=None, tau=None, use_iso=None, use_color=None, use_protect=None):
        super().__init__(model)
        self.lambda_grad = CONFIG["lam"] if lambda_grad is None else lambda_grad
        self.tau = CONFIG["tau"] if tau is None else tau
        # 消融开关：关闭孤立度时该项恒为 1；关闭颜色项时该项恒为 1；关闭标注保护时不屏蔽任何网格。
        self.use_iso = CONFIG["use_iso"] if use_iso is None else bool(use_iso)
        self.use_color = CONFIG["use_color"] if use_color is None else bool(use_color)
        self.use_protect = CONFIG["use_protect"] if use_protect is None else bool(use_protect)

    def spatial_penalty(self, preds, batch):
        scores, feats = preds["scores"], preds["feats"]
        sizes = [f.shape[-2] * f.shape[-1] for f in feats]
        # 图像先验不参与求导。白色背景视为无观测，不将空洞边缘解释为速率突变。
        with torch.no_grad():
            img = batch["img"].float()
            valid = ((1 - img).amax(1, keepdim=True) > 0.05).float()
            support = F.avg_pool2d(valid, 5, 1, 2)
            mean = F.avg_pool2d(img * valid, 5, 1, 2) / support.clamp_min(1e-6)
            residual = (img - mean).abs().mean(1, keepdim=True) * valid

        penalties = []
        for score, feat in zip(torch.split(scores, sizes, dim=2), feats):
            h, w = feat.shape[-2:]
            logits = score.float().reshape(scores.shape[0], scores.shape[1], h, w)
            prob = logits.sigmoid()
            with torch.no_grad():
                # 邻域支持只作为固定权重，避免模型通过抬高邻居置信度逃避惩罚。
                neighbor = (F.avg_pool2d(prob.detach(), 3, 1, 1, count_include_pad=False)
                            * F.avg_pool2d(torch.ones_like(prob), 3, 1, 1, divisor_override=1)
                            - prob.detach())
                count = F.avg_pool2d(torch.ones_like(prob), 3, 1, 1, divisor_override=1) - 1
                neighbor = neighbor / count.clamp_min(1)
                isolation = (1 - neighbor / prob.detach().clamp_min(1e-6)).clamp(0, 1)
                coverage = F.adaptive_avg_pool2d(valid, (h, w))
                roughness = (F.adaptive_avg_pool2d(residual, (h, w))
                             / coverage.clamp_min(1e-6)).clamp(0, 1)
                # 标注框扩大一个网格，保护小目标及边界附近的匹配点。
                protected = torch.zeros((scores.shape[0], 1, h, w), dtype=torch.bool, device=scores.device)
                if self.use_protect:
                    for box, index in zip(batch["bboxes"], batch["batch_idx"].reshape(-1)):
                        cx, cy, bw, bh = box.tolist()
                        x1, x2 = max(0, int((cx - bw / 2) * w) - 1), min(w, int((cx + bw / 2) * w) + 2)
                        y1, y2 = max(0, int((cy - bh / 2) * h) - 1), min(h, int((cy + bh / 2) * h) + 2)
                        protected[int(index), :, y1:y2, x1:x2] = True
                iso_term = isolation if self.use_iso else torch.ones_like(isolation)
                color_term = (0.25 + 0.75 * roughness) if self.use_color else torch.ones_like(roughness)
                weight = iso_term * color_term * (~protected)
                weight = weight * (prob.detach() > self.tau)
            # softplus 是背景 BCE：对高置信度 logits 提供明确的下降梯度。
            penalties.append((F.softplus(logits) * weight).sum() / weight.sum().clamp_min(1))
        return torch.stack(penalties).mean()

    def __call__(self, preds, batch):
        preds = self.one2many.parse_output(preds)
        loss, items = super().__call__(preds, batch)
        spatial = (self.o2m * self.spatial_penalty(preds["one2many"], batch)
                   + self.o2o * self.spatial_penalty(preds["one2one"], batch))
        # 原生 loss 是 box/cls/dfl 三项向量，只给分类项加惩罚，避免标量广播三次。
        extra = self.lambda_grad * spatial
        loss = loss.clone()
        loss[1] = loss[1] + extra * batch["img"].shape[0]
        return loss, {**items, "cls_loss": items["cls_loss"] + extra.detach()}


class NICSLDetectionModel(DetectionModel):
    def init_criterion(self):
        if getattr(self.model[-1], "one2one_cv2", None) is None:
            raise RuntimeError("NICSL requires an end-to-end YOLO26 detection head.")
        return NICSLoss(self)


class NICSLTrainer(DetectionTrainer):
    def get_model(self, cfg=None, weights=None, verbose=True):
        model = self.set_model_names_for_load(NICSLDetectionModel(
            cfg, nc=self.data["nc"], ch=self.data["channels"], verbose=verbose and RANK == -1
        ))
        if weights:
            model.load(weights)
        return model
