"""Lightweight instance-segmentation model shared by all runs (CPU-feasible proxy for YOLACT).

Mask R-CNN + MobileNetV3-Large-FPN backbone, 320 px input.
init="coco"     : backbone, RPN and box head from torchvision's COCO-pretrained
                  Faster R-CNN MobileNetV3-Large-320-FPN; the box classifier is sliced to
                  the subset's classes; the mask head is trained from scratch.
init="imagenet" : only the backbone is pretrained (ImageNet).
Works on torchvision 0.14 (BigDL env) and >=0.15 (TorchDistributor env).
"""
import torch
from torchvision.models import MobileNet_V3_Large_Weights
from torchvision.models.detection import MaskRCNN, FasterRCNN_MobileNet_V3_Large_320_FPN_Weights
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.backbone_utils import mobilenet_backbone
from torchvision.ops import MultiScaleRoIAlign

from .data import IMG_SIZE


def build_model(num_classes, coco_cat_ids=None, init="coco"):
    backbone = mobilenet_backbone(
        backbone_name="mobilenet_v3_large",
        weights=MobileNet_V3_Large_Weights.IMAGENET1K_V1 if init == "imagenet" else None,
        fpn=True, trainable_layers=3)
    anchors = AnchorGenerator(sizes=((32, 64, 128, 256, 512),) * 3, aspect_ratios=((0.5, 1.0, 2.0),) * 3)
    model = MaskRCNN(
        backbone, num_classes=num_classes,
        min_size=IMG_SIZE, max_size=IMG_SIZE,
        rpn_anchor_generator=anchors,
        box_roi_pool=MultiScaleRoIAlign(["0", "1"], output_size=7, sampling_ratio=2),
        mask_roi_pool=MultiScaleRoIAlign(["0", "1"], output_size=14, sampling_ratio=2),
        rpn_pre_nms_top_n_train=1000, rpn_post_nms_top_n_train=500,
        rpn_pre_nms_top_n_test=300, rpn_post_nms_top_n_test=150,
        box_batch_size_per_image=256)
    if init == "coco":
        assert coco_cat_ids is not None
        sd = FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.COCO_V1.get_state_dict(progress=False)
        rows = [0] + list(coco_cat_ids)  # torchvision COCO label index == COCO category id
        bi = torch.tensor([4 * r + k for r in rows for k in range(4)])
        sd["roi_heads.box_predictor.cls_score.weight"] = sd["roi_heads.box_predictor.cls_score.weight"][rows]
        sd["roi_heads.box_predictor.cls_score.bias"] = sd["roi_heads.box_predictor.cls_score.bias"][rows]
        sd["roi_heads.box_predictor.bbox_pred.weight"] = sd["roi_heads.box_predictor.bbox_pred.weight"][bi]
        sd["roi_heads.box_predictor.bbox_pred.bias"] = sd["roi_heads.box_predictor.bbox_pred.bias"][bi]
        missing, unexpected = model.load_state_dict(sd, strict=False)
        assert all(k.startswith("roi_heads.mask_") for k in missing), missing
        assert not unexpected, unexpected
    return model
