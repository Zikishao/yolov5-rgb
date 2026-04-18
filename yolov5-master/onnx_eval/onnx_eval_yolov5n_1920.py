import cv2
import numpy as np
import onnxruntime as ort

# ----------------------------
# 配置
# ----------------------------
MODEL_PATH = "../runs/train/yolov5n_1920_coco/weights/best.onnx"          # 你的 ONNX 模型路径
#IMAGE_PATH = "bus.jpg"# 测试图像
IMAGE_PATH = "traffic.jpg"# 测试图像
OUTPUT_PATH = "out_yolov5n_1920.jpg"     # 输出结果
IMG_SIZE = 1920                           # 必须与导出时一致
CONF_THRESHOLD = 0.05
IOU_THRESHOLD = 0.99

# COCO 类别名称（80 类）
COCO_NAMES = [
    'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat', 'traffic light',
    'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow',
    'elephant', 'bear', 'zebra', 'giraffe', 'backpack', 'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee',
    'skis', 'snowboard', 'sports ball', 'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard',
    'tennis racket', 'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple',
    'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch',
    'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse', 'remote', 'keyboard', 'cell phone',
    'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear',
    'hair drier', 'toothbrush'
]

# ----------------------------
# Letterbox 图像预处理（与 YOLOv5 一致）
# ----------------------------
def letterbox(im, new_shape=(640, 640), color=(114, 114, 114)):
    """
    Resize and pad image while meeting stride-multiple constraints.
    Returns: (letterboxed_image, ratio, (dw, dh))
    """
    shape = im.shape[:2]  # current shape [height, width]
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)

    # Scale ratio (new / old)
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])

    # Compute padding
    new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]  # wh padding

    dw /= 2  # divide padding into 2 sides
    dh /= 2

    if shape[::-1] != new_unpad:  # resize
        im = cv2.resize(im, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    im = cv2.copyMakeBorder(im, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)  # add border
    return im, r, (dw, dh)

# ----------------------------
# 后处理：解析 raw output 并还原到原图坐标
# ----------------------------
def postprocess(outputs, ratio, pad, orig_shape, conf_thres=0.3):
    """
    outputs: (1, 80, num_anchors) → reshape to (num_anchors, 85)
    ratio, pad: from letterbox
    orig_shape: (h, w)
    """
    pred = outputs[0]  # (1, 80, num_anchors)
    #pred = np.transpose(pred, (0, 2, 1))  # (1, num_anchors, 80)

    if pred.shape[-1] == 85:
        boxes = pred[0, :, :4]      # xywh (center_x, center_y, w, h) —— 归一化到 [0,1]?
        obj_conf = pred[0, :, 4:5]  # objectness
        cls_conf = pred[0, :, 5:]   # class probs

        scores = obj_conf * cls_conf
        max_scores = np.max(scores, axis=1)
        class_ids = np.argmax(scores, axis=1)

        mask = max_scores > conf_thres
        boxes = boxes[mask]
        scores = max_scores[mask]
        class_ids = class_ids[mask]

        if len(boxes) == 0:
            return [], [], []

        # YOLOv5 ONNX 导出时，box 是绝对像素值（不是归一化），但基于 letterbox 尺寸
        # 所以先转为 xyxy
        x_center, y_center, w, h = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        x1 = x_center - w / 2
        y1 = y_center - h / 2
        x2 = x_center + w / 2
        y2 = y_center + h / 2

        # 去除 letterbox padding
        x1 -= pad[0]
        x2 -= pad[0]
        y1 -= pad[1]
        y2 -= pad[1]

        # 还原到原始图像尺寸
        x1 /= ratio
        x2 /= ratio
        y1 /= ratio
        y2 /= ratio

        # 裁剪到图像边界
        x1 = np.clip(x1, 0, orig_shape[1])
        x2 = np.clip(x2, 0, orig_shape[1])
        y1 = np.clip(y1, 0, orig_shape[0])
        y2 = np.clip(y2, 0, orig_shape[0])

        boxes_xyxy = np.stack([x1, y1, x2, y2], axis=1).astype(int)
        return boxes_xyxy, scores, class_ids
    else:
        raise ValueError(f"Unexpected output shape: {pred.shape}")

# ----------------------------
# 主函数
# ----------------------------
def main():
    # 1. 读取图像
    img0 = cv2.imread(IMAGE_PATH)
    if img0 is None:
        raise FileNotFoundError(f"无法加载图像: {IMAGE_PATH}")
    orig_h, orig_w = img0.shape[:2]

    # 2. Letterbox 预处理（1920x1920）
    img, ratio, pad = letterbox(img0, new_shape=(IMG_SIZE, IMG_SIZE))

    # 3. 归一化 + CHW + batch
    img = img.astype(np.float32) / 255.0
    img = np.transpose(img, (2, 0, 1))
    img = np.expand_dims(img, axis=0)  # [1, 3, 1920, 1920]

    # 4. 加载 ONNX 模型并推理
    session = ort.InferenceSession(MODEL_PATH, providers=['CPUExecutionProvider'])
    outputs = session.run(None, {"images": img})

    # 5. 后处理
    boxes, scores, class_ids = postprocess(
        outputs, ratio=ratio, pad=pad, orig_shape=(orig_h, orig_w), conf_thres=CONF_THRESHOLD
    )

    # 6. 绘制结果
    for i in range(len(boxes)):
        x1, y1, x2, y2 = boxes[i]
        score = scores[i]
        cls_id = class_ids[i]
        label = f"{COCO_NAMES[cls_id]} {score:.2f}" if cls_id < len(COCO_NAMES) else f"cls{cls_id} {score:.2f}"

        cv2.rectangle(img0, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(img0, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    # 7. 保存结果
    cv2.imwrite(OUTPUT_PATH, img0)
    print(f"✅ 检测完成！结果已保存至: {OUTPUT_PATH}")
    print(f"🔍 检测到 {len(boxes)} 个目标")

if __name__ == "__main__":
    main()
