# PRR-Net

PyTorch inference for *PRR-Net: Paired Reference–Residual Reconstruction for Infrared Small Target Detection*.

## Pretrained weights

The IRSTD-1K and NUDT-SIRST weights are available with extraction code (提取码) `4ikv`. [Download from Baidu Netdisk (百度网盘)](https://pan.baidu.com/s/1cvh37Ckq091aENhxqvtl0A?pwd=4ikv)

Place `IRSTD-1K.pt` and `NUDT-SIRST.pt` in a local `weights/` directory.

## Inference

Install PyTorch, NumPy and Pillow. To load the model in Python:

```python
from inference import load_model

model = load_model("weights/IRSTD-1K.pt")
```

To predict a mask for an infrared image:

```bash
python inference.py --weights weights/IRSTD-1K.pt --image input.png --output irstd-mask.png
python inference.py --weights weights/NUDT-SIRST.pt --image input.png --output nudt-mask.png
```

The output is a grayscale PNG at the input resolution (background 0, foreground 255). The supplied checkpoints identify their dataset automatically. For a plain PyTorch `state_dict`, add `--dataset IRSTD-1K` (fixed λ = 0.10) or `--dataset NUDT-SIRST` (learned λ).

## Test-set evaluation

Install SciPy in the same environment (`python -m pip install scipy`). For each dataset, point `--data-root` at a local directory containing `images/<id>.png` and `masks/<id>.png`. Use grayscale masks with background 0 and foreground 255, and preserve the original filenames, including leading zeros.

```bash
python test.py --dataset IRSTD-1K --data-root data/IRSTD-1K --weights weights/IRSTD-1K.pt
python test.py --dataset NUDT-SIRST --data-root data/NUDT-SIRST --weights weights/NUDT-SIRST.pt
```

The script loads the weights once and evaluates the bundled test IDs at native resolution (201 IRSTD-1K images or 664 NUDT-SIRST images). It prints dataset-wide IoU and Pd as percentages and Fa as false-alarm pixels per million image pixels. Pd uses one-to-one matching of 8-connected components with centroid distance strictly below 3 pixels. Fa counts the area of unmatched predicted components.
