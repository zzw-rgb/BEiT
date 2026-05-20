# BEiT 学习代码

这是一个两阶段 BEiT 图像分类项目：

1. `trainstage1.py`：masked image modeling 预训练。
2. `trainstage2.py`：加载第一阶段 encoder，训练分类头；加 `--train_encoder` 可以微调整个 encoder。
3. `test.py`：在 `dataset/test` 上评估分类准确率。
4. `main.py`：对单张图片或文件夹图片做推理。

每次训练都会新建一个带时间戳的目录保存完整结果，同时把当前最优模型自动同步到 `weights/`：

```text
runs/
├── stage1/
│   └── 20260519_173000_123456/
│       ├── model_stage1_best.pth
│       ├── model_stage1_latest.pth
│       ├── model_structure.txt
│       ├── run_config.json
│       ├── best.txt
│       └── stage1_loss.png
└── stage2/
    └── 20260519_174000_123456/
        ├── model_stage2_best.pth
        ├── model_stage2_latest.pth
        ├── model_structure.txt
        ├── run_config.json
        ├── best.txt
        └── stage2_loss.png

weights/
├── model_stage1_best.pth
├── model_stage1_best_20260519_173000_123456.pth
├── model_stage2_best.pth
└── model_stage2_best_20260519_174000_123456.pth
```

`model_stage*_best.pth` 是固定入口，会被新 best 覆盖，方便下一阶段默认加载；带时间戳的 `model_stage*_best_*.pth` 会保留每次训练的最优权重。`trainstage2.py` 默认加载 `weights/model_stage1_best.pth`。`test.py` 和 `main.py` 默认加载 `weights/model_stage2_best.pth`。

## Dataset

数据集使用 `ImageFolder` 结构，`train` 和 `test` 下的类别文件夹要一致：

```text
dataset/
├── train/
│   ├── butterfly/
│   ├── cow/
│   ├── elephant/
│   ├── sheep/
│   └── squirrel/
└── test/
    ├── butterfly/
    ├── cow/
    ├── elephant/
    ├── sheep/
    └── squirrel/
```

## Install

```powershell
pip install -r requirements.txt
```

## Stage 1

```powershell
python trainstage1.py --batch_size 64 --max_epoch 5
```

指定 GPU：

```powershell
python trainstage1.py --gpu 1
python trainstage1.py --gpu cpu
```

默认每个 batch 打印训练进度和当前 loss，epoch 结束打印平均 loss、best loss 和保存路径。如果想减少终端输出，可以设置：

```powershell
python trainstage1.py --print_interval 20
python trainstage1.py --print_interval 0
```

## Stage 2

默认加载 `weights/model_stage1_best.pth`：

```powershell
python trainstage2.py --batch_size 64 --max_epoch 5
```

指定 GPU：

```powershell
python trainstage2.py --gpu 1
```

手动指定第一阶段权重：

```powershell
python trainstage2.py --pre_model runs/stage1/20260519_173000_123456/model_stage1_best.pth
```

默认只训练 `fc` 分类头；如果想微调整个 encoder：

```powershell
python trainstage2.py --train_encoder
```

## Test

默认加载 `weights/model_stage2_best.pth`：

```powershell
python test.py --batch_size 128
```

指定 GPU：

```powershell
python test.py --gpu 1
```

手动指定第二阶段权重：

```powershell
python test.py --pre_model runs/stage2/20260519_174000_123456/model_stage2_best.pth
```

## Predict Images

识别单张图片：

```powershell
python main.py --input_path your_image.jpg --mode image
```

指定 GPU：

```powershell
python main.py --input_path your_image.jpg --mode image --gpu 1
```

批量识别文件夹：

```powershell
python main.py --input_path img_path --mode folder --no_show
```

保存带文字标注的结果图：

```powershell
python main.py --input_path img_path --mode folder --save_dir result --no_show
```
