import subprocess
import time
import os
import sys

GPU_ID = 4                # 你想盯的 GPU 卡号
CHECK_INTERVAL = 5        # 秒
MEMORY_GB = 30            # 想占用的显存大小（根据卡调整）


def grab_gpu(gpu_id):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    print(f"✅ GPU {gpu_id} is free, grabbing it now!")

    import torch
    device = torch.device("cuda:0")

    # 申请显存（float32: 4 bytes）
    num_elements = MEMORY_GB * 1024**3 // 4
    x = torch.empty(num_elements, device=device)

    print(f"🔥 Occupied ~{MEMORY_GB} GB on GPU {gpu_id}")
    print("⏳ Holding GPU... Ctrl+C to release")

    while True:
        time.sleep(60)

grab_gpu(GPU_ID)