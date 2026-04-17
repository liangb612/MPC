import pandas as pd
import numpy as np
from scipy.ndimage import uniform_filter1d
import matplotlib.pyplot as plt
def smoothExpandData(data, group_size=4, smooth_size=3):
  '''
  将1维数组平滑分解扩充，同时保证局部分组总和守恒。
  参数:
      data (np.ndarray): 原始1维数组 (长度为N)
      group_size (int): 每个原数据分解的个数 (扩充总倍数)
      smooth_size (int): 平滑滤波的窗口大小，必须为奇数，值越大平滑过渡越明显
  '''
  original_len = len(data)
  expanded = np.repeat(data, group_size) / group_size
  smoothed = uniform_filter1d(expanded, size=smooth_size, mode='nearest')
  reshaped = smoothed.reshape(original_len, group_size)
  current_sums = reshaped.sum(axis=1, keepdims=True)
  # 计算修正比例: 目标原值 / 当前和 (加1e-8防除零)
  scale_factors = data.reshape(original_len, 1) / (current_sums + 1e-8)
  # 按比例缩放
  corrected = reshaped * scale_factors
  print(scale_factors.shape)
  return corrected.flatten()

  