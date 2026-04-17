# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import load

# %% [markdown]
# 读入数据并输出检查

# %%
file_path = r"C:\Users\Public\Desktop\两阶段鲁棒优化算法的微网多电源容量配置\robust optimization\output.csv"  # 替换为实际路径
df = pd.read_csv(file_path, index_col=0)
# 查看数据
#print(df)
#print(f"数据形状: {df.shape}")
print(f"列名: {list(df.columns)}")
print(f"行名：{list(df.index)}")
rst_pre_value = np.repeat(df.values,4,1)
print(rst_pre_value[0,:])

# %% [markdown]
# ### 更换时间尺度，化为15min的尺度数据，假设负载平均分布，
# ### 滚动优化过程主要是对储能和电网交互进行更加细致的出力调度
# 模型使用状态方程，控制模型的给定输入为风光电负荷的预测变化量、输出为电网交互功率与储能功率，状态变量为各个组分的出力
# 将预测值（时域P）看做输出端扰动，反馈回到输入端（也取时域P），两者差作为误差输入到优化模型
# 优化模型的输入为调整量（误差），为保证调整后的功率平衡，需要进行以调整量最小化为目标的优化，优化模型的输出为最优的调整量
# 用最优调整量修正调度模型，得到未来时域P内修正的时域模型，此时的模型消除了扰动，但是扰动是较小时间尺度的预测值，所以仍然具有预测误差
# 所以，需要加入另一个反馈量：实时反馈，
# 实时反馈量乘以误差修正系数hi，得到新的反馈量，这一过程叫做反馈校正，此时的反馈完全考虑了预测误差，应该具有很好的调度效果。  

# %%
#调度结果时间尺度转换
dispatch = df.values
pload = np.array(
            [945,845,745,780,998,1095,1147,1199,1300,1397,1449,1498,1397,1297,
            1197,1048,1000,1100,1202,1375,1298,1101,900,800,])
pw_f = np.array(
    [188,237,188,181,204,156,174,186,118,
                    89,77,54,52,80,82,107,144,185,163,221,215,
                    240,223,190,]
                  )
pv_f = np.array(
          [0,0,0,0,0,2.2000,5.5000,17.0000,28.6000,32.0000,39.0000,42.6000,42.0000,
            41.6000,40.5000,41.2000,36.5000,28.0000,16.0000,6.6000,1.1000,0,
            0,0,]
                )

# %% [markdown]
# 日内负载与风光电预测值生成，随机取值，正态分布，每次生成预测时域p个预测值
# 取日前预测与日内预测的差值作为误差
# 取误差为调整量，作为优化模型的输入
# 优化模型输出调整后的调度方案
# 调整后的调度方案仍然基于预测值，输入给实际的负荷，中间仍有误差
# 此误差与预测误差求加权和

# %%
#E_l_coef为负载误差系数，符合正态分布
np.random.seed(42) 
E_l_coef =np.random.uniform(0.9, 1.1, 96)
#生成随机系数
E_w_coef= np.random.uniform(0.6, 1.4, 96)
E_v_coef = np.random.uniform(0.6,1.4,96)

def preToIntra(E_l_coef:np.ndarray,pload:np.ndarray):
  pl_min_pre = np.repeat(pload,4,0)
  pl_min_intra = pl_min_pre*E_l_coef
  #x = np.array(range(96))
  plt.figure(figsize=(12,6))
  pl_error = pl_min_pre-pl_min_intra
  #plt.plot(x,pl_error, linewidth=1)
  #plt.show()
  pl_min_intra=np.hstack((pl_min_intra,np.zeros(7)))
  return(pl_error,pl_min_pre,pl_min_intra)
pl_error,pl_min_pre,pl_min_intra= preToIntra(E_l_coef,pload)
#print(f"{E_l_coef}\n{E_v_coef}")
pw_error,pw_min_pre,pw_min_intra=preToIntra(E_w_coef,pw_f)
pv_error,pv_min_pre,pv_min_intra=preToIntra(E_v_coef,pv_f)

    


