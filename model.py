from PIL.Image import new
from scipy.constants import lb
from matplotlib.pylab import shape, roll, reshape
import test 
import gurobipy as gp
from gurobipy import GRB
import numpy as np
import pandas


rst_pre = test.df
rst_pre_value = np.array(rst_pre.values)
rst_pre_value = np.repeat(rst_pre_value,4,1)
zero_p = np.zeros((10,7))
rst_pre_value = np.hstack((rst_pre_value,zero_p))
rst_pre_index = rst_pre.index
'''
已知参数
'''
# 储能模型中的常量
capmax = 800
p_s_max = 200
p_s_min= 0
socmax = 0.9#储能电量百分比
socmin = 0.2 
theta = 0.01/4
yita = 0.95
kees = 0.009

#碳排放因子
#___________
# 循环控制变量
# 时间
T = 96
# 火力发电机组数
n_g = 5
p_tie_max = 500
new_coef = np.random.uniform(0.95,1.05,7)
o=0
#模拟预测数据刷新
new_coef = np.insert(new_coef,0,1)
def rollOptimization(new_coef,o,soclast):
  '''
  优化变量
  '''
  model = gp.Model()
  p_dis_intra=model.addMVar(shape=(1,8),vtype=GRB.CONTINUOUS,name="分钟级储能放电功率")
  p_ch_intra = model.addMVar(shape=(1,8),vtype=GRB.CONTINUOUS,name="分钟级储能充电功率")
  p_buy_intra = model.addMVar(shape=(1,8),vtype=GRB.CONTINUOUS,name="联络线输入功率")
  p_sell_intra = model.addMVar(shape=(1,8),vtype=GRB.CONTINUOUS,name="联络线输出功率")
  u_dis = model.addMVar(shape=(1,8),vtype=GRB.BINARY,name="储能放电状态")
  u_ch = model.addMVar(shape=(1,8),vtype=GRB.BINARY,name="储能充电状态")
  u_buy = model.addMVar(shape=(1,8),vtype=GRB.BINARY,name="联络线输入状态")
  u_sell = model.addMVar(shape=(1,8),vtype=GRB.BINARY,name="联络线输出状态")
  soc0 = model.addVar(vtype=GRB.CONTINUOUS,name="初始电量")
  soc= model.addMVar(shape=(1,8),lb=socmin,ub=socmax,vtype=GRB.CONTINUOUS,name="储能容量百分比")
  #绝对值辅助变量
  abs_p_ch = model.addVars(8,lb=0, vtype=GRB.CONTINUOUS,name="变化绝对值1")
  abs_p_dis = model.addVars(8,lb=0, vtype=GRB.CONTINUOUS,name="变化绝对值2")
  model.update()
  '''
  约束规划
  '''
  #功率平衡约束
  '''
  边界处理i+o
  '''
  model.addConstrs(constrs=(rst_pre_value[0,i+o]+#火电1
    rst_pre_value[1,i+o]+#火电2
    rst_pre_value[2,i+o]+#火电3
    rst_pre_value[3,i+o]+#火电4
    rst_pre_value[4,i+o]+#火电5
    rst_pre_value[5,i+o]#水电
    -p_ch_intra[0,i]+#储能充电
    p_dis_intra[0,i]+#储能放电
    test.pw_min_intra[i+o]*new_coef[i]+
    test.pv_min_intra[i+o]*new_coef[i]+
    p_buy_intra[0,i]-
    p_sell_intra[0,i]
    ==test.pl_min_intra[i+o]*new_coef[i]
    for i in range(8)
    ))
  #日中储能约束
  model.addConstr(-p_ch_intra<=0)
  model.addConstr(p_ch_intra<=p_s_max*u_ch)
  model.addConstr(-p_dis_intra<=0)
  model.addConstr(p_dis_intra<=p_s_max*u_dis)
  model.addConstr(u_ch+u_dis<=1)

  for i in range(1,8):
    if i+o==95:
      model.addConstr(soc[0,95-o]==0.5)
    model.addConstr(soc[0,i]== soc[0,i-1]*(1-theta)+(p_ch_intra[0,i]*yita-p_dis_intra[0,i]/yita)*0.25/capmax)
  if o==0:
    model.addConstr(soc0==0.5)
  else:
    model.addConstr(soc0==soclast)
  
  model.addConstr(soc[0,0]==soc0*(1-theta)+(p_ch_intra[0,0]*yita-p_dis_intra[0,0]/yita)*0.25/capmax)

  #联络线约束
  model.addConstr(-p_buy_intra<=0)
  model.addConstr(p_buy_intra<=p_tie_max*u_buy)
  model.addConstr(-p_sell_intra<=0)
  model.addConstr(p_sell_intra<=p_tie_max*u_sell)
  model.addConstr(u_sell+u_buy<=1)
  #目标函数
  F=0
  for i in range(8):
    # 绝对值：y = |x|
    #model.addGenConstrAbs(abs_p_ch[i], p_ch_intra[0,i].item() + rst_pre_value[6,i])
    #model.addGenConstrAbs(abs_p_dis[i], p_dis_intra[0,i].item() - rst_pre_value[7,i])
    #abs_p_ch[0,i]+abs_p_dis[0,i]+
    expr_ch = p_ch_intra[0,i].item() + rst_pre_value[6,i]   # 或减号
    model.addConstr(abs_p_ch[i] >=  expr_ch)
    model.addConstr(abs_p_ch[i] >= -expr_ch)

    expr_dis = p_dis_intra[0,i].item() - rst_pre_value[7,i]
    model.addConstr(abs_p_dis[i] >=  expr_dis)
    model.addConstr(abs_p_dis[i] >= -expr_dis)

    F +=0.1*abs_p_ch[i]+0.1*abs_p_dis[i]+200*p_buy_intra[0,i]+p_sell_intra[0,i]

  model.setObjective(F,GRB.MINIMIZE)
  model.optimize()
  if model.status != GRB.OPTIMAL:
        print("Model is infeasible. Computing IIS...")
        model.computeIIS()
        model.write("infeasible.ilp")
        print("IIS written to 'infeasible.ilp'")
  elif model.status == GRB.UNBOUNDED:
        print("UNBOUNDED!!!")
  else:
    rst =[
    np.array(p_sell_intra.X)[0,0],
    np.array(p_buy_intra.X)[0,0],
    np.array(soc.X)[0,0],
    np.array(p_ch_intra.X)[0,0],
    np.array(p_dis_intra.X)[0,0],
    np.array(u_ch.X)[0,0],
    np.array(u_dis.X)[0,0],
    ]
    return (rst,rst[2])

theory = np.zeros((1,7))
for i in range(96):
  
  if i==0:
    rst_short,soc_last  = rollOptimization(new_coef,o,0.5)
    theory = np.vstack((theory,rst_short))
    
  else:  
    rst_short,soc_last  = rollOptimization(new_coef,o,soc_last)
    theory = np.vstack((theory,rst_short))
  o=i+1
  #模拟预测数据刷新
  new_coef = np.random.uniform(0.95,1.05,7)
  new_coef = np.insert(new_coef,0,1)
theory_df = pandas.DataFrame(theory)
theory_df.to_csv("theory_df.csv",index=False,header=False)