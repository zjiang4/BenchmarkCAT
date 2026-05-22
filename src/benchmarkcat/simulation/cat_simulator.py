"""
CAT Simulator - 基于已有响应数据的自适应测试仿真

核心思路:
1. 使用Fixed条件下的所有62题响应作为"ground truth"
2. 模拟CAT过程: 选题 → 获取已知响应 → 更新θ → 检查停止
3. 可以快速测试不同的停止标准、SEM阈值等

优势:
- 不需要重新调用LLM
- 可以反复调优参数
- 完全可重复
- 节省时间和成本
"""

import json
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, field
from catsim import irt
from catsim.selection import MaxInfoSelector
from catsim.estimation import NumericalSearchEstimator


@dataclass
class SimulationResult:
    """仿真结果"""
    model_name: str
    theta_final: float
    sem_final: float
    n_items: int
    items_administered: List[int]
    theta_trajectory: List[float]
    sem_trajectory: List[float]
    responses: List[int]
    stop_reason: str
    accuracy: float
    config_used: Dict


class AdaptiveSEMStopper:
    """分层SEM停止标准"""
    
    def __init__(self, item_pool_stats: Dict):
        """
        Args:
            item_pool_stats: {
                'mean_difficulty': float,
                'difficulty_range': Tuple[float, float]
            }
        """
        self.pool_mean = item_pool_stats['mean_difficulty']
        
    def get_threshold(self, theta_estimate: float) -> float:
        """根据θ与题库中心的距离返回SEM阈值"""
        distance = abs(theta_estimate - self.pool_mean)
        
        if distance <= 0.5:
            return 0.35  # 核心范围 - 严格
        elif distance <= 1.0:
            return 0.45  # 边缘范围 - 中等
        else:
            return 0.55  # 外围范围 - 放宽
    
    def should_stop(self, theta: float, sem: float) -> Tuple[bool, str]:
        """检查是否应该停止"""
        threshold = self.get_threshold(theta)
        
        if sem <= threshold:
            return True, f"SEM_converged (threshold={threshold:.2f})"
        else:
            return False, ""


class CATSimulator:
    """CAT仿真器"""
    
    def __init__(self, item_pool_path: str):
        """
        初始化仿真器
        
        Args:
            item_pool_path: 题库文件路径
        """
        self.item_pool = self._load_item_pool(item_pool_path)
        self.item_pool_stats = self._compute_pool_stats()
        
    def _load_item_pool(self, path: str) -> Dict:
        """加载题库"""
        import pandas as pd
        df = pd.read_csv(path)
        
        # 重命名列以匹配catsim的预期
        df = df.rename(columns={
            'discrimination': 'a',
            'difficulty': 'b',
            'guessing': 'c',
            'upper_asymptote': 'd'
        })
        
        # 如果没有d参数，设置为1.0
        if 'd' not in df.columns:
            df['d'] = 1.0
        
        return {
            'items': df.to_dict('records'),
            'n_items': len(df),
            'a_params': df['a'].values,
            'b_params': df['b'].values,
            'c_params': df['c'].values,
            'd_params': df['d'].values if 'd' in df.columns else np.ones(len(df))
        }
    
    def _compute_pool_stats(self) -> Dict:
        """计算题库统计信息"""
        return {
            'mean_difficulty': np.mean(self.item_pool['b_params']),
            'difficulty_range': (
                np.min(self.item_pool['b_params']),
                np.max(self.item_pool['b_params'])
            ),
            'std_difficulty': np.std(self.item_pool['b_params'])
        }
    
    def load_model_responses(self, fixed_result_path: str) -> Tuple[Dict[int, int], str]:
        """
        加载模型的完整响应数据
        
        Returns:
            responses: {item_index: response} (0=错误, 1=正确)
            model_name: 模型名称
        """
        with open(fixed_result_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        model_name = data['model']
        
        # Fixed条件是顺序的所有题目，responses按0-61顺序排列
        responses = {}
        for item_idx, response in enumerate(data['responses']):
            responses[item_idx] = response
        
        return responses, model_name
    
    def simulate_cat(
        self,
        model_responses: Dict[int, int],
        model_name: str,
        sem_mode: str = 'adaptive',  # 'adaptive', 'fixed_045', 'fixed_035'
        max_items: int = 40,
        min_items: int = 5,
        initial_theta: float = 0.0
    ) -> SimulationResult:
        """
        仿真CAT过程
        
        Args:
            model_responses: 模型对所有题目的响应
            model_name: 模型名称
            sem_mode: SEM标准模式
                - 'adaptive': 分层SEM (0.35/0.45/0.55)
                - 'fixed_045': 固定SEM ≤ 0.45
                - 'fixed_035': 固定SEM ≤ 0.35
            max_items: 最大题目数
            min_items: 最小题目数
            initial_theta: 初始θ估计
        
        Returns:
            仿真结果
        """
        # 初始化
        selector = MaxInfoSelector()
        estimator = NumericalSearchEstimator(method='bounded', dodd=True)
        
        if sem_mode == 'adaptive':
            sem_stopper = AdaptiveSEMStopper(self.item_pool_stats)
        else:
            # 固定阈值
            fixed_threshold = 0.45 if sem_mode == 'fixed_045' else 0.35
        
        # CAT状态
        theta_current = initial_theta
        items_administered = []
        responses = []
        theta_trajectory = [theta_current]
        sem_trajectory = []
        
        # 已使用的题目索引（catsim使用0-based）
        administered_indices = []
        
        # 仿真循环
        for item_num in range(1, max_items + 1):
            # 1. 选择下一题
            item_index = selector.select(
                items=self.item_pool['items'],
                administered_items=administered_indices,
                theta=theta_current
            )
            
            # 2. 获取该题的已知响应
            response = model_responses.get(item_index, 0)  # 如果没有，默认错误
            
            # 3. 更新已管理列表
            administered_indices.append(item_index)
            items_administered.append(item_index)
            responses.append(response)
            
            # 4. 更新θ估计
            theta_current = estimator.estimate(
                items=self.item_pool['items'],
                administered_items=administered_indices,
                response_vector=responses,
                est_theta=theta_current
            )
            
            # 5. 计算SEM
            sem = self._compute_sem(theta_current, administered_indices)
            
            theta_trajectory.append(theta_current)
            sem_trajectory.append(sem)
            
            # 6. 检查停止标准（在min_items之后）
            if item_num >= min_items:
                if sem_mode == 'adaptive':
                    should_stop, reason = sem_stopper.should_stop(theta_current, sem)
                else:
                    should_stop = (sem <= fixed_threshold)
                    reason = f"SEM_converged (threshold={fixed_threshold})" if should_stop else ""
                
                if should_stop:
                    stop_reason = reason
                    break
        else:
            # 达到max_items
            stop_reason = "max_items"
        
        # 计算准确率
        accuracy = sum(responses) / len(responses) if responses else 0.0
        
        return SimulationResult(
            model_name=model_name,
            theta_final=theta_current,
            sem_final=sem_trajectory[-1] if sem_trajectory else 1.0,
            n_items=len(items_administered),
            items_administered=items_administered,
            theta_trajectory=theta_trajectory,
            sem_trajectory=sem_trajectory,
            responses=responses,
            stop_reason=stop_reason,
            accuracy=accuracy,
            config_used={
                'sem_mode': sem_mode,
                'max_items': max_items,
                'min_items': min_items,
                'initial_theta': initial_theta
            }
        )
    
    def _compute_sem(self, theta: float, administered_indices: List[int]) -> float:
        """
        计算标准误 of Measurement
        
        SEM = 1 / sqrt(Test Information)
        Test Information = sum(Item Information)
        """
        test_info = 0.0
        
        for idx in administered_indices:
            a = self.item_pool['a_params'][idx]
            b = self.item_pool['b_params'][idx]
            c = self.item_pool['c_params'][idx]
            
            # 计算项目信息量
            item_info = irt.inf(theta, a, b, c)
            test_info += item_info
        
        if test_info > 0:
            sem = 1.0 / np.sqrt(test_info)
        else:
            sem = 10.0  # 如果没有信息，返回大值
        
        return sem
    
    def compare_sem_modes(
        self,
        model_responses: Dict[int, int],
        model_name: str
    ) -> Dict[str, SimulationResult]:
        """
        对比不同SEM标准的效果
        
        Returns:
            {
                'adaptive': SimulationResult,
                'fixed_045': SimulationResult,
                'fixed_035': SimulationResult
            }
        """
        results = {}
        
        for mode in ['adaptive', 'fixed_045', 'fixed_035']:
            results[mode] = self.simulate_cat(
                model_responses=model_responses,
                model_name=model_name,
                sem_mode=mode
            )
        
        return results


def run_simulation_study(
    item_pool_path: str,
    fixed_results_dir: str,
    output_path: str
):
    """
    运行完整的仿真研究
    
    Args:
        item_pool_path: 题库路径
        fixed_results_dir: Fixed结果目录
        output_path: 输出路径
    """
    simulator = CATSimulator(item_pool_path)
    
    # 查找所有fixed结果文件
    fixed_files = list(Path(fixed_results_dir).glob('*_fixed.json'))
    
    all_results = {
        'adaptive': [],
        'fixed_045': [],
        'fixed_035': []
    }
    
    print(f"Found {len(fixed_files)} models to simulate")
    print("=" * 60)
    
    for fixed_file in fixed_files:
        # 加载响应
        responses, model_name = simulator.load_model_responses(str(fixed_file))
        
        print(f"\nSimulating: {model_name}")
        
        # 对比不同SEM标准
        comparison = simulator.compare_sem_modes(responses, model_name)
        
        for mode, result in comparison.items():
            all_results[mode].append(result)
            
            print(f"  {mode:12s}: θ={result.theta_final:6.3f}, "
                  f"SEM={result.sem_final:5.3f}, "
                  f"Items={result.n_items:2d}, "
                  f"Acc={result.accuracy:.2%}, "
                  f"Stop={result.stop_reason}")
    
    # 保存结果
    output_data = {}
    for mode, results in all_results.items():
        output_data[mode] = [
            {
                'model': r.model_name,
                'theta': r.theta_final,
                'sem': r.sem_final,
                'n_items': r.n_items,
                'accuracy': r.accuracy,
                'stop_reason': r.stop_reason,
                'theta_trajectory': r.theta_trajectory,
                'sem_trajectory': r.sem_trajectory,
                'config': r.config_used
            }
            for r in results
        ]
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)
    
    print("\n" + "=" * 60)
    print("SIMULATION SUMMARY")
    print("=" * 60)
    
    for mode in ['adaptive', 'fixed_045', 'fixed_035']:
        results = all_results[mode]
        converged = sum(1 for r in results if 'SEM' in r.stop_reason)
        
        print(f"\n{mode}:")
        print(f"  Convergence rate: {converged}/{len(results)} ({converged/len(results):.1%})")
        print(f"  Mean items: {np.mean([r.n_items for r in results]):.1f}")
        print(f"  Mean SEM: {np.mean([r.sem_final for r in results]):.3f}")
    
    print(f"\nResults saved to: {output_path}")
    
    return all_results


if __name__ == "__main__":
    # 运行仿真研究
    results = run_simulation_study(
        item_pool_path="ui/data/sample_item_pool.csv",
        fixed_results_dir="results",
        output_path="results/simulation_comparison.json"
    )
