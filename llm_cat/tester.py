import os
import json
import time
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any
from datetime import datetime
import requests
from catsim.initialization import RandomInitializer, FixedPointInitializer
from catsim.selection import MaxInfoSelector, RandomSelector, LinearSelector
from catsim.estimation import NumericalSearchEstimator
from catsim.stopping import MaxItemStopper, MinErrorStopper
from catsim.irt import icc
import re

from .config import LLMConfig, CATConfig, ItemBankConfig, DEFAULT_ITEM_BANK_CONFIG, DEFAULT_LLM_CONFIG

class LLMAdaptiveTester:
    """Main class for conducting computerized adaptive testing on LLMs."""
    
    def __init__(
        self,
        item_bank_path: str,
        cat_config: Dict[str, Any],
        llm_config: Optional[Dict[str, Any]] = None,
        encoding: str = "latin1",
        column_map: Optional[Dict[str, str]] = None,
        default_params: Optional[Dict[str, float]] = None
    ):
        """Initialize the adaptive tester.
        
        Args:
            item_bank_path: Path to the item bank CSV file
            cat_config: CAT configuration dictionary
            llm_config: LLM configuration dictionary (optional for mock testing)
            encoding: Encoding of the item bank file
            column_map: Mapping of column names
            default_params: Default parameter values
        """
        self.item_bank_path = item_bank_path
        self.cat_config = cat_config
        self.llm_config = llm_config
        self.encoding = encoding
        self.column_map = column_map or {
            "question": "Question",
            "answer": "Key",
            "a_param": "a",
            "b_param": "b",
            "c_param": "c",
            "d_param": "d"
        }
        self.default_params = default_params or {
            "c_param": 0.0,
            "d_param": 1.0,
            "exposure": 0.0
        }
        
        # Load item bank
        self._load_item_bank()
        
        # Initialize CAT components
        self._initialize_cat_components()
        
        # Initialize test state
        self.reset_test_state()
    
    def _load_item_bank(self):
        """Load and preprocess the item bank."""
        try:
            # Read item bank
            self.item_bank_df = pd.read_csv(self.item_bank_path, encoding=self.encoding)
            print(f"Successfully loaded item bank with {len(self.item_bank_df)} items")
            print(f"Columns: {self.item_bank_df.columns.tolist()}")
            
            # Extract item parameters
            self.items = []
            self.questions = []
            self.answers = []
            
            for _, row in self.item_bank_df.iterrows():
                # Get item parameters
                a = float(row.get(self.column_map["a_param"], self.default_params.get("a_param", 1.0)))
                b = float(row.get(self.column_map["b_param"], self.default_params.get("b_param", 0.0)))
                c = float(row.get(self.column_map.get("c_param"), self.default_params.get("c_param", 0.0)))
                d = float(row.get(self.column_map.get("d_param"), self.default_params.get("d_param", 1.0)))
                
                # Store item parameters
                self.items.append([a, b, c, d])
                
                # Store question and answer
                self.questions.append(str(row[self.column_map["question"]]))
                self.answers.append(str(row[self.column_map["answer"]]))
            
            # Convert to numpy array
            self.items = np.array(self.items)
            
            # Add exposure rate column
            self.items = np.column_stack((self.items, np.zeros(len(self.items))))
            
        except Exception as e:
            raise Exception(f"Error loading item bank: {str(e)}")
    
    def _initialize_cat_components(self):
        """Initialize CAT components based on configuration."""
        # Initialize ability estimator
        self.estimator = NumericalSearchEstimator()
        
        # Initialize item selector
        selector_name = self.cat_config.item_selector
        if selector_name == "MaxInfoSelector":
            self.selector = MaxInfoSelector()
        elif selector_name == "RandomSelector":
            self.selector = RandomSelector()
        elif selector_name == "LinearSelector":
            self.selector = LinearSelector()
        else:
            raise ValueError(f"Unknown item selector: {selector_name}")
        
        # Initialize ability initializer
        init_method = self.cat_config.initialization_method
        if init_method == "random":
            self.initializer = RandomInitializer()
        else:  # fixed
            init_theta = float(self.cat_config.initial_theta)
            self.initializer = FixedPointInitializer(init_theta)
        
        # Initialize stopping criterion
        max_items = self.cat_config.stopping_criterion.get("max_items", 20)
        min_error = self.cat_config.stopping_criterion.get("min_error")
        
        self.stoppers = [MaxItemStopper(max_itens=max_items)]
        if min_error is not None:
            self.stoppers.append(MinErrorStopper(min_error))
    
    def reset_test_state(self):
        """Reset the test state for a new test."""
        self.administered_items = []
        self.responses = []
        self.theta_estimates = []
        self.sem_history = []
        self.current_theta = None
        self.current_sem = None
        self.test_log = []
        self.start_time = None
    
    def _query_llm(self, question: str) -> str:
        """Query the LLM with a question and return the response.
        
        This method should be overridden for mock testing.
        """
        if not self.llm_config:
            raise ValueError("LLM configuration is required for real testing")
        
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.llm_config.api_key}"
        }
        
        data = {
            "model": self.llm_config.model,
            "messages": [
                {
                    "role": "system",
                    "content": getattr(self.llm_config, "system_prompt", "Please answer the following question.")
                },
                {
                    "role": "user",
                    "content": question
                }
            ],
            "temperature": getattr(self.llm_config, "temperature", 0.1),
            "max_tokens": getattr(self.llm_config, "max_tokens", 1000)
        }
        
        try:
            response = requests.post(
                self.llm_config.base_url + "/chat/completions",
                headers=headers,
                json=data
            )
            
            if response.status_code != 200:
                print(f"API request failed: {response.text}")
                return json.dumps({"Answer": "ERROR"})
            
            content = response.json()["choices"][0]["message"]["content"]
            print(f"Raw LLM response: {content}")
            
            # Clean up response - remove markdown code block if present
            content = content.strip()
            if content.startswith("```"):
                content = content.split("\n", 1)[1] if "\n" in content else content[3:]
            if content.startswith("json"):
                content = content.split("\n", 1)[1] if "\n" in content else content[4:]
            if content.endswith("```"):
                content = content.rsplit("\n", 1)[0] if "\n" in content else content[:-3]
            content = content.strip()
            
            # Try to parse as JSON
            try:
                answer_data = json.loads(content)
                if "Answer" in answer_data:
                    answer = answer_data["Answer"].strip().upper()
                    if answer in ["A", "B", "C", "D", "E"]:
                        return json.dumps({"Answer": answer})
            except json.JSONDecodeError:
                pass
            
            # If JSON parsing fails, try to extract the letter directly
            for pattern in [
                r'[\{\s]"Answer"[\s]*:[\s]*"([A-E])"',  # {"Answer": "A"}
                r'[\{\s]"answer"[\s]*:[\s]*"([A-E])"',  # {"answer": "A"}
                r'[\{\s]"Answer"[\s]*:[\s]*([A-E])',    # {"Answer": A}
                r'[\{\s]"answer"[\s]*:[\s]*([A-E])',    # {"answer": A}
                r'Answer:[\s]*([A-E])',                 # Answer: A
                r'answer:[\s]*([A-E])',                 # answer: A
                r'选择[\s]*([A-E])',                    # 选择 A
                r'([A-E])[\s]*选项',                    # A 选项
                r'([A-E])[.\)]',                        # A. or A)
                r'[^A-Z]([A-E])[^A-Z]',                 # Surrounded by non-letters
                r'^([A-E])$'                            # Just A
            ]:
                match = re.search(pattern, content.upper())
                if match:
                    return json.dumps({"Answer": match.group(1)})
            
            print(f"Could not extract valid answer from response: {content}")
            return json.dumps({"Answer": "ERROR"})
            
        except Exception as e:
            print(f"Error in LLM API call: {str(e)}")
            print(f"Prompt was: {question}")
            return json.dumps({"Answer": "ERROR"})
    
    def _check_stopping_criteria(self) -> Tuple[bool, str]:
        """Check if any stopping criterion is met."""
        for stopper in self.stoppers:
            if isinstance(stopper, MaxItemStopper):
                if len(self.administered_items) >= stopper.max_itens:
                    return True, "Maximum items reached"
            elif isinstance(stopper, MinErrorStopper):
                if self.current_sem is not None and self.current_sem <= stopper._min_error:
                    return True, "Target precision reached"
        return False, ""
    
    def run_test(self) -> Dict[str, Any]:
        """Run the adaptive test and return results."""
        print("\nStarting adaptive test...")
        print(f"Item bank has {len(self.items)} items")
        print(f"Using {self._get_model_name()} model\n")
        
        self.reset_test_state()
        self.start_time = time.time()
        
        # 创建详细日志记录
        detailed_log = []
        
        try:
            # Initialize ability estimate
            self.current_theta = self.initializer.initialize()
            self.theta_estimates.append(self.current_theta)
            
            # 记录初始化信息
            detailed_log.append({
                "step": "initialization",
                "initial_theta": float(self.current_theta),
                "method": self.cat_config.initialization_method
            })
            
            while True:
                # 记录当前状态
                step_log = {
                    "step_num": len(self.administered_items) + 1,
                    "current_theta": float(self.current_theta) if self.current_theta is not None else None,
                    "current_sem": float(self.current_sem) if self.current_sem is not None else None
                }
                
                # Select next item
                available_mask = np.ones(len(self.items), dtype=bool)
                available_mask[self.administered_items] = False
                
                # Get available items
                available_items = self.items[available_mask]
                
                # 记录可用题目数量
                step_log["available_items_count"] = int(np.sum(available_mask))
                
                # Select next item from available items
                if len(self.administered_items) == 0:
                    # For the first item, use random selection
                    next_local_idx = np.random.randint(len(available_items))
                    step_log["selection_method"] = "random"
                else:
                    # For subsequent items, use the configured selector
                    step_log["selection_method"] = self.cat_config.item_selector
                    
                    # 记录选择过程
                    selection_info = {"candidate_items": []}
                    
                    # 计算并记录每个候选题目的信息量
                    if self.cat_config.item_selector == "MaxInfoSelector":
                        info_values = []
                        for i, item in enumerate(available_items):
                            a, b, c, d = item[0], item[1], item[2], item[3]
                            p = icc(theta=self.current_theta, a=a, b=b, c=c, d=d)
                            q = 1 - p
                            info = (a**2) * ((p-c)**2) / (p*q) if p*q > 0 else 0
                            info_values.append((i, float(info)))
                        
                        # 记录前5个最高信息量的题目
                        top_items = sorted(info_values, key=lambda x: x[1], reverse=True)[:5]
                        for idx, info in top_items:
                            item_global_idx = np.where(available_mask)[0][idx]
                            selection_info["candidate_items"].append({
                                "item_idx": int(item_global_idx),
                                "info_value": float(info),
                                "a": float(available_items[idx][0]),
                                "b": float(available_items[idx][1])
                            })
                    
                    step_log["selection_info"] = selection_info
                    
                    next_local_idx = self.selector.select(
                        items=available_items,
                        administered_items=self.items[self.administered_items],
                        est_theta=self.current_theta,
                        response_vector=self.responses
                    )
                
                # Convert local index to global index
                next_item_idx = np.where(available_mask)[0][next_local_idx]
                
                # 记录选中的题目信息
                selected_item = self.items[next_item_idx]
                step_log["selected_item"] = {
                    "item_idx": int(next_item_idx),
                    "a": float(selected_item[0]),
                    "b": float(selected_item[1]),
                    "c": float(selected_item[2]),
                    "d": float(selected_item[3])
                }
                
                # Administer item
                question = self.questions[next_item_idx]
                correct_answer = self.answers[next_item_idx]
                
                step_log["question"] = question
                step_log["correct_answer"] = correct_answer
                
                print(f"Item {len(self.administered_items) + 1}: {question[:100]}...")
                
                # Get LLM response
                llm_response = self._query_llm(question)
                print(f"LLM Response: {llm_response}")
                
                step_log["llm_response"] = llm_response
                
                try:
                    response_json = json.loads(llm_response)
                    llm_answer = response_json.get("Answer", "").strip().upper()
                except:
                    llm_answer = llm_response.strip().upper()
                
                step_log["llm_answer"] = llm_answer
                
                # Check if correct
                is_correct = llm_answer == correct_answer.strip().upper()
                print(f"Correct answer: {correct_answer}")
                print(f"Response is {'correct' if is_correct else 'incorrect'}\n")
                
                step_log["is_correct"] = is_correct
                
                # Update test state
                self.administered_items.append(next_item_idx)
                self.responses.append(int(is_correct))
                
                # 记录当前已作答题目和反应
                step_log["administered_items"] = [int(i) for i in self.administered_items]
                step_log["responses"] = [int(r) for r in self.responses]
                
                # Update ability estimate
                try:
                    # 记录能力估计过程
                    estimation_log = {}
                    
                    # Get administered items and responses
                    admin_items = self.items[self.administered_items]
                    response_vector = np.array(self.responses)
                    
                    # 记录用于估计的题目参数
                    estimation_log["items_for_estimation"] = []
                    for i, item in enumerate(admin_items):
                        estimation_log["items_for_estimation"].append({
                            "item_idx": int(self.administered_items[i]),
                            "a": float(item[0]),
                            "b": float(item[1]),
                            "c": float(item[2]),
                            "d": float(item[3]),
                            "response": int(response_vector[i])
                        })
                    
                    # Calculate probabilities for all administered items
                    ps = np.zeros(len(admin_items))
                    for i, item in enumerate(admin_items):
                        ps[i] = icc(theta=self.current_theta, a=item[0], b=item[1], c=item[2], d=item[3])
                    
                    # 记录当前theta下的概率
                    estimation_log["probabilities"] = [float(p) for p in ps]
                    
                    # Calculate log-likelihood
                    ll = np.sum(np.where(response_vector == 1, np.log(ps), np.log(1 - ps)))
                    estimation_log["current_log_likelihood"] = float(ll)
                    
                    # Find theta that maximizes log-likelihood
                    def neg_ll(theta):
                        ps = np.zeros(len(admin_items))
                        for i, item in enumerate(admin_items):
                            ps[i] = icc(theta=theta, a=item[0], b=item[1], c=item[2], d=item[3])
                        return -np.sum(np.where(response_vector == 1, np.log(ps), np.log(1 - ps)))
                    
                    from scipy.optimize import minimize_scalar
                    
                    # Get bounds from item difficulties
                    b_min = np.min(self.items[:, 1])
                    b_max = np.max(self.items[:, 1])
                    margin = (b_max - b_min) / 3
                    
                    # 记录优化边界
                    estimation_log["optimization_bounds"] = {
                        "lower": float(b_min - margin),
                        "upper": float(b_max + margin)
                    }
                    
                    # Optimize within bounds
                    res = minimize_scalar(
                        neg_ll,
                        bounds=(b_min - margin, b_max + margin),
                        method='bounded'
                    )
                    
                    # 记录优化结果
                    estimation_log["optimization_result"] = {
                        "success": bool(res.success),
                        "function_evaluations": int(res.nfev),
                        "message": str(res.message) if hasattr(res, 'message') else None
                    }
                    
                    # 更新theta
                    prev_theta = self.current_theta
                    self.current_theta = res.x
                    
                    estimation_log["theta_change"] = {
                        "from": float(prev_theta),
                        "to": float(self.current_theta),
                        "delta": float(self.current_theta - prev_theta)
                    }
                    
                    # Calculate SEM
                    info = 0.0
                    item_info = []
                    for item_idx in self.administered_items:
                        item = self.items[item_idx]
                        p = icc(theta=self.current_theta, a=item[0], b=item[1], c=item[2], d=item[3])
                        q = 1 - p
                        if p * q > 0:
                            item_information = (item[0] ** 2) * ((p - item[2]) ** 2) / (p * q)
                            info += item_information
                            item_info.append({
                                "item_idx": int(item_idx),
                                "information": float(item_information)
                            })
                    
                    # 记录信息量
                    estimation_log["item_information"] = item_info
                    estimation_log["total_information"] = float(info)
                    
                    self.current_sem = 1.0 / np.sqrt(info) if info > 0 else float('inf')
                    estimation_log["sem"] = float(self.current_sem)
                    
                    step_log["estimation"] = estimation_log
                    
                except Exception as e:
                    print(f"Error in ability estimation: {str(e)}")
                    step_log["estimation_error"] = str(e)
                    raise
                
                self.theta_estimates.append(self.current_theta)
                self.sem_history.append(self.current_sem)
                
                # 添加本步骤的日志
                detailed_log.append(step_log)
                
                # Log item administration
                self.test_log.append({
                    "item_idx": int(next_item_idx),
                    "question": question,
                    "correct_answer": correct_answer,
                    "llm_response": llm_response,
                    "is_correct": is_correct,
                    "theta_estimate": float(self.current_theta),
                    "sem": float(self.current_sem)
                })
                
                # Check stopping criteria
                should_stop, stop_reason = self._check_stopping_criteria()
                if should_stop:
                    print(f"\nStopping test: {stop_reason}")
                    
                    # 记录停止原因
                    detailed_log.append({
                        "step": "termination",
                        "reason": stop_reason,
                        "final_theta": float(self.current_theta),
                        "final_sem": float(self.current_sem),
                        "items_administered": len(self.administered_items)
                    })
                    
                    break
            
            # Calculate final results
            test_duration = time.time() - self.start_time
            accuracy = np.mean(self.responses)
            ci_lower = self.current_theta - 1.96 * self.current_sem
            ci_upper = self.current_theta + 1.96 * self.current_sem
            
            return {
                "final_theta": float(self.current_theta),
                "final_sem": float(self.current_sem),
                "ci_lower": float(ci_lower),
                "ci_upper": float(ci_upper),
                "num_items": len(self.administered_items),
                "accuracy": float(accuracy),
                "test_duration": float(test_duration),
                "theta_estimates": [float(t) for t in self.theta_estimates],
                "sem_history": [float(s) for s in self.sem_history],
                "test_log": self.test_log,
                "detailed_log": detailed_log  # 添加详细日志
            }
            
        except Exception as e:
            print(f"Error in test step: {str(e)}")
            raise
    
    def _get_model_name(self) -> str:
        """Get the name of the IRT model being used."""
        if np.all(self.items[:, 2] == 0.0) and np.all(self.items[:, 3] == 1.0):
            return "2PL"
        elif np.all(self.items[:, 3] == 1.0):
            return "3PL"
        else:
            return "4PL" 